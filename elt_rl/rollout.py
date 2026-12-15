"""One driver for chat inference, Tinker sampling and controlled replay forks."""

import json
import math
import os
import random
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from .env import GUIDED_PROMPT, PROMPT, Episode, parse_action


def entropy(tops):
    values = []
    for row in tops[:16]:
        if not row:
            continue
        probabilities = [math.exp(p) for p in row if math.isfinite(p)]
        mass = sum(probabilities)
        if not probabilities or mass > 1.001:
            continue
        probabilities.append(max(0.0, 1 - mass))
        values.append(-sum(p * math.log(p) for p in probabilities if p))
    return statistics.mean(values) if values else None


@dataclass
class Sample:
    text: str
    tokens: int
    prompt_tokens: int
    uncertainty: float | None = None
    transition: object | None = None


@dataclass
class Turn:
    sample: Sample
    action: dict
    feedback: dict


@dataclass
class Run:
    turns: list[Turn]
    result: dict
    manifest: dict | None
    seconds: float
    prefix: int = 0
    parent: int | None = None

    def report(self):
        fresh = self.turns[self.prefix :]
        return {
            "result": self.result,
            "manifest": self.manifest,
            "elapsed_s": round(self.seconds, 3),
            "shared_turns": self.prefix,
            "parent": self.parent,
            "calls": len(fresh),
            "generated": sum(t.sample.tokens for t in fresh),
            "input": sum(t.sample.prompt_tokens for t in fresh),
            "trace": [
                {
                    "action": t.action,
                    "feedback": t.feedback,
                    "entropy": t.sample.uncertainty,
                    "tokens": t.sample.tokens,
                }
                for t in self.turns
            ],
        }


class ChatPolicy:
    def __init__(self, key, model, topk=5, temperature=0.8):
        if not key:
            raise ValueError("Set ELT_API_KEY or use --key-stdin")
        base = os.environ.get("ELT_API_BASE", "")
        if not base.startswith("https://"):
            raise ValueError("Set ELT_API_BASE to the HTTPS API root for your ELT_API_KEY")
        self.url = base.rstrip("/") + "/chat/completions"
        self.key, self.model, self.topk, self.temperature = key, model, topk, temperature

    def sample(self, messages, seed, max_tokens):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "response_format": {"type": "json_object"},
        }
        if self.topk:
            body.update(logprobs=True, top_logprobs=self.topk)
        request = Request(
            self.url,
            json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        proxy = os.getenv("ELT_HTTPS_PROXY")
        client = build_opener(ProxyHandler({"https": proxy})) if proxy else build_opener()
        try:
            with client.open(request, timeout=60) as response:
                payload = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(
                f"Model service HTTP {exc.code}. Check model and top-k support."
            ) from exc
        choice = payload["choices"][0]
        usage = payload["usage"]
        tops = (choice.get("logprobs") or {}).get("content") or []
        scores = [[p["logprob"] for p in item.get("top_logprobs", [])] for item in tops]
        return Sample(
            choice["message"]["content"] or "",
            usage["completion_tokens"],
            usage["prompt_tokens"],
            entropy(scores),
        )


def play(
    policy,
    *,
    destination="duckdb",
    seed=1,
    check_seed=None,
    limit=24,
    budget=4096,
    prefix=(),
    parent=None,
    prompt=PROMPT,
    diagnostics=True,
    episode=None,
    tool_hints=False,
    guided=False,
    schema_reminder=False,
    repair_hints=False,
    schema_feedback=False,
):
    started = time.monotonic()
    if guided:
        if tool_hints or episode is not None or prompt != PROMPT:
            raise ValueError(
                "Guided mode requires the standard trains episode without --tool-hints"
            )
        prompt = GUIDED_PROMPT
    if schema_reminder:
        if not guided:
            raise ValueError("The schema reminder requires guided trains mode")
        prompt += (
            "\nTable roles for SQL: the input tables are train (singular) and cars. "
            "trains (plural) is the output. A build can read only inputs and its own CTEs. "
            "You can query trains after a successful build."
        )
    episode = (
        episode
        if episode is not None
        else Episode(
            destination,
            limit,
            check_seed,
            diagnostics,
            tool_hints=tool_hints,
            guided=guided,
            repair_hints=repair_hints,
            schema_feedback=schema_feedback,
        )
    )
    if tool_hints:
        prompt += (
            "\nFollow next_action_hint. When its value is an object, output that object "
            "alone. When it is text, follow the instructions. Encode SQL as a JSON "
            "string on one line. No markdown."
        )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Complete {episode.task_id} using {destination}. Start now."},
    ]
    turns = []
    with closing(episode) as env:
        while not env.done:
            index = len(turns)
            if index < len(prefix):
                turn = prefix[index]
                observation = env.step(turn.action)
                if json.dumps(observation, default=str) != json.dumps(turn.feedback, default=str):
                    raise RuntimeError(f"Prefix replay diverged at turn {index + 1}")
            else:
                if budget <= 0:
                    env.result["reason"] = "token_limit"
                    break
                sample = policy.sample(messages, seed + index, min(1200, budget))
                action = parse_action(sample.text)
                turn = Turn(sample, action, env.step(action))
            budget -= turn.sample.tokens
            turns.append(turn)
            messages.extend(
                [
                    {"role": "assistant", "content": turn.sample.text},
                    {"role": "user", "content": json.dumps(turn.feedback, default=str)},
                ]
            )
        return Run(turns, env.result, env.manifest, time.monotonic() - started, len(prefix), parent)


def branch_point(run, strategy, seed, threshold=0.02):
    # A boundary is immediately after a tool result, before its next assistant action.
    candidates = [
        i
        for i in range(1, len(run.turns))
        if run.turns[i - 1].action.get("tool") in ("sync", "query", "build")
        or "error" in run.turns[i - 1].feedback
    ]
    if not candidates:
        return None
    if strategy == "random":
        return random.Random(seed).choice(candidates)
    if strategy == "error":
        return next(
            (
                i
                for i in candidates
                if "error" in run.turns[i - 1].feedback or "warnings" in run.turns[i - 1].feedback
            ),
            None,
        )
    baseline = run.turns[0].sample.uncertainty
    if baseline is None:
        raise RuntimeError("The entropy arm requires top-k log probabilities")
    scores = [
        (run.turns[i].sample.uncertainty - baseline, i)
        for i in candidates
        if run.turns[i].sample.uncertainty is not None
    ]
    if not scores:
        raise RuntimeError("No usable post-tool entropy samples")
    delta, index = max(scores)
    return index if delta > threshold else None


def collect(policy, strategy, size, seed, workers=2, threshold=0.02, **kwargs):
    if size < 1 or (strategy != "independent" and size % 2):
        raise ValueError("Use a positive, even group size for branching")
    count = size if strategy == "independent" else size // 2
    kwargs.setdefault("check_seed", random.SystemRandom().getrandbits(64))

    def rollout(index):
        return play(policy, seed=seed + index * 100, **kwargs)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        roots = list(pool.map(rollout, range(count)))
        if strategy == "independent":
            return roots

        def continuation(i):
            point = branch_point(roots[i], strategy, seed + i, threshold)
            if point is None:
                return rollout(count + i)
            return play(
                policy,
                seed=seed + (count + i) * 100,
                prefix=roots[i].turns[:point],
                parent=i,
                **kwargs,
            )

        return roots + list(pool.map(continuation, range(count)))


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        handle.write(content)
    Path(handle.name).replace(path)
