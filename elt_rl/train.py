"""On-policy Tinker training. Reuse Cookbook's renderer, packing and group centering."""

import json
import math
import secrets
from collections import defaultdict
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import tinker
from tinker.auth import tinker_has_credentials
from tinker_cookbook import model_info, renderers
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.data_processing import compute_advantages, trajectory_to_data
from tinker_cookbook.rl.types import (
    PARSE_ERROR_MASKED_METRIC_KEY,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

from .rollout import Sample, collect, entropy, save


def make_renderer(model):
    tokenizer = get_tokenizer(model)
    names = model_info.get_recommended_renderer_names(model)
    name = next((n for n in names if n.endswith("disable_thinking")), names[0])
    return renderers.get_renderer(name, tokenizer)


class TinkerPolicy:
    def __init__(self, client, renderer, temperature, topk, max_prompt_tokens=None):
        self.client = client
        self.renderer = renderer
        self.temperature = temperature
        self.topk = topk
        self.max_prompt_tokens = max_prompt_tokens

    def sample(self, messages, seed, max_tokens):
        prompt = self.renderer.build_generation_prompt(messages)
        if self.max_prompt_tokens is not None and prompt.length > self.max_prompt_tokens:
            raise RuntimeError(f"Prompt exceeds configured limit: {prompt.length} tokens")
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=self.temperature,
            seed=seed,
            stop=self.renderer.get_stop_sequences(),
        )
        response = self.client.sample(
            prompt=prompt, num_samples=1, sampling_params=params, topk_sample_logprobs=self.topk
        ).result()
        action = TokensWithLogprobs.from_sample_response(response)
        if not action.tokens or len(action.tokens) != len(action.logprobs):
            raise RuntimeError("Expected nonempty sampled tokens and aligned behavior logprobs")
        if not all(map(math.isfinite, action.logprobs)):
            raise RuntimeError("Non-finite sampling log probabilities")
        parsed, _ = self.renderer.parse_response(action.tokens)
        text = renderers.get_text_content(parsed)
        top = response.sequences[0].topk_logprobs or []
        h = entropy([[p for _, p in (row or [])] for row in top])
        transition = Transition(ob=prompt, ac=action, reward=0.0, episode_done=False)
        return Sample(text, len(action.tokens), prompt.length, h, transition)


def make_batch(runs, mask_positive_errors=False):
    """Pack each unique sampled segment once, averaging descendants at a fork."""
    rewards = [r.result["reward"] for r in runs]
    if len(runs) < 2 or max(rewards) == min(rewards):
        return [], [0.0] * len(runs), 0
    trajectories = []
    for run in runs:
        transitions = [t.sample.transition for t in run.turns]
        if not transitions or any(t is None for t in transitions):
            raise ValueError("Training requires samples from the current Tinker policy")
        trajectories.append(Trajectory(transitions, tinker.ModelInput.empty()))
    group = TrajectoryGroup(trajectories, rewards, [{} for _ in runs])
    advantages = compute_advantages([group])[0].tolist()
    # A replayed prefix holds the exact same Python Turn objects as its root.
    descendants = defaultdict(list)
    for i, run in enumerate(runs):
        for turn in run.turns:
            descendants[id(turn)].append(i)
    datums, active = [], 0
    for i, run in enumerate(runs):
        for leaves, segment in groupby(run.turns, key=lambda t: descendants[id(t)]):
            if i != leaves[0]:
                continue
            weight = sum(advantages[j] for j in leaves) / len(leaves)
            # Cookbook centers float32 returns. A balanced fork can retain roundoff.
            if abs(weight) < 1e-7:
                continue
            transitions = []
            for turn in segment:
                transition = turn.sample.transition
                if mask_positive_errors and weight > 0 and "error" in turn.feedback:
                    # Keep the failed action as context for later repairs. The
                    # Cookbook mask removes only its own policy-gradient targets.
                    transition = replace(
                        transition,
                        metrics={**transition.metrics, PARSE_ERROR_MASKED_METRIC_KEY: 1.0},
                    )
                transitions.append(transition)
            traj = Trajectory(transitions, tinker.ModelInput.empty())
            for datum in trajectory_to_data(traj, weight, include_provenance=False):
                inputs = dict(datum.loss_fn_inputs)
                count = int(inputs.pop("mask").to_torch().sum().item())
                if not count:
                    continue
                active += count
                datums.append(replace(datum, loss_fn_inputs=inputs))
    if active == 0:
        raise RuntimeError("No assistant tokens carry an advantage")
    return datums, advantages, active


def fixed_probe(client, prompt):
    values = client.compute_logprobs(prompt).result()
    scores = [v for v in values[-64:] if v is not None]
    if not scores or not all(map(math.isfinite, scores)):
        raise RuntimeError("Invalid probe probabilities")
    return scores


def train(args):
    size = args.group if args.group is not None else 4
    if size < 2 or args.steps < 1 or not 0 < args.learning_rate <= 0.01:
        raise ValueError("Use group >= 2, steps >= 1 and a positive learning rate <= 0.01")
    if not tinker_has_credentials():
        raise SystemExit(
            "Tinker credentials required. Run tinker auth login or set TINKER_API_KEY."
        )
    model = args.model or "Qwen/Qwen3.5-4B"
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Choose a fresh --out path: {out}")
    prompt_cap = getattr(args, "max_prompt_tokens", None)
    train_cap = getattr(args, "max_train_tokens", None)
    tool_hints = getattr(args, "tool_hints", False)
    guided = getattr(args, "guided", False)
    repair_hints = getattr(args, "repair_hints", False)
    schema_feedback = getattr(args, "schema_feedback", False)
    loss = getattr(args, "loss", "importance_sampling")
    mask_errors = getattr(args, "mask_positive_errors", False)
    max_groups = getattr(args, "max_groups", None)
    total_cap = getattr(args, "max_total_train_tokens", None)
    match = getattr(args, "match_verifiers", None)
    seeds = {}
    if match:
        prior = json.loads(Path(match).read_text())
        groups = prior.get("training", prior.get("attempts", []))
        seeds = {g["seed"]: g["check_seed"] for g in groups}
        if not all(args.seed + i * 30000 in seeds for i in range(args.steps)):
            raise ValueError("Missing a first-attempt verifier seed for this run")
    if any(n is not None and n < 1 for n in (prompt_cap, train_cap, max_groups, total_cap)):
        raise ValueError("Token caps must be positive")
    renderer = make_renderer(model)
    print(f"Opening Tinker LoRA training client for {model}", flush=True)
    service = tinker.ServiceClient()
    trainer = service.create_lora_training_client(
        base_model=model, rank=16, seed=args.seed
    ).result()
    client = trainer.save_weights_and_get_sampling_client().result()
    optimizer = tinker.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    history = {
        "model": model,
        "strategy": args.strategy,
        "destination": args.destination,
        "config": {
            "group": size,
            "rank": 16,
            "loss": loss,
            "mask_positive_errors": mask_errors,
            "max_groups": max_groups,
            "max_total_train_tokens": total_cap,
            "turns": args.turns,
            "budget": args.budget,
            "temperature": args.temperature,
            "learning_rate": args.learning_rate,
            "max_prompt_tokens": prompt_cap,
            "max_train_tokens": train_cap,
            "diagnostics": not args.no_diagnostics,
            "tool_hints": tool_hints,
            "guided": guided,
            "repair_hints": repair_hints,
            "schema_feedback": schema_feedback,
            "workers": args.workers,
            "seed": args.seed,
        },
        "steps": [],
        "attempts": [],
    }
    save(out, history)
    for step in range(args.steps):
        policy = TinkerPolicy(
            client,
            renderer,
            args.temperature,
            args.topk if args.strategy == "entropy" else 0,
            prompt_cap,
        )
        for attempt in range(3):
            seed = args.seed + (step * 3 + attempt) * 10000
            if max_groups is not None and len(history["attempts"]) >= max_groups:
                raise RuntimeError("Group budget reached before sampling")
            check_seed = seeds[seed] if seed in seeds else secrets.randbits(52)
            print(f"Step {step + 1}, sampling group {attempt + 1}, seed {seed}", flush=True)
            runs = collect(
                policy,
                args.strategy,
                size,
                seed,
                args.workers,
                args.threshold,
                destination=args.destination,
                limit=args.turns,
                budget=args.budget,
                diagnostics=not args.no_diagnostics,
                tool_hints=tool_hints,
                guided=guided,
                repair_hints=repair_hints,
                schema_feedback=schema_feedback,
                check_seed=check_seed,
            )
            datums, advantages, active = make_batch(runs, mask_positive_errors=mask_errors)
            history["attempts"].append(
                {
                    "seed": seed,
                    "check_seed": check_seed,
                    "step": step + 1,
                    "advantages": advantages,
                    "runs": [r.report() for r in runs],
                    "active_tokens": active,
                }
            )
            save(out, history)
            print("Execution rewards:", [r.result["reward"] for r in runs], flush=True)
            if datums:
                break
        else:
            raise RuntimeError("Three constant-reward groups. No update for this step.")

        packed = sum(d.model_input.length for d in datums)
        if (
            total_cap is not None
            and packed + sum(s["packed_tokens"] for s in history["steps"]) > total_cap
        ):
            raise RuntimeError("Cumulative training token budget exceeded")
        if train_cap is not None and packed > train_cap:
            raise RuntimeError(f"Batch exceeds configured limit: {packed} packed tokens")
        print(f"Training on {active} action tokens, {packed} packed tokens", flush=True)
        # Use an actual nonzero-advantage continuation as a fixed before/after probe.
        probe = datums[0].model_input
        last_id = int(datums[0].loss_fn_inputs["target_tokens"].to_torch()[-1].item())
        probe = probe.append_int(last_id)
        before = fixed_probe(client, probe)
        backward = trainer.forward_backward(datums, loss_fn=loss).result()
        if not all(math.isfinite(v) for v in backward.metrics.values()):
            raise RuntimeError("Non-finite training metrics")
        update = trainer.optim_step(optimizer).result()
        receipt = {
            "step": step + 1,
            "active_tokens": active,
            "datums": len(datums),
            "packed_tokens": packed,
            "probe_tokens": probe.length,
            "probe_before": before,
            "forward_backward": backward.metrics,
            "optim_step": update.metrics,
            "optimizer_acknowledged": True,
        }
        history["steps"].append(receipt)
        save(out, history)
        receipt["checkpoint"] = trainer.save_state(name=f"elt-{step + 1}").result().path
        save(out, history)
        client = trainer.save_weights_and_get_sampling_client().result()
        after = fixed_probe(client, probe)
        receipt["probe_after"] = after
        delta = max(abs(a - b) for a, b in zip(before, after, strict=True))
        receipt["probe_max_abs_logprob_delta"] = delta
        save(out, history)
        print(f"Step {step + 1}: {active} action tokens, max probe delta {delta:.6g}")
        if delta == 0:
            raise RuntimeError("Optimizer acknowledged but the fixed probe did not change")
