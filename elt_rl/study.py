"""Export and verify the matched study without exposing Tinker checkpoint paths."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean

from . import task
from .env import Manifest, grade
from .evaluate import BLOCKS, MODEL
from .rollout import save
from .stress import boundary_inputs, mutations, passes

ARMS = ("hints", "guided", "updated")


def read(path):
    return json.loads(path.read_text())


def compact(run):
    row = {k: run[k] for k in ("calls", "input", "generated", "result", "manifest")}
    row["tools"] = [t["action"].get("tool", "invalid") for t in run["trace"]]
    row["errors"] = sum("error" in t["feedback"] for t in run["trace"])
    row["configure_errors"] = sum(
        "error" in t["feedback"] and t["action"].get("tool") == "configure" for t in run["trace"]
    )
    return row


def export(directory):
    train = read(directory / "train.json")
    if train["model"] != MODEL or not train["config"]["guided"] or train["destination"] != "duckdb":
        raise ValueError("Expected guided Qwen3.5-4B on DuckDB")
    groups = []
    for attempt in train["attempts"]:
        groups.append(
            {
                **{
                    k: attempt[k]
                    for k in ("step", "seed", "check_seed", "advantages", "active_tokens")
                },
                "runs": [compact(r) for r in attempt["runs"]],
            }
        )
    steps = []
    for step in train["steps"]:
        keys = (
            "step",
            "packed_tokens",
            "active_tokens",
            "optimizer_acknowledged",
            "probe_max_abs_logprob_delta",
            "probe_tokens",
            "probe_before",
            "probe_after",
        )
        steps.append({k: step[k] for k in keys})
    arms = {}
    for arm in ARMS:
        rows = []
        for seed, check_seed in BLOCKS:
            block = read(directory / f"{arm}-{seed}.json")
            m = block["metadata"]
            expected = train["steps"][-1]["checkpoint"] if arm == "updated" else None
            if (
                m["arm"] != arm
                or m["model"] != MODEL
                or m["checkpoint"] != expected
                or m["temperature"] != 0.8
                or m["max_prompt_tokens"] != 5120
                or m["config"]
                != {
                    "strategy": "independent",
                    "size": 4,
                    "workers": 4,
                    "limit": 12,
                    "budget": 2560,
                    "guided": arm != "hints",
                    "tool_hints": arm == "hints",
                }
                or (seed, check_seed) != (block["seed"], block["check_seed"])
            ):
                raise ValueError(f"Unexpected settings for {arm}/{seed}")
            rows.append(
                {
                    "seed": seed,
                    "check_seed": check_seed,
                    "runs": [compact(r) for r in block["runs"]],
                }
            )
        arms[arm] = rows
    return {
        "model": MODEL,
        "config": train["config"],
        "steps": steps,
        "training": groups,
        "evaluation": arms,
    }


def check_run(r, seed, boundary):
    result = r["result"]
    if r["calls"] != len(r["tools"]) or not 0 < r["calls"] <= 12 or r["generated"] > 2560:
        raise ValueError("Trajectory outside reported limits")
    if not r["manifest"]:
        if (
            result["reward"]
            or result["exact"]
            or result["reason"] not in ("turn_limit", "token_limit")
        ):
            raise ValueError("Inconsistent unfinished episode")
        return False
    manifest = Manifest(**r["manifest"])
    if r["tools"][-1] != "submit" or grade(manifest, seed=seed) != result:
        raise ValueError(f"Execution mismatch on verifier seed {seed}")
    return result["exact"] and passes(manifest.sql, boundary)


def summarize(groups, boundary):
    rows = [r for g in groups for r in g["runs"]]
    robust = sum(check_run(r, g["check_seed"], boundary) for g in groups for r in g["runs"])
    return {
        "n": len(rows),
        "mean_reward": round(mean(r["result"]["reward"] for r in rows), 6),
        "submitted": sum(r["manifest"] is not None for r in rows),
        "exact": sum(r["result"]["exact"] for r in rows),
        "also_pass_boundary": robust,
        "tool_errors": sum(r["errors"] for r in rows),
        "configure_errors": sum(r["configure_errors"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("input", "generated", "calls")},
    }


def verify(report):
    """Recompute saved SQL outcomes, advantage weights and probe deltas offline."""
    task.verify_assets()
    boundary = boundary_inputs()
    config = report["config"]
    steps = report["steps"]
    if report["model"] != MODEL or not steps or config["group"] != 4:
        raise ValueError("Missing training evidence")
    current = 1
    for group in report["training"]:
        rewards = [r["result"]["reward"] for r in group["runs"]]
        if group["step"] != current or len(rewards) != 4:
            raise ValueError("Training group out of order")
        for reward, adv in zip(rewards, group["advantages"], strict=True):
            if not math.isclose(reward - mean(rewards), adv, abs_tol=1e-6):
                raise ValueError("Bad group weighting")
        if max(rewards) == min(rewards):
            if group["active_tokens"]:
                raise ValueError("Unexpected constant-reward update")
            continue
        step = steps[current - 1]
        delta = max(
            abs(a - b) for a, b in zip(step["probe_before"], step["probe_after"], strict=True)
        )
        if not (
            step["step"] == current
            and step["optimizer_acknowledged"]
            and 0 < group["active_tokens"] == step["active_tokens"] <= step["packed_tokens"]
            and math.isfinite(delta)
            and 0 < delta == step["probe_max_abs_logprob_delta"]
        ):
            raise ValueError(f"Invalid optimization receipt for step {current}")
        current += 1
    if current != len(steps) + 1:
        raise ValueError("Mismatch between effective groups and updates")
    summary = {"training": summarize(report["training"], boundary)}
    for arm in ARMS:
        groups = report["evaluation"][arm]
        for group, seeds in zip(groups, BLOCKS, strict=True):
            if (group["seed"], group["check_seed"]) != seeds or len(group["runs"]) != 4:
                raise ValueError("Unmatched evaluation cases")
        summary[arm] = summarize(groups, boundary)

    def scores(arm):
        return [r["result"]["reward"] for g in report["evaluation"][arm] for r in g["runs"]]

    pairs = {}
    for first, second in pairwise(ARMS):
        changes = [b - a for a, b in zip(scores(first), scores(second), strict=True)]
        pairs[f"{first}_to_{second}"] = {
            "higher": sum(x > 0 for x in changes),
            "equal": changes.count(0),
            "lower": sum(x < 0 for x in changes),
        }
    return {"outcomes": summary, "paired_rewards": pairs, "mutation_passes": mutations()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path)
    parser.add_argument("--report", type=Path, default=Path("results/guided.json"))
    args = parser.parse_args()
    if args.export_from:
        if args.report.exists():
            raise FileExistsError("Choose a new report path")
        report = export(args.export_from)
        report["summary"] = verify(report)
        save(args.report, report)
    else:
        report = read(args.report)
        if verify(report) != report["summary"]:
            raise ValueError("Published aggregate does not match the archived trajectories")
    print(f"Verified {len(report['steps'])} optimizer records")
    print(json.dumps(report["summary"]["outcomes"], indent=2))


if __name__ == "__main__":
    main()
