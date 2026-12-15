"""Matched-budget evaluation of inference policies on the same frozen task."""

import argparse
import hashlib
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from . import task
from .rollout import ChatPolicy, Run, Sample, Turn, branch_point, play, save


def restore(path):
    record = json.loads(path.read_text())
    record["turns"] = [
        Turn(Sample(**t["sample"]), t["action"], t["feedback"]) for t in record["turns"]
    ]
    return Run(**record)


def summarize(runs):
    reports = [r.report() for r in runs]
    rewards = [r.result["reward"] for r in runs]
    return {
        "leaves": len(runs),
        "exact": sum(r.result["exact"] for r in runs),
        "mean_reward": round(statistics.mean(rewards), 4),
        "reward_range": round(max(rewards) - min(rewards), 4),
        "forks": sum(r.prefix > 0 for r in runs),
        "generated": sum(r["generated"] for r in reports),
        "input": sum(r["input"] for r in reports),
        "calls": sum(r["calls"] for r in reports),
        "replayed_tools": sum(r.prefix for r in runs),
    }


def evaluate(policy, folder, seed, workers, size=8, budget=2304, limit=12, threshold=0.02):
    """Reuse identical roots and exact same (prefix, continuation seed) across arms."""
    folder.mkdir(exist_ok=True, parents=True)
    half = size // 2
    check_seed = seed * 1009

    def leaf(index, point=None, diagnostics=True):
        name = f"{index}-{point or 0}-{'diagnostics' if diagnostics else 'baseline'}"
        path = folder / f"{name}.json"
        if path.exists():
            return restore(path)
        parent = index - half if point else None
        prefix = roots[parent].turns[:point] if point else ()
        run = play(
            policy,
            seed=seed + 100 * index,
            check_seed=check_seed,
            prefix=prefix,
            parent=parent,
            limit=limit,
            budget=budget,
            diagnostics=diagnostics,
        )
        save(path, asdict(run))
        print(seed, name, run.result["reward"], len(run.turns), flush=True)
        return run

    with ThreadPoolExecutor(max_workers=workers) as pool:
        independent = list(pool.map(leaf, range(size)))
        roots = independent[:half]
        baseline = list(pool.map(lambda i: leaf(i, diagnostics=False), range(half)))
        results = {
            "diagnostics_off": summarize(baseline),
            "diagnostics_on": summarize(roots),
            "independent": summarize(independent),
        }
        for strategy in ("random", "error", "entropy"):
            points = [
                branch_point(root, strategy, seed + i, threshold) for i, root in enumerate(roots)
            ]
            continuations = list(pool.map(leaf, range(half, size), points))
            results[strategy] = {**summarize(roots + continuations), "points": points}
    save(folder / "summary.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1001, 2001, 3001])
    parser.add_argument("--out", type=Path, default=Path("runs/compare"))
    parser.add_argument("--size", type=int, default=8)
    args = parser.parse_args()
    if args.size < 2 or args.size % 2:
        parser.error("size must be positive and even")
    task.verify_assets()
    key = sys.stdin.readline().strip() if args.key_stdin else os.getenv("ELT_API_KEY")
    policy = ChatPolicy(key, args.model)
    digest = hashlib.sha256()
    for name in ("task.py", "env.py", "warehouse.py", "rollout.py", "compare.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    config = {
        "model": args.model,
        "size": args.size,
        "source_sha256": digest.hexdigest(),
        "seeds": args.seeds,
        "temperature": policy.temperature,
        "topk": policy.topk,
        "tokens_per_leaf": 2304,
        "turns": 12,
        "entropy_threshold": 0.02,
    }
    manifest = args.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        parser.error("Use a new --out directory for a changed experiment")
    save(manifest, config)
    groups = {}
    for seed in args.seeds:
        groups[seed] = evaluate(policy, args.out / str(seed), seed, args.workers, args.size)
        save(args.out / "results.json", {"config": config, "groups": groups})


if __name__ == "__main__":
    main()
