"""Replay all matched development prefixes and request one pre-submit review."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .compare import restore
from .env import REVIEW, Episode
from .rollout import ChatPolicy, Turn, play, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("runs/compare"))
    parser.add_argument("--out", type=Path, default=Path("runs/review"))
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    key = sys.stdin.readline().strip() if args.key_stdin else os.getenv("ELT_API_KEY")
    policy = ChatPolicy(key, config["model"], config["topk"], config["temperature"])

    def review(pair):
        seed, index = pair
        path = args.out / f"{seed}-{index}.json"
        if path.exists():
            return json.loads(path.read_text())["summary"]
        source = args.source / str(seed) / f"{index}-0-diagnostics.json"
        root = restore(source)
        if not root.manifest or root.turns[-1].action != {"tool": "submit"}:
            raise ValueError(f"Expected a complete submitted prefix: {source}")
        # Recompute the final tool observation without sending grade or future actions.
        last = root.turns[-1]
        episode = Episode(limit=config["turns"], seed=seed * 1009, review=True)
        prefix = root.turns[:-1]
        # The policy already chose submit. Only the following model decisions are new.
        prefix.append(Turn(last.sample, last.action, {"review": REVIEW}))
        run = play(
            policy,
            seed=seed + 100 * index,
            prefix=prefix,
            budget=config["tokens_per_leaf"],
            episode=episode,
        )
        report = run.report()
        summary = {
            "seed": seed,
            "index": index,
            "before": root.result["exact"],
            "after": run.result["exact"],
            "extra_tokens": report["generated"],
            "extra_calls": report["calls"],
        }
        save(path, {"summary": summary, "run": report})
        print(summary, flush=True)
        return summary

    pairs = [(seed, i) for seed in config["seeds"] for i in range(config["size"] // 2)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        save(args.out / "results.json", list(pool.map(review, pairs)))


if __name__ == "__main__":
    main()
