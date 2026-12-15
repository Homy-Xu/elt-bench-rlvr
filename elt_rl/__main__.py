import argparse
import json
import os
import sys
from pathlib import Path

from . import task
from .env import Manifest, grade
from .rollout import ChatPolicy, collect, save
from .warehouse import DESTINATIONS


def main():
    parser = argparse.ArgumentParser(description="ELT-Bench trains")
    parser.add_argument("command", choices=["rollout", "replay", "train"])
    parser.add_argument("--destination", choices=DESTINATIONS, default="duckdb")
    parser.add_argument("--model")
    parser.add_argument("--tinker", action="store_true", help="Use Tinker for a standalone rollout")
    parser.add_argument("--group", type=int)
    hints = parser.add_mutually_exclusive_group()
    hints.add_argument(
        "--guided", action="store_true", help="Show explicit setup calls and source profiles"
    )
    parser.add_argument(
        "--strategy", choices=["independent", "random", "error", "entropy"], default="independent"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--no-diagnostics", action="store_true")
    parser.add_argument(
        "--schema-feedback",
        action="store_true",
        help="Report missing public output columns after builds",
    )
    parser.add_argument(
        "--repair-hints", action="store_true", help="Explain table roles on out-of-scope builds"
    )
    hints.add_argument(
        "--tool-hints", action="store_true", help="Show state-specific JSON tool hints"
    )
    parser.add_argument("--out")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--loss", choices=("importance_sampling", "ppo"), default="importance_sampling"
    )
    parser.add_argument(
        "--mask-positive-errors",
        action="store_true",
        help="Zero positive advantage on failed tool actions only",
    )
    parser.add_argument(
        "--match-verifiers", type=Path, help="Reuse grader seeds from a previous training report"
    )
    parser.add_argument("--max-groups", type=int, help="Cap total sampled groups including ties")
    parser.add_argument("--max-total-train-tokens", type=int)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument(
        "--max-prompt-tokens", type=int, help="Stop before an oversized Tinker request"
    )
    parser.add_argument(
        "--max-train-tokens", type=int, help="Cap packed tokens per optimization step"
    )
    args = parser.parse_args()
    if args.tinker and (args.command != "rollout" or args.key_stdin):
        parser.error("--tinker is for rollout only and uses the Tinker SDK credential")
    if args.out is None:
        args.out = f"runs/{args.command}.json"
    if args.group is not None and args.group < 1:
        parser.error("group must be positive")
    if min(args.workers, args.budget, args.turns) < 1 or args.topk < 0:
        parser.error("Use positive workers, token and turn budgets, and nonnegative top-k")
    if args.strategy == "entropy" and not args.topk:
        parser.error("Entropy branching requires --topk > 0")
    task.verify_assets()
    if args.command == "replay":
        if not args.manifest:
            parser.error("replay requires --manifest")
        print(
            json.dumps(grade(Manifest(**json.loads(args.manifest.read_text())), args.destination))
        )
        return
    if args.command == "train":
        from .train import train

        train(args)
        return
    if args.tinker:
        import tinker

        from .train import TinkerPolicy, make_renderer

        model = args.model or "Qwen/Qwen3.5-4B"
        renderer = make_renderer(model)
        service = tinker.ServiceClient()
        client = service.create_sampling_client(base_model=model).result()
        policy = TinkerPolicy(
            client,
            renderer,
            args.temperature,
            args.topk if args.strategy == "entropy" else 0,
            args.max_prompt_tokens,
        )
    else:
        key = sys.stdin.readline().strip() if args.key_stdin else os.getenv("ELT_API_KEY")
        model = args.model or "gpt-4.1-mini"
        policy = ChatPolicy(key, model, args.topk, args.temperature)
    size = args.group or (1 if args.strategy == "independent" else 4)
    runs = collect(
        policy,
        args.strategy,
        size,
        args.seed,
        args.workers,
        args.threshold,
        destination=args.destination,
        limit=args.turns,
        budget=args.budget,
        diagnostics=not args.no_diagnostics,
        tool_hints=args.tool_hints,
        guided=args.guided,
        repair_hints=args.repair_hints,
        schema_feedback=args.schema_feedback,
    )
    reports = [r.report() for r in runs]
    save(
        args.out,
        {
            "model": model,
            "provider": "tinker" if args.tinker else "chat",
            "destination": args.destination,
            "seed": args.seed,
            "strategy": args.strategy,
            "diagnostics": not args.no_diagnostics,
            "tool_hints": args.tool_hints,
            "guided": args.guided,
            "repair_hints": args.repair_hints,
            "schema_feedback": args.schema_feedback,
            "runs": reports,
        },
    )
    for i, report in enumerate(reports):
        if report["manifest"]:
            save(Path(args.out).with_suffix(f".{i}.manifest.json"), report["manifest"])
        print({k: report[k] for k in ("calls", "generated", "elapsed_s", "result")})


if __name__ == "__main__":
    main()
