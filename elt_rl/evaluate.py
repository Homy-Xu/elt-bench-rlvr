"""Matched, same-task inference on a base model or a local training receipt."""

import argparse
import json
from pathlib import Path

from . import task
from .rollout import collect, save

MODEL = "Qwen/Qwen3.5-4B"
BLOCKS = ((8101, 211173), (9101, 918273), (10101, 320519))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["hints", "guided", "updated", "schema"], required=True)
    parser.add_argument("--train-report", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.arm == "updated") != bool(args.train_report):
        parser.error("Specify --train-report only for the updated arm")

    import tinker

    from .train import TinkerPolicy, make_renderer

    task.verify_assets()
    checkpoint = None
    if args.train_report:
        report = json.loads(args.train_report.read_text())
        if report["model"] != MODEL or not report["config"]["guided"]:
            parser.error("Use a guided Qwen3.5-4B training report")
        step = report["steps"][-1]
        if not step["optimizer_acknowledged"] or not step["probe_max_abs_logprob_delta"] > 0:
            parser.error("Final step has no confirmed update")
        checkpoint = step["checkpoint"]
    config = {
        "strategy": "independent",
        "size": 4,
        "workers": 4,
        "limit": 12,
        "budget": 2560,
        "guided": args.arm != "hints",
        "tool_hints": args.arm == "hints",
    }
    if args.arm == "schema":
        config["schema_reminder"] = True
    metadata = {
        "model": MODEL,
        "arm": args.arm,
        "config": config,
        "checkpoint": checkpoint,
        "temperature": 0.8,
        "max_prompt_tokens": 5120,
    }
    client = None
    for seed, check_seed in BLOCKS:
        out = args.out_dir / f"{args.arm}-{seed}.json"
        if out.exists():
            prior = json.loads(out.read_text())
            if (
                prior["metadata"] != metadata
                or prior["seed"] != seed
                or prior["check_seed"] != check_seed
                or len(prior["runs"]) != config["size"]
            ):
                raise ValueError(f"Incompatible prior evaluation: {out}")
            continue
        if client is None:
            renderer = make_renderer(MODEL)
            service = tinker.ServiceClient()
            if checkpoint:
                trainer = service.create_training_client_from_state(checkpoint).result()
                client = trainer.save_weights_and_get_sampling_client().result()
            else:
                client = service.create_sampling_client(base_model=MODEL).result()
            policy = TinkerPolicy(
                client,
                renderer,
                temperature=metadata["temperature"],
                topk=0,
                max_prompt_tokens=metadata["max_prompt_tokens"],
            )
        print("Sampling", args.arm, seed, flush=True)
        runs = collect(policy, seed=seed, check_seed=check_seed, **config)
        save(
            out,
            {
                "metadata": metadata,
                "seed": seed,
                "check_seed": check_seed,
                "runs": [r.report() for r in runs],
            },
        )
        print(args.arm, seed, [r.result["reward"] for r in runs], flush=True)


if __name__ == "__main__":
    main()
