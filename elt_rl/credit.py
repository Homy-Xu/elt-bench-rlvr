"""Archive credit experiments and recompute grades, counts and paired contrasts offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .error_audit import category
from .evaluate import BLOCKS, MODEL
from .rollout import save
from .stress import boundary_inputs
from .study import compact, read, summarize

BASE = Path(__file__).resolve().parents[1] / "results" / "guided.json"
ARMS = ("ppo", "mask")


def compact_errors(run):
    row = compact(run)
    row["error_classes"] = [category(t) for t in run["trace"]]
    row["turn_tokens"] = [t["tokens"] for t in run["trace"]]
    return row


def collect_blocks(directory, name, checkpoint):
    blocks = []
    for seed, check_seed in BLOCKS:
        raw = read(directory / f"{name}-{seed}.json")
        metadata = raw["metadata"]
        if (
            metadata["model"] != MODEL
            or metadata["arm"] != name
            or metadata["checkpoint"] != checkpoint
            or metadata["temperature"] != 0.8
            or not metadata["config"]["guided"]
            or metadata["config"]["limit"] != 12
            or metadata["config"]["budget"] != 2560
            or bool(metadata["config"].get("schema_reminder")) != (name == "schema")
        ):
            raise ValueError("Mismatched evaluation configuration")
        blocks.append(
            {
                "seed": raw["seed"],
                "check_seed": raw["check_seed"],
                "runs": [compact_errors(r) for r in raw["runs"]],
            }
        )
    return blocks


def export(root):
    data = {"model": MODEL, "schema": collect_blocks(root / "credit-schema", "schema", None)}
    for name in ARMS:
        directory = root / f"credit-{name}"
        raw = read(directory / "train.json")
        if (
            raw["strategy"] != "independent"
            or raw["destination"] != "duckdb"
            or raw["model"] != MODEL
        ):
            raise ValueError("Wrong policy, strategy or warehouse")
        steps = [
            {
                k: s[k]
                for k in (
                    "step",
                    "packed_tokens",
                    "active_tokens",
                    "optimizer_acknowledged",
                    "probe_max_abs_logprob_delta",
                    "probe_before",
                    "probe_after",
                    "probe_tokens",
                )
            }
            for s in raw["steps"]
        ]
        groups = []
        for group in raw["attempts"]:
            runs = []
            for run in group["runs"]:
                row = compact_errors(run)
                row["failed_tokens"] = sum(
                    t["tokens"] for t in run["trace"] if "error" in t["feedback"]
                )
                runs.append(row)
            groups.append(
                {
                    **{
                        k: group[k]
                        for k in ("seed", "check_seed", "advantages", "step", "active_tokens")
                    },
                    "runs": runs,
                }
            )
        data[name] = {
            "config": raw["config"],
            "steps": steps,
            "groups": groups,
            "evaluation": collect_blocks(directory, "updated", raw["steps"][-1]["checkpoint"]),
        }
    return data


def check_updates(arm, name, base):
    config = arm["config"]
    if (
        not config["guided"]
        or config["group"] != 4
        or config["seed"] != 216
        or config["mask_positive_errors"] != (name == "mask")
        or config["loss"] != ("ppo" if name == "ppo" else "importance_sampling")
        or any(
            config[k] != base["config"][k]
            for k in (
                "temperature",
                "rank",
                "learning_rate",
                "turns",
                "budget",
                "workers",
                "max_prompt_tokens",
            )
        )
    ):
        raise ValueError("Unexpected training configuration")
    if len(arm["steps"]) != 10:
        raise ValueError("Missing update")
    i = 0
    masked = 0
    blocked = 0
    seeds = {g["seed"]: g["check_seed"] for g in base["training"]}
    for group in arm["groups"]:
        if group["step"] != i + 1 or len(group["runs"]) != 4:
            raise ValueError("Unexpected group order or size")
        if group["seed"] in seeds and group["check_seed"] != seeds[group["seed"]]:
            raise ValueError("Unmatched grade seed")
        scores = [row["result"]["reward"] for row in group["runs"]]
        center = mean(scores)
        active = 0
        for r, v in zip(group["runs"], group["advantages"], strict=True):
            if not math.isclose(r["result"]["reward"] - center, v, abs_tol=1e-6):
                raise ValueError("Inconsistent advantage")
            if abs(v) < 1e-7:
                continue
            failed = sum(n for e, n in zip(r["error_classes"], r["turn_tokens"], strict=True) if e)
            if r["failed_tokens"] != failed or r["generated"] != sum(r["turn_tokens"]):
                raise ValueError("Inconsistent per-turn counts")
            active += r["generated"]
            if v > 0:
                blocked += r["failed_tokens"]
                if name == "mask":
                    active -= r["failed_tokens"]
                    masked += r["failed_tokens"]
        if active != group["active_tokens"]:
            raise ValueError("Invalid action-token mask")
        if min(scores) == max(scores):
            continue
        step = arm["steps"][i]
        i += 1
        delta = max(
            abs(x - y) for x, y in zip(step["probe_before"], step["probe_after"], strict=True)
        )
        if not (
            step["step"] == i
            and step["optimizer_acknowledged"]
            and 0 < active == step["active_tokens"] <= step["packed_tokens"]
            and math.isfinite(delta)
            and 0 < delta == step["probe_max_abs_logprob_delta"]
        ):
            raise ValueError("Inconsistent update")
    if i != len(arm["steps"]):
        raise ValueError("Unexpected optimizer count")
    return {
        "active_tokens": sum(s["active_tokens"] for s in arm["steps"]),
        "positive_error_tokens_before_mask": blocked,
        "masked_tokens": masked,
        "packed_tokens": sum(s["packed_tokens"] for s in arm["steps"]),
    }


def paired(blocks, reference):
    def scores(b):
        return [r["result"]["reward"] for g in b for r in g["runs"]]

    differences = [x - y for x, y in zip(scores(blocks), scores(reference), strict=True)]
    return [sum(d > 0 for d in differences), differences.count(0), sum(d < 0 for d in differences)]


def verify(data):
    if data["model"] != MODEL:
        raise ValueError("Unexpected model")
    base = read(BASE)
    boundary = boundary_inputs()
    report = {}
    for name in (*ARMS, "schema"):
        groups = data["schema"] if name == "schema" else data[name]["evaluation"]
        for block, pair in zip(groups, BLOCKS, strict=True):
            if (block["seed"], block["check_seed"]) != pair or len(block["runs"]) != 4:
                raise ValueError("Unexpected eval block")
        reference = base["evaluation"]["guided" if name == "schema" else "updated"]
        result = {
            "evaluation": summarize(groups, boundary),
            "higher_equal_lower": paired(groups, reference),
        }
        if name != "schema":
            result["tokens"] = check_updates(data[name], name, base)
            result["training"] = summarize(data[name]["groups"], boundary)
            result["same_probes_as_baseline"] = sum(
                x["probe_before"] == y["probe_before"] and x["probe_after"] == y["probe_after"]
                for x, y in zip(data[name]["steps"], base["steps"], strict=True)
            )
            result["same_eval_manifests"] = sum(
                x["manifest"] == y["manifest"] and x["manifest"] is not None
                for a, b in zip(groups, reference, strict=True)
                for x, y in zip(a["runs"], b["runs"], strict=True)
            )
        report[name] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path)
    parser.add_argument("--report", type=Path, default=Path("results/credit.json"))
    args = parser.parse_args()
    if args.export_from:
        if args.report.exists():
            raise FileExistsError(args.report)
        data = export(args.export_from)
        data["summary"] = verify(data)
        save(args.report, data)
    else:
        data = read(args.report)
        if verify(data) != data["summary"]:
            raise ValueError("Recomputed results differ")
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
