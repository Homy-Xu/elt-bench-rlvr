"""Replay the recorded submissions without model access and recompute group totals."""

import json
import math
from contextlib import closing
from pathlib import Path

from . import task
from .env import Manifest, grade
from .holdout import SnapshotEpisode

ROOT = Path(__file__).resolve().parents[1] / "results"


def verify_training():
    """Check archived reward arithmetic and rerun the SQL without contacting Tinker."""
    report = json.loads((ROOT / "tinker_step.json").read_text())
    step = report["step"]
    pairs = zip(step["probe_before"], step["probe_after"], strict=True)
    delta = max(abs(a - b) for a, b in pairs)
    if not (step["optimizer_acknowledged"] and 0 < delta == step["probe_max_abs_logprob_delta"]):
        raise ValueError("Inconsistent optimization record")
    rewards = report["group"]["rewards"]
    center = sum(rewards) / len(rewards)
    if max(rewards) == min(rewards) or not 0 < step["active_tokens"] <= step["packed_tokens"]:
        raise ValueError("Empty training signal")
    count = 0
    for run, reward, advantage in zip(
        report["trajectories"], rewards, report["advantages"], strict=True
    ):
        if run["reward"] != reward or not math.isclose(advantage, reward - center, abs_tol=1e-6):
            raise ValueError("Unexpected group advantage or reward")
        if run["manifest"] is None:
            if reward or run["replay"]:
                raise ValueError("Unexpected reward for unfinished rollout")
            continue
        for seed, expected in zip(report["replay_seeds"], run["replay"], strict=True):
            actual = grade(Manifest(**run["manifest"]), seed=seed)
            if actual["reward"] != expected:
                raise ValueError(f"Unexpected Tinker replay reward for seed {seed}")
            count += 1
    print(f"Verified training record arithmetic and {count} fresh SQL replays.")


def check_groups(groups, candidates):
    for seed, group in groups.items():
        for arm, metrics in group.items():
            count = metrics["leaves"]
            context = "baseline" if arm == "diagnostics_off" else "diagnostics"
            points = metrics.get("points", [])
            prefixes = [0] * (count - len(points)) + [point or 0 for point in points]
            rows = [
                candidates[f"{seed}/{i}-{prefix}-{context}"] for i, prefix in enumerate(prefixes)
            ]
            totals = {key: sum(r[key] for r in rows) for key in ("input", "generated", "calls")}
            totals["exact"] = sum(r["result"]["exact"] for r in rows)
            totals["replayed_tools"] = sum(r["prefix"] for r in rows)
            for key, value in totals.items():
                if value != metrics[key]:
                    raise ValueError(f"Unexpected {arm}/{seed}/{key}: {value}")


def main():
    task.verify_assets()
    report = json.loads((ROOT / "experiment.json").read_text())
    candidates = {}
    for line in (ROOT / "candidates.jsonl").read_text().splitlines():
        row = json.loads(line)
        seed = int(row["id"].split("/")[0])
        result = grade(Manifest(**row["manifest"]), seed=seed * 1009)
        if result != row["result"] or row["id"] in candidates:
            raise ValueError(f"Replay mismatch: {row['id']}")
        candidates[row["id"]] = row
    check_groups(report["groups"], candidates)
    print(f"Verified {len(candidates)} trains submissions and all arm counts.")
    verified, unfinished = 0, 0
    for group in report["transfer"].values():
        for name, run in group.items():
            manifest = run["manifest"]
            if manifest is None:
                if run["result"]["reward"] != 0:
                    raise ValueError("Unsubmitted trace received positive reward")
                unfinished += 1
                continue
            with closing(SnapshotEpisode(manifest["task_id"])) as env:
                env.step({"tool": "inspect"})
                env.step({"tool": "configure", "streams": manifest["streams"], "mode": "replace"})
                env.step({"tool": "sync"})
                for model, sql in manifest["models"].items():
                    env.step({"tool": "build", "name": model, "sql": sql})
                env.step({"tool": "submit"})
                if env.result != run["result"]:
                    raise ValueError(f"Transfer replay mismatch: {name}")
                verified += 1
    print(f"Verified {verified} transfer submissions. {unfinished} runs ended without submission.")
    verify_training()


if __name__ == "__main__":
    main()
