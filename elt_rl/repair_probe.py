"""Paired next-action test on eight standardized, previously failed builds."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from . import task
from .env import GUIDED_PROMPT, Episode, Manifest, grade, parse_action
from .error_audit import category, rename_source
from .evaluate import MODEL
from .rollout import save


def cases():
    audit = json.loads(Path("results/error_audit.json").read_text())
    selected = {}
    for row in audit["scope_cases"]:
        if rename_source(row["sql"]):
            selected.setdefault((row["group"], row["index"]), row["sql"])
    return list(selected.values())


def prefix(env, sql, reminder=False, schema=False):
    messages = [
        {"role": "system", "content": GUIDED_PROMPT},
        {"role": "user", "content": "Complete trains using duckdb. Start now."},
    ]
    for action in [
        {"tool": "inspect"},
        {"tool": "configure", "streams": dict(task.SOURCES), "mode": "replace"},
        {"tool": "sync"},
        {"tool": "build", "sql": sql},
    ]:
        feedback = env.step(action)
        if action["tool"] == "build" and reminder:
            feedback["table_roles"] = (
                "The build can only read the input tables listed in the inspected schema. "
                "The output cannot be an input to its own build. "
                "Check table names and retry the build."
            )
        messages.extend(
            [
                {"role": "assistant", "content": json.dumps(action)},
                {"role": "user", "content": json.dumps(feedback, default=str)},
            ]
        )
    if schema:
        if not feedback.get("materialized") or not set(task.target_columns()).difference(
            feedback["columns"]
        ):
            raise ValueError("Expected missing public target columns")
    elif not feedback.get("error", "").startswith("Reference only"):
        raise ValueError("Expected a table scope failure")
    return messages


def run_one(sql, case, repeat, hint, policy=None, saved=None, schema=False):
    seed = (61000 if schema else 51000) + case * 100 + repeat
    with closing(
        Episode(
            limit=12,
            guided=True,
            repair_hints=hint is True and not schema,
            schema_feedback=schema and hint is True,
        )
    ) as env:
        messages = prefix(env, sql, reminder=hint == "reminder", schema=schema)
        if policy is not None:
            response = policy.sample(messages, seed, 1200)
            action = parse_action(response.text)
            usage = {"input": response.prompt_tokens, "generated": response.tokens}
        else:
            action = saved["action"]
            usage = saved["usage"]
        feedback = env.step(action)
        built = bool(feedback.get("materialized"))
        # Diagnostic only: score a successful build without claiming model submission.
        reward = (
            grade(Manifest(dict(env.config), env.sql), seed=98101 + case)["reward"]
            if built
            else None
        )
        return {
            "case": case,
            "repeat": repeat,
            "hint": hint,
            "seed": seed,
            "action": action,
            "error": category({"feedback": feedback}),
            "built": built,
            **(
                {"correct_names": built and set(task.target_columns()) == set(feedback["columns"])}
                if schema
                else {}
            ),
            "reward_if_submitted": reward,
            "usage": usage,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Run paid sampling into a new file")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--schema", action="store_true", help="Probe five missing-column cases")
    parser.add_argument(
        "--reminder",
        action="store_true",
        help="Run the follow-up reminder control without explicit table names",
    )
    args = parser.parse_args()
    examples = cases()
    if args.schema:
        if args.reminder:
            parser.error("--schema is separate from the --reminder control")
        source = json.loads(Path("results/credit.json").read_text())
        examples = [
            r["manifest"]["sql"]
            for g in source["mask"]["evaluation"]
            for r in g["runs"]
            if r["result"]["reward"] == 0.15
        ]
    jobs = [(i, j, h) for i in range(len(examples)) for j in range(3) for h in (False, True)]
    random.Random(732).shuffle(jobs)
    arms = (False, True)
    if args.reminder:
        arms = ("reminder",)
        jobs = [(i, j, "reminder") for i, j, h in jobs if h]
    if args.collect:
        if args.collect.exists():
            raise FileExistsError(args.collect)
        import tinker

        from .train import TinkerPolicy, make_renderer

        renderer = make_renderer(MODEL)
        svc = tinker.ServiceClient()
        client = svc.create_sampling_client(base_model=MODEL).result()
        policy = TinkerPolicy(client, renderer, 0.8, 0, 4096)
        rows = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(
                lambda job: run_one(examples[job[0]], *job, policy=policy, schema=args.schema), jobs
            ):
                rows.append(result)
                save(args.collect, rows)
                if len(rows) % 8 == 0:
                    print("Probes:", len(rows), flush=True)
    else:
        file = args.report or Path(
            "results/schema_repairs.json"
            if args.schema
            else "results/reminder.json"
            if args.reminder
            else "results/repairs.json"
        )
        rows = json.loads(file.read_text())
        for job, row in zip(jobs, rows, strict=True):
            if row != run_one(examples[job[0]], *job, saved=row, schema=args.schema):
                raise ValueError(f"Replay mismatch for {job}")
    for hint in arms:
        arm = [r for r in rows if r["hint"] == hint]
        if args.schema:
            print("Schema hint", hint, "correct output names", sum(r["correct_names"] for r in arm))
        print(
            "Hint",
            hint,
            "attempts",
            len(arm),
            "scope failures",
            sum(r["error"] == "table_scope" for r in arm),
            "built",
            sum(r["built"] for r in arm),
            "exact if submitted",
            sum(r["reward_if_submitted"] == 1 for r in arm),
        )


if __name__ == "__main__":
    main()
