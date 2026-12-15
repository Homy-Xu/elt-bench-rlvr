"""Audit action-level credit and isolate the effect of resolving one relation name."""

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

import sqlglot
from sqlglot import exp

from . import task
from .env import Manifest, grade
from .rollout import save
from .warehouse import ActionError, Warehouse


def category(turn):
    err = turn["feedback"].get("error")
    if not err:
        return None
    if err.startswith("Reference only"):
        return "table_scope"
    if err.startswith("Binder Error"):
        return "binding"
    if err.startswith("Unknown tool"):
        return "unrecognized_action"
    if err.startswith(("Invalid SQL", "Parser Error", "Use a single")):
        return "syntax_or_statement"
    if err.startswith(("Unsupported", "Function ")):
        return "unsupported"
    if err.startswith("Catalog Error"):
        return "catalog"
    return "protocol"


def rename_source(sql):
    """Change only a single table identifier, leaving column qualifiers untouched."""
    tree = sqlglot.parse_one(sql, read="duckdb")
    allowed = set(task.SOURCES) | {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    extra = [t for t in tree.find_all(exp.Table) if t.name.lower() not in allowed]
    if len(extra) != 1 or extra[0].name.lower() != "trains":
        return None
    token = extra[0].this.meta
    start, end = token["start"], token["end"] + 1
    if sql[start:end].lower() not in ("trains", '"trains"'):
        raise ValueError("Unexpected table span")
    return sql[:start] + "train" + sql[end:]


def rename_audit(cases):
    counts = Counter()
    distinct = set()
    for case in cases:
        sql = case["sql"]
        fixed = rename_source(sql)
        if fixed is None:
            continue
        distinct.add(sql)
        counts["attempts"] += 1
        with closing(Warehouse()) as db:
            db.load(task.base_inputs())
            try:
                db.run(sql, build=True)
            except ActionError as e:
                if not str(e).startswith("Reference only"):
                    raise
            else:
                raise ValueError("Original SQL unexpectedly succeeded")
            try:
                db.run(fixed, build=True)
            except ActionError as exc:
                counts[
                    "binding_failure" if str(exc).startswith("Binder Error") else "other_failure"
                ] += 1
                continue
        counts["executed"] += 1
        outcome = grade(Manifest(dict(task.SOURCES), fixed), seed=case["check_seed"])
        counts["exact"] += int(outcome["exact"])
        counts["load_credit_only"] += int(outcome["reward"] == 0.15)
    return {**counts, "distinct_sql": len(distinct)}


def audit_data(train):
    """Save error categories and token counts, omitting service and account identifiers."""
    actions, cases = [], []
    for group in train["attempts"]:
        for i, (run, adv) in enumerate(zip(group["runs"], group["advantages"], strict=True)):
            seen = set()
            row = []
            for t in run["trace"]:
                tool = t["action"].get("tool", "invalid")
                error = category(t)
                key = json.dumps(t["action"], sort_keys=True)
                duplicate = bool(error and t["action"] and key in seen)
                if error and t["action"]:
                    seen.add(key)
                if tool == "build" and error == "table_scope":
                    cases.append(
                        {
                            "group": group["seed"],
                            "index": i,
                            "check_seed": group["check_seed"],
                            "sql": t["action"]["sql"],
                        }
                    )
                row.append([tool, t["tokens"], error, duplicate])
            actions.append(
                {
                    "group": group["seed"],
                    "index": i,
                    "advantage": adv,
                    "reward": run["result"]["reward"],
                    "actions": row,
                }
            )
    return {
        "action_fields": ["tool", "tokens", "error_class", "repeated_failed_action"],
        "episodes": actions,
        "scope_cases": cases,
    }


def summarize(data):
    counts, types, tools = Counter(), Counter(), Counter()
    for r in data["episodes"]:
        positive = r["advantage"] > 0
        had_error = False
        for tool, tokens, err, repeat in r["actions"]:
            counts["turns"] += 1
            counts["tokens"] += tokens
            if positive:
                counts["positive_turns"] += 1
                counts["positive_tokens"] += tokens
            if not err:
                continue
            had_error = True
            counts["error_turns"] += 1
            counts["error_tokens"] += tokens
            counts["repeated_failed_action"] += int(repeat)
            types[err] += 1
            tools[tool] += 1
            if positive:
                counts["positive_error_turns"] += 1
                counts["positive_error_tokens"] += tokens
                if tool == "build":
                    counts["positive_build_error_tokens"] += tokens
        if r["reward"] == 1:
            counts["exact"] += 1
            counts["exact_after_error"] += int(had_error)
        if positive:
            counts["positive_runs"] += 1
            counts["positive_after_error"] += int(had_error)
    return {
        "counts": dict(counts),
        "error_class": dict(types),
        "failed_tools": dict(tools),
        "rename": rename_audit(data["scope_cases"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path, help="Private training report with full traces")
    parser.add_argument("--report", type=Path, default=Path("results/error_audit.json"))
    args = parser.parse_args()
    if args.export_from:
        if args.report.exists():
            raise FileExistsError(args.report)
        data = audit_data(json.loads(args.export_from.read_text()))
        data["summary"] = summarize(data)
        save(args.report, data)
    else:
        data = json.loads(args.report.read_text())
    result = summarize(data)
    if data["summary"] != result:
        raise ValueError("Audit summaries differ")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
