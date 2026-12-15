"""Exploratory evaluation on two additional, frozen ELT-Bench++ source snapshots."""

import argparse
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import duckdb

from .env import Episode
from .rollout import ChatPolicy, play, save
from .warehouse import ActionError, Warehouse, compile_query

ROOT = Path(__file__).resolve().parents[1] / "holdouts"
TASKS = {
    "world": ({"city": 4079, "country": 239, "countrylanguage": 984}, {"countries": 239}),
    "human_resources": (
        {"location": 8, "position": 4, "employee": 25},
        {"locations": 8, "positions": 4},
    ),
}
INSTRUCTIONS = """Build the requested ELT pipeline on frozen CSV source snapshots.
Use one JSON object per turn. Start with {"tool":"inspect"}.
Configure all streams using {"tool":"configure","streams":{"table_name":"csv"},"mode":"replace"},
then {"tool":"sync"}. Inspect actual values via {"tool":"query","sql":"SELECT ..."}.
For each required model use {"tool":"build","name":"output_name","sql":"SELECT ..."}.
Each SELECT must use only raw sources or CTEs. Check execution feedback, repair errors,
and finish all models with {"tool":"submit"}. Do not include DDL or prose."""


def snapshot(path):
    # Only the trusted fixture reader has filesystem access. The policy database has none.
    with closing(duckdb.connect(config={"threads": "1"})) as reader:
        relation = reader.read_csv(str(path), sample_size=-1)
        columns = [name.lower() for name in relation.columns]
        schema = ", ".join(f'"{c}" {t}' for c, t in zip(columns, relation.types, strict=True))
        return schema, columns, relation.fetchall()


def matches(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
    return a == b


def compare(output, target):
    columns, rows = output
    _, required, gold = target
    if len(rows) != len(gold) or required[0] not in columns or len(set(columns)) != len(columns):
        return []
    key = columns.index(required[0])
    actual = {row[key]: row for row in rows}
    if len(actual) != len(gold) or set(actual) != {row[0] for row in gold}:
        return []
    return [
        name
        for i, name in enumerate(required)
        if name in columns and all(matches(actual[r[0]][columns.index(name)], r[i]) for r in gold)
    ]


class SnapshotEpisode(Episode):
    def __init__(self, name):
        super().__init__(limit=16)
        self.task_id = name
        self.root = ROOT / name
        self.sources, self.targets = TASKS[name]
        self.artifacts = {}
        self.raw = {
            table: snapshot(self.root / "sources" / f"{table}.csv") for table in self.sources
        }
        if any(len(self.raw[k][2]) != n for k, n in self.sources.items()):
            raise RuntimeError("Snapshot row counts disagree with the pinned task")

    def load_all(self, db):
        db.schemas = {k: self.raw[k][0] for k in self.config}
        for name in self.config:
            schema, columns, rows = self.raw[name]
            db.db.execute(f'CREATE TABLE "{name}" ({schema})')
            marks = ",".join(["?"] * len(columns))
            db.db.executemany(f'INSERT INTO "{name}" VALUES ({marks})', rows)

    def execute(self, db, sql, name=None):
        readable = set(self.sources)
        if name is None:
            readable.update(self.artifacts)
        clean = compile_query(sql, "duckdb", sources=readable)
        try:
            with db.timeout():
                if name:
                    db.db.execute(
                        f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM ({clean}) q LIMIT 500'
                    )
                    clean = f'SELECT * FROM "{name}"'
                result = db.db.execute(
                    f"SELECT * FROM ({clean}) preview LIMIT {500 if name else 5}"
                )
                return [c[0].lower() for c in result.description], result.fetchall()
        except duckdb.Error as exc:
            raise ActionError(str(exc)[:450]) from exc

    def _dispatch(self, action):
        tool = action.get("tool")
        if tool == "inspect":
            self.inspected = True
            return {
                "inputs": {k: v[0] for k, v in self.raw.items()},
                "target": (self.root / "data_model.yaml").read_text(),
            }
        if not self.inspected:
            raise ActionError("Inspect first")
        if tool == "configure":
            if (
                action.get("streams") != dict.fromkeys(self.sources, "csv")
                or action.get("mode") != "replace"
            ):
                raise ActionError("Include every CSV source and mode=replace")
            self.close()
            self.config = dict(action["streams"])
            self.artifacts.clear()
            return {"configured": self.config}
        if tool == "sync" and self.config:
            self.close()
            self.artifacts.clear()
            self.db = Warehouse()
            self.load_all(self.db)
            return {"loaded": self.sources}
        if not self.db:
            raise ActionError("Configure and sync first")
        if tool in ("query", "build"):
            name = None
            if tool == "build":
                name = action.get("name")
                if not isinstance(name, str) or name not in self.targets:
                    raise ActionError(f"Choose one of {list(self.targets)}")
                self.artifacts.pop(name, None)
            cols, rows = self.execute(self.db, action.get("sql"), name)
            if name:
                self.artifacts[name] = action["sql"]
            result = {"columns": cols, "rows": rows[:4], "returned": len(rows)}
            if name and self.diagnostics:
                warnings = self.db.unmatched_literals(action["sql"])
                key = {
                    "countries": "country_code",
                    "positions": "position_id",
                    "locations": "location_id",
                }[name]
                if key not in cols:
                    warnings.append({"missing_key": key})
                else:
                    counts = Counter(r[cols.index(key)] for r in rows)
                    if len(counts) != len(rows):
                        warnings.append(
                            {
                                "duplicate_key": key,
                                "expected_grain": "one row per key",
                                "examples": counts.most_common(3),
                                "check": "Check one-to-many joins before rebuilding.",
                            }
                        )
                if warnings:
                    result["warnings"] = warnings
                    result["hint"] = (
                        "You can query the output. Correct the SQL and reserve a turn to submit."
                    )
            if self.limit - self.turns <= 4:
                result["remaining_turns_including_submit"] = self.limit - self.turns
            return result
        if tool != "submit" or self.artifacts.keys() != self.targets.keys():
            raise ActionError(f"Build all models before submit: {list(self.targets)}")
        passed, total = {}, 0
        with closing(Warehouse()) as clean:
            self.load_all(clean)
            for name, sql in self.artifacts.items():
                target = snapshot(self.root / "grader" / f"{name}.csv")
                if len(target[2]) != self.targets[name]:
                    raise RuntimeError("Invalid reference snapshot")
                passed[name] = compare(self.execute(clean, sql, name), target)
                total += len(target[1])
        correct = sum(map(len, passed.values()))
        self.manifest = {"task_id": self.task_id, "streams": self.config, "models": self.artifacts}
        self.result = {
            "reward": correct / total,
            "exact": correct == total,
            "passed": passed,
            "correct": correct,
            "total": total,
        }
        self.done = True
        return {"submitted": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--out", type=Path, default=Path("runs/holdout"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1001, 2001, 3001])
    parser.add_argument("--no-diagnostics", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    policy = ChatPolicy(
        sys.stdin.readline().strip() if args.key_stdin else os.getenv("ELT_API_KEY"),
        args.model,
        topk=0,
    )

    def run(pair):
        name, seed = pair
        path = args.out / f"{name}-{seed}.json"
        if path.exists():
            raise FileExistsError(f"Choose a fresh --out directory: {path}")
        episode = SnapshotEpisode(name)
        episode.diagnostics = not args.no_diagnostics
        result = play(policy, seed=seed, budget=4096, prompt=INSTRUCTIONS, episode=episode)
        save(path, {"model": args.model, "seed": seed, **result.report()})
        print(name, seed, result.result, flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, [(name, seed) for seed in args.seeds for name in args.tasks]))


if __name__ == "__main__":
    main()
