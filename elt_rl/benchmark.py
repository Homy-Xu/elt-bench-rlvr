"""Paired, credential-free timing of complete two-input grading on DuckDB."""

import argparse
import json
import random
import statistics
import time
from unittest.mock import patch

import duckdb

from pilot.probe import TRANSFORM

from . import task
from .env import Manifest, grade
from .warehouse import DESTINATIONS, Warehouse


class Batched(Warehouse):
    def load(self, data):
        self.schemas = {name: task.SCHEMAS[name] for name in data}
        for name, rows in data.items():
            self.db.execute(f"CREATE TABLE {name} ({self.schemas[name]})")
            fields = ",".join(["?"] * len(rows[0]))
            values = ",".join([f"({fields})"] * len(rows))
            self.db.execute(f"INSERT INTO {name} VALUES {values}", [v for row in rows for v in row])


def measure(pairs=30):
    task.verify_assets()
    sqls = (
        TRANSFORM,
        TRANSFORM.replace("'none'", "'open'"),
        TRANSFORM.replace("t.direction = 'east' AND ", ""),
    )
    timings = {"executemany": [], "batched": []}
    rng = random.Random(1701)
    for i in range(-3, pairs):
        manifest = Manifest(dict(task.SOURCES), sqls[i % len(sqls)])
        results = {}
        for name in rng.sample(list(timings), 2):
            with patch.dict(
                DESTINATIONS, {"benchmark": Warehouse if name == "executemany" else Batched}
            ):
                start = time.perf_counter()
                results[name] = grade(manifest, "benchmark", seed=7000 + i)
                elapsed = time.perf_counter() - start
                if i >= 0:
                    timings[name].append(round(elapsed * 1000, 4))
        if results["executemany"] != results["batched"]:
            raise RuntimeError(f"Different grades on pair {i}")
    medians = {name: statistics.median(values) for name, values in timings.items()}
    return {
        "pairs": pairs,
        "duckdb": duckdb.__version__,
        "median_ms": medians,
        "faster_pairs": sum(a > b for a, b in zip(*timings.values(), strict=True)),
        "ms": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Use a positive pair count")
    print(json.dumps(measure(args.pairs), indent=2))
