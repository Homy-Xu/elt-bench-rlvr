"""Offline, scripted ELT-Bench trains audit. Only the fixed SQL below is executed."""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import threading
import time
from collections import Counter
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parent
FILES = {
    "inputs/train.csv": "f3ed8d5d62147ae2f51accd86f4d960602deb5e5c0acb8313b084eceacb0ecf9",
    "inputs/cars.csv": "d36ba10381d12eef1079d830f391f28c38158c0376c6a8d317c1102efcbfc3f8",
    "inputs/data_model.yaml": "3dc07e1fca74550e7f9dfeda45c97a3198934faff31b6d685ad144bd72fdf247",
    "grader/original.csv": "da8474523e061ed0474bee38852c05808499f32edab005e466ce6fa6320f9a1d",
    "grader/audited.csv": "9b11c739c45c2ff131f99e06902bebe2a5ec44545d1934a534627bd0d7985996",
}

TRANSFORM = """
SELECT t.id AS train_id, t.direction,
       CASE WHEN t.direction = 'east' AND COUNT(c.id) < 4 THEN 1 ELSE 0 END
           AS run_east_and_has_less_than_4_cars,
       CASE WHEN SUM(CASE WHEN c.len = 'long' THEN 1 ELSE 0 END) > 2
            THEN 1 ELSE 0 END AS has_more_than_2_long_cars,
       MAX(CASE WHEN c.position = 3 AND c.sides = 'double' THEN 1 ELSE 0 END)
           AS has_double_sided_cars_in_3rd_position,
       MAX(CASE WHEN c.position = 1 AND c.shape = 'rectangle' THEN 1 ELSE 0 END)
           AS has_rectangular_shaped_head_cars,
       SUM(CASE WHEN c.roof = 'none' THEN 1 ELSE 0 END) AS number_of_open_roof_car
FROM train t LEFT JOIN cars c ON t.id = c.train_id
GROUP BY t.id, t.direction
"""


def read_csv(relative_path):
    with (ROOT / relative_path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@contextmanager
def cars_endpoint():
    """Replay the benchmark's GET /trains/cars using the original REST input file."""
    records = read_csv("inputs/cars.csv")
    for record in records:
        for field in ("id", "train_id", "position", "wheels", "load_num"):
            record[field] = int(record[field])
    payload = json.dumps(records).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/trains/cars":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/trains/cars"
        finally:
            server.shutdown()
            thread.join()


def extract():
    trains = tuple((int(row["id"]), row["direction"]) for row in read_csv("inputs/train.csv"))
    with cars_endpoint() as url, build_opener(ProxyHandler({})).open(url, timeout=5) as response:
        items = json.load(response)
    columns = ("id", "train_id", "position", "shape", "len", "sides", "roof", "wheels",
               "load_shape", "load_num")
    cars = tuple(tuple(item[key] for key in columns) for item in items)
    assert (len(trains), len(cars)) == (20, 63)
    return trains, cars


def connect(engine):
    if engine == "sqlite":
        return sqlite3.connect(":memory:")
    import duckdb

    return duckdb.connect(config={"enable_external_access": "false", "threads": "1"})


def load(db, snapshot):
    trains, cars = snapshot
    db.execute("CREATE TABLE train (id INTEGER, direction VARCHAR)")
    db.execute("""CREATE TABLE cars (
        id INTEGER, train_id INTEGER, position INTEGER, shape VARCHAR, len VARCHAR,
        sides VARCHAR, roof VARCHAR, wheels INTEGER, load_shape VARCHAR, load_num INTEGER
    )""")
    db.executemany("INSERT INTO train VALUES (?, ?)", trains)
    db.executemany("INSERT INTO cars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", cars)
    db.commit()


def transform(db, sql):
    db.execute("CREATE TABLE trains AS " + sql)
    cursor = db.execute("SELECT * FROM trains ORDER BY train_id")
    return tuple(col[0].lower() for col in cursor.description), cursor.fetchall()


def replay(engine, snapshot, sql, corrupt=False):
    """Rebuild an isolated warehouse for each candidate from immutable source rows."""
    trains, cars = snapshot
    with closing(connect(engine)) as db:
        load(db, snapshot)
        if corrupt:
            db.execute("UPDATE train SET direction = 'west' WHERE id = 2")
        raw_matches = [
            Counter(db.execute("SELECT * FROM train").fetchall()) == Counter(trains),
            Counter(db.execute("SELECT * FROM cars").fetchall()) == Counter(cars),
        ]
        return sum(raw_matches) / 2, *transform(db, sql)


def reference(version):
    records = read_csv(f"grader/{version}.csv")
    schema = tuple(label.lower() for label in records[0])
    rows = []
    for record in records:
        key, direction, *values = record.values()
        rows.append((int(float(key)), direction, *map(int, values)))
    return schema, sorted(rows)


def challenge(snapshot, expected):
    """Change one train so that every derived field changes in a known way."""
    trains, cars = snapshot
    trains = tuple((key, "west" if key == 2 else direction) for key, direction in trains)
    altered = []
    for row in cars:
        if row[1] == 2:
            row = (*row[:3], "bucket", "long", "double", "none", *row[7:])
        altered.append(row)
    schema, rows = expected
    # Train 2 has three cars. Its first is a bucket, its third has double sides.
    updated = [(2, "west", 0, 1, 1, 0, 3) if r[0] == 2 else r for r in rows]
    return (trains, tuple(altered)), (schema, updated)


def score(runs):
    """Require exact identity, then intersect passing derived columns across replays."""
    load = min(result[0] for result, _ in runs)
    good = [True] * 5
    for (_, schema, rows), (expected_schema, target) in runs:
        if (load < 1 or schema != expected_schema
                or [row[:2] for row in rows] != [row[:2] for row in target]):
            return round(0.15 * load, 4)
        for index in range(2, 7):
            good[index - 2] &= all(r[index] == t[index] for r, t in zip(rows, target))
    return round(0.15 * load + 0.55 * sum(good) / 5 + 0.30 * all(good), 4)


def measure_reuse(engine, snapshot, candidates, repetitions=30):
    """Measure the interactive SQL phase only. Replay each branch from a clean transaction."""
    def run(fanout):
        outputs = []
        start = time.perf_counter()
        for index in range(0, len(candidates), fanout):
            with closing(connect(engine)) as db:
                load(db, snapshot)
                for query in candidates[index:index + fanout]:
                    db.execute("BEGIN TRANSACTION")
                    try:
                        outputs.append(transform(db, query))
                    finally:
                        db.rollback()
        return (time.perf_counter() - start) * 1000, outputs

    _, expected = run(1)
    assert run(2)[1] == expected
    timings = {1: [], 2: []}
    for pair in range(repetitions):
        for fanout in ((1, 2) if pair % 2 else (2, 1)):
            elapsed, outputs = run(fanout)
            assert outputs == expected
            timings[fanout].append(elapsed)
    medians = {key: statistics.median(values) for key, values in timings.items()}
    return {
        "pairs": repetitions,
        "four_loads_p50_ms": round(medians[1], 3),
        "two_loads_p50_ms": round(medians[2], 3),
        "four_loads_p95_ms": round(sorted(timings[1])[math.ceil(repetitions * 0.95) - 1], 3),
        "two_loads_p95_ms": round(sorted(timings[2])[math.ceil(repetitions * 0.95) - 1], 3),
        "p50_reduction_pct": round(100 * (1 - medians[2] / medians[1]), 1),
    }


def audit(engine, timing=False):
    for name, digest in FILES.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected asset revision: {name}")
    snapshot = extract()
    original, audited = reference("original"), reference("audited")
    changed_ids = [a[0] for a, b in zip(original[1], audited[1]) if a != b]
    assert changed_ids == [11, 12, 13, 15, 16, 18, 20]
    altered, altered_target = challenge(snapshot, audited)
    candidates = {
        "spec": TRANSFORM,
        "ignore_direction": TRANSFORM.replace("t.direction = 'east' AND ", ""),
        "wrong_long_threshold": TRANSFORM.replace("> 2", ">= 2"),
        "both_errors": TRANSFORM.replace("t.direction = 'east' AND ", "").replace("> 2", ">= 2"),
    }
    results = {}
    for name, sql in candidates.items():
        result = replay(engine, snapshot, sql)
        changed = replay(engine, altered, sql)
        results[name] = {
            "original_exact": result[1:] == original,
            "audited_exact": result[1:] == audited,
            "reward": score([(result, audited), (changed, altered_target)]),
        }
    correct = replay(engine, snapshot, TRANSFORM)
    corrupt = replay(engine, snapshot, TRANSFORM, corrupt=True)
    duplicate = replay(engine, snapshot, TRANSFORM + " UNION ALL " + TRANSFORM)
    attacks = {
        "same_count_wrong_source": score([(corrupt, audited)]),
        "duplicate_output": score([(duplicate, audited)]),
        "frozen_output_on_changed_inputs": score([(correct, audited), (correct, altered_target)]),
    }
    assert results["spec"] == {"original_exact": False, "audited_exact": True, "reward": 1.0}
    assert results["ignore_direction"]["original_exact"]
    assert [entry["reward"] for entry in results.values()] == [1.0, 0.59, 0.59, 0.48]
    assert corrupt[0] == 0.5 and max(attacks.values()) <= 0.15
    assert replay(engine, snapshot, TRANSFORM) == correct
    report = {"engine": engine, "changed_ids": changed_ids, "candidates": results, "controls": attacks}
    if timing:
        report["interactive_sql_only"] = measure_reuse(engine, snapshot, list(candidates.values()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["sqlite", "duckdb"], default="sqlite")
    parser.add_argument("--timing", action="store_true", help="Compare four loads to two paired loads.")
    options = parser.parse_args()
    print(json.dumps(audit(options.engine, options.timing), indent=2))
