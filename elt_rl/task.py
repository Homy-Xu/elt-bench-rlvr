"""Pinned public task inputs, two source connectors, and grader-only checks."""

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1] / "pilot"
HASHES = {
    "inputs/train.csv": "f3ed8d5d62147ae2f51accd86f4d960602deb5e5c0acb8313b084eceacb0ecf9",
    "inputs/cars.csv": "d36ba10381d12eef1079d830f391f28c38158c0376c6a8d317c1102efcbfc3f8",
    "inputs/data_model.yaml": "3dc07e1fca74550e7f9dfeda45c97a3198934faff31b6d685ad144bd72fdf247",
    "grader/original.csv": "da8474523e061ed0474bee38852c05808499f32edab005e466ce6fa6320f9a1d",
    "grader/audited.csv": "9b11c739c45c2ff131f99e06902bebe2a5ec44545d1934a534627bd0d7985996",
}
SCHEMAS = {
    "train": "id INTEGER, direction VARCHAR",
    "cars": (
        "id INTEGER, train_id INTEGER, position INTEGER, shape VARCHAR, len VARCHAR, "
        "sides VARCHAR, roof VARCHAR, wheels INTEGER, load_shape VARCHAR, load_num INTEGER"
    ),
}
SOURCES = {"train": "csv", "cars": "api"}


def verify_assets():
    for filename, digest in HASHES.items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected fixture revision: {filename}")
    if oracle(base_inputs()) != reference("audited")[1]:
        raise RuntimeError("The independent task oracle disagrees with the audited reference")


def specification():
    return {
        "task": "trains",
        "streams": SOURCES,
        "schema": SCHEMAS,
        "target": (ROOT / "inputs/data_model.yaml").read_text(),
    }


def target_columns():
    """Read the column declarations from the pinned public trains YAML."""
    columns = re.findall(r"^      - name: (\S+)", specification()["target"], re.MULTILINE)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Expected distinct target names in the public task")
    return columns


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def typed_rows(name, records):
    fields = [field.split() for field in SCHEMAS[name].split(",")]
    return tuple(
        tuple(int(r[k]) if kind == "INTEGER" else r[k] for k, kind in fields) for r in records
    )


def base_inputs():
    return {k: typed_rows(k, read_csv(f"inputs/{k}.csv")) for k in SCHEMAS}


def extract(config):
    # Reuse the benchmark-compatible local HTTP fixture. No URLs come from the policy.
    from pilot.probe import cars_endpoint

    data = {}
    if "train" in config:
        data["train"] = typed_rows("train", read_csv("inputs/train.csv"))
    if "cars" in config:
        with cars_endpoint() as url, build_opener(ProxyHandler({})).open(url, timeout=5) as resp:
            data["cars"] = typed_rows("cars", json.load(resp))
    return data


def reference(version):
    rows = read_csv(f"grader/{version}.csv")
    schema = tuple(key.lower() for key in rows[0])
    result = []
    for row in rows:
        key, direction, *flags = row.values()
        result.append((int(float(key)), direction, *map(int, flags)))
    return schema, sorted(result)


def oracle(data):
    groups = defaultdict(list)
    for car in data["cars"]:
        groups[car[1]].append(car)
    rows = []
    for key, direction in data["train"]:
        cars = groups[key]
        rows.append(
            (
                key,
                direction,
                int(direction == "east" and len(cars) < 4),
                int(sum(c[4] == "long" for c in cars) > 2),
                int(any(c[2] == 3 and c[5] == "double" for c in cars)),
                int(any(c[2] == 1 and c[3] == "rectangle" for c in cars)),
                sum(c[6] == "none" for c in cars),
            )
        )
    return sorted(rows)


def variant(data, seed):
    """Construct fresh entity IDs and boundary cases independently of candidate SQL."""
    rng = random.Random(seed)
    trains, cars = [], []
    keys = rng.sample(range(100, 9999), 20)
    for index, key in enumerate(keys):
        direction = ("east", "west")[index % 2]
        trains.append((key, direction))
        count = (2, 3, 4, 3, 4)[index % 5]
        for position in range(1, count + 1):
            source = rng.choice(data["cars"])
            length = "long" if position <= index % 5 else "short"
            shape = rng.choice(["rectangle", "bucket", "ellipse"])
            sides = rng.choice(["double", "not_double"])
            roof = rng.choice(["none", "flat", "peaked"])
            cars.append((len(cars) + 1, key, position, shape, length, sides, roof, *source[7:]))
    rng.shuffle(cars)
    return {"train": tuple(trains), "cars": tuple(cars)}
