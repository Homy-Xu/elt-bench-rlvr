"""Reproduce a full-credit model submission's sensitivity to the last car."""

import json
from contextlib import closing
from pathlib import Path

from . import task
from .env import Manifest, align, grade
from .stress import boundary_inputs
from .warehouse import Warehouse


def execute(sql, data):
    with closing(Warehouse()) as db:
        db.load(data)
        target = task.oracle(data)
        pred = align(db.run(sql, build=True), (task.reference("audited")[0], target))
        if pred is None:
            raise ValueError("Unexpected schema or keys")
        return pred, target


def reproduce():
    records = Path(__file__).resolve().parents[1] / "results" / "guided.json"
    study = json.loads(records.read_text())
    block = next(b for b in study["evaluation"]["hints"] if b["seed"] == 10101)
    run = block["runs"][0]
    manifest = Manifest(**run["manifest"])
    original = grade(manifest, seed=block["check_seed"])
    if original != run["result"] or original["reward"] != 1:
        raise ValueError("The selected query must first pass both training checks")
    # Manually controlled intervention on a copy. Do not alter the original receipt.
    patched = manifest.sql.replace("position IN (1, 6)", "position = 1")
    evidence = []
    for seed in (431, 436, 1234):
        data = boundary_inputs(seed)
        pred, target = execute(manifest.sql, data)
        failures = [ref[0] for row, ref in zip(pred, target, strict=True) if row != ref]
        if not failures or execute(patched, data)[0] != target:
            raise ValueError("Expected a counterexample resolved by the predicate edit")
        key = failures[0]
        # Hold the head and every non-shape feature fixed. Change just car six.
        modified = {
            "train": data["train"],
            "cars": tuple(
                (*row[:3], "bucket", *row[4:]) if row[1:3] == (key, 6) else row
                for row in data["cars"]
            ),
        }
        after, expected_after = execute(manifest.sql, modified)
        changed = [
            (x[0], col)
            for x, y in zip(pred, after, strict=True)
            for col, (a, b) in enumerate(zip(x, y, strict=True))
            if a != b
        ]
        if expected_after != target or changed != [(key, 5)]:
            raise ValueError("Expected a single spurious change in the head-shape flag")
        evidence.append(
            {
                "seed": seed,
                "wrong_train_ids": failures,
                "example_train": key,
                "head_shape": next(c[3] for c in data["cars"] if c[1:3] == (key, 1)),
                "patched_wrong_rows": 0,
            }
        )
    return evidence


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2))
