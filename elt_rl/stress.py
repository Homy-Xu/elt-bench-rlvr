"""Offline boundary cases for the trains verifier, never included in training rewards."""

import random
from contextlib import closing

from . import task
from .env import align
from .warehouse import ActionError, Warehouse


def boundary_inputs(seed=431):
    """Cross direction, train size and number of long cars; shuffle unrelated IDs."""
    rng = random.Random(seed)
    source = task.base_inputs()["cars"]
    cases = [(d, n, k) for d in ("east", "west") for n in range(1, 7) for k in range(n + 1)]
    keys = rng.sample(range(10000, 99999), len(cases))
    car_keys = iter(rng.sample(range(200000, 999999), sum(n for _, n, _ in cases)))
    trains, cars = [], []
    for key, (direction, size, longs) in zip(keys, cases, strict=True):
        trains.append((key, direction))
        long_positions = set(rng.sample(range(1, size + 1), longs))
        for position in range(1, size + 1):
            row = rng.choice(source)
            length = "long" if position in long_positions else "short"
            cars.append((next(car_keys), key, position, row[3], length, *row[5:]))
    rng.shuffle(cars)
    return {"train": tuple(trains), "cars": tuple(cars)}


def passes(sql, data):
    """Evaluate a single transform on a fresh warehouse with a Python oracle."""
    expected = task.oracle(data)
    schema, _ = task.reference("audited")
    with closing(Warehouse()) as db:
        db.load(data)
        try:
            output = db.run(sql, build=True)
        except ActionError:
            return False
    return align(output, (schema, expected)) == expected


def mutations():
    """Deliberate semantic errors, not model outputs or an estimate of their prevalence."""
    from pilot.probe import TRANSFORM

    edits = {
        "ignore_direction": ("t.direction = 'east' AND ", ""),
        "exclude_four_only": ("COUNT(c.id) < 4", "COUNT(c.id) <> 4"),
        "omit_singletons": ("COUNT(c.id) < 4", "COUNT(c.id) BETWEEN 2 AND 3"),
        "exactly_three_long": (") > 2", ") = 3"),
        "any_rectangle": ("c.position = 1 AND ", ""),
        "wrong_roof": ("c.roof = 'none'", "c.roof = 'open'"),
    }
    base = task.base_inputs()
    datasets = [base, task.variant(base, 211173), boundary_inputs()]
    checks = {"control": TRANSFORM}
    for name, (old, new) in edits.items():
        if TRANSFORM.count(old) != 1:
            raise ValueError(f"Ambiguous SQL edit: {name}")
        checks[name] = TRANSFORM.replace(old, new)
    return {name: [passes(sql, data) for data in datasets] for name, sql in checks.items()}


if __name__ == "__main__":
    print("Pass by dataset: pinned, training variant (211173), boundary (431)")
    for name, outcomes in mutations().items():
        print(name, outcomes)
