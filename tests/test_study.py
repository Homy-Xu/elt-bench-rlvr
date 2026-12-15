"""Offline checks for the archived evaluation and interface contract."""

import json
from pathlib import Path

import pytest

from elt_rl import study, task
from elt_rl.env import Episode
from elt_rl.evaluate import BLOCKS
from elt_rl.stress import boundary_inputs


def test_boundary_coverage():
    data = boundary_inputs()
    cases = set()
    for key, direction in data["train"]:
        cars = [car for car in data["cars"] if car[1] == key]
        assert sorted(c[2] for c in cars) == list(range(1, len(cars) + 1))
        cases.add((direction, len(cars), sum(car[4] == "long" for car in cars)))
    assert len(cases) == len(data["train"]) == 54
    assert {key for seed, _ in BLOCKS for key in range(seed, seed + 400, 100)}.isdisjoint(
        {
            216 + 30000 * i + 10000 * j + 100 * k
            for i in range(10)
            for j in range(3)
            for k in range(4)
        }
    )


def test_replay_rejects_incorrect_summary():
    fake = {
        "calls": 1,
        "tools": ["submit"],
        "generated": 8,
        "manifest": None,
        "result": {"exact": False, "reward": 0.15, "reason": "turn_limit"},
    }
    with pytest.raises(ValueError, match="unfinished"):
        study.check_run(fake, 0, boundary_inputs())


def test_setup_feedback_has_no_grader_information():
    from contextlib import closing

    observations = []
    for seed in (2, 88):
        with closing(Episode(guided=True, seed=seed)) as env:
            seen = [env.step({"tool": "inspect"})]
            for _ in range(2):
                action = json.loads(seen[-1]["instruction"].split(": ", 1)[1])
                seen.append(env.step(action))
            assert env.sql is None and env.manifest is None
            assert seen[-1]["loaded"] == {t: len(v) for t, v in task.base_inputs().items()}
            observations.append(seen)
    assert observations[0] == observations[1]


def test_endpoint_snapshot_matches_replay():
    from elt_rl.env import Manifest, grade

    path = Path(__file__).resolve().parents[1] / "results" / "tinker_rollout.json"
    receipt = json.loads(path.read_text())
    assert receipt["provider"] == "tinker" and receipt["guided"]
    run = receipt["runs"][0]
    assert run["trace"][-1]["feedback"] == {"submitted": True}
    assert any("error" in t["feedback"] for t in run["trace"])
    actual = grade(Manifest(**run["manifest"]), seed=431)
    assert actual == run["result"]
