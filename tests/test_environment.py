import json
from contextlib import closing

import pytest

from elt_rl import task
from elt_rl.env import Episode, Manifest, grade
from elt_rl.rollout import Sample, branch_point, entropy, play
from elt_rl.warehouse import ActionError, compile_query
from pilot.probe import TRANSFORM


def configured():
    return {"tool": "configure", "streams": dict(task.SOURCES), "mode": "replace"}


def actions(sql):
    return [
        {"tool": "inspect"},
        configured(),
        {"tool": "sync"},
        {"tool": "query", "sql": "SELECT DISTINCT roof FROM cars ORDER BY roof"},
        {"tool": "build", "sql": sql},
        {"tool": "submit"},
    ]


class Script:
    def __init__(self, commands):
        self.commands = iter(commands)

    def sample(self, messages, seed, max_tokens):
        command = next(self.commands)
        return Sample(json.dumps(command), 10, 20, 0.9 if command["tool"] == "build" else 0.1)


def test_full_episode_and_fresh_replay(monkeypatch):
    for key in ("TINKER_API_KEY", "ELT_API_KEY", "SNOWFLAKE_CONNECTION_NAME"):
        monkeypatch.delenv(key, raising=False)
    task.verify_assets()
    run = play(Script(actions(TRANSFORM)), check_seed=10)
    assert run.result["exact"] and run.result["reward"] == 1.0
    assert run.result["matches"] == {"base": True, "original": False, "variant": True}
    assert run.turns[2].feedback["loaded"] == {"train": 20, "cars": 63}
    assert grade(Manifest(**run.manifest), seed=20)["exact"]


def test_feedback_repair_and_branch_isolation():
    wrong = TRANSFORM.replace("'none'", "'open'")
    root = play(Script(actions(wrong)), check_seed=9)
    assert root.result["reward"] == 0.59
    assert root.turns[4].feedback["warnings"][0]["source"] == "cars.roof"
    assert branch_point(root, "error", 1) == 5
    assert branch_point(root, "entropy", 1) == 4
    repaired = play(Script(actions(TRANSFORM)[-2:]), prefix=root.turns[:5], check_seed=9)
    assert repaired.result["exact"] and root.manifest["sql"] == wrong
    assert repaired.report()["generated"] == 20
    assert repaired.report()["shared_turns"] == 5
    assert not play(Script(actions(TRANSFORM)), budget=20).result["exact"]


def test_opt_in_tool_hints_never_execute_or_change_rewards():
    with closing(Episode(tool_hints=True)) as env:
        assert env.step({"tool": "inspect"})["next_action_hint"] == configured()
        invalid = env.step({"tool": "configure", "streams": task.SOURCES})
        assert "error" in invalid and invalid["next_action_hint"] == configured()
        assert not env.config and env.db is None
        assert env.step(configured())["next_action_hint"] == {"tool": "sync"}
        assert env.db is None
    for sql in (TRANSFORM, TRANSFORM.replace("'none'", "'open'")):
        original = play(Script(actions(sql)), check_seed=7)
        hinted = play(Script(actions(sql)), check_seed=7, tool_hints=True)
        assert original.result == hinted.result
        assert "next_action_hint" not in original.turns[0].feedback
        assert "next_action_hint" not in hinted.turns[-1].feedback


def test_invalidation_duplicate_and_missing_sync():
    with closing(Episode(limit=12)) as env:
        assert "error" in env.step({"tool": "submit"})
        for command in actions(TRANSFORM)[:-1]:
            env.step(command)
        assert "error" in env.step({"tool": "build", "sql": "SELECT missing FROM train"})
        assert "error" in env.step({"tool": "submit"})
        env.step(configured())
        assert "error" in env.step({"tool": "submit"})
        env.step({"tool": "sync"})
        env.step({"tool": "sync"})
        assert env.done and env.result["reward"] == 0
        with pytest.raises(RuntimeError):
            env.step({"tool": "submit"})
    with closing(Episode()) as env:
        for a in actions(TRANSFORM)[:3]:
            env.step(a)
        assert env.step({"tool": "sync"})["loaded"]["cars"] == 63
        assert env.step({"tool": "query", "sql": "SELECT COUNT(*) FROM cars"})["rows"] == [(63,)]
    duplicate = "SELECT * FROM (" + TRANSFORM + ") q CROSS JOIN (SELECT id FROM train) t"
    assert grade(Manifest(task.SOURCES, duplicate), seed=1)["reward"] <= 0.15


def test_guided_profile_and_grading():
    with closing(Episode(guided=True)) as env:
        response = env.step({"tool": "inspect"})
        assert json.loads(response["instruction"].split(": ", 1)[1]) == configured()
        assert not env.config
        assert "error" in env.step({"tool": "sync"})
        assert "error" in env.step({"tool": "submit"})
        env.step(configured())
        feedback = env.step({"tool": "sync"})
        assert feedback["source_profile"]["cars.roof"] == sorted(
            {row[6] for row in task.base_inputs()["cars"]}
        )
        assert not env.sql and not env.manifest
    for sql in (TRANSFORM, TRANSFORM.replace("'none'", "'open'")):
        guided = play(Script(actions(sql)), guided=True, check_seed=12)
        plain = play(Script(actions(sql)), check_seed=12)
        assert guided.result == plain.result
        assert "source_profile" not in plain.turns[2].feedback


@pytest.mark.parametrize(
    "bad",
    [
        "SELECT * FROM read_csv_auto('grader/audited.csv')",
        "SELECT 1; DROP TABLE train",
        "SELECT * FROM other_schema.train",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM sqlite_master",
        "COPY train TO 'file.csv'",
        "SELECT * FROM 'secret.csv'",
        "SELECT current_setting('home_directory')",
        "SELECT * FROM range(10000000)",
    ],
)
def test_reject_out_of_scope_queries(bad):
    for dialect in ("duckdb", "snowflake"):
        with pytest.raises(ActionError):
            compile_query(bad, dialect)


def test_original_bug_and_hardcoding():
    bad = TRANSFORM.replace("t.direction = 'east' AND ", "")
    result = grade(Manifest(task.SOURCES, bad), seed=123)
    assert result["matches"]["original"] and result["reward"] < 1
    fixed_keys = TRANSFORM.replace("FROM train t", "FROM (SELECT * FROM train WHERE id <= 20) t")
    result = grade(Manifest(task.SOURCES, fixed_keys), seed=123)
    assert result["matches"]["base"] and not result["matches"]["variant"]
    assert result["reward"] == 0.15
    assert entropy([]) is None
    assert entropy([[0.0]]) == 0


def test_corrupt_connector_same_count(monkeypatch):
    data = task.base_inputs()
    data["cars"] = tuple((*row[:-1], 90) for row in data["cars"])
    monkeypatch.setattr(task, "extract", lambda config: data)
    report = grade(Manifest(task.SOURCES, TRANSFORM), seed=9)
    assert report["matches"]["base"] and not report["exact"]
    assert report["load"] == 0.5 and report["reward"] == 0.075


def test_holdout_queries_can_inspect_but_not_reuse_prior_output():
    from elt_rl.holdout import SnapshotEpisode

    with closing(SnapshotEpisode("human_resources")) as env:
        env.step({"tool": "inspect"})
        env.step(
            {"tool": "configure", "streams": dict.fromkeys(env.sources, "csv"), "mode": "replace"}
        )
        env.step({"tool": "sync"})
        output = env.step(
            {
                "tool": "build",
                "name": "positions",
                "sql": "SELECT positionid AS position_id, gender='Female' AS flag FROM employee",
            }
        )
        assert output["warnings"][0]["source"] == "employee.gender"
        assert output["warnings"][1]["duplicate_key"] == "position_id"
        assert env.step({"tool": "query", "sql": "SELECT COUNT(*) FROM positions"})["rows"] == [
            (25,)
        ]
        assert "error" in env.step(
            {"tool": "build", "name": "positions", "sql": "SELECT * FROM positions"}
        )


def test_boundary_cases_reject_shortcuts_that_survive_training():
    from elt_rl.stress import mutations

    outcomes = mutations()
    assert outcomes["control"] == [True, True, True]
    assert outcomes["exclude_four_only"] == [True, True, False]
    assert outcomes["omit_singletons"] == [True, True, False]
    assert outcomes["exactly_three_long"] == [True, False, False]
    assert all(not row[2] for name, row in outcomes.items() if name != "control")
