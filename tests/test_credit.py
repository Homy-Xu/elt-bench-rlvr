"""Prevention of credit leaks and covert changes to the environment."""

import json
from contextlib import closing

from elt_rl.env import Episode
from elt_rl.error_audit import rename_source
from elt_rl.repair_probe import cases, prefix


def test_identifier_edit_is_local():
    sql = "SELECT 'trains' AS label, t.id FROM trains t"
    assert rename_source(sql) == "SELECT 'trains' AS label, t.id FROM train t"
    assert rename_source("WITH trains AS (SELECT id FROM train) SELECT * FROM trains") is None
    assert rename_source("SELECT * FROM wrong_table") is None


def test_matched_repair_contexts():
    sql = cases()[0]
    observed = []
    for specific, reminder in ((False, False), (True, False), (False, True)):
        with closing(Episode(limit=12, guided=True, repair_hints=specific)) as env:
            messages = prefix(env, sql, reminder=reminder)
            last = json.loads(messages[-1]["content"])
            assert ("table_roles" in last) == (specific or reminder)
            last.pop("table_roles", None)
            observed.append((messages[:-1], last))
            assert env.turns == 4 and env.sql is None and env.manifest is None
    assert observed[0] == observed[1] == observed[2]


def test_public_column_feedback_preserves_grade():
    from elt_rl import task

    sql = "SELECT id AS train_id, direction, 0, 0, 0, 0, 0 FROM train"
    outcomes = []
    for flag in [False, True]:
        with closing(Episode(limit=12, guided=True, schema_feedback=flag, seed=431)) as env:
            last = json.loads(prefix(env, sql, schema=True)[-1]["content"])
            if flag:
                assert last["missing_columns"] == task.target_columns()[2:]
            else:
                assert "missing_columns" not in last
            env.step({"tool": "submit"})
            outcomes.append(env.result)
    assert outcomes[0] == outcomes[1]
    assert outcomes[0]["reward"] == 0.15
