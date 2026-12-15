"""State machine shared by the live policy, local integration and Tinker."""

import json
import math
import secrets
from contextlib import closing
from dataclasses import asdict, dataclass
from decimal import Decimal

from . import task
from .warehouse import DESTINATIONS, ActionError

PROMPT = """Build the ELT-Bench trains pipeline. Use exactly one JSON object per turn.
Start with {"tool":"inspect"} to read the task. Configure the source-to-table mapping
with {"tool":"configure","streams":{"table_name":"csv or api"},"mode":"replace"}.
Run {"tool":"sync"} to extract and load the configured streams. Inspect source values,
fix execution errors and check results using {"tool":"query","sql":"SELECT ..."}.
Use {"tool":"build","sql":"SELECT ..."} to materialize the requested trains model.
Write a single SELECT, optionally with CTEs. Do not issue DDL. Return all specified columns.
After checking execution feedback, finish with {"tool":"submit"}. This freezes and replays
your current configuration and SQL on fresh data. Tools are sequential. No prose."""
GUIDED_PROMPT = """Solve the trains ELT task by calling one tool per response. Output exactly one
JSON object, without prose or markdown. Start with {"tool":"inspect"}. Read the task,
configure the streams and sync. Use the returned source values when writing SQL.
Use {"tool":"query","sql":"SELECT ..."} to inspect data if needed.
Use {"tool":"build","sql":"SELECT ..."} to materialize all target columns from the
loaded tables. Write a single SELECT, optionally with CTEs, as one JSON string.
Check every condition, especially ordering and counts. Repair errors with build.
Once the output is ready, return {"tool":"submit"}."""


def source_profile(data):
    """Bounded summaries of visible inputs only, independent of the target."""
    profile = {}
    for table, rows in data.items():
        for field, values in zip(task.SCHEMAS[table].split(","), zip(*rows), strict=True):
            name, kind = field.split()
            distinct = sorted(set(values))
            if kind == "VARCHAR" and len(distinct) <= 16:
                profile[f"{table}.{name}"] = distinct
            elif kind == "INTEGER":
                profile[f"{table}.{name}"] = {"min": distinct[0], "max": distinct[-1]}
    return profile


REVIEW = (
    "Before finalizing, independently check the business meaning of each predicate. "
    "Look for an input where the query would misinterpret a position or ordering, "
    "threshold, category or quantifier. You may query the loaded data. "
    "Rebuild if needed, then submit again."
)


@dataclass(frozen=True)
class Manifest:
    streams: dict[str, str]
    sql: str
    mode: str = "replace"
    task_id: str = "trains"
    version: int = 1

    def validate(self):
        if self.task_id != "trains" or self.version != 1 or self.mode != "replace":
            raise ActionError("Expected a v1 trains manifest with mode=replace")
        if not isinstance(self.streams, dict) or not self.streams:
            raise ActionError("Supply a nonempty map of table names to connector types")
        for name, connector in self.streams.items():
            if name not in task.SOURCES or connector != task.SOURCES[name]:
                raise ActionError("Unknown table or mismatched connector. Check inspect.streams")


def align(output, expected):
    columns, rows = output
    schema, target = expected
    if len(rows) != len(target) or len(columns) != len(set(columns)) or set(columns) != set(schema):
        return None
    indices = [columns.index(key) for key in schema]
    normalized = []
    for row in rows:
        ordered = tuple(row[index] for index in indices)
        for value in (ordered[0], *ordered[2:]):
            if not isinstance(value, (int, float, Decimal)) or not math.isfinite(value):
                return None
        normalized.append(ordered)
    normalized.sort(key=lambda row: row[0])
    if [row[:2] for row in normalized] != [row[:2] for row in target]:
        return None
    return normalized


def grade(manifest, destination="duckdb", seed=None):
    manifest.validate()
    schema, audited = task.reference("audited")
    original = task.reference("original")[1]
    pinned = task.base_inputs()
    private = task.variant(pinned, secrets.randbits(64) if seed is None else seed)
    load = 1.0
    passed = set(schema[2:])
    matches = {}
    for split, source, target in (
        ("base", task.extract(manifest.streams), audited),
        ("variant", private, task.oracle(private)),
    ):
        data = {name: source[name] for name in manifest.streams}
        with closing(DESTINATIONS[destination]()) as db:
            db.load(data)
            expected_inputs = pinned if split == "base" else private
            load = min(load, db.verified_fraction({k: expected_inputs[k] for k in data}))
            try:
                output = db.run(manifest.sql, build=True)
            except ActionError:
                output = ((), [])
        rows = align(output, (schema, target))
        matches[split] = rows == target
        if split == "base":
            matches["original"] = rows == original
        if rows is None or load < 1:
            passed.clear()
        else:
            for i, name in enumerate(schema[2:], 2):
                if any(row[i] != gold[i] for row, gold in zip(rows, target, strict=True)):
                    passed.discard(name)
    exact = load == 1 and matches["base"] and matches["variant"]
    fraction = len(passed) / (len(schema) - 2)
    return {
        "reward": round(0.15 * load + 0.55 * fraction + 0.30 * exact, 6),
        "exact": exact,
        "load": load,
        "columns": fraction,
        "passed": sorted(passed),
        "matches": matches,
    }


class Episode:
    task_id = "trains"

    def __init__(
        self,
        destination="duckdb",
        limit=24,
        seed=None,
        diagnostics=True,
        review=False,
        tool_hints=False,
        guided=False,
        repair_hints=False,
        schema_feedback=False,
    ):
        self.destination = destination
        self.limit = limit
        self.seed = seed
        self.diagnostics = diagnostics
        self.review_pending = review
        self.turns = 0
        self.inspected = False
        self.tool_hints = tool_hints
        self.guided = guided
        self.repair_hints = repair_hints
        self.schema_feedback = schema_feedback
        self.config = {}
        self.db = None
        self.sql = None
        self.done = False
        self.manifest = None
        self.result = {"reward": 0.0, "exact": False, "reason": "unfinished"}

    def close(self):
        if self.db is not None:
            db, self.db = self.db, None
            db.close()

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode has terminated")
        self.turns += 1
        try:
            if not isinstance(action, dict):
                raise ActionError("Return one JSON tool object")
            observation = self._dispatch(action)
        except ActionError as exc:
            observation = {"error": str(exc)}
            if (
                self.repair_hints
                and isinstance(action, dict)
                and action.get("tool") == "build"
                and str(exc).startswith("Reference only")
            ):
                observation["table_roles"] = (
                    "The build reads train (singular) and cars. "
                    "trains (plural) is the output and cannot be an input to its own build. "
                    "Check table names and retry the build."
                )
        if not self.done and self.turns >= self.limit:
            self.done = True
            self.result["reason"] = "turn_limit"
        if self.guided and not self.done:
            hint = self._hint()
            if "missing_columns" in observation:
                hint = "Rebuild with the exact output column names from inspect before submitting."
            elif isinstance(hint, dict):
                hint = "Return this tool call next: " + json.dumps(hint, separators=(",", ":"))
            elif "warnings" in observation:
                hint = "Review the unmatched literals against observed values and correct the build before submitting."
            observation = {
                **observation,
                "turns_left": self.limit - self.turns,
                "instruction": hint,
            }
        elif self.tool_hints and not self.done:
            observation = {**observation, "next_action_hint": self._hint()}
        return observation

    def _hint(self):
        """Show the interface for the current state. Never run a tool for the policy."""
        if not self.inspected:
            return {"tool": "inspect"}
        if self.config != task.SOURCES:
            return {"tool": "configure", "streams": dict(task.SOURCES), "mode": "replace"}
        if self.db is None:
            return {"tool": "sync"}
        if self.sql is not None:
            return 'Check the output and any warnings. Repair with build or finish with {"tool":"submit"}.'
        return (
            "Check source values with query if needed. Write the full target SELECT in "
            '{"tool":"build","sql":"..."} using the inspected schema. Use one JSON object.'
        )

    def _dispatch(self, action):
        tool = action.get("tool")
        if tool == "inspect":
            self.inspected = True
            return {**task.specification(), "dialect": self.destination}
        if not self.inspected:
            raise ActionError("Inspect the task first")
        if tool == "configure":
            settings = Manifest(action.get("streams"), "", action.get("mode"))
            settings.validate()
            self.close()
            self.config = dict(settings.streams)
            self.sql = None
            return {"configured": self.config, "next": "sync"}
        if tool == "sync":
            if not self.config:
                raise ActionError("Configure the requested streams first")
            data = task.extract(self.config)
            self.close()
            self.sql = None
            self.db = DESTINATIONS[self.destination]()
            self.db.load(data)
            result = {"loaded": {name: len(rows) for name, rows in data.items()}}
            if self.guided:
                result["source_profile"] = source_profile(data)
            return result
        if not self.db:
            raise ActionError("Configure streams and run sync first")
        if tool in ("query", "build"):
            if tool == "build":
                self.sql = None
            columns, rows = self.db.run(action.get("sql"), build=tool == "build")
            if tool == "build":
                self.sql = action["sql"]
            result = {
                "columns": columns,
                "rows": rows[:5],
                "returned": len(rows),
                "materialized": tool == "build",
            }
            if tool == "build" and self.schema_feedback:
                missing = [col for col in task.target_columns() if col not in columns]
                if missing:
                    result["missing_columns"] = missing
            if tool == "build" and self.diagnostics:
                warnings = self.db.unmatched_literals(self.sql)
                if warnings:
                    result["warnings"] = warnings
                    result["hint"] = (
                        "These comparisons match zero source rows. Check their intended meaning and rebuild if needed."
                    )
            return result
        if tool == "submit":
            if not self.sql or self.config != task.SOURCES:
                raise ActionError("Sync both sources and build successfully before submitting")
            if self.review_pending:
                self.review_pending = False
                return {"review": REVIEW}
            manifest = Manifest(dict(self.config), self.sql)
            self.result = grade(manifest, self.destination, self.seed)
            self.manifest = asdict(manifest)
            self.done = True
            return {"submitted": True}
        raise ActionError("Unknown tool. Use inspect, configure, sync, query, build or submit")


def parse_action(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].removeprefix("json").strip()
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}
