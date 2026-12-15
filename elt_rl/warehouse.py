"""Destination-owned connections, namespaces and restricted model SQL."""

import os
import threading
import uuid
from collections import Counter
from contextlib import contextmanager

import duckdb
import sqlglot
from sqlglot import exp

from .task import SCHEMAS


class ActionError(ValueError):
    """A model-correctable failure, as opposed to a transport or infrastructure error."""


FUNCTIONS = {
    "AND",
    "OR",
    "ABS",
    "AVG",
    "CASE",
    "CAST",
    "CEIL",
    "COALESCE",
    "CONCAT",
    "COUNT",
    "COUNT_IF",
    "DENSE_RANK",
    "FIRST_VALUE",
    "FLOOR",
    "GREATEST",
    "IF",
    "LENGTH",
    "LOWER",
    "MAX",
    "MIN",
    "NULLIF",
    "RANK",
    "ROUND",
    "ROW_NUMBER",
    "SUM",
    "TRIM",
    "TRY_CAST",
    "UPPER",
    "BOOL_OR",
    "LOGICAL_OR",
    "LOGICAL_AND",
    "BOOL_AND",
    "ANY_VALUE",
    "STRING_AGG",
    "GROUP_CONCAT",
    "ARG_MAX",
    "ARG_MIN",
    "MAX_BY",
    "MIN_BY",
    "IFNULL",
    "SUBSTRING",
    "REPLACE",
    "REGEXP_REPLACE",
    "CONCAT_WS",
    "FIRST",
    "LAST",
    "EXISTS",
}


def compile_query(sql, dialect, preview=False, sources=None):
    if not isinstance(sql, str) or not sql.strip() or len(sql) > 10000:
        raise ActionError("Provide a nonempty SELECT of at most 10000 characters")
    try:
        parsed = sqlglot.parse(sql, read=dialect)
    except (sqlglot.errors.SqlglotError, RecursionError) as exc:
        raise ActionError(f"Invalid SQL: {str(exc)[:240]}") from exc
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
        raise ActionError("Use a single SELECT or WITH ... SELECT")
    tree = parsed[0]
    allowed = set(SCHEMAS if sources is None else sources)
    if preview:
        allowed.add("trains")
    allowed.update(cte.alias.lower() for cte in tree.find_all(exp.CTE))
    if len(list(tree.walk())) > 800 or len(list(tree.find_all(exp.Join))) > 10:
        raise ActionError("Simplify the query")
    for node in tree.walk():
        if isinstance(
            node,
            (
                exp.DDL,
                exp.DML,
                exp.Into,
                exp.Command,
                exp.Dot,
                exp.Placeholder,
                exp.Unnest,
                exp.Lateral,
                exp.Values,
                exp.Lock,
                exp.Parameter,
            ),
        ):
            raise ActionError("Unsupported SQL operation")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise ActionError("Recursive CTEs are unavailable")
        if isinstance(node, exp.Table) and (
            not isinstance(node.this, exp.Identifier)
            or node.db
            or node.catalog
            or node.name.lower() not in allowed
        ):
            raise ActionError("Reference only the current episode's tables and CTEs")
        if isinstance(node, exp.Func):
            name = node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name()
            if name not in FUNCTIONS:
                raise ActionError(f"Function {name} is unavailable")
    return tree.sql(dialect=dialect, comments=False)


class Warehouse:
    placeholder = "?"
    dialect = "duckdb"
    query_errors = (duckdb.Error,)

    def __init__(self):
        self.schemas = {}
        self.db = duckdb.connect(
            ":memory:",
            config={
                "threads": "1",
                "memory_limit": "192MB",
                "enable_external_access": "false",
                "allow_unsigned_extensions": "false",
                "max_temp_directory_size": "0B",
            },
        )
        self.db.execute("SET lock_configuration = true")

    def load(self, data):
        self.schemas = {name: SCHEMAS[name] for name in data}
        for name, rows in data.items():
            self.db.execute(f"CREATE TABLE {name} ({SCHEMAS[name]})")
            marks = ", ".join([self.placeholder] * len(rows[0]))
            self.db.executemany(f"INSERT INTO {name} VALUES ({marks})", list(rows))

    def verified_fraction(self, expected):
        matched = 0
        for name, rows in expected.items():
            actual = self.db.execute(f"SELECT * FROM {name}").fetchall()
            matched += Counter(actual) == Counter(rows)
        return matched / len(SCHEMAS)

    def unmatched_literals(self, sql):
        """Flag empty string predicates using only the visible source data."""
        tree = sqlglot.parse_one(sql, read=self.dialect)
        fields = {}
        for table, schema in self.schemas.items():
            for field in schema.split(","):
                key = field.split()[0].strip('"').lower()
                if "VARCHAR" in field:
                    fields[key] = table if key not in fields else None
        warnings = []
        for comparison in tree.find_all(exp.EQ):
            column, literal = comparison.left, comparison.right
            if isinstance(column, exp.Literal):
                column, literal = literal, column
            if not (
                isinstance(column, exp.Column)
                and isinstance(literal, exp.Literal)
                and literal.is_string
                and column.name.lower() in fields
            ):
                continue
            key = column.name.lower()
            table = fields[key]
            if table is None:
                continue
            if self.dialect == "duckdb":
                table, key = f'"{table}"', f'"{key}"'
            values = self.db.execute(
                f"SELECT DISTINCT {key} FROM {table} ORDER BY {key} LIMIT 17"
            ).fetchall()
            if len(values) <= 16 and (literal.this,) not in values:
                warnings.append(
                    {
                        "unmatched": comparison.sql(),
                        "source": f"{table}.{key}".replace('"', ""),
                        "observed_values": [v[0] for v in values],
                    }
                )
        return warnings[:5]

    @contextmanager
    def timeout(self):
        timer = threading.Timer(4, self.db.interrupt)
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join()

    def run(self, sql, build=False):
        query = compile_query(sql, self.dialect, preview=not build)
        try:
            with self.timeout():
                if build:
                    self.db.execute(
                        f"CREATE OR REPLACE TABLE trains AS SELECT * FROM ({query}) q LIMIT 101"
                    )
                    query = "SELECT * FROM trains"
                cursor = self.db.execute(
                    f"SELECT * FROM ({query}) preview LIMIT {101 if build else 8}"
                )
                return tuple(c[0].lower() for c in cursor.description), cursor.fetchall()
        except self.query_errors as exc:
            raise ActionError(str(exc)[:500]) from exc

    def close(self):
        self.db.close()


class Snowflake(Warehouse):
    """A fresh, disposable schema inside a configured, dedicated sandbox database."""

    dialect = "snowflake"
    placeholder = "%s"

    def __init__(self):
        import snowflake.connector as sf

        self.query_errors = (sf.errors.ProgrammingError,)
        self.name = "ELT_" + uuid.uuid4().hex.upper()
        self.conn = sf.connect(
            connection_name=os.environ["SNOWFLAKE_CONNECTION_NAME"],
            session_parameters={"STATEMENT_TIMEOUT_IN_SECONDS": 30},
        )
        try:
            self.db = self.conn.cursor()
            self.db.execute(f"CREATE TRANSIENT SCHEMA {self.name}")
        except BaseException:
            self.conn.close()
            raise
        try:
            self.db.execute(f"USE SCHEMA {self.name}")
        except BaseException:
            self.close()
            raise

    @contextmanager
    def timeout(self):
        # The server enforces the session statement timeout.
        yield

    def close(self):
        try:
            self.db.execute(f"DROP SCHEMA IF EXISTS {self.name} CASCADE")
        finally:
            self.conn.close()


DESTINATIONS = {"duckdb": Warehouse, "snowflake": Snowflake}
