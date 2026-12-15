# Environment and verification

`inspect` returns the pinned target and stream schemas. `configure` declares the mapping and replace mode. `sync` extracts the train CSV and the original cars data served at `/trains/cars`. `query` previews source or output data. `build` replaces the model and returns bounded execution feedback. `submit` freezes the current manifest. Reconfiguration, resync and a failed rebuild invalidate submission eligibility. An episode is limited to 24 turns and 4096 generated tokens by default.

The loader and SQL runner live behind `elt_rl/warehouse.py`. DuckDB disables external access, locks configuration and limits memory, time and statement shapes. Model SQL is parsed as one SELECT with an allowlist of relations and functions. The agent sees a JSON tool interface. The trusted grader holds reference files and controls DDL. The runner is designed for isolated research workloads. Run publicly exposed, adversarial workloads inside an additional OS sandbox.

For Snowflake, set `SNOWFLAKE_CONNECTION_NAME` to a connector profile with a dedicated database, warehouse and restricted role permitted to create disposable schemas. Add `--extra snowflake` to `uv run` and `--destination snowflake` to the rollout, replay or training command. The adapter creates a unique transient schema per session, enforces a statement timeout and drops its schema on close. Both destinations use native stream loaders and SQL materialization. The task data and specification come from the benchmark. The external Airbyte, Terraform and dbt stack is replaced here by the controlled tool interface.

The grader compares raw row multisets, checks output schema and key multiplicity, and matches values by train ID. On the original snapshot it reports both published exact comparisons. Seven westbound trains differ between the original and audited targets despite identical task text. The audited version agrees with an independent Python oracle. A fresh generated input changes identities, positions and attributes. Only the grader sees this input. `R = 0.15 L + 0.55 C + 0.30 P`, where L is the minimum fraction of correct streams, C is the fraction of derived columns correct on every row of both executions, and P requires both complete outputs. Failed loading, key or schema checks disable C and P. The comparison to the legacy CSV uses exact keyed values. The original evaluation harness has separate ordering and tolerance rules.

## Interface and state

Each trajectory owns the selected stream mapping, a database connection, a materialized query, execution history and remaining action budget. A tool error becomes the next observation. Infrastructure failures propagate to the caller. There is no reward for merely selecting a tool or for submitting syntactically valid SQL.

| Tool | Precondition | State change or feedback |
|---|---|---|
| inspect | none | Public schemas and the target YAML become visible |
| configure | inspected | Set a flat table-to-connector mapping with replace mode and discard old work |
| sync | configured | Fetch streams, load fresh tables and report row counts |
| query | synced | Preview source rows or the current output |
| build | synced | Replace the transformation and return columns, rows and any literal warnings |
| submit | both streams loaded and a valid build | Freeze the query, re-execute and return a terminal score |

In the original interface the model infers the setup JSON from the schema. The optional `--tool-hints` appends a suggested next action. The separate `--guided` mode removes a placeholder example, gives the next setup call in serialized form, reports remaining turns and summarizes the extracted inputs. The profile includes integer ranges and up to 16 distinct values for categorical fields. All fields come from public inputs. The model can still ignore the suggested call, query, rebuild or fail. No tool is executed automatically. This setup measures SQL reasoning with much of the connector-format burden removed.

## Why replay matters

An agent can load the right number of rows yet corrupt the contents. Multiset equality catches this. A query can also emit the expected output for known train IDs without implementing the specification. Replaying on a different set of IDs tests that shortcut. A single hidden distribution can still miss a defect. The [boundary experiment](study.md) checks this limitation separately.

The reward emphasizes semantic partial credit. With both streams loaded, four of five derived columns correct and a wrong fifth, the score is 0.59. Full equality raises it to 1.0. A submitted pipeline with a broken output schema can receive only the loading component. A trajectory without submission scores zero. The weights are design choices. The clean replay can penalize nondeterministic SQL, and the shape check on its own does not prove semantic correctness.

## Adding another destination

Implement the methods used by `Episode` and `grade` in a new adapter, including typed ingestion, bounded query execution, warning generation, multiset comparison and cleanup. Register the factory in `DESTINATIONS`. A new warehouse must isolate concurrent rollouts, restrict SQL execution, parameterize inserted values and remove temporary state on failure. The RL loop consumes the same JSON observations and terminal reward. New benchmark tasks also need their own task inputs, schema checks and trusted grading logic.
