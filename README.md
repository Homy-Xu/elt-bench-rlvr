# ELT-Bench RLVR

Train a language model to build a data pipeline from a task specification. The agent reads the schema, configures CSV and HTTP streams, loads a warehouse, writes SQL, uses execution feedback, and submits a manifest. The grader reruns the manifest on fresh databases and scores the resulting tables.

This recipe uses the official [ELT-Bench trains task](https://github.com/uiuc-kang-lab/ELT-Bench/tree/f11d73620800a3baccde5a62731e648526b2998b/elt-bench/trains), a local DuckDB destination, and [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) for on-policy LoRA training. The HTTP source serves a pinned copy of the benchmark data. A controlled tool interface replaces the original Airbyte, Terraform and dbt infrastructure. The optional Snowflake adapter has no live validation.

[Design and reward](docs/environment.md) · [Matched study](docs/study.md) · [Error analysis and PPO](docs/credit.md) · [Earlier experiments](docs/pilots.md) · [Data and attribution](docs/sources.md)

## Results in brief

A live **10-step Qwen3.5-4B LoRA run** used 40 trajectories and 53,646 action tokens. With identical guided observations on 12 fresh sampling seeds, fully correct outputs increased from 1 to 4 while submissions fell from 10 to 8. Three of the four successes came from one seed block. See the [comparison and limitations](docs/study.md) and the [replayable report](results/guided.json).

A separate base-model output earned full reward even though changing only the sixth car could flip the head-car flag. Run `uv run --locked python -m elt_rl.witness` after installation to reproduce the counterexample.

**A failed action can still get positive advantage.** Among positive-advantage trajectories, 22% of turns triggered an error and accounted for 53.5% of the generated tokens. In a selected next-action test, naming the input and output tables improved immediate build success from 5/24 to 18/24. Only 4 of those 18 builds were fully correct. See the [repair probes and policy comparison](docs/credit.md) for controls and limitations.

## 1. Run locally without credentials

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root. Initial installation downloads dependencies. Local tests use an ephemeral loopback HTTP port. DuckDB runs in memory.

```sh
uv sync --locked --python 3.12 --extra test
uv run --locked --extra test python -m pytest -q
uv run --locked python -m elt_rl replay --manifest results/manifest.json
uv run --locked python -m elt_rl.verify_results
uv run --locked python -m elt_rl.study
```

The example should score 1.0 on both the audited input and a fresh variant. Its legacy match is false because seven reference rows differ. Training-specific tests skip when the training extras are absent. The last two commands recompute grades and check the arithmetic in the published reports. They cannot authenticate hosted optimizer responses.

## 2. Run one credentialed rollout

The next two sections use hosted sampling or training credits. Use a Tinker account with billing access. Authenticate with the CLI or set `TINKER_API_KEY` in the caller's environment. Keep credentials out of the repository.

```sh
uv sync --locked --extra train --extra test
uv run --locked --extra train tinker auth login
uv run --locked --extra train tinker auth status
uv run --locked --extra train python -m elt_rl rollout --tinker --guided \
  --seed 606016 --turns 12 --budget 2560 --max-prompt-tokens 5120 --out runs/live.json
```

Skip login if already authenticated. The first Qwen run needs tokenizer metadata. The [recorded rollout](results/tinker_rollout.json) includes an execution error, a repair and a submission. It earned 0.59. Actual generations can differ. If the model submits, replay its saved SQL with `uv run --locked python -m elt_rl replay --manifest runs/live.0.manifest.json`. Exhausted runs earn zero and have no manifest.

Add `--repair-hints` to the rollout or training command to report input and output table names after a disallowed table reference. Use `--schema-feedback` to list required columns missing after a build. Both are optional. The failed query is never rewritten for the agent.

An alternative Chat Completions interface accepts `ELT_API_BASE` (HTTPS root ending in `/v1`), `ELT_API_KEY`, and optionally `ELT_HTTPS_PROXY`. Run `uv run --locked python -m elt_rl rollout --model gpt-4.1-mini --out runs/chat.json`. The provider should support JSON objects, seed and log probabilities. Use `--topk 0` to skip top-k requests or `--key-stdin` to read the key from standard input.

## 3. Perform a real Tinker update

```sh
uv run --locked --extra train python -m elt_rl train --guided --steps 1 \
  --seed 216 --group 4 --workers 4 --turns 12 --budget 2560 \
  --max-prompt-tokens 5120 --max-train-tokens 85000 --out runs/train.json
```

The default model is `Qwen/Qwen3.5-4B`. Each group starts from a snapshot of one rank-16 LoRA policy. The trainer centers execution returns within the group. Cookbook packs trajectories, retains action log probabilities and masks observations. The trainer calls `forward_backward` with importance sampling, then Adam at 4e-5. It saves a private training checkpoint and compares log probabilities on a fixed sequence before and after the update.

Use a new output path each time. Inspect `steps` in the report for positive active-token counts, optimizer acknowledgement, the checkpoint URI and a nonzero probe delta. A constant-reward group triggers resampling up to three groups total. Three ties stop the step without a parameter update. Token ceilings apply per prompt, per rollout and per packed update. They do not enforce a dollar budget.

Two optional training variants are available. `--loss ppo` uses Tinker's clipped objective with the same group-centered advantages. `--mask-positive-errors` removes the positive policy-gradient target from failed actions while keeping their feedback in the conversation. The original importance-sampling recipe remains the default. See [commands, results and paired comparisons](docs/credit.md).

For the offline optimizer contract test, run `ELT_TEST_RENDERER=1 uv run --locked --extra train --extra test python -m pytest -q`. This uses a real tokenizer with simulated service responses and a separate tiny gradient sanity check.

## What to inspect

| Question | Entry point |
|---|---|
| What is visible to the agent? | [Episode and prompts](elt_rl/env.py) |
| How are actions sampled and replayed? | [Rollouts](elt_rl/rollout.py) |
| Where do SQL and destination-specific operations run? | [Warehouse adapters](elt_rl/warehouse.py) |
| What counts as a correct output? | [Reference comparison](elt_rl/env.py) and [input generator](elt_rl/task.py) |
| How do execution rewards become gradients? | [Tinker trainer](elt_rl/train.py) |
| Which queries pass incomplete checks? | [Boundary and mutation checks](elt_rl/stress.py) |
| How do I reproduce the training and evaluation? | [Experiment protocol and measured results](docs/study.md) |

The fixtures and adaptations are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [provenance and modifications](docs/sources.md).
