# Development experiments

## First live Tinker update

In the first live run, all 12 attempts received zero and no optimization ran. The model repeatedly misplaced the mode field or nested the source mapping. The optional `--tool-hints` flag shows the next valid setup action using the public stream mapping and suggests the available SQL tools. The model must still issue each call and write its own query. This changes the observations, so the two runs should not be used to measure learning. The reward function stays fixed. The prompt cap applies per request, the generation budget per rollout and the packed training cap per update. These are token limits, not billing controls.

With hints, the four rewards were 0.48, 0.48, 0.59 and 0. One trajectory hit the turn limit. The highest-scoring SQL used an unobserved roof category and missed one target column. The optimizer processed 3,934 action tokens and the maximum absolute log-probability change on the last 64 tokens of the fixed probe was 0.11956. This measures a policy change. The checkpoint remains private.

After reloading the checkpoint, we compared it with the base model on the same task using hints, four fresh sampling seeds (7351, 7451, 7551, 7651) and a common verifier seed (991231). The base model submitted 0/4 pipelines and the updated model submitted 1/4. Mean rewards were 0 and 0.065. Neither solved a rollout exactly. This small check cannot establish a gain in task accuracy. The offline verifier checks the archived group arithmetic and replays all three training submissions under three additional input seeds. It cannot independently authenticate the hosted optimizer response.

See the [single-step report](../results/tinker_step.json).

## Chat inference and branching

Three seed blocks (1001, 2001, 3001) used `gpt-4.1-mini`, temperature 0.8, top-5 log probabilities, at most 12 turns and 2304 generated tokens per leaf. The model sometimes compared `roof` to `open`, which never occurs. The generic warning reports the empty predicate and observed source values. It exposes no target labels. Across 12 paired independent attempts, the runs without and with the warning scored 0/12 and 8/12 respectively. Generated tokens rose from 5,239 to 9,689. Forcing a further review after the first submission produced 1/12 successes and 11 turn-limit exits. Default behavior accepts the first valid submission.

Across 24 candidates per sampling policy, independent sampling yielded 18 passes with 19,543 generated tokens. Uniform random branching yielded 17 with 15,009. Error or warning branching yielded 16 with 14,225. Entropy branching yielded 16 with 19,321. Independent sampling is the default. Each branch arm shares four roots and adds four continuations per seed. Identical prefix and continuation seeds reuse results across arms. Per-leaf caps match while actual consumption differs. Branches are correlated. These are inference comparisons on one task. They do not measure learning. All 68 unique submissions in the comparison miss exact legacy equality, including 40 that pass the audited and perturbed checks.

The ARPO-inspired strategy measures mean entropy over the first 16 generated positions using top-k tokens and one tail bucket. It selects the largest increase over the initial action above 0.02. The replay driver restores each prefix by executing its tools again and checking the observations. It charges inherited budgets. With no eligible boundary it samples a fresh trajectory. The trainer counts each shared segment once with the mean descendant advantage. Original ARPO uses a different entropy computation and default credit assignment. Compare strategies with `--strategy independent`, `random`, `error` or `entropy` on the rollout and train commands.

```sh
uv run --locked python -m elt_rl.compare --out runs/compare
uv run --locked python -m elt_rl.review --source runs/compare --out runs/review
uv run --locked python -m elt_rl.holdout --no-diagnostics --out runs/transfer_off
uv run --locked python -m elt_rl.holdout --out runs/transfer_on
```

The comparison checkpoints each leaf. Reuse its directory only with the same model, seeds and code. Use a fresh output directory for other runs. Hosted inference can vary even with fixed seeds. [Experiment summaries](../results/experiment.json) and [candidate manifests](../results/candidates.jsonl) preserve measured outcomes. The source hash in the summary identifies the original comparison run before subsequent fixes to the adapters. `pilot/probe.py` records the earlier scripted feasibility study. Its transaction microbenchmark measures SQL execution only.

The two exploratory tasks use audited specifications and frozen CSV equivalents of the upstream streams. Their score checks complete columns by key on one snapshot, with a numeric tolerance of 1e-5. Initially `human_resources` scored 0/3 without diagnostics and 2/3 with diagnostics. `world` scored 0/3 in both conditions. Two diagnostic runs ran out of turns. After allowing queries on materialized outputs and expanding duplicate-key feedback, a fresh `world` run scored 2/3. Both successful reruns followed different trajectories without triggering that warning, so the change cannot be attributed to the fix. These are development probes after inspecting failures.
