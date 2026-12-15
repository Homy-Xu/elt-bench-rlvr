# Does a change in reward translate to correct pipelines?

This study separates an interface change from a policy update. Each evaluation arm uses the same official `trains` task on DuckDB. Fresh seeds change sampling and verifier inputs. They do not produce new tasks.

## Protocol

| Arm | Policy | Observations |
|---|---|---|
| A · Hints | Qwen3.5-4B base | Original prompt and next-action hints |
| B · Guided | Same base | Rewritten instructions, explicit setup calls, remaining turns and source profiles |
| C · Updated | Final LoRA checkpoint reloaded from Tinker | Same interface as B |

A versus B compares a **bundle** of interface changes. B versus C holds that bundle fixed. Each arm has three blocks of four independent trajectories. Sampling starts at 8101, 9101 and 10101, adding 100 per trajectory within a block. The verifier uses 211173, 918273 and 320519 respectively. All arms use temperature 0.8, at most 12 actions, 2,560 generated tokens per rollout and a 5,120-token prompt ceiling. Seeds align requests, but hosted sampling can still differ across runs.

Training starts from a fresh base model with seed 216, the guided interface, four independent rollouts per group, rank-16 LoRA and Adam at 4e-5. Training verifier seeds are randomized and saved after sampling. A group with equal rewards contributes no update. We use the last checkpoint, without choosing a step by evaluation score.

## Results on 12 paired sampling seeds

All rates use the full set of 12 attempts, including unfinished episodes. Exact requires equality on the audited input and the randomly generated variant. The boundary column counts exact submissions that also passed the separate 54-train stress test.

| Arm | Submissions | Mean reward | Exact | Also pass boundary | Configure errors | Generated tokens |
|---|---:|---:|---:|---:|---:|---:|
| A · Hints | 8 | 0.336 | 1 | 0 | 30 | 11,690 |
| B · Guided | 10 | 0.489 | 1 | 1 | 0 | 18,222 |
| C · Updated | 8 | 0.521 | 4 | 4 | 0 | 15,145 |

The guided interface eliminated configuration errors on these seeds, but generated more tokens. Comparing B with C, reward rose on six pairs, tied on two and fell on four. The updated model got the open-roof count correct on seven attempts versus four before training. At the same time, build errors increased from 11 to 20. All four unfinished C episodes hit the action limit.

| Block | A exact | B exact | C exact |
|---|---:|---:|---:|
| 8101 | 0/4 | 0/4 | 3/4 |
| 9101 | 0/4 | 1/4 | 1/4 |
| 10101 | 1/4 | 0/4 | 0/4 |

The entire net increase in exact count came from the first block. The study has one training run, one task and 12 evaluation seeds. This is evidence of a working optimization path and a mixed behavioral change. It cannot establish a reliable accuracy gain or transfer to other ELT tasks.

## Training trajectory

Each row describes the four trajectories **before** its update. None of these groups tied. Only 29 of 40 rollouts submitted. Six hit the action cap and five exhausted the token budget. Seven earned full credit. Mean training reward was 0.4335, with substantial variation across groups. The final group is not a post-training test.

| Update | Mean reward | Submitted | Exact | Active action tokens |
|---:|---:|---:|---:|---:|
| 1 | 0.5450 | 3 | 1 | 6750 |
| 2 | 0.4525 | 4 | 0 | 7501 |
| 3 | 0.7675 | 4 | 2 | 4283 |
| 4 | 0.2400 | 2 | 0 | 6822 |
| 5 | 0.3050 | 3 | 0 | 4032 |
| 6 | 0.4075 | 3 | 1 | 4062 |
| 7 | 0.4900 | 3 | 1 | 5093 |
| 8 | 0.3325 | 3 | 0 | 4406 |
| 9 | 0.1475 | 1 | 0 | 6298 |
| 10 | 0.6475 | 3 | 2 | 4399 |

## Reproduce

Run the following commands in the repository root. Local replay needs only the core dependencies and a loopback port.

```sh
uv run --locked python -m elt_rl.study
uv run --locked python -m elt_rl.stress
uv run --locked python -m elt_rl.benchmark --pairs 30
```

For a new **paid** experiment, configure Tinker as described in the [README](../README.md). Use a fresh directory. The evaluation script reuses completed seed blocks only when the saved arm configuration matches.

```sh
d=runs/study
uv run --locked --extra train python -m elt_rl train --guided --steps 10 \
  --workers 4 --group 4 --seed 216 --turns 12 --budget 2560 \
  --max-prompt-tokens 5120 --max-train-tokens 85000 --out "$d/train.json"
uv run --locked --extra train python -m elt_rl.evaluate --out-dir "$d" --arm hints
uv run --locked --extra train python -m elt_rl.evaluate --out-dir "$d" --arm guided
uv run --locked --extra train python -m elt_rl.evaluate --out-dir "$d" \
  --arm updated --train-report "$d/train.json"
uv run --locked python -m elt_rl.study --export-from "$d" --report "$d/summary.json"
```

Keep raw reports private. The [compact archive](../results/guided.json) omits service identifiers and checkpoint paths. It includes submitted SQL, observed grades, generator seeds, action names, group advantages and fixed-probe log probabilities. Offline checks replay SQL, compare recorded returns, recompute group centering and verify probe arithmetic. Tool errors and usage counts are recorded measurements.

## A full-credit policy with a hidden error

Run `uv run --locked python -m elt_rl.witness` to reproduce this case from the archived model output. In arm A, sampling seed 10101, the model evaluated the head-car flag with the predicate `c.position IN (1, 6) AND c.shape = 'rectangle'`. The audited task uses position 1 as the head. Both normal inputs have at most four cars, so the extra position has no effect. The query earned 1.0.

The boundary suite introduced six-car trains. On seed 431, train 15797 has a U-shaped first car and a rectangular sixth car. The model output sets the head flag to 1. **Changing only the sixth car from a rectangle to a bucket flips that flag to 0**, while every oracle value stays fixed. This isolates sensitivity to a field that should be irrelevant. Replacing the position test with `position = 1` on a copy removes the error on all 54 rows for each of three seeds (431, 436, 1234). This was a manual diagnostic after observing the output. The patch never enters training or evaluation.

These longer trains are synthetic extrapolations. This case demonstrates a blind spot in the local verifier under the chosen interpretation of a head car. It does not imply misconduct by the model or an error in the upstream labels for this column.

## Mutation controls

We deliberately edited one correct SQL query six ways. A check rejects a mutation if its output differs from the reference. The original task input here uses audited labels. The training-style input uses verifier seed 211173. The extra boundary suite was developed during the study and never contributes to the training reward.

| SQL logic | Pinned data | Generated variant | Boundary suite |
|---|---|---|---|
| Correct control | Pass | Pass | Pass |
| Ignore direction | Fail | Fail | Fail |
| Count differs from four instead of below four | Pass | Pass | Fail |
| Count must be two or three | Pass | Pass | Fail |
| Exactly three long cars instead of more than two | Pass | Fail | Fail |
| Accept a rectangle in any position | Fail | Fail | Fail |
| Use an absent roof category | Fail | Fail | Fail |

Both training checks see only two to four cars per train. The extra suite crosses both directions, one to six cars, and every feasible number of long cars. That gives 54 trains with independently shuffled identifiers. In particular, an eastbound five-car train separates `<> 4` from `< 4`. The suite uses the same Python oracle, so it probes input coverage and cannot detect a shared specification error. These are hand-built mutations. They measure particular blind spots, not the prevalence of cheating by models.

## Can we reduce grading time?

We compared DuckDB 1.5.5 parameterized `executemany` with one parameterized multi-row insert per table. Each timed invocation includes HTTP extraction, two database loads, SQL execution and verification. The benchmark alternates among a correct transform, a roof-category mistake and a missing direction condition. It randomizes order within each pair, discards three warm-up pairs and checks equality of the complete grading results.

Across [30 local pairs](../results/latency.json), the median fell from **46.37 ms to 41.92 ms**. Batching was faster in 29 pairs and every grade agreed. This measures local grading only. The training and matched evaluation runs retain the original loader. Sampling and remote optimization time are excluded from this microbenchmark.
