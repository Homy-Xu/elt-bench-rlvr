# Why did a successful trajectory reward a failed SQL action?

A rollout can recover from a failed build and finish correctly. In the [original training run](study.md), 6 of 7 exact successes contained an earlier tool error. The trainer gives all action tokens in a rollout the same advantage, its return minus the four-rollout group mean. The final success can therefore give a failed build positive credit alongside the repair.

## Why the token percentage looks so high

The [action audit](../results/error_audit.json) covers all 40 baseline training episodes. It uses the environment's returned error field. A warning, such as a category matching zero rows, is not counted as a failure. For a malformed response the original log may contain only an empty action. We cannot recover the original syntax in such cases.

| Baseline training unit | Failed | Total | Share |
|---|---:|---:|---:|
| Tool turns | 113 | 332 | 34.0% |
| Tool turns in positive-advantage runs | 33 | 150 | 22.0% |
| Action tokens in positive-advantage runs | 12,711 | 23,764 | 53.5% |

Among positive-advantage actions, a failed call averaged 385 tokens. Other calls averaged 94. A long SQL statement can have one bad identifier. All of its tokens inherit the advantage, including the parts that carry over to the eventual repair. Failed builds alone account for 9,766 of the 12,711 tokens. These counts measure exposure to a training signal. They cannot establish the size or direction of the eventual parameter change for a particular action.

Of 62 failed builds, 29 referenced a disallowed table and 25 produced a DuckDB binding error. Other failures include unsupported operations, malformed SQL and calls made before setup. The tool guard deliberately restricts build inputs to raw tables and CTEs. The output table `trains` becomes queryable only after a successful build.

## Does correcting one identifier fix the pipeline?

Of 29 scope violations, 27 used the output `trains` as an input where the source was named `train`. They came from eight episodes and comprised 22 distinct SQL strings. We located the offending relation in the parsed tree and edited only that token in a copy. We left column qualifiers, literals and all transformation logic unchanged. The original guard rejected each unedited statement.

* Seven edits still produced a binding error.
* Twenty builds executed. Only two passed the full two-input verifier using the original group seeds.
* The edits are diagnostic. They are absent from training and from model submissions.

## What should the error message say?

We selected the first such violation in each of the eight episodes. We replayed a standardized inspect, configure, sync and failed build for each SQL. This reconstructs the failure without copying every preceding turn. The **base** Qwen3.5-4B policy generated one next action per case and seed. The same three seeds per case were used across messages, at temperature 0.8 and a 1,200-token cap. The two original conditions were interleaved in shuffled order. The reminder was a later exploratory control.

| Feedback after the same error | Scope error again | Successful next build | Exact if submitted |
|---|---:|---:|---:|
| Original message | 19/24 | 5/24 | 0/24 |
| Reminder to check input and output roles | 20/24 | 0/24 | 0/24 |
| Explicit input and output names | 2/24 | 18/24 | 4/24 |

The specific message names `train` and `cars` as inputs and `trains` as the output. It gives no transformation or reference labels. It improved immediate build success on seven of eight cases and tied on one. Fourteen paired attempts switched from unsuccessful to successful and one switched in the other direction. Two of the 24 specific replies chose other tools. The grader scored each successfully built query as if it had been submitted, on the same case-specific verifier seed. The four exact repairs came from only two distinct cases.

The [paired actions](../results/repairs.json) and [reminder actions](../results/reminder.json) are a conditional repair test on selected errors. They are not 72 independent tasks or complete rollouts. Use `--repair-hints` on a rollout or training run to enable targeted feedback after a build scope error. The flag leaves the failed SQL untouched. The training comparisons below keep the original observations for all three policies.

We also tried explaining table roles in the initial prompt of 12 full base-model rollouts. With the reminder, 9 submitted and 3 were exact, compared with 10 and 1 respectively in the earlier guided run. Neither arm encountered the specific table-scope failure on these seeds. This comparison therefore cannot tell us whether the reminder prevents this particular failure.

## Policy comparison

We reused the [guided protocol](study.md) and the original first-attempt grader seeds. Each arm starts with a fresh rank-16 adapter on Qwen3.5-4B. Each update uses four independent trajectories and a single Adam step at 4e-5. We evaluated the final checkpoint without selecting an intermediate step. Evaluation uses the same 12 sampling seeds and three fixed grader seeds across arms.

* **Group-centered importance sampling (IS)** uses signed terminal advantages and the original action log probabilities.
* **Clipped objective** replaces the policy loss with [Tinker's token-wise PPO loss](https://tinker-docs.thinkingmachines.ai/tinker/losses/ppo/). The advantages remain group-centered. We use no critic, GAE or repeated optimization over the same batch. A fresh policy snapshot at every step can leave little room for clipping to change the gradient.
* **IS with positive error masking** zeroes the advantage of any rejected action with positive credit. Its text and feedback remain visible to later turns. Negative credit, accepted actions, warnings and the execution reward are unchanged. The mask also changes effective gradient mass and the number of packed tokens.

### Training diagnostics

| Method | Submitted / 40 | Exact / 40 | Failed builds | Tokens with nonzero advantage | Positive error tokens masked |
|---|---:|---:|---:|---:|---:|
| IS | 29 | 7 | 62 | 53,646 | 0 |
| Clipped objective | 29 | 3 | 51 | 57,779 | 0 |
| IS with masking | 29 | 2 | 73 | 39,875 | 16,838 |

The mask changes the gradient targets, not the agent's context or the grader. The masked run still generated 16,838 tokens on failed actions in trajectories that beat their group mean. Removing those targets did not eliminate failed builds. These diagnostic counts come from changing policies during training. Each row contains trajectories from ten snapshots.

On the first update, the mask removed 2,990 of 6,750 action tokens on a common group with rewards 0.59, 1, 0.59 and 0. The clipped and IS runs had identical recorded trajectories, loss sums and fixed-probe values at each of the first three steps. The probes first differed on step four. This comparison cannot tell us how clipping would affect repeated updates over a fixed batch.

### Matched evaluation after ten updates

All denominators include unfinished episodes. The boundary column counts exact solutions that also pass the [54-train test](study.md). Scores use the complete task, without the new error or missing-column hints.

| Policy | Submitted / 12 | Exact / 12 | Also pass boundary | Mean reward | Tool errors | Generated tokens |
|---|---:|---:|---:|---:|---:|---:|
| Base, guided | 10 | 1 | 1 | 0.489 | 26 | 18,222 |
| IS | 8 | 4 | 4 | 0.521 | 34 | 15,145 |
| Clipped objective | 6 | 1 | 1 | 0.293 | 43 | 22,375 |
| IS with masking | 11 | 1 | 1 | 0.355 | 33 | 12,860 |

Compared with IS, the clipped policy had higher rewards on three paired seeds, equal rewards on two and lower rewards on seven. For masking the counts were four, three and five. The masked policy submitted more frequently, but five of its 11 submissions received only the loading credit of 0.15. One example followed three failed builds with `SELECT id AS train_id, direction, 0, 0, 0, 0, 0 FROM train`. It ran, and the grader rejected all five derived columns. No conclusion about intentional gaming follows from this trace.

We keep the original IS objective as the default. One training seed per method, a single task and reuse of development seeds limit the comparison. The three extra exact successes for IS over the base model came from the same four-seed block. This does not establish a general ranking of RL algorithms. The [compact records](../results/credit.json) contain per-turn errors, token counts, SQL, rewards and probe values. The offline verifier recomputes SQL returns and checks the advantage and masking arithmetic.

## Can the policy notice missing columns?

For all five 0.15-credit outputs from the masked evaluation we rebuilt a standard task prefix ending in the submitted SQL. We then sampled the **base model** on the next turn with three seeds per case. The treatment lists missing column names from the public task YAML and asks for a rebuild. It never reads expected row values. It leaves both submission eligibility and the grading function unchanged.

Without this intervention, the model immediately submitted the incomplete output in 9/15 trials. None of the 15 next actions built a table with the correct column names. With the intervention, 9/15 did so, at least once for each of the five cases. Three of these builds passed the full reward check, from two cases. This is a selected, one-action diagnostic, not an end-to-end test of the masked policy. The [saved replies](../results/schema_repairs.json) can be replayed offline.

Use `--guided --repair-hints --schema-feedback` to try both optional messages. The flags have not been evaluated jointly. An important next test is to measure their end-to-end benefit on unseen tasks before making them defaults.

## Reproduction

Run these checks with the local dependencies from the [README](../README.md). They use only a loopback HTTP fixture and local data.

```sh
uv run --locked python -m elt_rl.error_audit
uv run --locked python -m elt_rl.repair_probe
uv run --locked python -m elt_rl.repair_probe --reminder --report results/reminder.json
uv run --locked python -m elt_rl.repair_probe --schema
uv run --locked python -m elt_rl.credit
```

The one-action probes always use the published failed cases, even when training is rerun. For new **paid** trials, authenticate Tinker, then use a fresh output directory. Token limits are safeguards per run. They do not enforce a dollar cap.

```sh
set -e
d=runs/followup
for arm in ppo mask; do
  case "$arm" in
    ppo) option=--loss=ppo ;;
    mask) option=--mask-positive-errors ;;
  esac
  out="$d/credit-$arm"
  uv run --locked --extra train python -m elt_rl train --guided --steps 10 \
    --seed 216 --workers 4 --group 4 --turns 12 --budget 2560 --max-prompt-tokens 5120 \
    --max-train-tokens 110000 --max-groups 13 --max-total-train-tokens 780000 \
    --match-verifiers results/guided.json "$option" --out "$out/train.json"
  uv run --locked --extra train python -m elt_rl.evaluate --arm updated \
    --train-report "$out/train.json" --out-dir "$out"
done
uv run --locked --extra train python -m elt_rl.evaluate --arm schema --out-dir "$d/credit-schema"
uv run --locked python -m elt_rl.credit --export-from "$d" --report "$d/summary.json"
uv run --locked --extra train python -m elt_rl.repair_probe --collect "$d/repairs.json"
uv run --locked --extra train python -m elt_rl.repair_probe --reminder --collect "$d/reminder.json"
uv run --locked --extra train python -m elt_rl.repair_probe --schema --collect "$d/schema_repairs.json"
```
