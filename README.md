# PlanCarry

PlanCarry retains selected contextual keys and values across successive plan revisions. We evaluate how often the model can continue responding within a fixed context budget and how often its schedules satisfy the updated constraints.

FC100 covers 100 NaturalPlan scenarios. The checkpoint and Base comparisons use a shared 24-scenario subset. Scores below come from completed runs. See the [evaluation protocol](PROTOCOL.md) and [FC100 construction](ARTIFACTS.md#fc100-construction).

<a id="fc100--continuous-revision-c10"></a>

## FC100 · Continuous revision (C10) — 100 scenarios · 1,000 steps per row

FC100 schedules ten feasible updates per scenario under a 1,024-token budget. Trajectory completion rate (TCR) is the percentage of scenarios with a terminated, nonempty response at every update. An incorrect response, including INFEASIBLE, counts toward completion. Availability and both accuracy measures use all 1,000 scheduled steps, including blocked steps.

| Checkpoint | Method | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---|---:|---:|---:|---:|---:|
| Reader E1 | Contextual K/V | 99% | 99.2% | 34.4% | 9.9% | 13 |
| Reader E1 | Reencode | 90% | 96.5% | 37.6% | 10.1% | 29 |
| Reader E1 | Bounded PiP | 0% | 67.3% | 15.7% | 6.7% | 328 |
| Writer E1 | Contextual K/V | 96% | 98.1% | 33.3% | 8.9% | 15 |
| Writer E1 | Reencode | 83% | 90.6% | 38.3% | 9.8% | 45 |
| Writer E1 | Bounded PiP | 0% | 67.5% | 16.0% | 6.4% | 347 |
| Joint E1 | Contextual K/V | 97% | 98.2% | 34.6% | 8.7% | 13 |
| Joint E1 | Reencode | 82% | 90.5% | 38.4% | 9.4% | 48 |
| Joint E1 | Bounded PiP | 0% | 67.2% | 17.2% | 6.6% | 339 |

With Reader E1, contextual K/V completed nine more trajectories than Reencode. Reencode passed 32 more Native checks and two more Semantic checks across the 1,000 updates.

## FC100 · Reader E1 references — 100 scenarios · 1,000 steps per row

| Method | Context policy | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---|---:|---:|---:|---:|---:|
| PlanCarry (contextual K/V) | 1,024 | 99% | 992/1000 | 34.4% | 9.9% | 13 |
| PlanCarry (Reencode) | 1,024 | 90% | 965/1000 | 37.6% | 10.1% | 29 |
| Bounded PiP | 1,024 | 0% | 673/1000 | 15.7% | 6.7% | 328 |
| Self-Summary | 1,024 active | 3% | 238/1000 | 9.2% | 5.3% | 8 |
| Full History | Uncapped by 1,024 | 100% | 1000/1000 | 41.7% | 9.3% | 10 |
| PiP Original | Uncapped by 1,024 | 100% | 1000/1000 | 33.3% | 7.4% | 39 |

All rows share initial plans and observations. Full History passed 73 more Native checks than contextual K/V. Contextual K/V passed six more Semantic checks. Aggregating Semantic passes by scenario gives 16 wins, 16 losses and 68 ties for contextual K/V against Full History.

Self-Summary stopped in 97 scenarios because summary generation did not finish. Its 1,024-token limit applies to the active planning context. The summary writer uses a separate generation pass. Blocked updates remain in the denominator.

### Paired Semantic accuracy differences · Reader E1

Differences are contextual K/V minus each reference in percentage points. The exploratory 95% percentile intervals resample 100 entire scenarios with replacement 10,000 times. The three comparisons are unadjusted.

| Reference | Difference (pp) | 95% interval (pp) |
|---|---:|---:|
| Full History | +0.6 | [-2.9, +4.3] |
| PiP Original | +2.5 | [-0.5, +5.5] |
| Self-Summary | +4.6 | [+1.7, +7.9] |

## Checkpoint comparison · 24 shared scenarios · 240 C10 and 72 R3 steps per row

Each checkpoint uses the same 24 tasks from FC100. C10 measures ten continuous revisions. R3 measures three revisions with process restarts. TCR columns give completed trajectories out of 24. All accuracy columns include blocked steps. This subset was used during development.

| Backbone | Checkpoint | C10 TCR | C10 Native | C10 Semantic | R3 TCR | R3 Native | R3 Semantic |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 7B | S1 | 20/24 | 30.4% | 12.5% | 20/24 | 34.7% | 11.1% |
| Qwen2.5 7B | Reader E1 | 24/24 | 27.5% | 16.7% | 24/24 | 30.6% | 8.3% |
| Qwen2.5 7B | Reader E2 | 22/24 | 25.4% | 14.2% | 24/24 | 29.2% | 6.9% |
| Qwen2.5 7B | Reader E3 | 19/24 | 31.2% | 16.7% | 24/24 | 37.5% | 12.5% |
| Qwen2.5 7B | Writer E1 | 24/24 | 33.3% | 13.8% | 24/24 | 34.7% | 13.9% |
| Qwen2.5 7B | Writer E2 | 23/24 | 30.4% | 11.2% | 23/24 | 27.8% | 11.1% |
| Qwen2.5 7B | Writer E3 | 19/24 | 30.0% | 10.8% | 22/24 | 25.0% | 4.2% |
| Qwen2.5 7B | Joint E1 | 24/24 | 33.3% | 13.8% | 24/24 | 38.9% | 16.7% |
| Qwen2.5 7B | Joint E2 | 23/24 | 31.7% | 11.2% | 23/24 | 34.7% | 9.7% |
| Qwen2.5 7B | Joint E3 | 18/24 | 31.2% | 10.8% | 22/24 | 27.8% | 5.6% |
| Llama 3.1 8B | Reader E1 | 24/24 | 32.5% | 11.2% | 24/24 | 26.4% | 16.7% |
| Llama 3.1 8B | Writer E1 | 24/24 | 27.5% | 5.8% | 24/24 | 20.8% | 6.9% |
| Llama 3.1 8B | Joint E1 | 24/24 | 25.8% | 5.8% | 24/24 | 20.8% | 6.9% |

The table above uses contextual K/V. Qwen Reader E1 and E3 each passed 40 of 240 C10 Semantic checks. Reader E1 completed 24 trajectories versus 19 for E3. Llama Reader E1 passed 27 checks versus 14 each for Writer and Joint.

<details><summary>Matched Reencode and Bounded PiP results on the same 24 scenarios</summary>

| Backbone | Checkpoint | Method | C10 TCR | C10 Native | C10 Semantic | R3 TCR | R3 Native | R3 Semantic |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 7B | S1 | Reencode | 12/24 | 22.1% | 5.8% | 19/24 | 36.1% | 15.3% |
| Qwen2.5 7B | S1 | Bounded PiP | 0/24 | 8.3% | 3.3% | 24/24 | 11.1% | 0.0% |
| Qwen2.5 7B | Reader E1 | Reencode | 20/24 | 29.2% | 12.9% | 24/24 | 41.7% | 11.1% |
| Qwen2.5 7B | Reader E1 | Bounded PiP | 0/24 | 14.2% | 5.8% | 24/24 | 31.9% | 11.1% |
| Qwen2.5 7B | Reader E2 | Reencode | 19/24 | 27.9% | 13.3% | 23/24 | 38.9% | 9.7% |
| Qwen2.5 7B | Reader E2 | Bounded PiP | 0/24 | 12.5% | 5.8% | 24/24 | 33.3% | 11.1% |
| Qwen2.5 7B | Reader E3 | Reencode | 15/24 | 30.4% | 12.5% | 22/24 | 40.3% | 9.7% |
| Qwen2.5 7B | Reader E3 | Bounded PiP | 0/24 | 16.2% | 6.2% | 24/24 | 36.1% | 11.1% |
| Qwen2.5 7B | Writer E1 | Reencode | 20/24 | 41.7% | 14.6% | 24/24 | 45.8% | 19.4% |
| Qwen2.5 7B | Writer E1 | Bounded PiP | 0/24 | 17.5% | 6.7% | 24/24 | 34.7% | 11.1% |
| Qwen2.5 7B | Writer E2 | Reencode | 20/24 | 32.9% | 7.1% | 23/24 | 43.1% | 15.3% |
| Qwen2.5 7B | Writer E2 | Bounded PiP | 0/24 | 15.4% | 5.8% | 24/24 | 36.1% | 13.9% |
| Qwen2.5 7B | Writer E3 | Reencode | 16/24 | 25.0% | 7.9% | 20/24 | 36.1% | 8.3% |
| Qwen2.5 7B | Writer E3 | Bounded PiP | 0/24 | 13.8% | 3.3% | 24/24 | 36.1% | 9.7% |
| Qwen2.5 7B | Joint E1 | Reencode | 20/24 | 40.8% | 14.2% | 24/24 | 47.2% | 19.4% |
| Qwen2.5 7B | Joint E1 | Bounded PiP | 0/24 | 17.5% | 7.5% | 24/24 | 34.7% | 12.5% |
| Qwen2.5 7B | Joint E2 | Reencode | 19/24 | 30.4% | 7.1% | 22/24 | 43.1% | 15.3% |
| Qwen2.5 7B | Joint E2 | Bounded PiP | 0/24 | 15.4% | 5.8% | 24/24 | 36.1% | 12.5% |
| Qwen2.5 7B | Joint E3 | Reencode | 17/24 | 26.7% | 7.9% | 19/24 | 37.5% | 9.7% |
| Qwen2.5 7B | Joint E3 | Bounded PiP | 0/24 | 13.8% | 3.3% | 24/24 | 34.7% | 9.7% |
| Llama 3.1 8B | Reader E1 | Reencode | 24/24 | 32.1% | 8.3% | 24/24 | 26.4% | 15.3% |
| Llama 3.1 8B | Writer E1 | Reencode | 24/24 | 24.6% | 3.8% | 24/24 | 18.1% | 5.6% |
| Llama 3.1 8B | Joint E1 | Reencode | 24/24 | 22.9% | 3.8% | 24/24 | 18.1% | 5.6% |

Llama runs evaluated contextual K/V and Reencode only.

</details>

[Scored records](results/supplement.csv) · [Evaluation details](PROTOCOL.md#checkpoint-and-reference-comparisons) · Regenerate these comparisons with `python comparison.py`.

<a id="base-vs-plancarry--matched-c10-comparison"></a>

## Base vs. PlanCarry · Matched C10 comparison — 24 shared scenarios · 240 steps per row

Base is frozen Qwen2.5-7B-Instruct without a trained adapter or reader. All rows use the same contextual K/V retention policy and 1,024-token budget. Base predictions cover 24 of the 100 FC100 scenarios, so this comparison uses only those same 24 scenarios for every checkpoint.

| Checkpoint | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---:|---:|---:|---:|---:|
| Base | 19/24 (79.2%) | 201/240 | 22.1% | 7.9% | 34 |
| Reader E1 | 24/24 (100.0%) | 240/240 | 27.5% | 16.7% | 5 |
| Writer E1 | 24/24 (100.0%) | 240/240 | 33.3% | 13.8% | 2 |
| Joint E1 | 24/24 (100.0%) | 240/240 | 33.3% | 13.8% | 2 |

Reader E1 completed five more trajectories than Base and passed 40 of 240 Semantic checks versus 19 for Base. This comparison measures the effect of changing checkpoints with the retention policy held fixed.

[Per-step scores](results/base_matched.csv) · [Table generation](base_table.py)

<a id="fc100--recovery-r3"></a>

## FC100 · Recovery (R3) — 100 scenarios · 300 steps per row

Each update resumes from saved state in a fresh process. TCR uses the same completion rule over three updates. Step metrics use all 300 scheduled updates per row.

| Checkpoint | Method | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---|---:|---:|---:|---:|---:|
| Reader E1 | Contextual K/V | 99% | 99.7% | 42.7% | 21.7% | 2 |
| Reader E1 | Reencode | 99% | 99.7% | 55.3% | 24.0% | 12 |
| Reader E1 | Bounded PiP | 100% | 100.0% | 36.7% | 19.3% | 135 |
| Writer E1 | Contextual K/V | 99% | 99.7% | 47.7% | 24.3% | 6 |
| Writer E1 | Reencode | 98% | 99.3% | 51.7% | 23.3% | 24 |
| Writer E1 | Bounded PiP | 100% | 100.0% | 35.0% | 19.0% | 152 |
| Joint E1 | Contextual K/V | 99% | 99.7% | 49.3% | 24.7% | 6 |
| Joint E1 | Reencode | 97% | 99.0% | 50.0% | 23.3% | 26 |
| Joint E1 | Bounded PiP | 100% | 100.0% | 34.7% | 19.0% | 153 |


## Train and evaluate Reader E1

Download the [training data](https://github.com/tungooxx/PlanCarry-Reproducibility/releases/tag/pipeline-v2) with authenticated GitHub CLI access. The [FC100 generator](dataset/fc100.py) uses the original tasks and update schedules included in this repository. No evaluation archive is required.

```bash
gh release download pipeline-v2 -D assets -p pipeline-data.zip
# From a writable checkout on two Kaggle T4 GPUs
python -m pip install -r requirements.txt
python pipeline.py
```

1. Build FC100 and verify the model inputs and scoring oracle separately. Inspect `work/fc/manifest.json`.
2. Train the S1 adapter on Qwen2.5-7B-Instruct using the default schedule.
3. Use that adapter to generate all 617 teacher targets and initialize the R3 student.
4. Train the first R3 epoch (78 optimizer steps) and verify the adapter and reader against the new checkpoint.
5. Evaluate all three methods on FC100, then score predictions. Inspect `work/lineage.json`, `work/scores.json` and `work/metrics.json`.

Use a new work directory for every run. To validate inputs on CPU without launching training, append `--check-only /path/to/tokenizer.json` and use a separate directory. Run `python -m unittest` for the checkpoint handoff and metric tests.

## Replay archived Reader E1 predictions on CPU

From the repository root with Python 3.11 and authenticated GitHub CLI access to the [Reader E1 release](https://github.com/tungooxx/PlanCarry-Reproducibility/releases/tag/reader-e1-v1), run

```bash
gh release download reader-e1-v1 -D assets -p 'FC100*.zip'
python reproduce.py replay --work replay
python verify.py
python -m unittest
python report.py
```

Replay writes 3,900 records to `replay/scores.json` including 900 recovery records. Each printed C10 tuple gives policy, available steps, Native passes, Semantic passes and false infeasibility reports. PLAN, REENCODE and BOUNDED follow the Reader E1 row order. Run `python fc_tables.py` to render the Reader, Writer and Joint tables from [per-scenario flags](results/fc100.csv). [Additional Reader diagnostics](RESULTS.md) use archived flags.

Run `python reader_audit.py` to reproduce [Reader KD E1 transitions, gold interventions and paired uncertainty](READER_AUDIT.md) from archived scenario summaries on CPU.

## Repository design

- [THUDM LongBench](https://github.com/THUDM/LongBench) inspired separating prediction artifacts from table generation.
- [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) inspired keeping sample-level records available for later audits.

The [Native evaluator](scoring/native.py) includes Google LLC code under the [Apache 2.0 license](scoring/LICENSE-native.txt).
