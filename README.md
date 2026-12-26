# PlanCarry

Can a planning model keep revising a plan through ten updates within a 1,024-token budget? PlanCarry retains contextual keys and values across updates. We measure continuity first and report plan accuracy alongside it.

FC100 contains 100 distinct scenarios. The tables report completed E1 evaluations on the same cases. The training pipeline below reproduces the Reader configuration. Writer and Joint results come from archived runs.

## FC100 · Continuous revision (C10)

Each method receives ten updates per scenario under a 1,024-token budget. Trajectory completion rate (TCR) counts scenarios with an output at every update. Availability and both accuracy measures use all 1,000 scheduled steps, including blocked steps. All targets are feasible.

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

Reader E1 completed 99 trajectories with contextual K/V and 90 with the Reencode ablation. Reencode passed 32 more Native checks and two more Semantic checks. Completion measures continuity independently of plan validity.

## FC100 · Recovery (R3)

Each update resumes from saved state in a fresh process. TCR requires outputs at all three updates. Step metrics use all 300 scheduled updates per row.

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

## Reader E1 · Matched D2 feasibility

Each of 99 histories has a feasible and an infeasible variant under three wordings. A positive prediction means INFEASIBLE. Equal rates for contextual K/V give 50% balanced accuracy, so high completion alone does not establish prompt robustness.

| Method | False positives | True positives | Balanced accuracy |
|---|---:|---:|---:|
| Contextual K/V | 28/297 | 28/297 | 50.00% |
| Reencode | 110/297 | 121/297 | 51.85% |
| Bounded PiP | 261/297 | 283/297 | 53.70% |

[Scenario-level flags](results/fc100.csv) · [Additional Reader diagnostics](RESULTS.md) · [Protocol](PROTOCOL.md)

Run `python fc_tables.py` to regenerate these tables from the scored records.

## Train and evaluate in one command

Download the [training data](https://github.com/tungooxx/PlanCarry-Reproducibility/releases/tag/pipeline-v2) with authenticated GitHub CLI access. The [FC100 generator](dataset/fc100.py) uses the original tasks and update schedules included in this repository. No evaluation archive is required.

```bash
gh release download pipeline-v2 -D assets -p pipeline-data.zip
# From a writable checkout on two Kaggle T4 GPUs
python -m pip install -r requirements.txt
python pipeline.py
```

1. Build FC100 and verify the model inputs and scoring oracle separately. Inspect `work/fc/manifest.json`.
2. Train Qwen2.5-7B-Instruct through S1 epoch 6.
3. Use that adapter to generate all 617 teacher targets and initialize the R3 student.
4. Train the first R3 epoch (78 optimizer steps) and verify the adapter and reader against the new checkpoint.
5. Evaluate all three methods on FC100, then score predictions. Inspect `work/lineage.json`, `work/scores.json` and `work/metrics.json`.

Use a new work directory for every run. To validate inputs on CPU without launching training, append `--check-only /path/to/tokenizer.json` and use a separate directory. Run `python -m unittest` for the checkpoint handoff and metric tests.

## Replay archived predictions on CPU

From the repository root with Python 3.11 and authenticated GitHub CLI access to the [Reader E1 release](https://github.com/tungooxx/PlanCarry-Reproducibility/releases/tag/reader-e1-v1), run

```bash
gh release download reader-e1-v1 -D assets -p 'FC100*.zip'
python reproduce.py replay --work replay
python verify.py
python -m unittest
python report.py
```

Replay writes 3,900 records to `replay/scores.json` including 900 recovery records. Each printed C10 tuple gives policy, available steps, Native passes, Semantic passes and false infeasibility reports. PLAN, REENCODE and BOUNDED follow the Reader E1 row order. The other diagnostics use archived flags.

## Repository design

- [THUDM LongBench](https://github.com/THUDM/LongBench) inspired separating prediction artifacts from table generation.
- [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) inspired keeping sample-level records available for later audits.

These are organizational references. The scripts here were written for PlanCarry.
