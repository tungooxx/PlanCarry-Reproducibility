# PlanCarry

Can a planning model keep revising a plan through ten updates within a 1,024-token budget? PlanCarry retains contextual keys and values across updates. We measure continuity first and report plan accuracy alongside it.

## FC100 · newly trained Reader E1

| Method | Trajectory completion (TCR) | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---:|---:|---:|---:|---:|
| PlanCarry (contextual K/V) | - | - | - | - | - |
| PlanCarry (Reencode ablation) | - | - | - | - | - |
| Bounded text-state PiP | - | - | - | - | - |

A dash means no result for this run. TCR requires outputs at all ten updates per scenario. Both accuracies count passes over all 1,000 scheduled updates, including blocked steps.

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

## Historical replay

[Archived results](RESULTS.md) and [protocol](PROTOCOL.md) refer to the archived run. The fresh pipeline regenerates the same FC100 benchmark and leaves the new results blank until evaluation.

## Replay archived predictions on CPU

From the repository root with Python 3.11 and authenticated GitHub CLI access to the [private release](https://github.com/tungooxx/PlanCarry-Reproducibility/releases/tag/reader-e1-v1), run

```bash
gh release download reader-e1-v1 -D assets -p 'FC100*.zip'
python reproduce.py replay --work replay
python verify.py
python -m unittest
python report.py
```

Replay writes 3,900 records to `replay/scores.json` including 900 recovery records. Each printed C10 tuple gives policy, available steps, Native passes, Semantic passes and false infeasibility reports. PLAN, REENCODE and BOUNDED follow the table order. The other diagnostics use archived flags.

## Repository design

- [THUDM LongBench](https://github.com/THUDM/LongBench) inspired separating prediction artifacts from table generation.
- [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) inspired keeping sample-level records available for later audits.

These are organizational references. The scripts here were written for PlanCarry.
