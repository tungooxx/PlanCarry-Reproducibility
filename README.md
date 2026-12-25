# PlanCarry

Can a planning model keep revising a plan through ten updates within a 1,024-token budget? PlanCarry retains contextual keys and values across updates. We measure continuity first and report plan accuracy alongside it.

## FC100 · Reader E1

| Method | Trajectory completion (TCR) | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |
|---|---:|---:|---:|---:|---:|
| PlanCarry (contextual K/V) | **99%** | 99.2% | 34.4% | 9.9% | 13 |
| PlanCarry (Reencode ablation) | 90% | 96.5% | **37.6%** | **10.1%** | 29 |
| Bounded text-state PiP | 0% | 67.3% | 15.7% | 6.7% | 328 |

TCR counts scenarios with outputs at all ten updates out of 100. Both accuracy columns count passes under the respective scorer divided by all 1,000 scheduled updates, including blocked steps. Every target here is feasible. An available output can still be invalid.

Contextual K/V completed nine more trajectories than Reencode. Reencode passed 32 more Native checks and two more Semantic checks. On the separate matched D2 feasibility test, contextual K/V scored 50% balanced accuracy. The completion advantage alone does not establish robustness to prompt wording.

[Protocol](PROTOCOL.md) · [All tables and diagnostics](RESULTS.md) · [Per-trajectory flags](results/trajectories.csv) · [Checkpoint provenance](ARTIFACTS.md)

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

## Rebuild and evaluate

Download the remaining assets before moving the repository and assets to a writable dual-T4 Kaggle workspace. Use a fresh work directory and keep Python assertions enabled.

```bash
gh release download reader-e1-v1 -D assets --skip-existing
python reproduce.py prepare
# With the pinned Qwen tokenizer, regenerate and verify the input bytes
python dataset/generate.py work/fc/model /path/to/tokenizer.json
# GPU stages, each with its archived inputs
python reproduce.py s1
python reproduce.py kd
python reproduce.py fc100
python reproduce.py score
```

See [environment and stage boundaries](ARTIFACTS.md) before running. To evaluate the released checkpoint directly, skip s1 and kd.

## Repository design

- [THUDM LongBench](https://github.com/THUDM/LongBench) inspired separating prediction artifacts from table generation.
- [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) inspired keeping sample-level records available for later audits.

These are organizational references. The scripts here were written for PlanCarry.
