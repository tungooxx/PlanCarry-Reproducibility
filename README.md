# PlanCarry

How long can a language model revise a plan under a 1,024-token budget, and does the plan remain valid?

[Reference tables](RESULTS.md) · [Evaluation protocol](PROTOCOL.md) · [Source counts](results/)

## Reproduce the tables

Python 3.10+ and the standard library are sufficient. Run these commands at the repository root.

```sh
python -m unittest -v
python report.py > reproduced.md
git diff --no-index RESULTS.md reproduced.md
```

An empty diff means the published counts produce the same tables. The CSVs transcribe the project’s Reader E1 audit. This snapshot supports aggregate verification only. The original training and inference programs, scenario inputs, raw predictions, validity scorer and model weights are absent. Independent model reproduction remains pending.

## Check scored trajectories

With access to the private Reader E1 score exports, place both disjoint shards under private/ and run the command below.

```sh
python aggregate.py private/fc24/scores.json private/fc76/scores.json
```

Each input is a JSON array. Each C10 record carries case, policy, phase (C), j (1–10), status, native, semantic and false_infeasible. Include blocked rows with zero flags. Output columns are policy, successful calls, Native, Semantic and false infeasible counts. Compare PLAN, REENCODE and BOUNDED with KV, Reencode and PiP in the FC100 table. PiP-P0 comes from a separate diagnostic. See test_metrics.py for a synthetic example.

## Reading the results

KV returned outputs on 992 of 1,000 FC100 steps. Only 99 passed Semantic. On the matched feasibility diagnostic its balanced accuracy was 50%. A method that always proposes a plan also scores 50% there.

## Repository design

- [THUDM LongBench](https://github.com/THUDM/LongBench) inspired separating prediction artifacts from table generation.
- [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) inspired keeping sample-level records available for later audits.

These are organizational references. The scripts here were written for PlanCarry.
