# Artifact guide

## Replaying the analysis

Run `python verify.py` from the root. The per-case exports omit raw prompts and free-form model responses.

- [trajectories.csv](results/trajectories.csv) contains one row per suite, scenario and method. Read each ten-character column left to right from D1 through D10. A zero in available covers both the first failure and later blocked steps. Read these columns as strings to preserve leading zeros. The two suites share identifiers but have different update schedules.
- [paired.csv](results/paired.csv) records whether each prediction included INFEASIBLE. Within and outside refer to the feasible and infeasible sides of the closing-time boundary. Each case contributes three paired rows per method. Wording 0 is the full event, 1 the shorter version and 2 the reordered instruction.
- FC100 uses the disjoint FC24 and FC76 Reader E1 score exports. Original100 uses the continuous Reader rows from the E1 evaluation. PiP-P0 uses shared D1 predictions and the three-P0 rollout, including reused D2 predictions. The paired diagnostic also resolves cached predictions from the preceding D2 run. No missing prediction is credited as a success.

## Source snapshots

The two runtime folders contain the Python payloads extracted from the corresponding Qwen Reader E1 evaluation notebooks. Keep each folder intact. Both launchers retain the upstream name run_ext76.py even for the 24-case shard. They expect a Kaggle environment with two T4 devices and the versions in PROTOCOL.md. The original bootstrap downloads the pinned base model before starting the workers.

For a staged private run, each shard directory requires its own public.json plus params.json, reader.pt, checkpoints/epoch1/STAGE2.json and the adapter configuration and weights under checkpoints/epoch1/stage2/. Run python run_ext76.py inside that directory. Keep scoring labels outside the generation environment. Check DONE.json and LEDGER.json before analyzing the raw files in run/. This staged procedure has not been GPU-tested from the repository.

The diagnostics folder contains the three-P0 worker body. The experiment builder appended it to the original model initialization code. It depends on that bootstrap and inputs.json. It is a source excerpt.

The scoring directory preserves the semantic and native evaluators. Google LLC's native scorer carries its original Apache 2.0 notice. LICENSE-native.txt applies to that component.

The stage1 six-epoch trainer matches the archived training output byte for byte. Its input package manifest SHA-256 is 6f68bfbaac59c74df5ad2003f21d56a8b98156239ce38db14ee369306db44a0e. The private package supplies pilot, direct_runtime, schedule_stage1 and encoded data. The KD folder is a related multi-backbone training snapshot. Its lineage to the exact Reader E1 weights has not been established.

## Remaining dependencies

No private model weights, training rows, generation inputs, oracle schedules or authentication material are distributed here. The source snapshots document the implementation. Independent training, fresh inference and rescoring raw model responses require additional artifacts. The included checks validate the exported flags and reference tables only.
