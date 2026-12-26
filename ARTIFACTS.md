# Fresh training inputs

Use pipeline.py with pipeline-data.zip from pipeline-v2. The package contains encoded train and validation data for both stages, S1 data statistics, the KD schedule and state probes. It contains no trained parameters or teacher predictions. Its digest is pinned in pipeline-data.sha256. The pipeline starts at S1 training from prepared examples.

## FC100 construction

[Source data](dataset/source.json) contains the original NaturalPlan meeting tasks, initial facts, pre-repair field changes and prompt templates. The cohort and device fields preserve the metadata used by the archived evaluator. All 100 tasks form one benchmark. Neither the repaired states nor their answers are supplied to the generator.

The generator reconstructs the original trajectory before repair. It reverses the initial opening shift in six cases. For each of 73 infeasible scored updates, it selects a feasible intermediate value and adjusts the following delta to recover the original next state. The ranking prefers small changes, preserves directions where possible and breaks ties deterministically. All 927 originally feasible scored states are retained. The initial event and subsequent changes are rendered from consecutive states.

The [generator](dataset/fc100.py) ranks candidate repairs by update magnitude, direction and distance from the original state. The prompts keep the original INFEASIBLE option. [Source digests](dataset/provenance.json) identify the archived inputs. The generator verifies canonical SHA-256 digests for both the public token IDs and the separate oracle before training. Only public.json is copied to the evaluator.

## Training handoff

fresh_kd.py sets the parent from the newly trained S1 checkpoint and limits the student loop to epoch one. The original batch schedule remains intact. Teacher preparation and training use the same code and parent. The evaluator checks the new adapter, reader, parent and manifest against the exported run metadata. The archived reproduce.py commands remain separate.

## Historical Reader E1 lineage


The evaluation notebook plancarry_r3_p0_e123_audit names [dominhtung1/plancarry-s2-kd-v2-r3](https://www.kaggle.com/code/dominhtung1/plancarry-s2-kd-v2-r3) (153161131) as its source. The R3 epoch 1 adapter and reader match the evaluation copies byte for byte. [Protocol](PROTOCOL.md) lists both digests.

| Release archive | Role |
|---|---|
| plancarry-stage1-public-data-20261208.zip | Stage 1 payload for the [six-epoch trainer](https://www.kaggle.com/code/lordchucky/plancarry-s1-six-epoch-dual-t4-v1) |
| plancarry-v2r3-s1e6-input.zip | Frozen S1 E6 parent and R3 training inputs |
| plancarry-v1-kd-verify-input.zip | Encoded examples and 617 cached KD targets |
| reader-e1.zip | Evaluation adapter, reader and metadata |
| FC100.zip | Frozen events, model inputs and separate scoring oracle |
| FC100-predictions.zip | Archived predictions for CPU replay |

[Archive digests](assets.json) are checked before extraction. Preparation checks [KD source hashes](training/kd/source_hashes.json), the training schedule, parent, targets and epoch 1 metadata (step 78). The original train_s2.py SHA-256 is 751be45506ca2a4dffe3ef2554c87bdd85bc2d6356ecea566c802b054abbd6be. The S1 E6 adapter SHA-256 is 48f53237f4e1cc6b5a4aeb186b9127f5c2d35a8b73ebeeda10f7030466f7e045.

## Environment and historical replay

Use the Kaggle CUDA environment with PyTorch 2.11.0+cu130 and install requirements.txt. Model acquisition needs access to Qwen/Qwen2.5-7B-Instruct at revision a09a35458c702b33eeacc393d103063234e8bc28. Use tokenizer.json from that revision. The generator rebuilds public.json from the fixed event schedule and verifies its exact digest. The evaluator reads a verified copy. The pipeline checks the oracle during dataset preparation and uses it for scoring. Model inference reads only the public task inputs.

In reproduce.py, Stage 1 trains from the packaged data. KD uses the archived S1 E6 weights and cached teacher outputs. FC100 uses the released Reader E1. These commands replay each stage independently. Fresh weights are never substituted automatically because the downstream manifests pin their inputs. Retraining may produce numerical differences. Use `pipeline.py` to regenerate teacher targets from the newly trained adapter and evaluate the resulting Reader on the fixed FC100 benchmark.
