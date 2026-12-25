# Evaluation protocol

## Reader E1

Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, NF4 double quantization, FP16, SDPA, greedy decoding. The run used transformers 4.57.1, accelerate 1.11.0, peft 0.18.0 and bitsandbytes 0.48.2.

| Private component | Expected SHA-256 from run manifest |
|---|---|
| Adapter | b7294140c069616aac8ef5d45618dd6414b0231b84af871a1a17dae6b43743cf |
| Reader | 851fe0ea6def34687fbc1e575e2c9bf4ac07b33f51c3775327e0ca383081d7c0 |

## Continuous revision

Each suite has 100 scenarios with 10 scheduled updates. FC100 has feasible targets throughout. Original100 includes 73 infeasible updates. Keep suites separate. The denominator for availability, Native and Semantic is 1,000 including blocked steps. Trajectory completion requires all ten steps per case and cannot be inferred from aggregate availability. Native and Semantic are distinct upstream scoring flags.

KV retains selected contextual keys and values. Reencode recomputes the cache from retained token IDs at matching positions. Bounded PiP rebuilds the latest plan with observation history. PiP-P0 adds the original self-authored plan. Reserve 256 output tokens plus the new turn and newline within 1,024 positions.

## Matched D2

Exclude the one FC100 trajectory already reporting infeasibility at D1. Hold the other 99 histories fixed, vary closing time across the feasibility boundary and use three wordings per condition. INFEASIBLE is the positive prediction. Balanced accuracy averages specificity and sensitivity. Wordings share histories and are dependent observations. Ten pairs also change update direction. This diagnostic only tests closing-time changes.

Counts come from the Reader E1 three-P0 audit and earlier matched evaluations. New generations used batched continuation after the first token. Numerical variation may affect later tokens. No hard-reset or other checkpoint results are included.
