# Evaluation protocol

## Reader E1

Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28, NF4 double quantization, FP16, SDPA, greedy decoding. The run used transformers 4.57.1, accelerate 1.11.0, peft 0.18.0 and bitsandbytes 0.48.2.

| Released component | Expected SHA-256 from run manifest |
|---|---|
| Adapter | b7294140c069616aac8ef5d45618dd6414b0231b84af871a1a17dae6b43743cf |
| Reader | 851fe0ea6def34687fbc1e575e2c9bf4ac07b33f51c3775327e0ca383081d7c0 |

## Continuous revision

Each suite has 100 scenarios with 10 scheduled updates. FC100 has feasible targets throughout. Original100 includes 73 infeasible updates. Results are reported separately for each suite. The denominator for availability, Native and Semantic is 1,000 including blocked steps. Trajectory completion requires all ten steps per case and cannot be inferred from aggregate availability. A step is available when generation terminates with nonempty text. A budget failure or incomplete generation blocks subsequent steps for that method. A terminated INFEASIBLE response counts as available.

- [Native](scoring/native.py) applies the NaturalPlan validator to the parsed response.
- [Semantic](scoring/score_semantic.py) requires the specified response format and checks locations, travel, arrival, waiting, meeting duration and availability. On infeasible cases it accepts a normalized infeasibility verdict.
- For FC100, the replay counts an available response containing the string INFEASIBLE (case-insensitive) as a false infeasibility report.

KV retains selected contextual keys and values. Reencode recomputes the cache from retained token IDs at matching positions. Bounded PiP rebuilds the latest plan with observation history. PiP-P0 adds the original self-authored plan. Reserve 256 output tokens plus the new turn and newline within 1,024 positions.

## Matched D2

Exclude the one FC100 trajectory already reporting infeasibility at D1. Hold the other 99 histories fixed, vary closing time across the feasibility boundary and use three wordings per condition. INFEASIBLE is the positive prediction. Balanced accuracy averages specificity and sensitivity. Wordings share histories and are dependent observations. Ten pairs also change update direction. This diagnostic only tests closing-time changes.

The [paired records](results/paired.csv) cover Reader E1. Batched continuation after the first generated token can introduce numerical variation in later tokens.

## Checkpoint and reference comparisons

The 24-scenario comparison uses the same IDs as results/base_matched.csv. Qwen runs include contextual K/V, Reencode and Bounded PiP. Llama 3.1 8B Instruct runs include the first two methods. The three restart revisions form a separate trajectory from the ten continuous revisions. Each bit string in results/supplement.csv follows increasing revision depth. Qwen Reader, Writer and Joint E1 rows come from results/fc100.csv filtered by case ID.

The three FC100 references use the archived Qwen Reader E1 initial plans. Full History keeps the running transcript. PiP Original rebuilds its prompt from the first plan, latest plan and observation history. Both allow inputs beyond the 1,024-token planning budget. Self-Summary uses a separate summary generation capped at 160 tokens before rebuilding the active context. Its 97 summary-generation failures count as unavailable along with all subsequent blocked steps. These are protocol outcomes, not infrastructure failures.

For unchanged prefixes, the evaluation reused earlier outputs after matching initial plan token IDs and the public input through the corresponding update. Full History and PiP Original each reused 594 steps. Self-Summary reused 186 successful steps and 81 summary failures. The remaining 16 summary failures occurred on the new run. All scored rows use FC100 constraints. Blocked steps remain in the denominator.

The comparison script reconstructs tables from scored records. The training pipeline targets Qwen Reader E1. The additional checkpoints and reference runs are reported from archived evaluations. The 24-case subset overlaps FC100 and should not be counted as independent replication.
