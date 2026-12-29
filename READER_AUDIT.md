# Reader KD E1 evidence and scope

Run `python reader_audit.py` from the repository root with Python 3.11. No model or dataset download is required for this aggregation. The checkpoint hashes and evaluator are in [PROTOCOL.md](PROTOCOL.md). For independent rescoring of the archived free runs follow the README release instructions.

## Historical FC100

The 24 scenarios used for checkpoint comparisons are included once in FC100. The other 76 are reported separately to expose sensitivity to that subset. Multiple looks at FC100 make these comparisons exploratory. Each bootstrap draw resamples entire scenarios with replacement, keeping the two policies and all ten updates together. Intervals use 10,000 draws and seed 1226. They omit training seed variability and multiplicity corrections.

| Outcome | Contextual K/V | Reencode | Difference in percentage points (95% interval) |
|---|---:|---:|---:|
| Ten available responses | 99/100 | 90/100 | +9 [4, 15] |
| Semantic, free run | 99/1000 | 101/1000 | −0.2 [−2.2, 1.9] |
| Semantic, gold initialization | 135/1000 | 183/1000 | −4.8 [−7.1, −2.7] |
| Semantic, gold previous plan | 479/1000 | 507/1000 | −2.8 [−5.7, 0.1] |
| Gold previous plan at D2 | 48/100 | 64/100 | −16 [−26, −6] |

The D2 difference is zero on the 24 and −16/76 on the remaining scenarios. Gold initialization supplies the initial plans. Gold previous supplies the correct preceding plan at each revision. The latter intervention changes the input distribution and removes accumulated plan errors. The gain cannot identify a unique cause such as forgetting or reader failure.

[Transition records](results/reader_transitions.csv) use the numeric NaturalPlan example suffix as the case key. Each character corresponds to D1 through D10. Gold columns are semantic pass bits derived from archived interventions. These summaries support aggregation only. Independent validation of gold outputs requires the underlying generations. For transitions, start with the pre-D1 plan and evaluate the previous output against both old and updated constraints. Count blocked steps as failures.

| Previous plan | Code | K/V semantic passes | Reencode semantic passes |
|---|---|---:|---:|
| Valid before and after update | P | 49/70 | 50/67 |
| Valid before, invalid after | V | 29/60 | 37/68 |
| Already invalid or missing | R | 21/870 | 14/865 |

Each policy induces its own denominators. R includes prolonged failures and differs from a controlled one-step corruption test. Across 965 updates available to both, mean input positions were 594.87 and 594.16, mean peak positions 665.79 and 664.07, maximum 809 for each. The CSV stores the count, sums and peak maximum on that intersection. This comparison excludes blocked calls and cannot establish end-to-end latency savings.

## Text controls

[Historical scores](RESULTS.md) separate FC100 from Original100. At 1,024 positions, Bounded PiP rebuilds the latest plan and observation history. PiP-P0 also carries the initial plan. Their FC100 availability is 67.3% and 39.2%, semantic accuracy 6.7% and 6.2%. Observation growth can exhaust the admission budget. Neither isolates the effect of contextualization. Reencode is the internal control for retaining token IDs and logical positions while rebuilding the cache. A text policy using an independently optimized rolling summary with identical admission rules remains a distinct comparison. The evidence supports continuity under these policies and leaves broader text-policy superiority open.

## Relationship to prior work

- [KVzip](https://arxiv.org/abs/2505.23416) already compresses reusable KV states through context reconstruction. [Penelope](https://arxiv.org/abs/2611.00391) studies suffix reuse and recomputation in agent serving. Cache retention alone is established.
- [Plans Fade Fast](https://arxiv.org/abs/2606.22953) investigates dependence on prior plan exchanges through paired replay. Here the controlled comparison retains selected plan tokens and positions while changing how cache values and keys are obtained. Free trajectories may diverge after the first changed output.
- [dwDPO](https://aclanthology.org/2026.emnlp-main.2406/) concentrates preference supervision around a divergence step. [Critical-Branch Preference Optimization](https://arxiv.org/abs/2612.01649) studies early branching decisions in recommendation. These precedents limit any generic priority claim for divergence supervision. The historical KD E1 results above use no new paired objective.

The empirical contribution is a test of how plan-state representation affects the ability to continue and satisfy changing constraints under a fixed budget. The two outcomes diverge. Evidence of a representation effect does not establish successful recovery of hidden information or a general advantage in plan quality.
