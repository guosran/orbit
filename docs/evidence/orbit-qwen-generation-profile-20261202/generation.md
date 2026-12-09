# Complete Qwen generation evidence plots

Each N-output request uses128 original input tokens, one prefill and N-1 decode calls.

Formal timings exclude probes and capture callbacks. Workers remain individually identified; a passed worker in an incomplete campaign does not establish a completed campaign.

| Label | Round | Mode | Status | Formal timing admission |
|---|---:|---|---|---|
| Joint BF16 | 1 | cpu | passed | admitted |
| Joint BF16 | 1 | npu | passed | admitted |
| Joint BF16 | 2 | npu | passed | admitted |
| Joint BF16 | 2 | cpu | passed | admitted |

| Label / mode | Output tokens | Calls | Total median ms | TTFT median ms | Decode median ms |
|---|---:|---:|---:|---:|---:|
| Joint BF16 / cpu | 128 | 6 | 18699.482 | 839.618 | 17795.975 |
| Joint BF16 / cpu | 256 | 6 | 36317.158 | 828.512 | 35304.515 |
| Joint BF16 / npu | 128 | 6 | 41621.018 | 564.032 | 41047.784 |
| Joint BF16 / npu | 256 | 6 | 83257.421 | 558.359 | 82699.101 |

Component medians need not sum to the total median. The stacked plot uses arithmetic means, which do add.

| Paired label / round | Outputs | CPU median ms | NPU median ms | CPU / NPU |
|---|---:|---:|---:|---:|
| Joint BF16 / 1 | 128 | 18854.263 | 41596.643 | 0.453 |
| Joint BF16 / 1 | 256 | 36543.709 | 83170.021 | 0.439 |
| Joint BF16 / 2 | 128 | 18370.906 | 41632.623 | 0.441 |
| Joint BF16 / 2 | 256 | 35848.792 | 83332.458 | 0.430 |

- Joint BF16: long256-plus-all-four-short; status=passed; diagnostic timings excluded.
  Numerical indicators: {"KV_full": {"admission_scopes": [], "all_reported_pass": true, "checks": 20736, "max_abs": 0.5234375, "max_per_value_violations": 0, "max_relative_l2": 0.029142331331968307, "rejected_entries": [], "relative_l2_diagnostic_rejections": 0}, "KV_new_or_initial": {"admission_scopes": ["finite + original per-value bound; new-row relativeL2 diagnostic only"], "all_reported_pass": true, "checks": 20736, "max_abs": 0.5234375, "max_per_value_violations": 0, "max_relative_l2": 0.07910722494125366, "rejected_entries": [], "relative_l2_diagnostic_rejections": 11}, "all_reported_gates_pass": true, "failed_steps": [], "gates": 5, "max_KV_abs": 0.5234375, "max_KV_per_value_violations": 0, "max_KV_relative_l2": 0.07910722494125366, "max_logit_abs": 0.625, "max_logit_relative_l2": 0.04084997996687889, "policy": {"adjustment_after_candidate_results": true, "frozen_before_any_candidate": false, "kv_atol": 1.0, "kv_relative_l2_max": 0.05, "kv_rtol": 0.1, "logit_max_abs": 1.0, "logit_relative_l2_max": 0.05}}
  Recorded policy scope: full-returned-KV-per-step-v2.
  Recorded scope decision: Post-result scope correction: original policy reduces relativeL2 over each full returned layer/kind KV tensor; v1 additionally gated each new row. Preserve v1 rejections. New-row finite/per-value bounds remain mandatory; new-row relativeL2 is diagnostic. Fresh full256 qualification required.

- v1 standard252 rejection: short-probe-only; status=numerical-rejection; diagnostic timings excluded.
  Numerical indicators: {"KV_full": {"admission_scopes": [], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.02927609533071518, "rejected_entries": [], "relative_l2_diagnostic_rejections": 0}, "KV_new_or_initial": {"admission_scopes": [], "all_reported_pass": false, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.05934750661253929, "rejected_entries": [{"max_abs": 0.1153564453125, "per_value_violations": 0, "relative_l2": 0.05106048285961151, "step": 3, "value": "L22.values"}, {"max_abs": 0.099609375, "per_value_violations": 0, "relative_l2": 0.053004924207925797, "step": 3, "value": "L23.values"}, {"max_abs": 0.181640625, "per_value_violations": 0, "relative_l2": 0.05934750661253929, "step": 7, "value": "L23.values"}, {"max_abs": 0.12890625, "per_value_violations": 0, "relative_l2": 0.05120312422513962, "step": 7, "value": "L24.values"}, {"max_abs": 0.11328125, "per_value_violations": 0, "relative_l2": 0.052610594779253006, "step": 7, "value": "L26.values"}], "relative_l2_diagnostic_rejections": 0}, "all_reported_gates_pass": false, "failed_steps": [{"gate": "short-community_garden", "step": 3}, {"gate": "short-community_garden", "step": 7}], "gates": 4, "max_KV_abs": 0.5, "max_KV_per_value_violations": 0, "max_KV_relative_l2": 0.05934750661253929, "max_logit_abs": 0.677734375, "max_logit_relative_l2": 0.033075783401727676, "policy": {"adjustment_after_candidate_results": true, "frozen_before_any_candidate": false, "kv_atol": 1.0, "kv_relative_l2_max": 0.05, "kv_rtol": 0.1, "logit_max_abs": 1.0, "logit_relative_l2_max": 0.05}}

- v1 composed180 rejection: short-probe-only; status=numerical-rejection; diagnostic timings excluded.
  Numerical indicators: {"KV_full": {"admission_scopes": [], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.029142331331968307, "rejected_entries": [], "relative_l2_diagnostic_rejections": 0}, "KV_new_or_initial": {"admission_scopes": [], "all_reported_pass": false, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.05580569803714752, "rejected_entries": [{"max_abs": 0.10546875, "per_value_violations": 0, "relative_l2": 0.05580569803714752, "step": 3, "value": "L26.values"}, {"max_abs": 0.119140625, "per_value_violations": 0, "relative_l2": 0.05194021016359329, "step": 3, "value": "L22.values"}], "relative_l2_diagnostic_rejections": 0}, "all_reported_gates_pass": false, "failed_steps": [{"gate": "short-community_garden", "step": 3}, {"gate": "short-mountain_pollinator_survey", "step": 3}], "gates": 4, "max_KV_abs": 0.5, "max_KV_per_value_violations": 0, "max_KV_relative_l2": 0.05580569803714752, "max_logit_abs": 0.375, "max_logit_relative_l2": 0.027406206354498863, "policy": {"adjustment_after_candidate_results": true, "frozen_before_any_candidate": false, "kv_atol": 1.0, "kv_relative_l2_max": 0.05, "kv_rtol": 0.1, "logit_max_abs": 1.0, "logit_relative_l2_max": 0.05}}

- v2 standard252 probe: short-probe-only; status=passed; diagnostic timings excluded.
  Numerical indicators: {"KV_full": {"admission_scopes": [], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.02927609533071518, "rejected_entries": [], "relative_l2_diagnostic_rejections": 0}, "KV_new_or_initial": {"admission_scopes": ["finite + original per-value bound; new-row relativeL2 diagnostic only"], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.05934750661253929, "rejected_entries": [], "relative_l2_diagnostic_rejections": 5}, "all_reported_gates_pass": true, "failed_steps": [], "gates": 4, "max_KV_abs": 0.5, "max_KV_per_value_violations": 0, "max_KV_relative_l2": 0.05934750661253929, "max_logit_abs": 0.677734375, "max_logit_relative_l2": 0.033075783401727676, "policy": {"adjustment_after_candidate_results": true, "frozen_before_any_candidate": false, "kv_atol": 1.0, "kv_relative_l2_max": 0.05, "kv_rtol": 0.1, "logit_max_abs": 1.0, "logit_relative_l2_max": 0.05}}
  Recorded policy scope: full-returned-KV-per-step-v2.
  Recorded scope decision: Post-result scope correction: original policy reduces relativeL2 over each full returned layer/kind KV tensor; v1 additionally gated each new row. Preserve v1 rejections. New-row finite/per-value bounds remain mandatory; new-row relativeL2 is diagnostic. Fresh full256 qualification required.

- v2 composed180 probe: short-probe-only; status=passed; diagnostic timings excluded.
  Numerical indicators: {"KV_full": {"admission_scopes": [], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.029142331331968307, "rejected_entries": [], "relative_l2_diagnostic_rejections": 0}, "KV_new_or_initial": {"admission_scopes": ["finite + original per-value bound; new-row relativeL2 diagnostic only"], "all_reported_pass": true, "checks": 2304, "max_abs": 0.5, "max_per_value_violations": 0, "max_relative_l2": 0.05580569803714752, "rejected_entries": [], "relative_l2_diagnostic_rejections": 2}, "all_reported_gates_pass": true, "failed_steps": [], "gates": 4, "max_KV_abs": 0.5, "max_KV_per_value_violations": 0, "max_KV_relative_l2": 0.05580569803714752, "max_logit_abs": 0.375, "max_logit_relative_l2": 0.027406206354498863, "policy": {"adjustment_after_candidate_results": true, "frozen_before_any_candidate": false, "kv_atol": 1.0, "kv_relative_l2_max": 0.05, "kv_rtol": 0.1, "logit_max_abs": 1.0, "logit_relative_l2_max": 0.05}}
  Recorded policy scope: full-returned-KV-per-step-v2.
  Recorded scope decision: Post-result scope correction: original policy reduces relativeL2 over each full returned layer/kind KV tensor; v1 additionally gated each new row. Preserve v1 rejections. New-row finite/per-value bounds remain mandatory; new-row relativeL2 is diagnostic. Fresh full256 qualification required.

| Worker | Round | Incremental measured weight preparation ms |
|---|---:|---:|
| Joint BF16 / npu | 1 | 27913.796 |
| Joint BF16 / npu | 2 | 10217.794 |

One-time weight storage preparation uses the explicit nonoverlap declaration and exactly `resident_initialization_ns + storage_migration_ns`. Other `right_preparation_ns` is excluded from this selected storage scope; no recurring versus one-time claim is made for that separate counter. Worker variation is retained as separate reuse curves. Model loading and other setup/qualification costs are outside this scope; these analytic reuse curves are not complete cold-start latency.

| NPU label / outputs | Decode steps | Device wait ms | Input ms | Output ms | Left pack ms | Other CPU/framework/dispatch ms | Actual step ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint BF16 / 128 | 762 | 270.192 | 2.811 | 2.553 | 5.707 | 41.875 | 323.138 |
| Joint BF16 / 256 | 1530 | 270.575 | 2.848 | 2.580 | 5.794 | 42.310 | 324.107 |

Per-step profiles sum sequential native/composed submit-wait, input upload, output download and left packing counters; the residual is measured actual step wall minus that sum. Inclusive FFN event timings and activation counters are never added. Device wait includes configuration/DMA; residual includes other CPU computation/framework/dispatch and uninstrumented preparation. Neither denotes pure compute.

| Own-greedy label | Outputs | Paired repeats | First differing index (zero-based) | Differing positions |
|---|---:|---:|---|---|
| Joint BF16 | 128 | 6 | [4] | [121] / 128 |
| Joint BF16 | 256 | 6 | [4] | [247] / 256 |

Complete cold-start cost is unavailable unless an explicit measured total field was selected. Recorded partial initialization fields are preserved in JSON and are never silently added.

Token divergence is retained as a separate own-greedy observation. Numerical qualification compares logits and KV on the same CPU-token teacher-forced context.

