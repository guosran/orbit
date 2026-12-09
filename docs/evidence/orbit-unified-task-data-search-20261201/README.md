# Complete FFN inherited-baseline diagnostic

This is a measured 36-plan native Task/data neighborhood around the prior STREAM start. It is **not a zero-start optimization result** or a general graph optimality proof. Every plotted value is a complete-plan callback result; the separate independent audit checked all 144 full output captures and both numerical oracles.

![Four conditional layout domains](diagnostic-layout-heatmaps.png)

![Measured campaign stage costs](diagnostic-stage-breakdown.png)

Baseline objective: 1530.5860 ms; best in 36: 1206.9035 ms (1.268x). Objective is once host packing plus 64 preuploaded complete host:sequence calls; upload/download are excluded. Task settings of the best measured plan equal the inherited start, so this experiment does not demonstrate a Task-rewrite performance improvement.

Input case: `/home/shiran/project/orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v12/payload/orbit-stream-swiglu-large-inputs-v1/small-normal-20261130`; 3 warmup and 20 timed calls per plan. This figure covers one input case, not multi-profile qualification.

[Complete compact results](diagnostic-results.json) · [CSV](diagnostic-results.csv). SVG and PDF versions of both figures are provided beside the PNGs.
