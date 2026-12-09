# Complete Mixer 224 joint search: no reproduced speedup

192 轮完整搜索已完成；搜索中的 0.56% 收益未在独立复测中复现，原始 CPU 仍是已验证的性能基线。

The frozen 192-evaluation search completed, but its tentative 0.56% lower search
price did **not** repeat in independent validation. The original CPU graph is
the validated performance baseline. The selected joint plan remains preserved
as the search incumbent; no validation result was written back into its price.

## Complete source and numerical scope

This is the complete MLP-Mixer B16-224 explicit-LayerNorm ONNX: 399 original
operations, 49 MatMuls, 12 blocks and all 1000 classifier logits. Every operation
executes. Each source MatMul independently chooses CPU or native HIGH direct
BF16 kernels with actual tiling/output replicas, and row/column-major B storage.
The other 350 operations remain CPU. This is a heterogeneous complete-model
backend, not an all-NPU model or a sum of separately priced layers.

The source is F32 with deterministic random weights, not a pretrained accuracy
benchmark. Native F32 MatMul uses four direct BF16 products and F32 recombination;
it is approximate F32. Admission requires every logit to pass the preregistered
atol=rtol=1e-4 and relative L2 <= .03 gates against both independent Torch and
unoptimized ONNX Runtime references, on seeds 20261202/03/04. Top-1/top-5 are also
recorded. The shared native implementation was separately qualified with real
device execution and positive compiled BF16-to-F32 MAC evidence.

The independent final audit recomputed all 63 retained complete outputs against
both references, reread original ONNX node ordinals/kinds/names, checked every
placement trace, and verified the 34 original Python files against their frozen
snapshots. All numerical gates, top-1 and top-5 sets passed. There are 21 complete
calls per final plan: three fresh runs, each with 1 warmup, 3 full-seed gates and
3 timed calls of its designated seed. This establishes 63×399 source operations
and 63×1000 retained output values. The all-native-MatMul control has 4116 model
submits; the selected one-MatMul plan has 84. Tiny qualification submits are
separate from those model counts. These are checks of retained arrays and
receipts, not independent hardware attestation.

## Frozen independent timings

Each number below is a measured complete input-to-output call, including CPU
auxiliary arithmetic, input/layout packing, native transfers/submits/waits,
context eviction/recreation and output materialization. Construction, cold
compilation in warmup, references and diagnostic serialization are outside
the repeated-call clock. Real once-only weight preparation is charged
separately. All three plans use the same one-live-native-geometry policy with
deferred final diagnostic serialization and actual drain/context work retained.

| Frozen plan | Seed 20261202 median ms | Seed 20261203 median ms | Seed 20261204 median ms | Median of seed medians ms | Median once preparation ms | Once +20×median ms |
|---|---:|---:|---:|---:|---:|---:|
| Original CPU0, original row-major |225.527990|225.537090|226.291731|225.537090|0|4510.741800|
| Fixed all 49 native-MatMul control |1151.161821|1099.869077|1121.281732|1121.281732|146.945342|22572.579982|
| Selected joint plan, one native MatMul |237.810377|227.008480|238.089811|237.810377|11.185768|4767.393308|

The selected plan places only `block1.channel.fc1.matmul` on native hardware,
with tiles 32/64/32, output replicas 4×8 and column-major B; the other 48 MatMuls
remain original CPU/row-major. Its independent full-call median is 5.44% slower
and its 20-invocation objective is 5.69% higher than CPU0. The search sample had
224.721956 ms median plus 8.619415 ms preparation, objective 4503.058535 ms, compared
with CPU0's search objective 4528.221140 ms. That small search advantage is not
reproducible evidence of speedup. It is not reported as a validated gain.

The all 49 native control uses the separately qualified 16/32/32, 4×4, column-major
configuration. It is an independent fixed control, not a search seed or a
previously priced candidate. Its approximately 5×higher objective demonstrates
why native placement alone is not a performance result.

The first validation launch failed during Torch import, before device use,
because an added external PYTHONPATH exposed an older `typing_extensions`.
Its separate failed `frozen-final-validation-v1` receipt is preserved. The
successful v 2 uses the normal virtual-environment module path, matching the
provider; no frozen backend source was changed. Final controls took 58.070612 s,
outside the 192 evaluation budget.

## Search domain, exposure and wall accounting

The zero plan was the original CPU graph and original row-major storage. The
98 dimensions comprise two decisions for each of 49 source scopes. Each Task
decision contains CPU plus 16 unpriced native proposals from the source/resource
grammar; data chooses row/column-major storage. The prefix is bounded and
excludes fusion, arbitrary placement, other core-row counts and device weight
retention across calls. No previous winner or prices seeded the domain.

The search completed 192 unique full-plan callbacks: 162 admitted and 30 unknown,
with no price for an unknown. It returned `FEASIBLE`, reason “Evaluation quota
reached; unexamined compatible assignments remain.” It did not prove finite
domain exhaustion or global optimality. The actual solve trace contains 64 scope
block preferences: all 49 source scopes appear, each once or twice. These are
soft preferences, not hard neighborhoods or proof every requested change was
executed. Every scope also appears as a native placement in at least one
callback; callbacks with unknown outcomes may stop before full output.

| Disjoint whole-search phase | Seconds |
|---|---:|
| Callback protocol, including worker and dependency verification |6211.549972|
| CP-SAT solving |8.345206|
| Model construction |0.015090|
| Prediction |0|
| Other measured search overhead |0.012329|
| **Actual total wall** |**6219.922597**|

Actual wall is 103.665377 minutes. Two coordination pauses remain in that total.
Only their confirmed idle subsets, 576.456865 s and 804.169390 s, are separately
identified: 1380.626255 s combined. Exact child exits were observation-bounded;
the entire 1542.044701 s pause span is not subtracted as if it were idle. Both
pauses stopped only the verified scheduler, allowed active owners to finish and
drain normally, and resumed the same frozen CLI/config/192 budget.

Within callback protocol, dependency verification took 774.741613 s and the
worker-process span 5436.652123 s; the latter includes the confirmed coordination
waiting. Worker-reported stages include 276.517197 s of additional source-binding
checks and 3482.232786 s of complete-model evaluation/setup. Runtime counters
record 641.854726 s of successful model compilations and 275.109007 s of successful
tiny-qualification compilations. These are nested observations, not disjoint
phases to add to the table. Failed compile time and cache-validation time were
not separately instrumented. The frozen hot path also rehashes four small
implementation files on each raw product; that real provider overhead stays
inside full-model clocks.

Thus callback evaluation and binding/compilation dominate this campaign;
CP-SAT solving consumed only 8.35 s. The scope and failure ledgers expose useful
efficiency work without converting unknown outcomes into fabricated costs.

## Exact unknown groups and evidence limits

All three keys below use source M 196, N 3072, K 768, padded M 224, N 3072, K 768 and
tiles 8/16/8. They are exact source/compiler-input groups, not domain-wide
infeasibility classes. The complete configs and their source-engine hashes are
retained in the linked failure ledger.

| Key prefix | Replicas / B layout | Attempts (repeats) | Child worker seconds, all attempts | Child worker seconds, repeats only |
|---|---|---:|---:|---:|
|`b81c8053259d`|4×1 / column-major|16(15)|247.852468|241.029414|
|`d11f043de2f1`|4×2 / column-major|13(12)|225.586358|200.987482|
|`45d65be1cb88`|4×2 / row-major|1(0)|7.050871|0|

The 27 repeated attempts occupy 442.016897 s of child-reported worker stages.
These stages also include binding, qualification and any other partial model
work; they are **not** a separately measured 442 s of failed compilation, nor a
guaranteed amount recoverable by a cache. Protocol callback totals for the
three groups are 329.794466 s, 932.566950 s and 12.054823 s respectively; the second
includes 576.456865 s of confirmed coordination waiting. The failure ledger
retains both nested boundaries and individual attempts.

For the two column-major keys, later retries open the same log with truncation
then fail because the failed output directory already exists. Their original
lowering stdout was overwritten before the observer began and cannot be
recovered from retained logs. Surviving `input.mlir`, core objects and static
descriptor-risk evidence do not justify inventing the original error. Repeated
`FileExistsError` is directly evidenced, but says nothing about mathematical or
arbitrary hardware infeasibility.

For row-major `45d65...`, the original log is retained: the compiler rejects
decomposition of a BD with runtime repeat count because it needs to scale by
1/96. It identifies B sizes `[96,96,8,16]`, strides `[32,24576,3072,1]` and
static length 12288. This is a rejection by that bound lowering/ABI. A failed
single-BD encoding or decomposition does not prove no alternate legal mapping,
packing or descriptor sequence exists. All 30 outcomes remain unknown.

A next version can reuse an **unknown** failure receipt only for the same
source, complete compile input, compiler/kernel bytes, target ABI and observed
failure state. It must invalidate on changes, preserve the original evidence,
reuse no performance price and infer no wider infeasibility. The current
frozen provider and 192 results were not changed. The external log observer
preserves later close events by content hash; shared-cache events are attributed
to Mixer only by keys actually referenced by Mixer callbacks.

## Exact source and freeze association

Artifact root: `/dev/shm/orbit-mixer-native-joint-224-v1`.

| Association | Identity / SHA256 |
|---|---|
| Raw ONNX/source graph identity |`3262bc1f41f0ea42033aff13309e0db2ac462d9b3065c9f533150e5aced3382c`|
| Bound search/provider source identity |`bcecbca114c6db24a196c2f0e068de02fa74eb617d405cbe993b02eb93dd86be`|
| `source-freeze.json`, 34 Python snapshots |`fef01b933e6bb00ee8f66f4b6906ff39016ef99753fafa2c5b6f49de768f9c71`|
| `bundle.json`, 1231 deduplicated bound real paths |`0996068e96fc55d629c4962d732b55dd9665083b49b40bd5b3f0bbdfa74ae84e`|
| Frozen optimizer executable |`f2e4e83b45bd5cf566791a7a4d42a7813b6e31f001ab755f3a73ff2e34e7b2ce`|
| Final `search/search.json` |`fe531413241dc038fc0de613264c31b6b89129bc82922f19e2082d17a406a052`|
| Final v 2 `controls.json` |`7eb0afe59995f06d4970daef63e9f2004c132f2056bd678fc0df118a45b1d14e`|

Raw ONNX is
`/tmp/orbit-ram-evidence-on-disk-20261201/orbit-stream-mixer-full-v1/mixer-b16-224-explicit-ln.onnx`,
86852 bytes, SHA`c8e0ecd5d5bff35bcfb839e29135a14d380d1c08cf1ddb4d6580dcc3319c9d5e`.
Its external weights file is 239512480 bytes,
SHA`80209a4691046846e5012760258582313cfd8a5a330cf06603346b4dddf64475`.
The source-freeze manifest maps every original Python path to its archived
snapshot. The bundle additionally binds raw source, references, compiler/native
library/kernel inputs and the optimizer by full content. Actual shared HIGH
qualification freeze identity is
`8664d91b23a221103f74a75e595e69bb1a17f239245377957cf89e8337c7e097`.

Machine-readable evidence:

- [Independent 63 capture/source/final-clock audit](orbit-mixer-joint-224-final-audit-20261202.json).
- [Independent disjoint search accounting and both pause receipts](orbit-mixer-joint-224-search-accounting-20261202.json).
- [Actual scope preference/exposure and successful compile counters](orbit-mixer-joint-224-search-scope-20261202.json).
- [Exact unknown groups, retained diagnostics and nested attempt times](orbit-mixer-joint-224-failures-20261202.json).

The 512 full-model all 49 native qualification separately passed complete 399-node,
three-seed/all 1000-logit checks. It is a qualification result, not a 512 joint
search or validated speedup. All frozen FFN, Mixer qualification and campaign
artifacts remain preserved. Final device drain and lease reacquisition were
recorded at `2026-12-02T03:07:48.443138Z`, followed by explicit resource handoff.
