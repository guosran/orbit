# Qwen next kernel analysis, 2026-12-02

The next useful implementation is a 32-core, K256 FFN mapping with physically packed B streams. Reusing the retained gate mapping for up is immediately possible; applying it to down requires a transport change because the original strided B descriptor does not lower. The new packed down transport now compiles and has passed twelve real full-shape down tests. Packing through a temporary NumPy buffer loses the benefit; the follow-up direct-to-BO implementation instead reduces a measured complete down call from 10.139 ms to 6.714 ms while including every packing and sync operation. Full-model validation remains necessary.

## Current complete-model limit

The independently audited joint comparison retains the original 36 layers, 128 input tokens, all seven native roles, CPU attention/normalization/residual/head, and the unchanged `kv-atol-1-v1` policy. CPU median is 858.829 ms. Chain resident is 1192.695 ms: device submit/wait 755.785 ms, weight copy/sync 276.689 ms, input/output transfers 18.164 ms, and other full-model host work 142.057 ms. Removing all remaining weight-copy cost would still leave approximately 916.006 ms in that representative sample. Kernel execution must improve as well.

Source: [audited joint summary](orbit-qwen-joint-chain-profile-20261202/summary.json). The phase breakdown is from the actual median sample, not a sum of independent medians; it is not a forecast of a future implementation.

Fresh native-stream timed Linear medians, each summed over all 36 layers, are:

| Role | Mapping `(m,n,k,rows,cols)` | Layout | Median over seven complete-forward role sums, ms |
|---|---|---|---:|
| q | 16,32,32,4,4 | column-major | 87.961 |
| k | 16,32,32,4,4 | column-major | 29.983 |
| v | 16,32,32,4,4 | column-major | 27.511 |
| o | 16,32,32,4,4 | column-major | 79.393 |
| gate | 16,32,256,4,8 | column-major | 226.688 |
| up | 16,64,32,4,4 | column-major | 348.963 |
| down | 16,16,32,4,4 | column-major | 395.390 |

Source: `artifacts/qwen-joint-chain-v1/results/native-stream/events.json`, timed forward indices 5–11. These inclusive spans contain device and transfer time and must not be added to backend phase counters. Independent role medians do not sum to an observed full-forward sample.

## Concrete retained candidates

All cache paths below are under `/dev/shm/orbit-qwen-native-policy-context-v2/native-cache/`.

| Role or use | Exact cache directory | Mapping | Observation |
|---|---|---|---|
| gate, reusable for up | `338ee796ed1e8496fdb9b30ba51a1d0a1620f27b3a13989e156920fbdf90e955` | 16,32,256,4,8 column-major | Same `[128,11008,2048]` GEMM for gate and up. Historical gate role sum 213.279 ms in joint-search-v2/provider-15; fresh current gate 226.688 ms versus up 348.963 ms. |
| current up | `87deaf56f5904aed719921d81e39bff885bb35ae25d9d51e5ee748bec23992a3` | 16,64,32,4,4 column-major | Same logical work as gate, fewer cores and eight times as many K acquisitions. |
| current down | `9e53a71cbeed38ab5562b230775bdf066140ef05b81bb2446cc91897101917bd` | 16,16,32,4,4 column-major | Fresh role sum 395.390 ms. |
| retained fast down | `824a3fede9725fd5163fb40c69f08898b5f9fe2fc1326f56d90fa92db971d804` | 32,64,64,4,8 row-major | Context-v2/provider-14: 211.442 ms median down role sum; provider-12: 232.988 ms. |
| retained row-major up | `f1b093f979429c4c705649a1badbd0dba2f0d136c69be36aa6b5dfd9e15588fd` | 32,32,64,4,8 row-major | Context-v2/provider-9: 303.021 ms up role sum, still slower than the existing gate mapping's same-shape result. |

These observations came from different complete plans and machine states. They identify candidates, not causal isolated speedups. The row-major down measurements also incurred 1,623,195,648 bytes of extra prepared host weights across 36 layers. Provider-12 reports 677.192 ms once-per-model right preparation, which contributes about 84.649 ms at reuse eight. The current all-column-major request has zero additional host layout copies.

## Why the down gate mapping failed before packing

The authorized unchanged-backend compile used candidate `(16,32,256,4,8,column-major)` at exact geometry `[128,2048,11008,128,2048,11008,64,256]`. It failed in DMA lowering after 7.888 seconds, before an ELF existed. Its B descriptor had sizes `[8,43,32,256]` and strides `[2818048,256,11008,1]`. The compiler reported that the required split needs per-descriptor repeat counts and cannot become separate tasks because the task repeat count is a runtime value.

Preserved evidence: `artifacts/qwen-goal-v1/down-gate-mapping/compile-receipt.json` and the adjacent native-cache log. Source: [compile_down.py](../../experimental/qwen-goal-profile/compile_down.py).

The unchanged generator streams each B column through output-N groups, K blocks, local N, and local K. Physically materializing that sequence removes its long-stride descriptor without changing the worker, its local FIFO tile shape, its GEMM function, or the A/C taps:

```python
packed = W_NK.reshape(N // n // cols, cols, n, K // k, k)
packed = packed.transpose(1, 0, 3, 2, 4).copy()
```

Each shim column then reads one contiguous `N/cols*K` segment per M row block. This is device-addressable weight transport, not an on-chip weight residency claim. It does not reduce the logical B bytes or the worker's arithmetic.

## Implemented packed down kernel

The isolated implementation is in [layout.py](../../experimental/qwen-whole-packed/layout.py), [the B-only upstream wrapper](../../experimental/qwen-whole-packed/whole_array/whole_array.py), and [compile_down.py](../../experimental/qwen-whole-packed/compile_down.py). It imports the original whole-array generator and changes only B entries returned by `step_transfers`. A and C entries and all workers remain the original implementation.

The full address proof checks all 22,544,384 element addresses against independently enumerated original per-column taps using unique uint32 source values and 65,536-element comparison chunks. `layout-proof.json` records the stream hash and bounds. Compilation succeeded in 10.696 seconds:

- Proof: `artifacts/qwen-goal-v1/down-whole-packed-v2/kernel/precision-proof.json`, SHA256 `023ca2e7317c9396411bca8a501c128a86a72d6f6dbf227c4089f51f4ef737fd`.
- ELF: adjacent `design.elf`, 235,912 bytes, SHA256 `832945e50dba54bd4486c752cf6f3debffea4e4b8e414069f577e013b67a72db`.
- Transport identity: `whole-array-per-column-B-tile-stream.v1`. A caller must pack B; the ordinary `right_layout=column-major` candidate alone does not identify this physical representation.

The compiler first builds the unchanged arithmetic and checks normalized LLVM equality against the retained gate objects, dropping only ModuleID and source_filename build paths. It then copies the exact retained gate object bytes before the final ELF link. `original-object-reuse.json` records both fresh and retained hashes and the normalized LLVM hash. The final proof records `original_arithmetic_objects_identical=true`. A first packed compile had already succeeded, but its object identity assertion rejected build-path differences in embedded LLVM; the v2 result preserves exact original object bytes.

## Actual board probe, including packing

[probe.py](../../experimental/qwen-whole-packed/probe.py) ran under the exclusive lease, retained owners through drain, checked sources before and after, and saved all qualification/post outputs. It used the twelve retained real FFN H tensors spanning four prompts and layers 0, 17, and 35, with the original checkpoint down weights. Each case has seven samples per arm in rotating order, plus qualification, warmup, and post checks. CPU references independently compute BF16 `linear(H, Wd)` on the complete shape.

Result: `artifacts/qwen-goal-v1/down-whole-packed-probe-v1/complete.json`. All twelve cases and all post checks pass. Packed outputs are BF16 bit-identical to the original down output in every qualification. Against CPU, maximum absolute error is 0.125, maximum relative L2 is 0.000105661, with zero per-element policy violations. Owners drained and source-after verification succeeded.

Pooled medians across all 84 timed calls in each arm:

| Arm | Full down call, ms | Device wait, ms | Weight upload, ms | Per-call packing, ms |
|---|---:|---:|---:|---:|
| original | 10.316 | 7.220 | 2.189 | 0 |
| packed, prepared diagnostic | 5.351 | 2.619 | 2.198 | 0 |
| packed, pack every call | 12.685 | 2.642 | 2.193 | 5.392 |

The prepared diagnostic demonstrates a faster kernel, not a deployable free packing cost. The bounded NumPy pack-per-call arm is slower end to end. Early cold packing takes roughly 25–42 ms; later cold measurements settle around 4.6–6 ms. This variation and host timing noise remain in the raw receipts; no samples were removed.

Packing into an intermediate contiguous ndarray followed by `np.copyto` into the B BO makes two host destination passes. A concrete next transport implementation should pack directly into the mapped B BO, or retain prepared packed storage and account for its memory and once-per-weight cost. A down-only prepared model adds 1,623,195,648 host bytes; all three FFN roles add 4,869,586,944 bytes. The checkpoint + stage BO + pin budget + 2 GiB reserve guard must include those additions. Per-call scratch uses one extra 45,088,768-byte weight allocation and must remain inside the timer.

## Pairing gate and up without inventing new arithmetic

The exact gate and up logical shapes are identical. Reusing the gate proof gives both the 32-core K256 mapping and an opportunity to issue two runtime calls inside one explicit gate configuration scope:

```python
with gate.configure():
    gate.runtimes[0].call(X, Wgate, G)
    gate.runtimes[0].call(X, Wup, U)
```

The installed `DeviceConfiguration.configure` emits one ConfigureOp and the installed `Runtime.call` emits a run operation within that scope; `call` does not emit a configure. The original whole-array workers consume fresh RTP values and step their dispatch barrier off after reading it. This makes a three-configuration FFN (paired gate/up, activation, down) a concrete compiler experiment. Board validation remains required. Current four-configuration composition has already reduced host launches to one; another change in host launch count is not its remaining opportunity.

A single concatenated `[128,22016,2048]` gate/up GEMM is more invasive: weights require a combined layout, combined row-major output makes each G/U slice strided, and the activation ABI must understand that layout. It does not automatically reduce GEMM FLOPs or B traffic. Reusing one configuration for two existing runtimes is the smaller implementation with a clear configuration-count effect.

## Direct-to-BO follow-up

The separate [probe_direct.py](../../experimental/qwen-whole-packed/probe_direct.py) preserves the first probe unchanged and adds a fourth arm that copies the transposed tiled source view straight into the mapped B BO, followed by sync. It allocates no intermediate packed weight tensor. Its twelve real full-shape cases each contain seven rotated samples per arm. All qualification outputs are BF16 bit-identical to both the original and prepared packed controls, all post gates pass, and owner drain/source-after verification succeed.

Evidence: `artifacts/qwen-goal-v1/down-whole-packed-direct-probe-v2/complete.json`.

| Arm | Median of all 84 complete calls, ms | Device wait, ms | Packing/write, ms | BO sync, ms |
|---|---:|---:|---:|---:|
| original | 10.139 | 7.373 | included in 2.294 ms ordinary weight upload | included in upload |
| packed, prepared diagnostic | 5.310 | 2.587 | included in 2.298 ms ordinary weight upload | included in upload |
| packed through temporary | 13.998 | 2.595 | 6.968 ms temporary pack plus ordinary upload | included in upload |
| packed directly into B BO | 6.714 | 2.572 | 3.234 | 0.426 |

The direct arm's combined packing/write/sync counter is 3.648 ms. Component medians need not add to a median complete call. Every raw sample remains retained. The observed complete-call reduction is 3.425 ms per down invocation, approximately 123.285 ms over 36 invocations as an arithmetic extrapolation, not a measured complete-model gain.

The root's [packed_runtime.py](../../experimental/qwen-goal-profile/packed_runtime.py) uses the same direct mapped-write order. [test_packed_runtime.py](../../experimental/qwen-whole-packed/test_packed_runtime.py) checks actual destination bytes, B argument rebinding, one sync, upload accounting, fallback and tracked mutation refusal with a fake BO. The proposed [packed_resident_runtime.py](../../experimental/qwen-goal-profile/packed_resident_runtime.py) additionally retains one packed BO per down weight and charges allocation/packing/sync once. Four [fake-BO tests](../../experimental/qwen-whole-packed/test_packed_resident_runtime.py) pass: cold initialization and hit reuse; capacity/reserve refusal before allocation; retained unready owners after map/sync failures; and retained ready owners after binding failure through the actual chain close/drain order. The tests use small accessed tensors and unvisited budget metadata to avoid a model-sized allocation. They are CPU safety/accounting tests, not device evidence for that persistent integration.

Persistent packed down storage requires an explicit 1,623,195,648-byte additional capacity in model admission and installation receipts. Its once-per-weight allocation/write/sync time must enter the reuse objective. Nested direct-write/sync diagnostics must not be added again to their enclosing weight-upload interval.

## Recommended next integration

Use the gate proof for both projections, reduce gate/up to one explicit configuration, and integrate the validated direct-to-BO packed down path. Compare it against prepared persistent packed storage while keeping full-call timing, memory admission and the unchanged numerical policy. The same full 73-output gates and post-timing checks remain necessary before claiming that any integrated candidate beats the 858.829 ms CPU baseline.

## Subsequent complete-model validation

The coordinated full-model follow-up retained the same four prompt gates, post-timing gate, seven samples, 36 layers and numerical policy. Direct packed down plus shared user-pointer weights passed at 735.144 ms warm median. Persistent packed down passed at 581.348 ms. All five sets of 73 candidate NPY hashes were identical across these two candidates. The persistent candidate declares and admits its additional 1,623,195,648 bytes of packed weight BOs; warm calls perform no B upload or packing. Both development workers reported complete before/after source verification and zero live contexts/weight BOs after model disposal.

The selected persistent request was then frozen for three fresh-process comparison rounds, with CPU→candidate, candidate→CPU, CPU→candidate order. No candidate source was changed between these workers. All six workers passed their gates, retained all seven samples, verified sources before/after, and reported drained owners. Source: `artifacts/qwen-goal-v1/final-paired/manifest.json`.

| Round | CPU median, ms | Candidate warm median, ms | CPU/candidate | Candidate cold cost, ms | Candidate warm + cold/8, ms |
|---|---:|---:|---:|---:|---:|
| 1 | 872.091 | 559.238 | 1.5594× | 7566.653 | 1505.070 |
| 2 | 855.164 | 553.634 | 1.5446× | 7148.494 | 1447.196 |
| 3 | 846.440 | 544.880 | 1.5534× | 7248.072 | 1450.889 |

The pooled median of all 21 CPU samples is 848.589 ms; the pooled candidate median is 553.634 ms. The candidate's observed warm advantage repeats across all three orders, while the eight-use amortized objective remains slower than CPU. Registration, packed initialization and diagnostics are charged at their actual measured wall time; none is subtracted. These are worker-reported final receipts; independent retained-array/source verification was handed to the auditor after all timing finished.
