# Raw full-workload campaign, 2026-12-02

## Baseline audit

`SourceDataSearch` evaluates and pins the identity action before optional seeds;
its data search starts at the zero choices supplied by the provider. It does not
undo optimization already present in caller IR, placements, layouts, or provider
zero choices. Therefore “identity first” alone is insufficient evidence of a
raw zero-optimization baseline.

The older `prepare.py` / `evaluate.py` diagnostic path under
`experimental/ffn-joint-search` starts from the
Stream-derived `/tmp/orbit-stream-swiglu-native-medium-v1` recipe and arithmetic
objects. Its complete raw graph is five operators (three Gemm, SiLU, Mul), but its
native zero choice already contains staged front tiling, two call tiles, MEDIUM
microkernels, front postops, and an eight-column down mapping. This is a useful
complete FFN board baseline, not raw unmapped source or a complete Transformer.
The new `prepare_zero.py` / `native_space` path developed during this campaign
instead starts from the raw native source; the preceding diagnosis does not
apply to that new zero-source path. The six-role
X/Wgate/Wup/Wdown/intermediate/Y ABI and frozen dimensions cannot
honestly benchmark arbitrary attention, CNN, Mixer, or full-model shapes.

The new `experimental/full-workload-search` path loads raw ONNX bytes, preserves
every raw operator and typed value, imports no mapping or winner, and evaluates
one Task/operator, row_major, phase-local residence first. The production
`orbit-graph-search` finite Task/data entrypoint uses the same `searchProgramSpace`
implementation as the reusable C++ API. This is the external typed-operator route,
not native MLIR `SourceDataSearch` arithmetic lowering.

Zero optimization here is relative to the supplied ONNX files. The ResNet export
already folds inference BatchNorm into Conv, as recorded below. This campaign
does not undo that export transformation or claim to restore the original
pre-export framework graph; it applies no Orbit Task/data optimization before
the recorded raw identity candidate.

## Concrete complete sources

| Source | Complete graph and shape | Payload / numerical evidence | Present runtime boundary |
|---|---|---|---|
| `/tmp/orbit-ram-evidence-on-disk-20261201/orbit-resnet50-full-application-v1/resnet50-224.onnx` | 123 raw nodes: Conv53, Relu49, Add17, MaxPool, GlobalAveragePool, Flatten, MatMul. `[1,3,224,224]` to `[1,1000]`; BN folded into Conv; classifier bias preserved. Also 512 and 1024 image variants. | 108 embedded initializers, about 102MB; official torchvision DEFAULT pretrained weights. Existing complete Torch/ORT checks pass. | New analytical provider covers every raw node. Older full native DSE was a separate TPU-like model, not AIE board execution; 1024 originally hit a Pool capacity issue and a changed order repaired it. |
| `/tmp/orbit-ram-evidence-on-disk-20261201/orbit-stream-mixer-full-v1/mixer-b16-224-explicit-ln.onnx` and `.weights` | Complete 12-block Mixer-B16: 399 raw nodes, patch Conv, all 24 GELU, all explicit normalization, residual/bias and final classifier. `[1,3,224,224]` to `[1,1000]`, width768, 196 tokens, channel hidden3072. Also explicit-LN512 variant (1024 tokens). | 227 initializers,138 external; external weight file present. Deterministic random weights, not pretrained. Existing Torch/ORT complete-logit checks pass. Fresh ONNX reference run below. | New analytical provider covers all399 raw nodes. Older Stream full mapping timed out at300s, which is an observed algorithm cost, not proof of physical impossibility. |
| `/tmp/orbit-stream-bottlenecks-v3/20-attention2048/attention.onnx` | Complete projected single-head attention graph,7 nodes: Q/K/V projection MatMul3, Transpose, score MatMul, Softmax, context MatMul. X `[2048,512]`, three weights `[512,64]`, Y `[2048,64]`. | Weights are explicit inputs, not embedded pretrained payload. Raw semantics are unscaled/noncausal attention. | New analytical provider covers all7 nodes; this is not a complete Transformer layer. |
| `/tmp/orbit-stream-mha-high-precision-native-v1/model.onnx` | Same full projected-attention scope,7 nodes; X `[128,512]`, weights `[8,512,64]`, output `[8,128,64]`. | External inputs. | Existing physical high-precision adapter uses QKV3 + attention call. Its broad stress validation is incomplete (18/30 math passes), so it is not a universal correctness-qualified board provider. |
| `/tmp/orbit-stream-bottlenecks-v2/upstream/stream/inputs/examples/workload/swiglu_256_4096_14336.onnx` | Complete5op FFN, X/Y `[256,4096]`, hidden14336. Also token512/1024/2048/4096 raw shapes. | Initializer shape/type placeholders lack actual weights; cases supply synthetic weights separately. | Existing board path supports its fixed shape/ABI and its own numerical gates; new raw importer records missing payloads rather than pretending pretrained weights exist. |
| `/tmp/orbit-stream-large-chain-native-v1/chain4.onnx` | Complete four-block FFN chain,20 raw operators; `[256,512]`, hidden2048,12 distinct weight inputs. | Weight placeholders, no checkpoint payload. | One compiled block image may serve four calls with distinct weights. This is not a Transformer; older BD/resource failures must remain explicit. |
| `/tmp/orbit-qwen-full-inference-20261201-v6/` | Actual full Qwen2.5-3B-Instruct,36 layers, hidden2048, FFN11008,16 Q heads/2 KV heads, vocab151936; prefill128 and32 decode steps. | Pinned checkpoint revision, full adapter/contracts and full-logit evidence exist. | Hybrid NPU projections/attention plus CPU RMSNorm/RoPE/residual/activation/head/decode. No standalone generic full-model ONNX source/provider; frozen FFN cannot represent it. |

The raw example `resnet18.onnx` references an absent `resnet18.external`; importer
rejects it. `fsrcnn.onnx` contains only eight Conv nodes and lacks conventional
activation/pixel-shuffle image reconstruction, so it is not advertised as a
complete conventional super-resolution application. No complete standalone small
Transformer ONNX was found in the inspected assets.

## Implemented checks and cost boundary

The new importer binds the raw model and every external weight file, records all
ONNX ports/attributes/opsets, requires static positive shapes and explicit known
dtypes, and rejects custom graphs/functions and unsupported operators. The
existing C++ `taskflow-graph-opt` parses the emitted `ProgramOperatorSource`,
rehashes all bindings and checks a full-source CPU reference cover and final ABI.
Preparation now executes the actual complete CPU reference first, instruments
every raw operator callback including contiguous output materialization, and
registers one measured CPU implementation per source operator. The C++ graph
therefore contains all123/399/7 source instances and their actual producer/consumer
versions, allocation lifetimes, dependencies and final output. Those observations
belong only to the separate CPU calendar, not the analytical target. Its certificate is a source,
interface and scheduling contract, not a native arithmetic/backend proof.

Each complete analytical assignment rebuilds output tiles and a versioned event
ledger from source. Output partitions are disjoint and exhaustive; MatMul K,
Conv channels/kernel and Softmax reduction axes remain complete. Conv/Pool tiles
use input halos; unimplemented projections conservatively stage full operands.
Intermediate retention keeps a complete tensor from production through last
consumer and exports final outputs. An independent ledger replay checks actual
regions, dependencies, versions, sequential schedule, capacity, output export,
work/transfer counts and the objective sum. Seven CPU tests include a real tiled
5x7x9 MatMul/broadcast/fanout computation against raw ONNX, nondivisible bounds,
capacity cases where tiling changes feasibility and retention changes it again,
and forged event/version/partition/cost evidence rejection.

The serialized default target is explicitly **uncalibrated analytical**:
100e9 scalar equivalents/s, DRAM10e9 bytes/s, local100e9 bytes/s, Task5us,
transfer2us, local256MiB. Costs use actual operator/tensor shapes and explicit
scalar-equivalent weights for transcendental functions. Sequential roofline,
materialized row_major layouts, no cache/overlap/vectorization. Unsupported costs
are unknown/rejected, never0. These model milliseconds are not measured board
latencies, calibrated hardware predictions, or numerical equivalence evidence
for a generated tiled backend.

This local memory is an abstract shared execution budget, **not** SDA per-core
SRAM or a calibrated real-board architecture. A separate256KiB/2MiB sweep probes
actual staged weights, activation regions and lifetime capacity under the bounded
1/2/4-output-tile domain; all-failing cases remain infeasible with their failure
prefix ledgers. Such failures do not prove physical impossibility with a future
K-streaming or differently tiled implementation.

## Completed equal-budget campaign

All runs used raw source, eight deterministic source-order groups (capped at
operator count), Task choices1/2/4, phase-local/retain data choices, production
`joint-cp-sat-branch-and-check`, evaluation quota32 and wall budget120s. All-zero
is the first recorded assignment. All32 evaluations in each run had known
feasibility and cost. No finite-domain optimum was proved.

| Full raw source | Baseline modeled ms | Sampled best modeled ms | Actual search wall s | Callback s | Solver ms |
|---|---:|---:|---:|---:|---:|
| ResNet50-224,123 operators | 118.428207 | 94.519247 | 20.957 | 20.900 | 54.893 |
| Mixer-B16-224,399 operators | 345.162971 | 284.586059 | 40.219 | 40.163 | 52.973 |
| Projected attention2048,7 operators | 19.585689 | 15.996530 | 7.159 | 7.097 | 58.687 |

Replay artifacts are `/tmp/orbit-full-workload-campaign-resnet50-224-v1`,
`/tmp/orbit-full-workload-campaign-mixer-b16-224-v1`, and
`/tmp/orbit-full-workload-campaign-attention2048-v1`. Each contains raw import,
target, C++ source-check certificate, exact requests, per-candidate event ledgers,
dependency hashes, coverage and evaluation/solve traces. The initial v1
source-check registrations had null reference durations. They validated every
source binding and operator but correctly returned UNKNOWN calendar feasibility
and `selected_graph_independently_checked=false`; they are not full-graph
materialization certificates. This was caught in review. Fresh campaigns execute
the complete CPU reference first and require a true complete C++ certificate;
the separately measured host wall never enters the analytical objective.
Attention2048 v3 was checked true after an actual560.991ms CPU run with finite
BF16 output, preserving the raw source dtype. The analytical target assumes one
dtype-independent scalar throughput and charges actual tensor byte widths.

Fresh full Mixer raw ONNX execution used `onnx.reference.ReferenceEvaluator`,
the saved original input and independent saved Torch logits: all1000 logits
finite and within tolerance, max abs7.45058e-7, relative L2 6.73656e-7, CPU0.860s.
Output and receipt are `fresh-reference-output.npy` / `fresh-reference-check.json`
under the Mixer campaign. This newly executed result establishes complete raw
graph semantics, separately from analytical search.

Callback subprocess startup, full model/weight hashing and independent full
ledger reconstruction dominate search time. Solver time is below0.06s in all
three. The coverage policy deliberately exposes all local choices, but spends
many evaluations on uniformly tiled combinations whose additional setup and
operand rereads cost more under this target. The optional adaptive-neighborhood
proposal policy retains periodic unrestricted coverage. It is compared using
fresh identical-source/budget runs; an adaptive win is not assumed. Provider
files remain fixed during each hash-bound run.

The all-node experiment made this algorithm cost concrete. With399 operators,
798 independent Task/data dimensions and128 evaluations/600s, the original
adaptive policy completed only10 callbacks:600.0848s total,586.6537s in proposal
solving,13.4248s callbacks,1,407,548KiB process peak RSS. It stopped UNKNOWN before
the next callback and returned modeled311.004694ms; coverage completed128 calls
in232.3002s and found284.586059ms. These complete traces are preserved under
`/tmp/orbit-full-workload-mixer-b16-224-allnodes-128-{coverage,adaptive-neighborhood}`.
The response is a bounded proposal optimizer, not pruning valid assignments or
inventing additive prices: a configurable1s per-proposal solve budget, current
incumbent hints, FEASIBLE proposal acceptance, and short SAT fallback when ranking
does not finish. Equal128/600 reruns use frozen tool copies and fresh costs.

## Ordered input/intermediate/output streaming extension

The initial whole-weight domain correctly failed all sampled1/2/4-output-tile
plans at256KiB and2MiB. Both ResNet and Mixer contain9,437,184-byte weight
operands; complete weight staging cannot fit those budgets. That was a domain
limitation, not evidence that a streamed implementation is physically impossible.
`streaming.py` now adds actual matrix M/N/K and Conv output/input-channel slices.
Each output tile initializes one persistent FP32 accumulator (FP64 for FP64
source), processes K or Cin intervals in increasing order, reads/applies bias
once, finalizes its output dtype, and exports the output tile once. Conv preserves
complete KH/KW inside each channel slice and uses exact clipped stride/dilation
halos. A full source value becomes ready only after all its output tiles complete.

Compact and moderate are explicit bounded tile proposals, not inherited winners.
They start at matrix64/128/128 versus128/256/256 and Conv Cout/Cin64/64,H4 versus
128/128,H8. Deterministic legalization further splits independent output
coordinates, including W, when an actual halo/shape exceeds256KiB or2MiB phase-local
storage. Views use exact flat intervals; normalization axes come from the actual
bound ONNX initializer; Softmax preserves the full reduction while slicing rows.
Retention still owns the entire produced tensor until last use and can exceed
capacity even when phase-local streaming fits. No producer-consumer tile is
consumed before whole-value completion, and no parallel reduction combine is
invented. The analytical schedule is sequential: streaming legalizes capacity
and changes setup/transfer costs; it does not create a replica speedup mechanism.

`check_streaming.py` independently loads the bound raw source and derives matrix,
Conv, broadcast, transpose, view and reduction read regions without importing the
provider's geometry functions. It verifies output coverage, ordered complete K,
one accumulator lifetime and initialization, single bias/final export, actual
versions/readiness, last-use releases, every event, capacity, work and duration.
Counterexamples reject truncated K, halo errors, stale versions, partial stores,
extra events and overlapping tile lifetimes. CPU tests reconstruct actual tiled
Gemm for all four transpose cases and Conv with Cin tails, nonzero padding,
stride/dilation; full outputs are bitexact to a fixed-order scalar oracle and
agree with raw ONNX within tolerance. The full CPU test suite now has25 tests,
including complete normalization with bound initializer axes, transpose,
nondivisible linear views, Softmax and a final keepdims=0 reduction compared
against raw ONNX.

Independent full-source feasibility prechecks completed for all five workload
shapes (not preselected search winners). Actual complete per-operator C++ graphs
also checked true for both512-image variants. Full-model results below are
analytical and remain separate from those observed CPU callback durations.

| Complete raw graph | Compact peak bytes,256KiB budget | Moderate peak bytes,2MiB budget |
|---|---:|---:|
| ResNet50-224 | 248064 | 1307136 |
| Mixer-B16-224 | 191616 | 655360 |
| Projected attention2048 | 73728 | 524800 |
| ResNet50-512 | 262144 | 1671424 |
| Mixer-B16-512 | 262144 | 1179648 |

Receipt: `/tmp/orbit-streaming-complete-validation-v1.json`. These feasibility
prechecks use whole phase-local graphs to exercise every source operator and
region; the actual production search starts again from raw all-zero choices and
must discover a complete feasible assignment. Search now exposes one independent
Task and one data dimension per raw operator (246/798/14 dimensions), rather than
only eight source-order groups. The paired comparison uses identical32-evaluation,
600s budgets and a1s proposal-solve cap. All source/provider/checker/tool hashes
are fixed per run, and full streaming ledgers are preserved as compressed JSON.

## Completed independent-operator streaming search

All five raw graphs were searched with one Task and one data choice per source
operator:246 dimensions for each ResNet,798 for each Mixer and14 for attention.
Each policy/capacity/model run used32 full-plan evaluations,600s wall budget,
1s proposal-solve cap and periodic global coverage3. Every one of these20 runs
evaluated raw all-zero first, correctly found that baseline infeasible, then
discovered a complete feasible plan. All final winners passed the separate raw
per-operator C++ graph checker and independent full streaming-ledger checker.
No callback had unknown feasibility or unknown feasible cost. No finite-domain
optimum was proved.

| Complete graph | 2MiB coverage model ms | 2MiB adaptive model ms | 256KiB coverage model ms | 256KiB adaptive model ms |
|---|---:|---:|---:|---:|
| ResNet50-224 | 151.335553 | 151.475361 | 279.717994 | 273.464322 |
| Mixer-B16-224 | 427.271707 | 427.284793 | 690.665312 | 689.520699 |
| Projected attention2048 | 25.116964 | 24.364748 | 39.444541 | 27.249393 |
| ResNet50-512 | 673.690594 | 673.983593 | 1041.224923 | 1038.665923 |
| Mixer-B16-512 | 2023.341343 | 2023.297826 | 2978.393647 | 2977.653445 |

These are sequential uncalibrated analytical objective values, not NPU latency
measurements. Source truth remains: ResNet pretrained; Mixer deterministic random
weights; attention is the complete supplied projected-attention graph, not a
Transformer. The20 runs' exact targets, checks, choices, event counts, source/tool
hashes and actual solver/callback times are preserved in
[`campaign-results.json`](../../experimental/full-workload-search/results/campaign-results.json).
[`workload-sources.json`](../../experimental/full-workload-search/results/workload-sources.json)
binds the model and weight paths/hashes without copying weights into the repo.

The runs also show why the optional policy is not assumed universally superior:
coverage slightly wins several2MiB cases. At2MiB, full data choices participate:
coverage retains one operator output in each graph; adaptive winners retain two
or three. At256KiB attention, all retained complete intermediates are too large
to help; every selected data choice is phase_local and the gain comes from mixed
legal Task tiles reducing serialized setup/traffic.

## Actual solver-stall repair evidence

| Same399-op/798-dimension Mixer domain | Full callbacks | Actual search s | Callback s | Solver s | Best analytical ms |
|---|---:|---:|---:|---:|---:|
| Original coverage | 128 | 232.300 | 201.972 | 30.280 | 284.586059 |
| Original adaptive | 10 | 600.085 | 13.425 | 586.654 | 311.004694 |
| Bounded coverage | 128 | 238.430 | 206.583 | 31.803 | 284.586059 |
| Bounded adaptive | 128 | 266.573 | 198.342 | 68.189 | 307.935241 |
| Bounded multiscale | 128 | 228.683 | 169.955 | 58.685 | 284.586059 |

The per-proposal cap fixes starvation and allows the intended128 complete
evaluations. It does not repair adaptive candidate quality on this domain:
coverage still finds a lower analytical objective. This negative result is kept,
not replaced by the attention improvement. Different model campaign processes
ran concurrently; each individual model ran coverage then adaptive sequentially.
Observed wall times therefore establish the solver bottleneck and budget
behavior, not isolated machine timing. CPU source-certificate preparation is
outside these search times.

The additional optional `multiscale-neighborhood` policy keeps periodic global
coverage, then alternates coordinate preferences with scope-block preferences.
At a block step, changes inside one registered scope (`task` or `data`) are not
penalized by Hamming distance; other scopes still have that preference. Exposure
counts break ties. There are no hard neighborhood cuts, extra Boolean variables,
additive operator prices or preselected retained winner.

On the same798-dimension Mixer/128-evaluation/600s case, the ninth complete
callback (`provider-8`) discovers the fully checked choice with all399 Task
dimensions at their zero choice and all399 data decisions retained. The final
128-callback result matches coverage's284.586059ms, while the bounded coordinate
policy remains worse at307.935241ms. On the same256KiB attention/32-evaluation/600s
case, multiscale independently finds exactly the same mixed per-operator plan
as adaptive:27.249393ms,0 unknowns,8.468s actual search wall,8.386s callback and
0.080s solver. This verifies the mixed-capacity case did not regress in that
sample; it is not a universal claim. The policy remains optional.

All earlier negative outcomes remain in the now35-run compact summary. The
20-run full five-model/two-capacity matrix is unchanged; the two additional
multiscale tests are explicitly scoped to the large Mixer counterexample and
the attention capacity motivation. There are21 streaming runs in total, all
raw-zero first with complete source/ledger checks and zero unknown callbacks.

![Actual search overhead and complete analytical graph results](../../experimental/full-workload-search/results/campaign-overview.svg)

## Seven-operator256KiB attention motivation

The actual coverage winner uses compact tiles for all seven operators. The
adaptive winner independently selects moderate tiles for the three projections,
K transpose, score MatMul and context MatMul, while keeping Softmax compact.
Both use phase_local data throughout. The complete candidate checks, rather
than a local cost table, accept the mixed assignment.
The additional multiscale run finds exactly these same seven Task/data choices.

| Raw source operator | Coverage winner Task | Adaptive winner Task | Both data choices |
|---|---|---|---|
| Q projection MatMul | compact | moderate | phase_local |
| K projection MatMul | compact | moderate | phase_local |
| V projection MatMul | compact | moderate | phase_local |
| K transpose | compact | moderate | phase_local |
| Score MatMul | compact | moderate | phase_local |
| Softmax | compact | compact | phase_local |
| Context MatMul | compact | moderate | phase_local |

| Checked winner | Peak local bytes | Transfer bytes | DMA events | Compute events | Output tiles | Analytical ms |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 73728 | 68681728 | 4096 | 1728 | 960 | 39.444541 |
| Adaptive | 245760 | 55050240 | 1440 | 624 | 464 | 27.249393 |

After search, independent explanatory controls confirm all-compact is legal and
all-moderate fails specifically at Softmax:64 rows require262144 input bytes,
262144 output bytes and512 scratch bytes, totaling524800>262144. These controls
did not choose or seed the winners. The adaptive mixed plan stays within245760
bytes and reduces transfers/serialized Task setup. It is not a replica speedup
or a full-Transformer result. Full source/report/ledger hashes and control
receipts are in
[`attention-256KiB.json`](../../experimental/full-workload-search/results/attention-256KiB.json).

![Actual seven-operator choices and capacity failure](../../experimental/full-workload-search/results/attention-256KiB.svg)

## Remaining extension boundary

The provider currently evaluates a complete analytical graph; it does not lower
these models onto the board. Real NPU support needs per-operator executable
registration, correct typed layouts/packing, resource-feasible lowering,
whole-application CPU-versus-board numerical checks, and measured calibration.
No task or data winner is licensed to bypass those checks. Arbitrary layouts,
parallel partial-reduction combines, tiling retained nested native affine reductions,
multi-output operator tiling, dynamic shape models and full Transformer adapters
remain explicit extensions, not silently supported features.
