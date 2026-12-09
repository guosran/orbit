# Original-model Qwen2.5-3B, full 128-token prefill

Status: both the fixed-library campaign and the subsequent all252-Linear native
HIGH full-model qualification failed the unchanged strict K/V contract. The
HIGH plan really completed all36layers; a CPU F32 single-round negative control
also shows accumulated late-layer differences. A separate14-dimensional mixed
CPU/native role domain is ready but has not run. The large-workload optimization
goal is not complete; originalCPU remains the only admitted Qwen baseline.

The new run root is `/dev/shm/orbit-qwen-full-joint-v1`; source identity is
`d3400ddab52f1199ffe47a2b75b4d9ad32560c0a480ef9542a972f16604753c9`.
The pinned original BF16 checkpoint revision is
`aa8e72537993ba99e69dfaafa59ed015b17504d1`, already present locally. No weights
are downloaded, quantized, or replaced with a previous winning mapping.

The historical r19 workload uses Q4 weights, five prompt tokens and recurrent
decode. It cannot establish completion of this original-BF16, batch-1,
128-token-prefill task. The recent v6 complete model adapter provides real
fixed-ABI library kernels; its old timing results and its top-5-only admission
are not reused as current search costs or numerical acceptance evidence.

Every new callback loads the original 36-layer HF model and freshly runs all
three original 128-token prompts. Complete final-position vocabulary logits
and all 72 full K/V arrays are persisted. The original CPU model with no Orbit
hooks is assignment `[0,0]` and executes first. CPU ATen capture is separate
from formal timed samples. Hybrid callbacks record every actual CPU ATen
operation, every accelerator launch, all 36-layer callback boundaries and a
complete source-op cover witness. CPU embedding, RMSNorm, RoPE, residual,
SwiGLU, KV update, final head and every actual bridge remain in whole-forward
latency. No FFN-only timing, sampled layer, layer multiplier, or old local price
table supplies a callback cost.

The initial finite domain contains original CPU execution or actual outer
GEMM row tiles of 32, 64 or 128, crossed with per-launch staged weights or
retained device buffers. The CPU/resident combination is invalid. Kernels retain
their existing internal STREAM/AIR mappings: changing the outer tile repeats
the fixed 128-row ABI with explicit zeros and assembles disjoint real output
rows. This does not search kernel-internal tile/core/replica choices. Arbitrary
blocked DMA layouts and complete-model native resynthesis remain future work.

The production `orbit-graph-search` finite-task-data path evaluates complete
assignments. Budget: eight complete assignments, 3600 seconds, 600 seconds per
callback; three formal full-prefill samples after one warmup. The explicit
objective is `adapter preparation ms / 8 + complete-prefill median ms`. Original
model loading and hash/setup wall time are recorded separately. Upload and
packing are therefore not treated as free. This bounded first domain does not
claim global optimality.

Numerical policy was frozen before any candidate execution: all full-vocabulary
logits finite, relative L2 at most 0.05 and max absolute error at most 1.0; each
of all 72 complete K/V arrays finite, relative L2 at most 0.05, and every element
satisfying `abs(error) <= 0.1 + 0.1*abs(reference)`. All three prompts and the
additional mutual-top-5 condition must pass. This is an explicit approximate
MEDIUM/BFP16 contract, not exact original-BF16 arithmetic. No threshold may be
relaxed after observing a candidate. The CPU tests already verify that a single
corrupted late-layer KV element and incorrect full logits with identical top-5
tokens are both rejected.

The production search completed eight of eight assignments in 379.933516 seconds
and exited successfully. The unmodified CPU model passed all three complete
prompts with bitexact logits and all 72 K/V arrays. Its three measured complete
128-token-prefill forwards have median **820.977702 ms**. Six actual NPU
row-tile/residency candidates completed all 36 layers and source-cover checks,
but all failed the same fixed K/V policy and receive no latency price. The
remaining CPU/resident assignment is invalid. The finite eight-choice domain
therefore selects CPU; that local exhaustive result is not full-model hardware
optimization or a global optimum over real Task/data implementations.

All six actual NPU variants have identical complete output file hashes across
the three prompts: one full vocabulary array plus all 72 complete K/V arrays
per prompt. This confirms the implemented outer-row/storage alternatives
preserve their backend's arithmetic. It does not establish original-HF
equivalence. Logit max errors are 0.375, 0.7578125 and 0.5; relative L2 errors are
0.021615, 0.031344 and 0.027061. Those logit checks pass, but respectively 68,
70 and 70 K/V arrays fail; there are 8,368, 8,844 and 18,368 individual element
violations. The first failure is layer-1 keys, and maximum per-array K/V relative
L2 reaches 0.059259, 0.060712 and 0.071088. No threshold is loosened.

`fixed-library-summary.json` and `fixed-library-arithmetic-consistency.json`
under the run root retain those results; the actual original source capture has
2,646 ATen operations. The next implementation keeps original HF attention,
RoPE and cache code, and replaces original linear modules using a qualified
direct-BF16, F32-accumulating backend followed by one BF16 output rounding. It
will use new source identities and costs rather than overwriting this failure.

To release approximately 3 GiB RAM before loading the complete model, the three
generated FFN tmpfs trees were completely preserved as
`artifacts/ffn-zero-joint-20261202/tmpfs-complete.tar.gz`, SHA256
`ad550003ee85479549e3f3e770124e0e97a0c651bb51d304245a37ec135b9867`.
All 27,672 members, including every suffix, matched the originals using GNU
`tar --compare` before removal. External original inputs were untouched. Those
receipts require restoring the tar at its exact `/dev/shm` paths before replay.

## Native HIGH qualification and role-dependent legality

The next immutable attempt is
`/dev/shm/orbit-qwen-direct-high-qualification-v1`, source identity
`bad82d5d0ea5e47437cb5b06995d57d96453e76de94986d4ca042b5123691658`.
It preserves original HF attention/RoPE/cache and replaces only the seven
original Linear roles with true BF16 products, F32 accumulation, original bias,
and one BF16 module-exit rounding. The shared library is frozen at
`8664d91b23a221103f74a75e595e69bb1a17f239245377957cf89e8337c7e097`.
No numerical threshold changes. The original CPU point passed three prompts
plus the last timed-forward gate, with complete-prefill median 807.766491 ms.

The shared 16-core column-major candidate (tiles16/32/32, replicas4×4) did
not complete a model forward. Its tiny actual-device qualification passed,
and layer0 q/k/v/o executed, but gate_proj's full M128/N11008/K2048 ELF
compilation failed: a B DMA descriptor with sizes[86,64,32,32] could not be
split while preserving its shared task repeat count. That callback is unknown,
with no NPU performance price; it is not a numerical rejection or a completed
large-workload implementation.

Campaign wall was94.586706174s. Its NPU protocol receipt records32.957755749s
worker-process wall,11.389716034s dependency checks before and11.501849144s
after. Inside the worker, source hashing took3.608468330s, model load1.482669728s,
fresh original references2.621546150s, tiny qualification6.023506819s and
partial candidate capture17.777646552s. That last phase includes actual complete
shape compilation and its failure as well as partial accelerator execution;
it cannot be labeled17.78s of device execution. The shared compile_ns counter
only increases after successful compilation, so zero failure compile_ns does
not mean compilation took zero time.

Before introducing role code, all2448 original-bound Python/JSON files were
hash-verified against this attempt's provider-config and copied, with manifest,
to `artifacts/qwen-direct-high-qualification-20261202/source-snapshot`.
The old direct adapter/evaluator/preparer remain unchanged. The exact optimizer
copy is retained in the run root (frozen protocol-v2 SHA256
`f2e4e83b45bd5cf566791a7a4d42a7813b6e31f001ab755f3a73ff2e34e7b2ce`).

A new role-specific legality pass,
`/dev/shm/orbit-qwen-direct-role-compile-v1`, actually compiled all seven role
shapes using the same frozen backend. It derives choices from model geometry
and an unpriced tiny-qualified library candidate: gate/up widen n32 to n64
(repeat86→43), while down uses n16 to bound the column walk stride. All four
unique full-shape ELFs passed actual compilation; repeated q/o, k/v and gate/up
reuse the compiled artifacts. Per-role elapsed receipts include cache/proof
checks and any failing compiler subprocess via finally timing. This is legality
preparation, not a latency search or hardware performance result.

The next complete-model qualification is
`/dev/shm/orbit-qwen-direct-role-qualification-v1`, source identity
`5faf1f46561f724d2bf2aa5de78f61582cabc4f5470d3a53d82767bafa088edb`.
Its production space has15coordinates: originalCPU/all252native execution,
then independent Task/data bindings for q/k/v/o/gate/up/down, each reused across
36layers. Qualification fixes the14role coordinates at their compiled unpriced
points; it does not claim they were optimized. Raw CPU executes first. Each
new native plan still executes and prices the complete model. Tiny contexts
are drained before model execution; the role adapter admits only the registered
128-token shapes and bounds model XRT contexts at seven, recording the observed
peak and setup/close costs. The CPU-only252-boundary and context-guard fixture
passes; it is not device evidence. Full three-prompt/72KV qualification is
running and must pass before a broader joint domain is searched.

The role qualification finished (98.979215685s campaign wall). Both complete
plans executed. Original CPU median was822.97495ms and all gates passed. The
all-native plan completed every one of the252Linear calls for each of three
full36-layer prompts; all three source-operation covers passed. The actual
context peak was4, within the declared bound4, and final remaining contexts0.
Model context creation cost31.097372ms and final close18.733242ms were recorded;
tiny qualification contexts were released first. Tiny actual qualification
wall18.557183153s and complete candidate capture8.169593377s remain separate
worker stages.

Nevertheless, the full native plan is a **known numerical rejection**, not a
feasible timing result. All logit bounds pass (max errors0.203125/0.1875/0.3125;
relative L2 .0110067/.0104586/.0185405), but16/14/25KV arrays respectively
contain200/249/615 element violations, first at layer20 keys. Maximum per-array
L2 is .0250218/.0263555/.0308920; passing aggregate L2 cannot override the
pre-registered per-element gate. Formal native timings were therefore not run
and no native price was admitted. All arrays, source witnesses and exact
provider receipts are retained. All2453 bound Python/JSON files were independently
verified and snapshotted before any future implementation revision.

A short CPU-only follow-up tests original BF16 F.linear against a full-model
CPU F32 product+bias followed by one BF16 round, plus local first-layer rounding
alternatives. It is a semantic diagnosis, not accelerator performance evidence.
The acceptance policy remains unchanged. Broader role Task/data search waits
for a numerically admissible execution path or an explicitly modeled mixture
of native and original CPU roles, with every operator and bridge still present
in whole-model cost.

The CPU semantic diagnostic completed in15.731s under
`/dev/shm/orbit-qwen-cpu-rounding-diagnostic-v1`. Replacing only all original
Linear calls with CPU F32 GEMM+bias→BF16 also fails the unchanged per-element
KV policy:213/246/659 violations in17/11/21 arrays. Logit relativeL2 remains
.0109743/.0124666/.0141234. At the original first-layer inputs, single-round
outputs differ from original BF16 F.linear in only5–375 elements per role
(relativeL2 roughly1e-7–3e-5). Rounding the product toBF16 before adding bias
instead causes7k–72k differences for q/k/v and is not a justified repair.
These are clues that accumulation association and repeated BF16 boundaries can
amplify small differences through36layers; they do not prove a unique cause.
The shared real compiled HIGH body separately retains F32 accumulation across
all K tiles, with no identified internal BF16 truncation or BFP instruction.
All negative controls and numerical thresholds are preserved.

A separate, currently static14-dimensional mixed provider now permits each
role to retain its original CPU implementation or choose an actual native
Task/data binding. All252 original paths still execute. OriginalCPU remains
all-zero and is evaluated first; no all-CPU fallback is represented as native
optimization. Qualification will first test a few predeclared full-model
MLP-role mixtures. The formal source includes calls/warmup/reuse, the provider
config is a sealed CLI dependency, and formal search defaults to96 complete
plans with multiscale role-block proposals. No mixed candidate has been run yet.

Before the mixed campaign is frozen, its new worker adds actual-selected-plan
compile admission before checkpoint loading, CPU references or tiny device
qualification. A compiler rejection remains unknown and unpriced; remaining
roles are explicitly not-run. Formal search may stop after the first complete
prompt fails the unchanged numerical policy. The seven diagnostic qualification
controls instead retain all three prompts. Every priced plan still requires
all three complete73-output gates and a repeat gate on its final actual timed
forward; no early failure can be converted to a partial performance price.

Generated NPY artifacts are freshly computed and written before exact-byte
deduplication into a separate campaign-local tmpfs CAS. The provider paths,
bytes, SHA256 and sizes remain unchanged; readonly hardlinks replace duplicate
files atomically only after full hash/size and streaming byte comparisons.
CAS corruption/collision fails closed; a mutation during replacement restores
the fresh provider file. Bound inputs are never deduplicated. Deduplication,
hash checks and artifact persistence are outside the recorded model elapsed
interval and have separate wall/byte receipts. This saves storage without
reusing model execution, numerical verification or prices.

The source contract also seals a conservative pre-model RAM admission rule:
checkpoint weight bytes, actual proposed padded per-layer host layout copies,
unique native three-BO allocations, plus a2GiB reserve must fit current
MemAvailable. This is a coarse guard, not an OOM guarantee. Phase snapshots
retain worker RSS/kernel VmHWM, parent current RSS and MemAvailable, explicitly
without claiming a continuous system peak. Eighteen lightweight CPU protocol
and adversarial tests passed, including corrupted CAS, simulated hash collision,
rollback during replacement, raw-input aliases, shared-context allocation
arithmetic, compile failure before model load, and late failure revoking a price.
The seven complete mixed controls are prepared for a separately granted device
window; none of these storage/protocol tests is numerical or hardware evidence.

The seven mixed controls completed with exit0 in323.447762s under
`/dev/shm/orbit-qwen-mixed-role-qualification-v1`, source
`13d613134eb3854da6cd44ec5eea52b1bea89688615cb90dcc43f2892716db45`.
The exact frozen optimizer is activation-v4
`b124571138a6aeb9224f233b05ef51c1e8e926e79c1bde0311ba9bcd89ac1ed3`.
Before launch,3579 bound source files(76,973,037bytes) were copied and independently
hash-verified; the complete runtime binding list remains in its snapshot manifest.
OriginalCPU again passed all3prompts and the final timed gate, median868.481525ms.
All six native mixtures completed all3full-model prompts and complete source-op
covers, but every mixture failed the unchanged KV elementwise policy:

| Native roles across36layers | KV element violations, three prompts |
| --- | --- |
| gate+up+down |209 /259 /296 |
| o |200 /257 /319 |
| gate |223 /241 /287 |
| up |183 /234 /623 |
| down |186 /246 /652 |
| gate+up |197 /255 /310 |

These are six known rejections with no native price; there are no unknown
callbacks in this qualification. No formal96-plan search was launched. All native
contexts drained to0, the process exited, and the NPU lease was verified available
before handing resources back to Mixer. This leaves complete Qwen native
optimization unfinished. The frozen controls and all arrays remain available.

Worker total was108.920547s. Actual selected-plan compile preflight used3.905s,
tiny qualification4.845s, checkpoint loading10.470s, fresh reference captures17.778s,
complete candidate captures28.833s and CAS processing1.343s. The outer protocol
receipts account for309.429402s:194.346913s of full before/after dependency hashing,
115.081326s worker process execution and small request/response phases. The remaining
14.018360s lies outside those protocol receipts and is retained as residual;
it is not attributed to solver/model phases without evidence. In particular,
complete candidate captures include CPU/device work and output persistence, and
are not accelerator-only times. The seven callbacks freshly wrote3139 NPY paths;
exact-byte deduplication saved119,748,864bytes while adding109,685,376unique bytes.
Observed worker kernel peak RSS was7,078,211,584bytes and minimum sampled
MemAvailable15,697,047,552bytes. Compact exact receipts are in
`orbit-full-workload-qualification-20261202/qwen-mixed-seven-qualification.json`.

A new, not-yet-executed source-block provider is prepared in `prepare_blocks.py`,
`evaluate_blocks.py` and `block_adapter.py`; all completed controls' code bytes
remain untouched. It retains the complete model while allowing each role's
native Task to apply to an exact original contiguous layer block, leaving every
other original module on CPU. The finite source-derived prefix retains whole36,
terminal/initial singleton blocks and bounded binary source intervals, with at
most16 total Task choices including CPU per role rather than a materialized
kernel-by-block Cartesian space. Seven terminal-block controls are pre-registered
for the next qualification window. The terminal MLP follows all original KV
updates, giving a dependency-based qualification rationale; it is not a speed
prediction or a relaxation of the full-logit/all72KV policy. Every candidate
still executes all36layers/all252modulepaths. Twelve pure Python routing/domain/
protocol tests pass; no actual block-provider preparation hash, compilation,
model execution or formal96-plan search has been started. See
`experimental/qwen-full-joint-search/README-blocks.md` for the exact scope.

The terminal-block qualification completed in338.102671s, source
`22a6c8998162ee389533ff6de8d6ee642f10d1e208a47ed1893969e09de80bf5`.
All seven plans passed3complete prompts and final timed73-output checks, with
all72KV arrays bitexact. Independent F64 array checks, all252module/2646source-op
covers, request/config/timing bindings and drained contexts also passed. These
are **low-coverage qualification controls**, not the requested large-workload
optimization result: only1–3of252Linear modules(0.40–1.19%) in1of36layers(2.78%)
use native NPU. Observed3-call medians are retained without a stable speedup claim.
Following the user's explicit requirement that most or nearly all layers use
NPU, the proposed96-candidate low-coverage search was never launched. The complete
positive/negative controls remain preserved. The compact independent audit is
`orbit-full-workload-qualification-20261202/qwen-terminal-seven-independent-audit.json`.

The scope has returned to high-coverage numerical diagnosis. The actual previous
all36-native HIGH failures begin atL20KV in every prompt, with16/14/25failed arrays
and200/249/615element violations. L33values contribute140/191/287violations. All
earlierL0–19KV remain inside the frozen bounds. The separate all36 CPUF32 product
and singleBF16-round control also fails213/246/659elements. Neither fact alone
identifies a unique root cause. Per-layer distributions for both controls are
in `orbit-full-workload-qualification-20261202/qwen-high-coverage-failure-layers.json`.

A fresh diagnostic identity
`d9418c40df36acb8d33f6344921b1b6f7be553d67cf23af119339604636bb457`
completed all756actual original Linear boundaries(252×3prompts) in74.46s under
`/dev/shm/orbit-qwen-high-coverage-boundary-diagnostic-v1`. Each boundary compares
the real directBF16×BF16→F32 native product against CPUF32 and column-chunked CPUF64,
then compares their singleBF16 exits with original CPU Linear. Original CPU
outputs continue feeding the unchanged whole graph; all3complete output sets
remain bitexact. Every original input, originalBF16 output, nativeF32 product and
all disagreement coordinates are retained. No diagnostic elapsed time is a
performance price. The actual CPU dispatch is oneDNN
`brg_matmul:avx512_core_bf16`; this is not Mixer four-product arithmetic.

Native-versus-original BF16 first differs already atL0q(57/68/81elements). Across
all252original-input boundaries,38,641/38,486/38,550native exits differ from original,
compared with29,473/29,359/28,984CPUF32 exits and27,240/27,280/26,799F64-rounded exits.
The largest raw native discrepancy concentrates atL2down(K11008): relativeL2
2.27e-5–2.66e-5 and maxabs0.046–0.055 against F64, versus CPUF32 relativeL2 roughly
2e-7–3e-7. Other q/k/v/o/gate/up native relativeL2 remains roughly3e-7–9e-7. This
localizes a large-K accumulation/conditioning concern in addition to original
CPU BF16 rounding differences. It does not yet prove the causal source of full
late-KV failures or qualify a high-coverage replacement. All gates remain fixed,
and high-coverage Qwen optimization remains unfinished.

### Isolated native reduction repair (in progress)

The CPU oracle is now complete: every BF16 result in all 756 retained original
Linear boundaries (396,361,728 elements) matches the original local oneDNN result
bit for bit. This identifies the observed local arithmetic contract, not a
portable PyTorch or ideal-real-arithmetic guarantee. The contract uses independent
K1024 F32 partials, upper-then-lower BF16 pair MACs, first-partial copy, subsequent
F32 partial-plus-total merges, and the original final bias/BF16 boundary. Down's
last K partial has 768 elements. Source/provenance and all matrices are retained.

A new, isolated device implementation preserves the existing DMA microstream,
implements this ordering and partial reduction on chip, and does not return
partial sums to the CPU. It leaves every earlier negative-control source intact.
The first actual full down-shape compile exposed a flat/2D scratch-buffer ABI
mismatch. The second reached the full device link but overflowed each core's
program memory by 7,584 bytes. Both source revisions, logs and generated evidence
remain in `/dev/shm/orbit-qwen-native-reduction-compile-worst-v{1,2}`. The third
revision uses a device loop for repeated complete K blocks and explicit first
and tail blocks; the same full 128×2048×11008 ELF compiled successfully in
12.942391375 seconds. Compilation alone does not establish numerical correctness.

The final isolated runtime and its old helper/upstream dependencies are bound by
17 exact file records and copied to
`/dev/shm/orbit-qwen-native-reduction-source-v1/source-freeze.json`, identity
`bfd5587a90abb867855fa159ad11fe5f79ae909e4ac33d6d858e438eb0493ddf`.
The staged verifier requires three real device arithmetic/order goldens and all
three original worst down-projection matrices before admitting the complete
756-boundary run. A separate new whole-model driver subsequently requires those
retained arrays to be bitexact before fresh original-reference and actual
all-252-native, all-36-layer propagated execution. Ten CPU adversarial tests
cover source completeness, entry binding, retained-array mutation, signed-zero
and original final-rounding behavior. No new native numerical or performance
success is claimed until these device and full-model stages complete.

### Ordered hardware implementation: real numerical negative result

The frozen ordered implementation passed its three actual sparse device goldens
(pair order, K1024 reset, K768 tail). On the three original complete L2 down
matrices, however, 75/88/71 of 262,144 BF16 outputs still differed from the
original. This additional bitexact diagnostic is stronger than the registered
whole-model tolerance contract. Consequently a separately registered complete
model diagnostic tested the original tolerance contract directly; it did not
claim the bitexact boundary prerequisite had passed.

Two initial full-model driver runs stopped during optional CAS receipt setup,
with zero NPU calls, and remain explicit unknown setup failures in roots v1/v2.
The corrected caller passed a real fresh-NPY/CAS integration test before v3.
The complete v3 run executed all 36 layers and all 252 Transformer projection/MLP
Linears on the NPU for each of the three original prompts. Original HF attention,
RoPE, cache, residual work and final CPU `lm_head` remained in the full graph.
Source-operation coverage and 756 actual model launches are retained separately
from nine sparse qualification launches; all contexts were drained afterward.
The root is `/dev/shm/orbit-qwen-native-reduction-full-diagnostic-v3`, source
`e9606926f72490fa2a7c68b6a244476f756516ea6e6d97930066a1bd4f5f0478`.

The original full-model gates rejected this implementation for all three
prompts: 13/12/23 KV arrays had 187/250/807 element violations, starting at
layers 20/20/19. Full-vocabulary logits passed their registered thresholds
(maximum errors .21875/.21875/.25; relative L2 .012301/.012371/.015453).
There is no admitted NPU latency, post-timing gate or optimization price. The
complete wall was 66.783160463 seconds: binding/admission 4.439350s, load
1.497032s, fresh CPU captures 2.777224s, ordinary CPU warmup/timing 3.248050s,
native initialization/qualification 27.027934s, complete candidate captures
27.686306s, numerical checks .077988s, close .019651s. Candidate capture includes
first-use full-shape compilation and dispatch tracing; it is not an inference
latency measurement.

Independent full-matrix CPU diagnostics now establish that actual local
VDPBF16PS and two separate upper-then-lower FP32 FMAs produce identical F32
results for all 786,432 worst-shape outputs. The native implementation differs
in 232,171/232,236/232,107 F32 outputs, with maximum absolute errors
3.0517578125e-5/2.44140625e-4/6.103515625e-5. Thus the remaining difference is
not explained by a mistaken assumption about the local CPU pair instruction on
these actual operands. Actual native prefix replay further isolates one
ordinary MAC halfway case: both incoming partial and exact BF16 product match,
but the native result selects the lower odd F32 neighbor while CPU RNE selects
the upper even neighbor. The first mismatch in a complete prefix1–128 scan is
prefix106, within the first K1024 block, excluding a merge-only explanation.
Retained operands and F32 bits are in
`/dev/shm/orbit-qwen-native-mac-step-diagnostic-v1/isolated-exact-add.json`.
A separate new exact-integer reference kernel is being developed; no numerical
or performance success is inferred for it yet.

### Integer-only device reference: worst shape passed, full model running

A separate, newly bound implementation now computes BF16 products, FP32 RNE
updates, K1024 partials and merges using vector integer operations on the NPU.
It preserves the original DMA ABI and returns only final products; there is no
host partial-sum reduction. Its independently compiled 16-lane full-ELF device
probes passed all add/MAC/jam cases, including the observed midpoint, signed
zero, DAZ/FTZ, rescued subnormal/overflow products, gradual merge underflow and
large per-lane shifts. The actual CPU instruction supplies MAC expectations;
Python/NumPy IEEE addition and independent integer shifts supply other oracles.
One initial negative-zero probe mismatch was a CPU harness error: a synthetic
upper +0 product changed a -0 seed before the intended single MAC. The corrected
upper -0×1 identity preserves the seed; the fresh v2 run passed all 48 lanes in
three actual launches (2.530642420s). Both harness source revisions remain
snapshotted; kernel arithmetic was unchanged.

The small 32×32×2048 full ELF compiled in 6.022683171s. An initial precision
checker incorrectly ignored LLVM `invoke` calls; the actual outlined integer
functions were present. The fresh checker recognizes `call` and `invoke` and
continues rejecting floating arithmetic. The new complete source freeze has 28
files, identity `cb7d124d3b81e5981dc3a23ac0bacca6725088c0946760b8c3d6aea37667eefe`,
in `/dev/shm/orbit-qwen-native-ieee-source-v2/source-freeze.json`.

On the three real full 128×2048×11008 down matrices, this new NPU implementation
passed all 786,432 BF16 outputs. Independently retained raw F32 arrays also
match both actual CPU VDPBF16PS and separate FP32 FMA oracles in every bit.
The worst run took 30.051464424s, including 16.079276965s compilation; three
actual full matrices spent 8.372939680s in device submit/wait, indicating this
correctness reference is expensive. This diagnostic is not an optimization
price or a speed claim.

A complete756-boundary diagnostic began, but the original whole-model contract
took priority over this stronger additional diagnostic. It was interrupted by
a caught SIGINT during the next compile, with all device owners safely drained
inside the held lease. Its explicit unknown receipt records only 18/756
boundaries (all three prompts at layer0 q/k/v/o/gate/up), with 10,223,616 BF16
outputs and zero differences. It must not be reported as a passed756 run.
The new complete-model qualification therefore explicitly uses the original
full-output tolerance entry point, registers the passed worst prerequisite,
and records that full756 bitexact admission has not occurred. It executes
three complete original prompts and, only if they pass, one ordinary timed
forward with a full73-output post-timing gate (`calls=1`, `warmup=0`). This
answers numerical usability and supplies a single-call profile, not a stable
performance result. Root:
`/dev/shm/orbit-qwen-native-ieee-full-qualification-v1`.

## Full 36-layer integer NPU qualification completed

`/dev/shm/orbit-qwen-native-ieee-full-qualification-v1/complete.json` records PASS, source identity `6db07e0dfa771c27058640663d081fa4822d5b49532e5ce75b92830c6314158d`, total wall 1450.313351 s and safely drained owners. All three distinct 128-token prompts and the final timed-forward gate matched the fresh original CPU reference bit for bit for the entire 151936-value last-position logits and every element of all 72 KV arrays. The actual complete execution has 36 layers and 252 native Transformer projection/MLP Linear calls per forward; attention, RoPE, cache, residual operations and final lm_head remain the original CPU implementations. The four complete model forwards made 1008 actual NPU launches plus 9 separate tiny qualification launches. The optional 756-boundary exact diagnostic remains partial/unknown; this complete-model acceptance uses the original unchanged numerical contract and independently achieves bitexact exits.

This is a correctness qualification, not completed joint optimization or acceleration. With calls=1 and warmup=0, the whole-model timed call was 348.019130935 s versus 0.793230242 s for the fresh CPU call (about 439 times slower). Its nonoverlapping backend counters include 343.379830772 s device submit/wait, 3.394148523 s finite-source validation, 0.310915872 s input/weight uploads and 0.106607221 s output download; no compile/context setup occurred in that timed call. Captures, preparation and compilation are separately retained in stage-receipts.json. Per-call upload includes the complete 5,549,064,192 logical weight bytes; no device residency is claimed. A cheaper native product-plus-separate-add diagnostic is next, after this completed owner has drained.

## Native separate multiply/add diagnostic: counterexample retained

After the full-model owner safely drained, the frozen `experimental/qwen-native-arithmetic-probes/` sources (manifest SHA256 `120917334780c195653998d6352eeb0a45cb4cd6bc3e8327a5068d005d9d854e`) compiled four actual tiny ELFs. `/dev/shm/orbit-qwen-native-arithmetic-device-v1/complete.json` records all eight device batches completed in 1.484540259 s, source identity `7f0f7f53afdd7af95de75b765cb82ef49367eda874160b3bf3f5fb529486d114`, and owners safely drained. Completed here means observations were collected, not that any new arithmetic path was admitted. The compact-observations.json separately binds the complete receipt and verifies all retained array SHA256/size records.

Native BF16 product-only matched the exact normal finite products in both batches (32/32 and 23/23). However, native independent F32 accumulator add and separate BF16 product-plus-add both reproduced 8/32 signed odd-anchor halfway discrepancies against both actual local CPU VDPBF16PS FMA and ordinary CPU add. For the measured source midpoint, native MAC, separate mul/add and independent add all returned `0x3cd92561`, whereas both CPU references returned even `0x3cd92562`. Ordinary CPU-add comparison additionally exposes four cancellation-to-subnormal differences in the edge batch. Thus this cheaper raw separate path does not repair the demonstrated RNE discrepancy; product-underflow/overflow rescue negative controls are also retained, and no full-FMA or model correctness is claimed for it. No new model prices or search candidates were created.

## High-coverage mixed ordered-native controls

The isolated `qualify_native_role_control.py` reuses the unchanged source-bound per-role adapter and ordered-native backend freeze `bfd5587a90abb867855fa159ad11fe5f79ae909e4ac33d6d858e438eb0493ddf`. Each forward still covers every one of the original 252 Transformer Linear paths and all 36 layers; CPU roles keep their original torch.Linear method. Independent original CPU references and new candidate executions are computed for every control. Dynamic per-timed-call native count assertions, complete-source-op coverage, final actual ELF/IR provenance verification and original 73-output gates remain enabled. Lightweight source-work accounting and existing mixed-adapter CPU-preservation tests passed (four tests).

Two controls were executed with fresh identities: `/dev/shm/orbit-qwen-ordered-downCPU-control-v1` (only down_proj CPU) and `/dev/shm/orbit-qwen-ordered-upCPU-control-v1` (only up_proj CPU). Each has 216/252 native Transformer Linear calls per forward and 502,511,173,632 / 710,280,216,576 original dense Linear FLOPs = 70.7482993% native under the explicit 2MNK convention; attention, bias, lm_head and other auxiliary operators are outside this FLOP denominator but remain included in complete execution. All three original prompts were fully executed for both controls. Down-CPU failed 16/12/26 KV arrays, with first failing layers 18/20/19; up-CPU failed 17/14/25 KV arrays. Neither entered formal candidate timing or post-timing gates, so neither has a model price. Total walls were 24.010519 s and 23.501421 s, respectively; all device owners drained. This rejects these two particular high-coverage plans without weakening the original gates or implying that another placement is impossible. Compact bound receipts and retained-output hash checks are in `orbit-full-workload-qualification-20261202/qwen-ordered-high-coverage-controls.json`.
