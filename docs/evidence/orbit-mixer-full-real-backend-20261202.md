# Complete Mixer real backend — live work

The prior 399-node ONNX/STREAM experiments do not establish an executable NPU
implementation. The old 512 native mapping attempt timed out after 300 seconds;
there is no emitted full-model ELF or NPU output. Existing Torch/ORT evidence
validates the source graph only. The analytical streaming campaigns are not
accepted as actual end-to-end performance measurements.

New implementation lives in `experimental/mixer-full-search/`. It starts from
the complete explicit-LayerNorm ONNX and its external weights, without a prior
winner or price catalogue. Every original node remains an executed operation.
The matrix backend is replaceable; all nonmatrix source operations initially
execute on the CPU. This is explicitly a heterogeneous backend, not an all-NPU
claim. Output is all 1000 classifier logits after all 12 Mixer blocks.

Source 224: 196 tokens, width 768, tokenMLP 384, channelMLP 3072,
239521888F32parameter bytes, 12601767936 MACs, 399 nodes.
Source 512: 1024 tokens, 270085024F32external weight bytes,
65834563584 MACs, 399 nodes. Weights are deterministic random data, not pretrained.

Actual source directory:
`/tmp/orbit-ram-evidence-on-disk-20261201/orbit-stream-mixer-full-v1`.
It includes original input, full Torch and ORT logits, ONNX and weights for both
resolutions. The new runtime binds their exact bytes and records all 399 executed
node ordinals on every invocation. Complete wallclock is measured directly;
operator timings are diagnostic and never summed into the objective.

Actual complete CPU diagnostic invocations passed at both resolutions:
224 median 239.913322 ms and 512 median 1219.640090 ms, each one warmup plus
three timed calls. Every call executed 399 source nodes and checked all 1000
logits against both independent Torch and ORT references. The largest absolute
error was below 8 e-7. These runs used one seeded input and earlier implementation
bytes: they are diagnostics, not the final immutable three-seed search baseline.
Roots: `/dev/shm/orbit-mixer-real-cpu-{224,512}-v1`.

The actual shared native HIGH backend has now passed fresh full-ELF compilation
and real NPU qualification at both the minimum one-core row-major mapping and a
16-core column-major mapping. Source freeze identity:
`8664d91b23a221103f74a75e595e69bb1a17f239245377957cf89e8337c7e097`.
Compact audit: `orbit-common-native-high-qualification-20261202.json` in this
directory. This is only small-matrix qualification, not a full Mixer result.
The F32 path sums four direct-BF16 products and remains an approximation; full
original-F32 output gates are mandatory. No BFP16 precision substitution is used.

The new whole-source provider uses 98 independent decisions: one Task choice and
one actual right-operand layout for each of 49 original MatMuls. Each Task starts
at the original CPU operation and can select source-derived native tiling and
output replicas. All other 350 source operations execute on CPU. This finite
hybrid backend excludes cross-call device weight retention and operator fusion.
Every price is an actual complete input-to-logits measurement, with once-only
weight/layout preparation added explicitly; no operator prices are summed.
The fixed admission gate checks every logit from three source-derived inputs
against independent Torch and unoptimized ORT (atol=rtol=1e-4, relative L2<=.03).
Top-1 and top 5 agreement are recorded as additional diagnostics. Compilation,
qualification and warmup are outside the repeated-call boundary and recorded.

Four focused CPU tests pass, including full-node LN/GELU/residual execution,
column-layout copy reuse, exact scope choices, and a forged complete-output
oracle which is rejected without a price. They do not load the device or compile.
The provider uses callback_timeout_seconds=0 so active device owners drain before
its lease can release. Fresh source identities bind all provider/common Python
bytes, original ONNX/external weights, three inputs/references and the frozen CLI.

Qwen owns the next actual compile/NPU slot for complete HIGH qualification.
Mixer 224 all 49 native MatMuls follows its release event, then ResNet. Mixer 512
and actual scoped search remain required later work. No full Mixer NPU execution
or search improvement has yet been established.

Resource observation at entry: root 4.1 GiB available, tmpfs 6.8 GiB available.
Reuse immutable source weights; new compilation products belong under
`/dev/shm`, with compact evidence only in the checkout. Expected first distinct
matrix-shape compilation is seconds to minutes each, to be measured rather
than treated as a guaranteed completion time.

Complete 224 native qualification subsequently passed at the frozen shared
16/32/32, 4 x 4, column-major mapping. Root:
`/dev/shm/orbit-mixer-native-full-224-qualification-v1/run`.
Every one of 5 complete invocations executed 399 original operations, with exactly
49 native MatMuls and 350 CPU auxiliary source operations. Total actual model
submits 980 =49×4 products×5 calls, excluding tiny qualification. Three independent
seeds passed every 1000 logit against both Torch and ORT. Largest absolute error
3.52e-6, relative L2 below 5.3e-6, all top-1/top-5 match. One timed full call was
376.317002 ms; once-only weight packing 215.970938 ms. Full worker 40.7 s included
31.0 s cold compilation. This is a backend qualification with only one timed
call, not search, a comparative benchmark, or a speedup claim.

The compact independent checks in
`orbit-mixer-native-full-224-audit-20261202.json` recompute every captured output
gate, validate every ordered original 399 node/name/backend coverage row and
all 49 native event names per invocation, and bind 6 actual compiled ELF/object/LLVM
sets. The coordinating agent independently repeated these checks in
`orbit-full-workload-qualification-20261202/orbit-mixer224-native-independent-audit.json`.
The 22 original Python files are preserved under the qualification root's
`frozen-python/`, with original/snapshot hashes in`frozen-python-index.json`.

The formal search will use NEW`prepare_bounded.py`/`provider_bounded.py`, with
192 evaluations and 98 source dimensions. Its declared policy retains at most one
live native geometry across all candidate pools. It drains/closes on transitions
and charges the actual close/serialization/context recreation inside whole-call
timing. This addresses observed context-creation failures in a different large
workload without assuming an unverified larger hardware residency capacity.
The earlier qualification had 5 model geometries resident, so its 376 ms is not a
formal performance control for this revised residency policy. All final controls
will be newly measured under the same bounded policy.

`validate_plan.py` times each of the three preregistered inputs independently,
retaining every complete output and coverage trace. CPU0, full-native control
and joint winner will receive separate frozen validation roots. The formal
bundle binds exact installed compiler/toolchain/kernel dependency bytes using
only the qualified implementation inventory, without reading mapping prices.
Actual callback/compiler wallclock remains part of total analysis time. A
source-derived DMA review uses actual upstream access patterns and installed
encoding APIs; a failed single-BD test is only a decomposition warning, never
an unsupported claim of whole-program infeasibility or a performance prior.
The actual preferred-scope trace must demonstrate opportunities across 49 scopes;
a numerical budget alone is not evidence of that coverage.

Formal context eviction additionally uses the independent
`experimental/common-npu-context/eviction.py` subclass. It invokes the unchanged
native wait/drain/close while explicitly deferring only full event-log JSON
serialization until final teardown. All accumulated events are retained;
immediate nonterminal-drain safety receipts remain enabled. The declared
`diagnostic_write_policy` is bound in the new source identity and receipts.
Two additional focused tests verify complete event persistence across evictions
and retained nonterminal owners/refused dispatch. This avoids charging repeated
large diagnostic rewrites as necessary model computation while retaining real
device drain/destruction/recreation in full clocks. The earlier qualification
is preserved with its original implementation bytes and timing boundary.

512 qualification also passed with the one-live-geometry/deferred-diagnostics
ABI. Root `/dev/shm/orbit-mixer-native-full-512-qualification-v1`: all 399 source
operations and 49 native MatMuls per call, 5 complete calls, 980 actual submits.
Every full 1000-logit three-seed Torch+ORT gate passed, max absolute error below
3.79e-6, all top-1/top-5 match. Observed context peak 1, 244 evictions. One timed call
2223.819154 ms, once packing 185.295922 ms. Total worker 40.1 s included 24.1 s cold
compilation. These are qualification observations, not a search speedup.

Formal 224 search is now actually running at
`/dev/shm/orbit-mixer-native-joint-224-v1/search-config.json`.
Identity`bcecbca114c6db24a196c2f0e068de02fa74eb617d405cbe993b02eb93dd86be`;
98 dimensions/49 scopes; 192 evaluations; 14400 s soft analysis wall;
cooperative callback timeout 0; 3 formal complete calls plus warmup and three
full input gates per callback; objective once preparation+20×complete median.
The frozen optimizer is `/tmp/orbit-graph-cli-protocol-v2/orbit-graph-search`,
SHA`f2e4e83b45bd5cf566791a7a4d42a7813b6e31f001ab755f3a73ff2e34e7b2ce`.
1231 unique real-path source/toolchain/kernel dependencies are content-bound;
34 Python sources are copied under this campaign's`frozen-python/`.
Existing actual kernel ELF cache entries can be reused only through their
content-checked proof keys; no previous mapping price or winner seeds proposals.

Actual source-only DMA review covered 160 unique shape/Task/layout combinations:
140 fit as single descriptors at every possible npu 2 shim column, 20 carry
possible decomposition warnings. Zero candidates were removed. The complete
compiler remains authoritative for those warnings.

Provider 0 is the original CPU/row-major graph and was admitted at
226.411057 ms complete median, zero once preparation, 4528.22114 ms objective.
Its callback protocol independently hashed 2.389 GB of dependencies before/after:
8.43 s total protocol callback, 4.32 s worker and 4.11 s dependency hashing. All of
that is analysis time, outside the repeated-model objective clock. Subsequent
callbacks may cold-compile multiple actual candidate kernels; partial work does
not receive a price. Search is still in progress; no final gain, scope coverage
or selected-plan validation claim is established yet.

A coordinated external build window temporarily stopped only frozen search
parent PID 2701543 with SIGSTOP. Provider 16 PID 2711018 was never signaled and
naturally completed its full callback/drain; its exited zombie state and complete
response were observed before CPU handoff. The original 192 evaluation budget and
frozen optimizer/config remain unchanged. Detailed UTC and available monotonic
observations are in campaign`orchestration-build-window-1.json`. The initial
pause monotonic timestamp was not captured and is not reconstructed. Actual
child exit is bounded by observations, not assigned a fabricated exact time.
The interval from verified idle handoff until eventualSIGCONT is explicit
external coordination waiting. Total analysis wall includes it; the stopped
parent's callback protocol span may include waiting after its child exited and
must not be interpreted entirely as provider or kernel computation.

The same frozen CLI parent resumed withSIGCONT after the external build/test
window. Its argv/start-ticks/stopped state were reverified before signaling.
Verified-idle coordination waiting was 576.456865 s; total UTC pause 674.588351 s.
Initial pause monotonic time was unavailable, so total pause is explicitly a
wall-clock observation, not fabricated monotonic duration. Budget remains 192.
Provider 16's completed response was an unknown compilation failure (not an
admitted plan); successful handoff required exited/drained ownership, not a
feasible mathematical result. The orchestration receipt records the correct
response fields.

Repeated-call clocks intentionally include provider overhead such as source
node dispatch/coverage collection and frozen `compile_shape`'s four small
implementation-file hashes/cache-key construction on every raw product. This
version does not separately instrument or subtract that hot-path hash overhead.
Native submit/wait counters alone are not the whole-model timing boundary.
No frozen backend optimization was introduced during the formal campaign.

At the 75-completed checkpoint, 64 plans were admitted and 11 had unknown compiler
outcomes; provider 0 remained best at 4528.22114 ms objective (226.411057 ms full
median). No native speedup is established. The parent search was alive after
47 minutes of actual elapsed wall including the recorded orchestration pause.
Root filesystem had 2.048 GB free and tmpfs 8.901 GB; no artifacts were deleted.
Provider 74's independent protocol profile recorded 10.316623 s total, 6.317630 s
worker and 3.998511 s before/after dependency checks over 2.389341 GB. These are
observed callback overheads, not kernel timings or a modelled layer price.
A separate read-only inotify observer preserves each newly closed compiler log
by content hash because frozen compiler retries reuse log names; it does not
change source, requests, domain, or measurements. Earlier overwritten logs are
not claimed recoverable or complete.

A second requested coordination window paused only the exact original CLI
parent PID 2701543 at2026-12-02T02:11:52.041434Z, with both Unix and monotonic
readings captured before SIGSTOP. Provider 82 PID 2748532 was never signaled;
it naturally exited and was observed as an exited zombie with no live
descendants at the handoff (Unix 1796177575328386975 ns,
perf_counter 4801853678667625 ns). Exact child exit remains observation-bounded.
The independent `orchestration-build-window-2.json` records this window for a
resource-fix build/test and seven complete Qwen qualification controls. It is
coordination, not another Mixer search evaluation or a reduced 192 budget.
The original scheduler/config/source binding remain frozen and paused pending
an explicit resume event; total wall will include the complete window.

Window 2 resumed the original verified scheduler at
2026-12-02T02:26:19.497790Z after the parent reported all seven Qwen controls
complete with zero remaining contexts and lease handoff. Recorded total pause
was 867.456349456 s by Unix wall and 867.456348836 s by monotonic clock. Only the
confirmed idle handoff-to-resume subset 804.169390385 s is separately attributable
to external coordination; the earlier natural provider drain remains included
in callback work. Both orchestration receipts must accompany final accounting.
Original CLI/config/source identity and 192 evaluation budget were reverified
unchanged before SIGCONT. The shared compiler-log observer may also observe
other users of that cache during a coordination window; final Mixer accounting
must join exact keys actually referenced by Mixer callbacks, not attribute every
shared-cache log event to this campaign.

At 100 completed full-plan callbacks, 86 were admitted and 14 unknown; the original
CPU0 remained best at 4528.22114 ms objective. No native speedup had appeared.
The original frozen search continued after window 2; no proposals, source bytes,
callback timeouts, or evaluation quotas were changed during either pause.
Independent CPU0/all 49 native-control/selected-plan three-seed timed validations
remain pending until the 192 evaluation search completes.

The 192 evaluation search subsequently completed normally: 162 admitted and 30 unknown,
FEASIBLE with unexamined assignments remaining, no optimality proof. Actual total
wall was 6219.922597 s including both coordination windows; CP-SAT solve 8.345206 s,
model build 0.015090 s, callback 6211.549972 s. Actual scope preferences covered all 49
source groups across 64 block solves (each once or twice), verified from the final
trace rather than inferred from the evaluation quota.

Provider 167 selected one native `block1.channel.fc1.matmul` (tiles 32/64/32,
replicas 4 x 8, column-major) and 48 CPU/row-major MatMuls. Its search price 4503.058535 ms
was 0.56% below CPU0's 4528.221140 ms, but the independent frozen validation did not
repeat this gain. All three plans passed all three seeds and every complete
output. CPU0 median-of-seed-medians 225.537090 ms (20-call objective 4510.741800 ms),
all 49 native control 1121.281732 ms (22572.579982 ms), selected joint 237.810377 ms
(4767.393308 ms). Thus no validated native speedup is established; original CPU
is the performance baseline. Search incumbent/price remain unchanged and final
validation was not fed back into search.

The independent numerical/source audit passed all 63 complete captures (21 per
plan), all 399 operations, all 1000 logits against both references, top-1/top-5, actual
4116 all-native-control and 84 selected-plan model submits, and all 34 Python source
snapshots. The original failed validation launch is retained separately: its
external PYTHONPATH exposed an old typing_extensions during Torch import before
device use. The successful v 2 uses the provider's normal virtual environment.
Device drain, lease reacquisition and explicit resource handoff completed at
2026-12-02T03:07:48.443138Z. No further device work was launched in this window.

Readable final findings, exact identities and all machine ledgers are linked in
[orbit-mixer-joint-224-final-report-20261202.md](orbit-mixer-joint-224-final-report-20261202.md).
Thirty unknown callbacks group into three exact compiler keys, 27 repeated
attempts. Initial stdout for two keys was overwritten by frozen log truncation;
retained later retries fail on existing output directories. The third preserves
an explicit runtime-repeat BD decomposition rejection. These remain unknown,
not global hardware infeasibility. No compiler/backend behavior was changed.
