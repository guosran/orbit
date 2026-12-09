# NativeMatrix packed-layout extension, 2026-12-02

An isolated next-version adapter now connects generic AccessPatternLayout
proposals to common NativeMatrix **static single-core HIGH BF16** compiler input,
with actual host bit packing, exact DMA sequence proof, and an opt-in runtime
wrapper. This is CPU implementation/property evidence. No actual new ELF, NPU
output, model latency, or full-model search result is claimed.

Files are in [`experimental/native-packed-layout`](../../experimental/native-packed-layout/README.md).
Existing `common-npu-matmul/*.py`, context eviction, full-model search code,
shared compiler cache and current frozen campaign were not modified by this work.
The ongoing formal campaign owns NPU and heavy CPU; this work did not compile,
open a device, pack a full-model weight, or enumerate a full real-shape walk.

## Actual supported domain

The input is the current Task's original `orbit.native-high-compiled-matrix.v1`
precision proof and exact `input.mlir`. The adapter verifies input, arithmetic
objects and retained LLVM bytes against that proof. The original three BO sizes
must equal padded `[Mp,Kp]`, `[Kp,Np]`, and `[Mp,Np]` element counts, with original
BF16/BF16/F32 element types and legal current Task divisibility. No model shape,
latency table, or historical mapping is supplied to proposal generation.

Static single-core custom-printer DMA has literal nonnegative offsets/strides,
positive sizes/lengths and fixed runtime buffers. The B layout domain is regenerated
from every B walk of the current input. Original row-major B uses source shape
`[Kp,Np]`; original column-major B uses `[Np,Kp]`, matching actual inherited upload
bytes. Access-derived integer factor/permutation layouts may interleave tile
axes; they go beyond choosing only a whole-matrix transpose. Non-power factors
remain supported by the integer mapping rather than being mislabeled F₂ layouts.

Every admitted candidate keeps the complete ordered DMA iteration domain.
Exhaustive bounded-memory mixed-radix proof checks that each new address equals
the physical image of the corresponding old address. All B walks are covered
exactly once; unknown fields, changed ownership, duplicate/omitted walks, changed
sizes or out-of-allocation addresses fail. Only B numeric offset/stride fields
can change. All other source bytes, A/C DMA semantics, external calls, FIFO
programs, reduction grouping and kernel source stay fixed. The compiler driver
links original objects via symlinks and rechecks their exact hashes; no arithmetic
kernel is regenerated.

Host packing reshapes the complete padded uint16 BF16 allocation into its inferred
mixed-radix factors, transposes the complete factor-axis permutation and copies
those bits into a contiguous BO payload. Shape-product equality and the complete
axis permutation prove a bijection over the full allocation, including padding.
There is no float conversion in packing. The runtime retains original and packed
B tensors and uses the inherited upload path. It inherits the source BF16 matmul
and original F32 hi/lo decomposition, four products in `HH,HL,LH,LL` order, and
`((HH+HL)+LH)+LL` recombination. Packing duration is included in persistent
`right_preparation_ns`; repeated B products reuse the retained packed payload.

Rank zero uses the original runtime; nonzero layout rank requires that the current
Task's conditional proposal domain actually contains that rank. The wrapper is
opt-in and has not been added to the current full-model finite search domain.
Consumer acceptance requires actual compilation and complete output checking;
address legality alone does not imply descriptor encoding or successful placement.
Compiler failures must remain unknown unless a specific check proves the reason.

## Independent CPU evidence

The seven tests pass using the installed AIE Python environment:

```sh
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/native-packed-layout/test_backend.py
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/native-packed-layout/test_runtime.py
```

Four backend tests cover 36 complete permutations across non-power and singleton
shapes, an independent scalar address mapper and complete bijection/multiset/inverse
checks, a padded `K=13,N=27` inside a `16×32` BO, exact rewritten stream equality,
untargeted-source/arithmetic preservation, mutation/ownership/allocation rejection,
and actual existing generic-CLI proposals for both row/column physical sources.
No synthetic fixture is represented as actual compiler/precision evidence.

Three runtime tests use tiny real torch BF16 buffers and mock only dispatch.
They verify the exact packed uint16 payload reaches the inherited row/column
upload ABI, repeated payload reuse and packing accounting, inherited source
matmul/qualification methods, and actual inherited F32 product operand order and
recombination with cancellation-sensitive synthetic term values. These tests
are CPU binding properties, not NPU arithmetic or compile evidence.

Read-only inspection also accepted an actual cached single-core input at key
`83f92b94fe014abf5e034e7a2df8dff8b1c1686c39fe3d839de8c2191dc3fd83`:
original geometry `[196,768,3072,200,768,3072,8,16]`, original column-major B physical
shape `[768,3072]`, 25 B DMA walks, two bound original arithmetic objects and two
retained LLVM files. Inspection checks source/BO grammar and hashes only; no
full-shape address proof or host packing was run. Exact identities are in
[`cpu-evidence.json`](../../experimental/native-packed-layout/cpu-evidence.json).

## Evidence-backed blocker and remaining work

Actual whole-array cached input at key
`c3895141f2d0a765c8ef84cdcc4d88cc2b8daa688487f1aaecae9668cf98b229` has geometry
`[196,3072,768,256,3072,768,128,512]` and `4×8` replicas. Its runtime DMA sizes and
strides include SSA operands such as `%310`, `%266`, `%267` and `%256`, produced
by integer arithmetic inside/scoped around nested `scf.if`. The initial parser
explicitly rejects this domain. Blind token replacement, source-shape guessing,
or treating unresolved SSA as static would not prove complete element order.
A separate constant/scoped lowering plus source/physical proof is required for
whole-array layouts; this version does not claim support.

After the current device/CPU owner hands over resources, remaining validation is:
actual full-shape conditional proposals and complete address proof, measured host
packing including memory/capacity, actual descriptor/compiler checks with retained
object/LLVM identity, real BF16/F32 qualification with lease held through drain,
and independent complete-model output/whole-plan cost comparison. Until those
steps finish, neither new-layout NPU feasibility nor any speedup is established.
