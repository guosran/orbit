# Next-version common NativeMatrix packed B layouts

This isolated extension derives integer split/permutation layouts from the
**current Task's actual B DMA walks**, using existing generic AccessPatternLayout
proposals. It performs real bitwise host packing and rewrites B DMA offsets and
strides while keeping arithmetic objects, FIFO/kernel source, reduction order,
BF16 precision and F32 four-product combination unchanged. It contains no model
shape tables, measured prices or inherited winning layout.

Current support is deliberately limited to actual **static single-core HIGH**
`NativeMatrix` compiler IR with three BF16/BF16/F32 BOs. Both original row-major
and column-major B allocations are supported. The latter is interpreted as the
row-major physical source tensor `[Np,Kp]`, then permuted; this avoids silently
interpreting old column-major addresses as `[Kp,Np]`. Source logical K/N padding
remains in the full BO and undergoes the same bijection.

Whole-array SSA/runtime DMA is **explicitly unsupported** by this version. Its
input IR contains dynamically spelled SSA offsets/sizes/strides and scoped
control flow; interpreting those requires a separately proved lowering. No
unsupported Task silently falls back to row-major or CPU.

Small CPU tests (no compiler/device):

```sh
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/native-packed-layout/test_backend.py
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/native-packed-layout/test_runtime.py
```

To inspect a bound original HIGH compilation without proving/enumerating its
full addresses, use `backend.py describe PROOF OUT.json`. To regenerate the
conditional layout domain, use `backend.py propose PROOF LAYOUT_CLI NEW_OUT`.
The proposal CLI is the existing `orbit-layout-search` binary in `propose_only`
mode. Per-Task ranks missing from that domain fail explicitly.

`backend.materialize(PROOF, CANDIDATE, NEW_OUT)` proves **every ordered address**
of every B DMA (deduplicating identical walks), changes only B offset/stride
numeric fields, and produces receipts. Host packing uses `pack_bits` on the
complete uint16 view of the padded BF16 BO. The complete mixed-radix factorization
and axis permutation prove allocation-wide bijectivity; CPU properties independently
check the mapping, inverse, exact multiset, padding and DMA consumption order.

The opt-in `runtime.PackedNativeMatrix` subclass accepts `layout_rank` plus
`layout_cli`, retaining the frozen common candidate fields. Rank zero uses the
original native runtime. Nonzero ranks propose/prove/compile independently for
each actual shape/Task. `compile_driver.py NEW_OUT` verifies original and changed
AIE modules and links the **original byte-identical .o files**, without generating
new arithmetic kernels. This path has not yet been run in the current resource
window. Its compiler support remains unverified until an actual compile.

The wrapper packs actual BF16 high/low B tensors and routes the packed bits through
the inherited BO upload ABI; it does not override F32 splitting, the four-product
order/combination, or the source BF16 matmul method. Packing is cached per retained
B tensor/version and counted in `right_preparation_ns` (with a separate
`packed_right_ns` diagnostic). Full-model objective code must continue including
persistent right preparation. The caller retains `/tmp/npu.lock` for the entire
wrapper lifetime, including inherited device drain in `close()`; this module
never kills a device owner or releases the caller's lease.

No current frozen helper/campaign is edited. This is an opt-in next-version
adapter, **not an executed full-model joint search**. Full-shape address proof,
large host packing, actual compilation, NPU qualification, complete-model output
comparison and performance are pending resource handoff and execution.
See [evidence and exact limits](../../docs/evidence/orbit-native-packed-layout-extension-20261202.md).
