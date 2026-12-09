# Shared actual matrix backend

`matmul.Matrix(candidate, out, mode='npu')` supplies
`matmul(A: torch.float32, B: torch.float32, name) -> torch.float32`, `qualify()`,
`finish()` and `close()`. The caller owns `/tmp/npu.lock` for construction,
qualification, all invocations and teardown. CPU emulation uses
`mode='cpu-emulation'`; it supplies no device timing or precision qualification.

The candidate has exactly `l1_m`, `l1_n`, `l2_k`, `replica_m`, `replica_n`,
`right_layout`. Core output replicas change the generated AIR forall bounds;
per-core tiles change its actual packing/reduction/vectorization. Row/column
right layouts change the actual allocated data and kernel strides. No previous
mapping or measured winner is read. Compilation still decides legality.

The public factory uses the original native IRON single-core and whole-array
generators, bound by exact source bytes. The raw minimum is8x16x8 and one output
replica, derived from the installed direct-BF16 library's4x8x8MAC and2x2microtile
steps. Whole-array replicas are4rows by1/2/4/8columns; other row counts are
explicitly excluded. All output-tile and K loops run inside the device program;
one complete BF16 MatMul takes one XRT submission, rather than a Python loop
submitting every microtile. `emulate_bf16_mmul_with_bfp16=False` is fixed.

Actual one-core and16core/column-layout tiny qualification passed on all3seeds,
including unaligned extents, broad exponents and signed cancellation. Each
checks every one of627outputs in raw BF16, public single-product BF16 and
four-product F32 modes. Exact receipts, full input/output arrays, ELF, objects,
object disassembly and LLVM are retained under `/dev/shm/orbit-common-native-high-*`.
The earlier Triton transform prototype and its failed singleton transformations
remain diagnostic source in this directory; they are not the public execution
path, and their failures are not hardware infeasibility claims.

The source is F32. Its intended approximation splits each operand into high/low
BF16 and sums four **direct** BF16 products in F32. This is not exact F32,
and cannot repair BFP truncation of a leading product. Every compiled shape must
positively identify typed `llvm.aie2p.I512.I512.ACC1024.bf.mac.conf` call
instructions in actual retained core LLVM, reject other matrix MAC/BFP calls,
and retain corresponding compiled objects/ELFs. A real small-matrix qualification
with all-element F32 and exact-BF16 checks is mandatory before public model use.
Full model logits need an independently registered oracle gate as well.

`compile_probe.py` invokes the bound native generator, compiles its actual
external kernels with embedded LLVM bitcode, verifies the positively called
BF16 arithmetic function, and compiles a complete full-reset ELF. It does not
instantiate an XRT device or dispatch.
Do not call it while another campaign is timing. Actual device use only occurs
after the root agent hands over its queue slot.

`stats` separately records matrix calls, actual native launches, compilation,
right preparation, per-call left packing and host recombination. Persistent
right preparation is a once cost which the full-plan objective must include;
it is not a free data-layout transformation. All per-call transfers/dispatch/wait
and host work belong inside the complete-model invocation interval.

BF16 source operands use the public single-product fastpath and return F32;
the caller applies bias and its original one-time BF16 output rounding.
Original HF `weight.T` column views retain the source BF16 storage with no F32
high/low weight copies. Physical row/column conversions, when necessary, are
real and counted. `candidate_space(shapes, max_candidates, source_layout)`
returns separate `task_candidates` and `data_candidates`, preserving a raw
minimum and source-native original layout. There are no historical prices or
winner inputs. `cache_root=` shares only content-bound actual kernel builds,
not selected plans or measured costs; every plan still needs a complete run.

After an accepted submission, context/run/BO owners remain live until a terminal
COMPLETED/ERROR/ABORT state. Nonterminal wait timeouts refuse new submissions;
`close()` drains while retaining those owners and the caller's lease. Wait
exceptions query state and retain/retry when completion is unknown. Callers must
convert SIGTERM into a Python exception and call `close()` in `finally` before
releasing the lease. An external SIGKILL or interpreter/native crash cannot be
made safe by this Python adapter. Official device callbacks therefore require
the cooperative/unbounded outer callback mode, not timeout-kill-and-continue.
