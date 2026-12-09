# Qwen BF16 decode mapping follow-up — static source inspection

2026-12-02. This note inspects local retained sources only. No compiler, model, device command, or new performance experiment was run. It does not change the frozen generation campaign.

The current physical M=64 is a **selected mapping minimum**, not an established hardware minimum. The lowest-change follow-up is `l1_m=8, replica_m=4`, giving physical M=32 while preserving the existing N/K tiles, column counts, BF16 arithmetic family and all prefill weight representations. Compilation, positive precision inspection, real numerical qualification and timing would still be required.

## Where 64 comes from

[`NativeMatrix.geometry()`](/home/shiran/project/orbit/experimental/common-npu-matmul/native.py:43) rounds M to a multiple of `l1_m * replica_m`. Current [attention config](/home/shiran/project/orbit/artifacts/qwen-decode-joint-v1/compile/q_proj-config.json:2) is `(m,n,k,rows,cols)=(16,32,32,4,4)`; [FFN config](/home/shiran/project/orbit/artifacts/qwen-decode-joint-v1/compile/gate_proj-config.json:2) is `(16,32,256,4,8)`. Logical M=1 consequently becomes64 in both.

The upstream [whole-array generator](/home/shiran/project/aie-toy/vendor/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py:148) fixes four compute rows; its runtime [requires](/home/shiran/project/aie-toy/vendor/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py:300) `M % (m*4)==0`, `K % k==0`, and `N % (n*cols)==0`. Its workers zero each output tile and accumulate K tiles in order. Changing logical M alone cannot remove this physical-row requirement.

The current decode [compiler](/home/shiran/project/orbit/experimental/qwen-decode-joint/compile.py:132), [composed runtime](/home/shiran/project/orbit/experimental/qwen-decode-joint/composed_runtime.py:35), activation proof and stage budgets explicitly bind64; they must remain intact. A future experiment needs separate sources/proofs/budgets, rather than passing a new candidate through the frozen artifacts. The [initial prepare contract](/home/shiran/project/orbit/experimental/qwen-decode-joint/prepare.py:49) also deliberately requires decode candidates to equal prefill candidates; a separately versioned contract would need to permit independent decode mappings.

## What smaller tiles the existing direct BF16 kernel permits

The installed [AIE2P MAC table](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/python/aie/iron/kernels/linalg.py:99) exposes native BF16→F32 primitive geometry `(r,s,t)=(4,8,8)`. The vectorized kernel uses a 2×2 expansion: [factory checks](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/python/aie/iron/kernels/linalg.py:647) and [C++ static assertions](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/include/aie_kernels/linalg/mm_aie2p.h:390) require `m%8==0`, `k%8==0`, `n%16==0`. Thus m=8 is supported by the existing source family; m=4/1 is not supported by this vectorized wrapper. The primitive's four rows do not prove that the hardware cannot implement another single-row algorithm.

[`native.validate()`](/home/shiran/project/orbit/experimental/common-npu-matmul/native.py:15) agrees with these tile multiples. It admits only `(replica_m,replica_n)=(1,1)` or `(4,1/2/4/8)`, and a necessary local-memory estimate

`4*(m*k+k*n) + 8*m*n + 3328 <= 65536` bytes.

| Source-compatible candidate | Physical M for logical1 | Necessary per-core memory estimate | Existing B representation |
|---|---:|---:|---|
| Attention `(8,32,32,4,4)` |32|10,496B|Same original W[N,K] shared BO |
| Attention `(8,32,32,4,8)` |32|10,496B|Same original W[N,K]; different per-column taps |
| FFN `(8,32,256,4,8)` |32|46,336B|Same gate/up original BOs and down packed BO |
| Attention single core `(8,32,32,1,1)` |8|10,496B|Original W[N,K] can be consumed by single-core generator |
| FFN single core `(8,32,256,1,1)` |8|46,336B|Original gate/up fit; existing packed-down representation is incompatible |

All current N/K dimensions divide the listed whole-array tile factors, including N=256 for k/v at eight columns and K=11008 for down at k=256. These are source-legality observations, not successful compilation/resource placement claims. Native compilation explicitly chooses the [single-core generator for replica_m=1](/home/shiran/project/orbit/experimental/common-npu-matmul/native_compile.py:33), which requires M divisible by m and creates one worker; it does not provide a one-row×eight-column array by changing the candidate fields.

Changing only replicas to `(1,1)` while retaining m=16 gives physical M=16, not 64. Its matrix arithmetic specialization has the same m/n/k and can in principle retain the existing arithmetic object; transport and schedule still need fresh compilation/proof. This single-core control loses the same column parallelism described below, and packed down remains incompatible with the unmodified single-core transport. The upstream whole-array function also exposes a scalar option, but the current compiler fixes `scalar=False`; selecting scalar arithmetic is a different path and is not evidence for a native-MMUL M=1 kernel.

The full [NPU2 target model](/home/shiran/project/aie-toy/vendor/mlir-aie/include/aie/Dialect/AIE/IR/AIETargetModel.h:1238) has four compute rows and eight columns, so the current admitted whole-array mappings request4/8/16/32 compute workers. The generator also rejects [column counts above the target capacity](/home/shiran/project/aie-toy/vendor/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py:183). This does not establish routing, DMA or placement success for every nominally legal mapping.

## Weight reuse, activation and likely experimental scope

The [packed-down layout](/home/shiran/project/orbit/experimental/qwen-whole-packed/layout.py:6) depends on `(n,k,cols,right_layout)`, not m or the number of A rows. Keeping `(32,256,8,column-major)` permits byte-identical reuse of all 36 existing packed-down BOs; the adapter already [checks exactly those layout fields](/home/shiran/project/orbit/experimental/qwen-decode-joint/adapter.py:196). Changing only m to 8 therefore does not require another 1.62GB packed copy. The B-only [transport override](/home/shiran/project/orbit/experimental/qwen-whole-packed/whole_array/whole_array.py:12) remains a contiguous per-column stream. Changing columns or K/N tile sizes would require a different down layout, a proven transport conversion, or repacking; it is not safe to reinterpret the current BO.

The existing [activation design](/home/shiran/project/orbit/experimental/qwen-ffn-chain/activation_v3.py:18) uses four workers and fixed1024-element arithmetic calls. At M=32, `32*11008/(4*1024)=86` calls per worker exactly: new activation transport IR could retain that arithmetic object, with a new shape proof. At M=8 this quotient is21.5, so the same four-worker/full-tile activation transport would not cover the tensor exactly. A single-core FFN experiment therefore needs an explicit activation tail/padding or another worker/tile arrangement. Current frozen runtime checks would reject it.

For physical M=32, linear scaling predicts **capacity**, not speed: standard A/C-only stage3,063,808B; composed attention plus X/G/U/H/Y stage4,472,832B. Both still have logical M=1 and would execute31 zero rows. New m=8 matrix objects must be compiled and inspected; changing the DIM_M specialization prevents the current compiler's exact-old-object reuse check from being assumed. BF16 inputs, F32 accumulation and `emulate_bf16_mmul_with_bfp16=False` can remain the same, but bitwise output identity is not established statically.

Reducing m halves redundant row arithmetic and A/C/activation capacity for the whole-array path. It does **not** halve full B traffic, launch count, configuration count, CPU attention/head work or host dispatch. Single-core mappings reduce row padding further but also remove column parallelism and distributed memory bandwidth. A one-row×eight-column generator might retain that parallelism, yet `(1,8)` is outside the current validator and whole-array topology and would be a separate implementation experiment. No speedup, CPU crossover, or preferred final mapping follows from this inspection.

## 对 Orbit 表达与搜索的直接启示

完整生成应以 `T_prepare + T_prefill + Σ T_decode(context_length)` 为目标，而不是把prefill最快的Task映射直接继承到decode。已测的M64实现正是一个反例：prefill更快，单token阶段却执行大量补零工作。当前正式campaign是固定候选扩展，不是上述联合目标已经自动搜索完成的证据。

在Orbit图中，prefill与decode可采用不同Task tiling，同时引用同一个持续存活的权重Data版本。是否能够复用既有BO，应比较实际物理布局映射和消费ABI，不能只比较整个Task候选是否相同。此例packeddown的布局键不含M tile，因此`l1_m=16→8`可以先作为“改变Task、保持权重Data表示”的候选；改变N/K tile或列分片则需要显式新增重排/搬运节点、额外内存和一次性费用。合法性仍需编译和设备资格证明。

搜索可先用精确布局等价检查剪掉不必要的重排，再以实际生成长度组合各阶段费用，选择保留哪种权重表示。更激进的单tokenkernel或不同阵列拓扑需要后端新增执行实现；图能表达这一候选，不等于当前编译器已经能生成它。这里的方向由代码与测量支持，具体候选的速度尚未实测。
