# ORBIT Layout Engine & VEK280 Readiness Workflow

This directory provides Python bindings (`orbit_layout_engine.py`) and a host-side
benchmark/manifest generator (`vek280_ready_benchmark.py`) backed by the pure-C++17
ORBIT Layout Engine (`include/Taskflow/LayoutEngine.h`, `lib/Taskflow/LayoutEngine.cpp`,
`tools/orbit-layout-engine/orbit-layout-engine.cpp`).

## What it solves
1. **Zero-division compiled direct-to-BO host packing** (`CompiledLayoutTransform`):
   coalesces contiguous innermost blocks into single `memcpy` spans, writes directly
   into mapped destination buffers without temporary full-tensor allocations when
   non-overlapping, and parallelizes across outer tiles.
2. **Microsecond hardware DMA BD legality pre-check** (`checkDmaWalkHardware`):
   folds affine walks losslessly and checks exact upstream MLIR-AIE register widths
   for **VEK280 (`XC2VE2802` AIE-ML)**, `NPU1`, and `NPU2` (catching e.g. Qwen `down_proj`
   20-bit Shim stride overflows in microseconds instead of 8-second failed compiles).
3. **Multi-phase layout reuse & amortization planning** (`planTensorLayouts`):
   verifies whether prefill and decode phases share one physical packed BO, checks
   exact layout equivalence across integer and F₂ `LinearLayout` representations,
   synthesizes conflict-free F₂ XOR bank-swizzle layouts for L1/MemTile SRAMs, and
   selects `Original` vs `DirectPackPerCall` vs `PersistentPacked` under memory budgets.

## Run on host (while VEK280 MAC registration is pending)
```sh
python3 experimental/vek280-layout-engine/vek280_ready_benchmark.py --target vek280 --cols 8
```

## Deploying to VEK280 once MAC is registered
The core C++17 library (`LinearLayout.cpp`, `PhysicalLayout.cpp`,
`AccessPatternLayout.cpp`, `DataLayoutSearch.cpp`, `LayoutEngine.cpp`,
`LayoutEngineCAPI.cpp`) has **zero LLVM/MLIR dependencies** and can be compiled
natively on the VEK280 ARM64 PS (`g++ -std=c++17 -O3 -pthread ...`) or cross-compiled
to pack weights directly into XRT/VEK280 device-accessible BOs.
