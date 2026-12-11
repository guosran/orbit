# ORBIT VEK280 PL Hardware Layout Engine & Q4 AIE-ML Accelerator Report

**Target Hardware**: AMD Versal AI Edge **VEK280** (`xcve2802-vsvh1760-2MP-e-S`, PetaLinux 2024.2, XRT 2.18.0, `xilinx_vek280_base_202420_1`)  
**Toolchain**: AMD Vitis / Vivado / AIE Compiler **2024.2.2**  
**End-to-End Workload**: Full 36-Layer **`Qwen/Qwen2.5-3B-Instruct`** + `lm_head` (`151,936` vocab, real HuggingFace safetensors weights)  
**Date**: 2026-12-10

---

## 1. Executive Summary

Starting from ORBIT's memory-layout and DMA stride bottlenecks on AMD Versal AI Edge VEK280, we designed, synthesized, routed, and verified on **live VEK280 silicon** a complete hardware/software stack spanning:

1. **Software C++17 Layout Engine** (`include/Taskflow/LayoutEngine.h`, `lib/Taskflow/LayoutEngine.cpp`): 104 checks PASS (Release + ASan/UBSan), packing Qwen `down_proj` in `2.61 ms/layer` (`217.6×` faster than legacy `PhysicalLayout`).
2. **Hand-Written SystemVerilog RTL PL Layout Engine** (`hw/vek280-pl-layout-engine/rtl/`): bit-exact across all 4 modes in Verilator 5.020; Vivado 2024.2.2 OOC synthesis closes at **312.5 MHz (`WNS = +0.129 ns`, Fmax = 325.6 MHz)** using **3,537 LUT (0.68%) / 1,781 FF (0.17%) / 16 RAMB36E5 / 1 DSP58**.
3. **Stage 0 On-Board PL Layout Engine + 8-Lane AIE-ML Passthrough** (`hw/vek280-pl-layout-engine/`): 300 MHz (`WNS = +0.176 ns`), 6/6 live silicon tests PASS 100% bit-exact (`4.79 GB/s` = 99.7% wire speed on >20-bit strides; `6.20×` vs ARM CPU repack).
4. **Full 36-Layer `Qwen/Qwen2.5-3B-Instruct` End-to-End Autoregressive Generation on Live VEK280 Silicon** across four progressive hardware/runtime iterations (**Phase 1 → Phase 2 → Phase 3 → Phase 3.5**):
   - **Autoregressive Decode**: **`0.59 tok/s` (`1,700.1 ms/tok`) → `7.95 tok/s` (`125.8 ms/tok`)** (**`13.51×` real E2E speedup**; **`16.40×` pure PL+AIE-ML hardware speedup**: `1,315.0 ms → 80.2 ms/tok`).
   - **Prefill TTFT (`31 tokens`)**: **`3,363.6 ms → 424.4 ms`** (**`7.93×` real E2E speedup**; linear GEMM+XRT accelerated **`12.50×`**: `1,615.6 ms → 129.3 ms`, reaching **`1.47 TFLOP/s` full-model end-to-end wall throughput** and **`~2.2 TFLOP/s` hardware peak**).
   - **Effective Weight Bandwidth**: **`4.95 GB/s → 80.24 GB/s` BF16 equivalent** via **256 parallel zero-DSP IEEE-754 `Q4_G32` online dequantizers** fed by 4 native 512-bit NoC AXI ports (`22.57 GB/s` sustained physical Q4 LPDDR4).
   - **Timing & Silicon Utilization (Phase 3 @ 300 MHz)**: **`WNS = +0.032 ns` (0 violations across 356,017 paths)**, **12.10% LUT / 6.98% FF / 42.83% BRAM / 12.12% URAM / 3.58% DSP / 32 AIE-ML cores**.

---

## 2. VEK280 Physical Platform Analysis (`hw.xsa` Inspection)

Inspection of `xilinx_vek280_base_202420_1/hw/hw.xsa` (`vitis_design.bd`) revealed the exact hardware ceiling of the board:

- **Device**: `xcve2802-vsvh1760-2MP-e-S` — **304 AIE-ML cores** (`38 cols × 8 core rows`), **76 Mem Tiles** (38 MB), **520,704 LUT**, **1,041,408 FF**, **600 BRAM**, **264 URAM** (9.5 MB), **1,312 DSP58**, Dual-Core ARM Cortex-A72.
- **XRT Dedicated DRAM Bank (`group 2`, `0x50000000000`, 8 GB)** on `noc_lpddr4`:
  - Connected to **4 × 32-bit LPDDR4-3733 channels** (`ch0/ch1_lpddr4_trip2` + `ch0/ch1_lpddr4_trip3`) via **4 Memory Controller Ports (`NUM_MCP = 4`)** → **`59.1 GB/s` physical peak** (`~42–46 GB/s` realistic sustained).
  - Linux OS RAM is `1.7 GB`, SD `/` free space is `1.0 GB`; therefore all model weights are streamed over TCP directly into XRT LPDDR4 BOs in `group 2`.
- **Fixed PL Clock**: Clock Index 2 = **299.999724 MHz (300 MHz)**.

---

## 3. End-to-End Architecture Evolution

```mermaid
flowchart LR
    subgraph LPDDR4["VEK280 8 GB XRT LPDDR4 (4x32b LPDDR4-3733, 59.1 GB/s peak)"]
        A_DDR["Act BF16\n(128-bit AXI)"]
        Q4_0["Q4_G32 Port 0\n(512-bit AXI)"]
        Q4_1["Q4_G32 Port 1\n(512-bit AXI)"]
        Q4_2["Q4_G32 Port 2\n(512-bit AXI)"]
        Q4_3["Q4_G32 Port 3\n(512-bit AXI)"]
        C_DDR["Out BF16\n(512-bit AXI)"]
    end

    subgraph PL["VEK280 Programmable Logic @ 300 MHz (12.1% LUT, 32 URAM, 3.6% DSP)"]
        ACT["orbit_pl_act_engine_v3\n32-URAM Activation Cache\n(1x DDR load per m_blk)\n+ 4x m_axis_cfg (Zero RTP!)"]
        WGT["orbit_pl_wgt_q4_512\n256x Zero-DSP IEEE-754 Q4->BF16\n(153.6 GB/s BF16 peak, II=1)"]
        OUT["orbit_pl_out_unpacker_v3\n8-Lane Parallel Drain (128 cyc)\n+ 512-bit Burst Writeback"]
    end

    subgraph AIE["AIE-ML Array (32 / 304 Cores, 4x8 2D K-Cascade)"]
        K0["K-Stage 0\n8 Cores"] -->|512b 1GHz Cascade| K1["K-Stage 1\n8 Cores"]
        K1 -->|512b 1GHz Cascade| K2["K-Stage 2\n8 Cores"]
        K2 -->|512b 1GHz Cascade| K3["K-Stage 3\n8 Cores"]
    end

    A_DDR --> ACT
    ACT -->|"4x 128b PLIO (19.2 GB/s) + 4x cfg"| K0
    ACT --> K1
    ACT --> K2
    ACT --> K3
    Q4_0 & Q4_1 & Q4_2 & Q4_3 --> WGT
    WGT -->|"32x 128b PLIO (153.6 GB/s BF16)"| K0 & K1 & K2 & K3
    K3 -->|"8x 128b PLIO"| OUT
    OUT --> C_DDR
```

### Key Architectural Innovations

1. **Zero-DSP IEEE-754 Bit-Exact `Q4_G32` Online Dequantizer**:
   - Group size 32, symmetric signed 4-bit weights (`-8..+7`) with BF16 scale (`3.56×` compression vs BF16).
   - Pure fabric `8×4`-bit mantissa product + exponent normalize + round-to-nearest-even (`dequant_int4_bf16`): verified exhaustively across **1,019,904** normal BF16 × int4 combinations with **0 mismatches and 0 DSP58s**.
   - Phase 3 runs **256 dequantizers in parallel at 300 MHz** (`76.8B dequants/s = 153.6 GB/s` BF16 peak) using only **9.75% PL LUT** and **0 extra DSPs**.
2. **Stream-Fed Dynamic `k_steps` (`plio_cfg`) Eliminating XRT Async RTP Deadlocks**:
   - XRT 2.18 `adf::async` RTP updates deadlock on the 2-slot ping-pong lock when updated repeatedly on flat VEK280 platforms, and `xrtGraphEnd()` terminates AIE `main()` until reboot.
   - Replacing RTP with 32-bit AXI-Stream `plio_cfg` (1 word per output tile) eliminates all RTP locks forever and switches seamlessly between `K=2048` and `K=11008` in a single hardware call (verified with 0 hangs across >6,000 consecutive calls).
3. **2D `4 (K-Cascade) × 8 (N-Parallel) = 32-Core` AIE-ML Array**:
   - Super-tile `[M=32, K_SUPER=256, N_BLOCK=256]` divides **every** Qwen2.5-3B projection (`K=2048/11008`, `N=256/2048/11008`) with **zero padding waste**.
   - All 32 cores accumulate `k_steps` independently in local 4 KiB FP32 `acc_mem`, then perform a single 64-cycle (`64 ns`) 512-bit hardware cascade reduction at the end of the K-loop — requiring **only 8 output PLIOs** for 32 cores.
4. **32-URAM On-Chip Activation Cache (`orbit_pl_act_engine_v3`)**:
   - Caches the entire `A[32, K]` tile (up to `K=16,384` = 1 MiB) once per `m_blk` in 32 URAMs (12.1% of VEK280 URAM), eliminating **100% of LPDDR4 activation reads** across all `n_blocks` (up to `594` for `lm_head`) and boosting Prefill `M=32` linear throughput by `3.5×–4.8×`.
5. **Phase 3.5 Zero-Rebuild Software Fusion + Dual-Core ARMv8 NEON Runtime**:
   - Concatenating per-port Q4 tiles along `N` fuses `Q/K/V` (`[2048, 2560]`) and `Gate/Up` (`[2048, 22016]`) with zero FPGA rebuild and bit-exact math, cutting hardware calls/token from **433 → 253 → 145**.
   - Persistent 2-core spin-wait thread pool + explicit `<arm_neon.h>` 128-bit coalesced DMA loads/stores (`vld1q_u16`/`vst1q_u16`) cut ARM Decode non-linear time to **`13.3 ms/tok`** (`10.6%` of total Decode time).

---

## 4. Real VEK280 Silicon Benchmarks

### 4.1 Full 36-Layer `Qwen/Qwen2.5-3B-Instruct` End-to-End Generation

- **Prompt (31 tokens)**: `"What is an FPGA? Answer in one short sentence."`
- **Phase 1 Output (BF16, 20 tokens)**: `"FPGA stands for Field-Programmable Gate Array, a semiconductor integrated circuit that can be configured"`
- **Phase 2 / 3 / 3.5 Output (`Q4_G32`, 24 tokens — 24/24 bit-identical across all three Q4 builds)**:  
  `"Field-Programmable Gate Array is a configurable semiconductor that can have its circuits configured by a user via a software tool"`

| Metric (`Qwen/Qwen2.5-3B-Instruct`, 36 layers + `lm_head`) | Phase 1<br>8-Core BF16 + Python | Phase 2<br>8-Core 128b Q4 + ARM C | Phase 3<br>32-Core 4×512b Q4 + URAM | **Phase 3.5**<br>**+ Fused QKV/GateUp + NEON Pool** | Speedup<br>(P3.5 vs P1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decode E2E Latency / Throughput** | `1,700.1 ms/tok`<br>(`0.59 tok/s`) | `322.1 ms/tok`<br>(`3.10 tok/s`) | `170.8 ms/tok`<br>(`5.86 tok/s`) | **`125.8 ms/tok`**<br>**(`7.95 tok/s`)** | **13.51×** |
| ├─ Decode Pure PL+AIE-ML HW | `1,315.0 ms` | `225.5 ms` | `79.9 ms` | **`80.2 ms`** (63.8%) | **16.40×** |
| ├─ Decode XRT + DMA Sync | `~290 ms` | `38.1 ms` | `49.4 ms` | **`32.3 ms`** (25.7%) | **~9.0×** |
| └─ Decode ARM Non-Linear Ops | `~95 ms` | `58.5 ms` | `41.4 ms` | **`13.3 ms`** (10.6%) | **~7.1×** |
| **Prefill TTFT (31 tokens)** | `3,363.6 ms` | `1,600.3 ms` | `683.1 ms` | **`424.4 ms`** | **7.93×** |
| ├─ Prefill GEMM + XRT | `1,615.6 ms` | `667.4 ms` | `172.0 ms` | **`129.3 ms`** (`1.47 TFLOP/s` wall) | **12.50×** |
| └─ Prefill ARM Non-Linear Ops | `1,748.0 ms` | `932.9 ms` | `511.1 ms` | **`295.2 ms`** | **5.92×** |
| **HW Calls per Token** | `433` | `253` | `253` | **`145`** | **-66.5%** |
| **XRT LPDDR4 Weight Footprint** | `6.98 GB` | `2.36 GB` | `2.36 GB` | **`2.36 GB`** | **2.96×** |
| **Peak Decode Effective BF16 BW** | `4.95 GB/s` | `27.76 GB/s` | `80.24 GB/s` | **`80.24 GB/s`** (`22.57 GB/s` Q4 DDR) | **16.21×** |

### 4.2 Per-Projection Silicon Kernel Benchmarks (Phase 3, 32-Core `Q4_G32`)

Accuracy vs exact Q4 reference: **`cos_sim = 0.999996`** (`q_proj`) and **`0.999997`** (`down_proj`); vs FP32 reference: **`0.995604`** (`q_proj`) and **`0.995338`** (`down_proj`).

| Projection | Shape `[K, N]` | Decode `M=1` HW (ms) | Decode `M=1` Q4 DDR (GB/s) | Decode `M=1` PL BF16 (GB/s) | Prefill `M=32` Wall incl. XRT (ms) | Prefill `M=32` Wall GFLOP/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q_proj` | `[2048, 2048]` | `0.122` | `19.38` | `68.90` | `0.524` | `512.3` |
| `k_proj` | `[2048, 256]` | `0.036` | `8.18` | `29.10` | `0.423` | `79.3` |
| `v_proj` | `[2048, 256]` | `0.037` | `8.03` | `28.54` | `0.419` | `80.1` |
| `o_proj` | `[2048, 2048]` | `0.122` | `19.28` | `68.54` | `0.519` | `517.2` |
| `gate_proj` | `[2048, 11008]` | `0.562` | **`22.57`** | **`80.24`** | `1.037` | **`1,391.4`** |
| `up_proj` | `[2048, 11008]` | `0.568` | `22.31` | `79.34` | `1.056` | `1,366.3` |
| `down_proj` | `[11008, 2048]` | `0.577` | `21.98` | `78.14` | `1.108` | `1,302.2` |
| **36 Layers Total** | — | **`72.9 ms`** | — | — | **`183.1 ms`** (Python XRT) | — |

### 4.3 Post-Route Vivado 2024.2.2 Timing & Resource Utilization (`xcve2802`)

| Build | Clock | WNS (ns) | LUT | FF (REG) | BRAM | URAM | DSP58 | AIE-ML Cores |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hand-Written SV RTL (OOC) | `312.5 MHz` | `+0.129` | `3,537 (0.68%)` | `1,781 (0.17%)` | `16 (2.67%)` | `0` | `1 (0.08%)` | — |
| Stage 0 PL Layout + 8-Lane AIE | `300 MHz` | `+0.176` | — | — | — | — | — | `8` |
| Phase 1 (8-Core BF16 GEMM) | `300 MHz` | `+0.341` | `15,610 (3.01%)` | `21,450 (2.06%)` | `51 (8.50%)` | `0` | `54 (4.12%)` | `8` |
| Phase 2 (8-Core 128b Q4) | `300 MHz` | `+0.111` | `21,382 (4.13%)` | `25,306 (2.45%)` | `108 (18.00%)` | `0` | `52 (3.96%)` | `8` |
| **Phase 3 (32-Core 512b Q4 + URAM)** | **`300 MHz`** | **`+0.032`** | **`62,367 (12.10%)`** | **`71,369 (6.98%)`** | **`257 (42.83%)`** | **`32 (12.12%)`** | **`47 (3.58%)`** | **`32`** |

---

## 5. Repository Structure & Reproducibility

### Directory Map
- `include/Taskflow/LayoutEngine.h`, `lib/Taskflow/LayoutEngine.cpp`, `lib/Taskflow/LayoutEngineCAPI.cpp`, `tools/orbit-layout-engine/`, `test/TaskflowGeneric/layout-engine.cpp`: Software C++17 Layout Engine + C ABI + CLI + tests.
- `experimental/vek280-layout-engine/`: Python bridge and host microbenchmark for `LayoutEngine`.
- `hw/vek280-pl-layout-engine/`: Hand-written SystemVerilog RTL + Verilator testbench + Vivado OOC synth TCL + Stage 0 PL/AIE passthrough overlay.
- `hw/vek280-pl-gemm/`: Phase 1 (4-port BF16 PL Layout Engine + 8-core AIE-ML GEMM + Qwen E2E Python runtime).
- `hw/vek280-pl-gemm-q4/`: Phase 2 (4×128b PL Zero-DSP Q4 Dequantizer + `plio_cfg` dynamic `k_steps` + 8-core AIE-ML v2 + ARM64 C99 `qwen_arm_ops.c`).
- `hw/vek280-pl-gemm-q4-32core/`: **Phase 3 / 3.5 Production Accelerator** (32-core 2D K-cascade AIE-ML + 4×512b PL Zero-DSP Q4 Dequantizer + 32-URAM Activation Cache + 8-lane 512b Unpacker + Pure C++17 Fused NEON Runtime).

### Build & Run (Phase 3.5 Production Stack)
See [`hw/vek280-pl-gemm-q4-32core/README.md`](../hw/vek280-pl-gemm-q4-32core/README.md) for step-by-step Vitis 2024.2.2 build, memory-safe linking (`synth.jobs=1, impl.jobs=1, general.maxThreads=2` for 27 GB hosts), board flashing, and live Qwen2.5-3B-Instruct E2E execution commands.
