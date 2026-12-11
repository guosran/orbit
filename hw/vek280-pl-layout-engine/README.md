# ORBIT VEK280 Programmable Logic (PL) Hardware Layout Engine

Synthesizable SystemVerilog RTL + Vitis HLS C++ hardware layout engine for
**AMD Versal AI Edge VEK280 (`XC2VE2802`: AIE-ML + Programmable Logic)**.

## Architecture
Sits directly on the VEK280 FPGA fabric between **Versal NoC AXI4-MM (LPDDR5)**
and **AIE-ML ShimPL 128-bit AXI4-Stream (`PLIO`)** ports, controlled at runtime
over **AXI4-Lite** (no FPGA bitstream rebuild when ORBIT changes shape/tiling/layout):

- **Mode 0 (`MODE_DIRECT_SG`)**: 4D nested 48-bit hardware Address Generator +
  contiguous AXI4-MM burst splitter (4KB & `ARLEN<=255` compliant) -> up to 8
  parallel 128-bit `PLIO` lanes. Completely bypasses AIE2 ShimNOC 20-bit BD stride
  limits (e.g., Qwen2.5-3B `down_proj` 5.64 MB stride) with **0 extra DRAM**
  (saves 1.51 GiB across 36 layers) and **0 ms CPU packing**, while keeping all
  12 VEK280 ShimNOC columns free.
- **Mode 1 (`MODE_PINGPONG_XPOSE`)**: Double-buffered 8-way row-banked BRAM/URAM
  repacker performing **II=1 (128-bit/cycle, zero inter-tile bubble)** 16-bit BF16
  2D tile transpose while overlapping DDR fill of tile `t+1` with `PLIO` emission
  of tile `t`.
- **Mode 2 (`MODE_PINGPONG_SWIZZLE`)**: **II=1** hardware F₂ XOR bank-conflict-free
  swizzle matching ORBIT `LinearLayout` bit maps.
- **Mode 3 (`MODE_STREAM_ZEROPAD`)**: On-the-fly decode activation zero-padding
  (`M=1 -> M=32/64`), reducing decode DDR reads by 32x–64x.

## Directory Layout
- `rtl/`: Synthesizable SystemVerilog (`orbit_pl_layout_pkg.sv`,
  `orbit_pl_layout_ctrl.sv`, `orbit_pl_addr_gen.sv`, `orbit_pl_tile_repacker.sv`,
  `orbit_pl_layout_engine_top.sv`)
- `hls/`: Vitis HLS C++ equivalent (`orbit_pl_layout_engine_hls.cpp`)
- `vitis/`: VEK280 `v++ --link` connectivity (`system_vek280.cfg`) & `Makefile`
- `sim/`: Verilator 5.020 cycle-accurate testbench (`tb_orbit_pl_layout_engine.cpp`)
  linked directly against ORBIT C++ `PhysicalLayout` / `LinearLayout` oracles
- `bridge/`: ORBIT-to-PL AXI4-Lite descriptor emitter (`emit_pl_descriptors.py`)

## Quick Verification (Host, no Vivado required)
```sh
cd hw/vek280-pl-layout-engine/vitis
make lint
make sim
python3 ../bridge/emit_pl_descriptors.py
```

## Build on VEK280 once Vitis 2024.2 & MAC registration are ready
```sh
source /tools/Xilinx/Vitis/2024.2/settings64.sh
cd hw/vek280-pl-layout-engine/vitis
make hls-xo
```
