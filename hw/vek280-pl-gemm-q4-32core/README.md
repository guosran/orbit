# ORBIT VEK280 Phase 3 / 3.5: 32-Core 2D K-Cascade AIE-ML + 4×512-bit PL Zero-DSP Q4_G32 Accelerator

Achieves **`7.95 tok/s` (`125.8 ms/tok`) Decode** and **`424.4 ms` TTFT (31 tokens)** on full 36-layer **`Qwen/Qwen2.5-3B-Instruct`** on live AMD Versal AI Edge VEK280 silicon (`xcve2802`, 300 MHz, `WNS = +0.032 ns`).

See the full engineering report at [`docs/vek280-pl-layout-engine-qwen-e2e-report.md`](../../docs/vek280-pl-layout-engine-qwen-e2e-report.md).

## 1. Hardware Build (Vitis 2024.2.2)

```bash
export XILINXD_LICENSE_FILE=/home/shiran/.Xilinx/Xilinx.lic
source /tools/Xilinx/Vitis/2024.2/settings64.sh
PLAT=/tools/Xilinx/Vitis/2024.2/base_platforms/xilinx_vek280_base_202420_1/xilinx_vek280_base_202420_1.xpfm
cd vitis

# 1. Compile 32-core 2D K-cascade AIE-ML graph (memory-safe -j1)
v++ -c --mode aie --target hw --platform "$PLAT" \
  --include ../aie --work_dir build_aie --aie.Xelfgen="-j1" \
  ../aie/orbit_aie_gemm_q4_32core_graph.cpp -o libadf.a

# 2. Synthesize 3 PL HLS kernels (all II=1, 411 MHz estimated Fmax)
v++ -c -t hw --platform "$PLAT" -k orbit_pl_act_engine_v3 ../hls/orbit_pl_act_engine_v3.cpp -o orbit_pl_act_engine_v3.xo
v++ -c -t hw --platform "$PLAT" -k orbit_pl_out_unpacker_v3 ../hls/orbit_pl_out_unpacker_v3.cpp -o orbit_pl_out_unpacker_v3.xo
v++ -c -t hw --platform "$PLAT" -k orbit_pl_wgt_q4_512 ../hls/orbit_pl_wgt_q4_512.cpp -o orbit_pl_wgt_q4_512.xo

# 3. Link & package (flat VEK280 SD boot image; --package.defer_aie_run)
v++ -l -t hw --platform "$PLAT" --config system_vek280_gemm_q4_32core.cfg \
  orbit_pl_act_engine_v3.xo orbit_pl_wgt_q4_512.xo orbit_pl_out_unpacker_v3.xo libadf.a \
  -o orbit_pl_gemm_q4_32core.xsa

v++ --package -t hw --platform "$PLAT" orbit_pl_gemm_q4_32core.xsa libadf.a \
  --package.boot_mode=sd --package.defer_aie_run --package.out_dir=pkg_out \
  -o orbit_pl_gemm_q4_32core.xclbin
```

## 2. Build Host Streamer & Cross-Compile ARM64 C++17 NEON Runtime

```bash
cd host

# Host 512-bit Fused QKV+GateUp Q4_G32 quantizer & TCP streamer
g++ -O3 -std=c++17 -fopenmp stream_qwen_q4_512_fused_weights.cpp -o stream_qwen_q4_512_fused_weights

# VEK280 ARM Cortex-A72 pure C++17 dual-core NEON runtime
/tools/Xilinx/Vitis/2024.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++ \
  -O3 -std=c++17 -march=armv8-a+simd -fno-math-errno -fno-trapping-math \
  qwen_vek280_q4_32core_fused.cpp -o qwen_vek280_q4_32core_fused -lpthread -ldl -lm
```

## 3. Deploy & Run on Live VEK280

```bash
# Upload artifacts to VEK280
scp vitis/pkg_out/BOOT.BIN vitis/orbit_pl_gemm_q4_32core.xclbin \
    host/qwen_vek280_q4_32core_fused host/run_phase3_qwen.py host/run_vek280_q4_32core_bench.py \
    petalinux@<VEK280_IP>:~/orbit_vek280_q4_32core/

# Flash BOOT.BIN on VEK280 and reboot
ssh -t petalinux@<VEK280_IP> \
  "sudo cp ~/orbit_vek280_q4_32core/BOOT.BIN /run/media/mmcblk0p1/BOOT.BIN && sudo sync && sudo /sbin/reboot"

# 1) Silicon accuracy & per-projection benchmark
ssh petalinux@<VEK280_IP> \
  "python3 ~/orbit_vek280_q4_32core/run_vek280_q4_32core_bench.py --xclbin ~/orbit_vek280_q4_32core/orbit_pl_gemm_q4_32core.xclbin"

# 2) Full Qwen2.5-3B-Instruct E2E (start VEK280 listener, then stream 2.36 GB Q4 weights from host)
ssh petalinux@<VEK280_IP> \
  "python3 -u ~/orbit_vek280_q4_32core/run_phase3_qwen.py \
     --exe qwen_vek280_q4_32core_fused \
     --xclbin ~/orbit_vek280_q4_32core/orbit_pl_gemm_q4_32core.xclbin \
     --tokenizer ~/orbit_vek280_gemm/tokenizer.json --port 19280 --max-tokens 24" &
./host/stream_qwen_q4_512_fused_weights <VEK280_IP> 19280 <path/to/qwen2.5-3b-instruct>
```
