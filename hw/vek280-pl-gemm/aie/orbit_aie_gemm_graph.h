#pragma once
#include "aie_bf16_gemm_kernel.h"
#include <adf.h>

// 8-Core AIE-ML BF16 GEMM Graph for VEK280 (N_block = 8 x 32 = 256 cols/wave)
//   - 1 shared 128-bit Activation PLIO (plio_a) hardware-broadcast to all 8 cores
//   - 8 parallel 128-bit Weight PLIOs (plio_b0..7) fed by 4-port 19.2 GB/s PL Weight Engine
//   - 8 parallel 128-bit Output PLIOs (plio_c0..7) drained by PL Output Unpacker
//   - 1 shared runtime parameter (rtp_k_steps) supporting arbitrary K = 64 * k_steps
class OrbitAieGemmGraph : public adf::graph {
public:
  static constexpr int kNumCores = 8;

  adf::input_plio plio_a;
  adf::input_plio plio_b[kNumCores];
  adf::output_plio plio_c[kNumCores];
  adf::input_port rtp_k_steps[kNumCores];
  adf::kernel k_core[kNumCores];

  OrbitAieGemmGraph() {
    plio_a = adf::input_plio::create("plio_a", adf::plio_128_bits, "data/in_a.txt", 300.0);

    const char *kBNames[kNumCores] = {
        "plio_b0", "plio_b1", "plio_b2", "plio_b3",
        "plio_b4", "plio_b5", "plio_b6", "plio_b7"};
    const char *kCNames[kNumCores] = {
        "plio_c0", "plio_c1", "plio_c2", "plio_c3",
        "plio_c4", "plio_c5", "plio_c6", "plio_c7"};

    for (int i = 0; i < kNumCores; ++i) {
      plio_b[i] = adf::input_plio::create(
          kBNames[i], adf::plio_128_bits,
          "data/in_b" + std::to_string(i) + ".txt", 300.0);
      plio_c[i] = adf::output_plio::create(
          kCNames[i], adf::plio_128_bits,
          "data/out_c" + std::to_string(i) + ".txt", 300.0);

      k_core[i] = adf::kernel::create(aie_bf16_gemm_core);
      adf::source(k_core[i]) = "aie_bf16_gemm_kernel.cc";
      adf::runtime<adf::ratio>(k_core[i]) = 0.9;

      // Broadcast A activation tile to all 8 AIE-ML cores; dedicated B/C per core.
      adf::connect(plio_a.out[0], k_core[i].in[0]);
      adf::connect(plio_b[i].out[0], k_core[i].in[1]);
      adf::connect(k_core[i].out[0], plio_c[i].in[0]);
      adf::connect<adf::parameter>(rtp_k_steps[i], adf::async(k_core[i].in[2]));
    }
  }
};
