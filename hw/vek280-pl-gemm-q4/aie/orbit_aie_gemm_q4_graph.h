#pragma once
#include "aie_bf16_gemm_v2.h"
#include <adf.h>

// 8-Core AIE-ML BF16 GEMM Graph v2 (Zero-RTP, Stream-Fed k_steps, 38.4 GB/s Weight PLIO)
class OrbitAieGemmQ4Graph : public adf::graph {
public:
  static constexpr int kNumCores = 8;

  adf::input_plio plio_a;
  adf::input_plio plio_cfg;
  adf::input_plio plio_b[kNumCores];
  adf::output_plio plio_c[kNumCores];
  adf::kernel k_core[kNumCores];

  OrbitAieGemmQ4Graph() {
    plio_a = adf::input_plio::create("plio_a", adf::plio_128_bits, "data/in_a.txt", 300.0);
    plio_cfg = adf::input_plio::create("plio_cfg", adf::plio_32_bits, "data/in_cfg.txt", 300.0);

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

      k_core[i] = adf::kernel::create(aie_bf16_gemm_core_v2);
      adf::source(k_core[i]) = "aie_bf16_gemm_v2.cc";
      adf::runtime<adf::ratio>(k_core[i]) = 0.9;

      adf::connect(plio_a.out[0], k_core[i].in[0]);
      adf::connect(plio_b[i].out[0], k_core[i].in[1]);
      adf::connect<adf::stream>(plio_cfg.out[0], k_core[i].in[2]);
      adf::connect(k_core[i].out[0], plio_c[i].in[0]);
    }
  }
};
