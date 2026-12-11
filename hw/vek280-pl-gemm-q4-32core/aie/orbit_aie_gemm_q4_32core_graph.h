#pragma once
#include <adf.h>
#include <string>
#include "aie_bf16_gemm_v3.h"

// ORBIT VEK280 Phase 3: 32-Core 2D Cascade AIE-ML BF16 GEMM Graph
//   - 4 K-cascade stages (s=0..3) x 8 N-parallel columns (n=0..7) = 32 AIE-ML cores
//   - 32 x 128-bit weight PLIOs = 153.6 GB/s BF16 @ 300 MHz!
//   - 4  x 128-bit activation PLIOs (1 per K-slice, broadcast to 8 N-cores)
//   - 4  x 32-bit dynamic k_steps config PLIOs (1 per K-slice, fanout=8, ZERO RTP locks!)
//   - 8  x 128-bit output PLIOs (only final K-stage writes outC!)
class OrbitAieGemmQ432CoreGraph : public adf::graph {
public:
  static constexpr int K_STAGES = 4;
  static constexpr int N_LANES  = 8;

  adf::input_plio  in_a[K_STAGES];
  adf::input_plio  in_cfg[K_STAGES];
  adf::input_plio  in_b[K_STAGES][N_LANES];
  adf::output_plio out_c[N_LANES];

  adf::kernel k_core[K_STAGES][N_LANES];

  OrbitAieGemmQ432CoreGraph() {
    for (int s = 0; s < K_STAGES; ++s) {
      in_a[s] = adf::input_plio::create(
          "plio_a" + std::to_string(s), adf::plio_128_bits,
          "data/in_a" + std::to_string(s) + ".txt");
      in_cfg[s] = adf::input_plio::create(
          "plio_cfg" + std::to_string(s), adf::plio_32_bits,
          "data/in_cfg" + std::to_string(s) + ".txt");
    }

    for (int n = 0; n < N_LANES; ++n) {
      out_c[n] = adf::output_plio::create(
          "plio_c" + std::to_string(n), adf::plio_128_bits,
          "data/out_c" + std::to_string(n) + ".txt");

      for (int s = 0; s < K_STAGES; ++s) {
        in_b[s][n] = adf::input_plio::create(
            "plio_b_k" + std::to_string(s) + "_n" + std::to_string(n),
            adf::plio_128_bits,
            "data/in_b_k" + std::to_string(s) + "_n" + std::to_string(n) + ".txt");

        if (s == 0) {
          k_core[s][n] = adf::kernel::create(aie_bf16_gemm_kfirst);
        } else if (s < K_STAGES - 1) {
          k_core[s][n] = adf::kernel::create(aie_bf16_gemm_kmid);
        } else {
          k_core[s][n] = adf::kernel::create(aie_bf16_gemm_klast);
        }

        adf::source(k_core[s][n]) = "aie_bf16_gemm_v3.cc";
        adf::runtime<ratio>(k_core[s][n]) = 0.9;

        // Activation (broadcast across 8 N-lanes) + Weight (dedicated PLIO) + Dynamic k_steps
        adf::connect(in_a[s].out[0],   k_core[s][n].in[0]);
        adf::connect(in_b[s][n].out[0], k_core[s][n].in[1]);

        if (s == 0) {
          adf::connect<adf::stream>(in_cfg[s].out[0], k_core[s][n].in[2]);
        } else if (s < K_STAGES - 1) {
          adf::connect<adf::stream>(in_cfg[s].out[0], k_core[s][n].in[2]);
          adf::connect<adf::cascade>(k_core[s - 1][n].out[0], k_core[s][n].in[3]);
        } else {
          adf::connect<adf::stream>(in_cfg[s].out[0], k_core[s][n].in[2]);
          adf::connect<adf::cascade>(k_core[s - 1][n].out[0], k_core[s][n].in[3]);
          adf::connect(k_core[s][n].out[0], out_c[n].in[0]);
        }
      }
    }
  }
};
