#include "aie_bf16_gemm_kernel.h"
#include <aie_api/aie.hpp>

// Native AIE-ML (AIE2) BF16xBF16 -> FP32 GEMM Core Kernel
// Tile per invocation: [M=64, K=k_steps*64] x [K=k_steps*64, N=32] -> [M=64, N=32] BF16
// Micro-tile layouts (produced on-the-fly by VEK280 PL Layout Engine at II=1):
//   inA  : [16 M-blks][8 K-blks][4x8 BF16 row-major]  (4096 elems = 8 KiB)
//   inB  : [8 K-blks][4 N-blks][8x8 BF16 row-major]   (2048 elems = 4 KiB)
//   outC : [16 M-blks][4 N-blks][4x8 BF16 row-major]  (2048 elems = 4 KiB)
// Tile-local FP32 accumulator in static data memory (NOT on 1 KiB AIE-ML stack!)
alignas(32) static float acc_mem[GEMM_M_TILE * GEMM_N_TILE];

void aie_bf16_gemm_core(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    int32 k_steps) {
  using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;

  for (int ks = 0; ks < k_steps; ++ks) {
    inA.acquire();
    inB.acquire();
    const bool is_first = (ks == 0);
    const bool is_last = (ks + 1 == k_steps);
    if (is_last)
      outC.acquire();

    const bfloat16 *__restrict pA = inA.data();
    const bfloat16 *__restrict pB = inB.data();
    bfloat16 *__restrict pC = is_last ? outC.data() : nullptr;

    for (int mi = 0; mi < 16; mi += 2) {
      for (int ni = 0; ni < 4; ni += 2) {
        const int off00 = ((mi + 0) * 4 + (ni + 0)) * 32;
        const int off01 = ((mi + 0) * 4 + (ni + 1)) * 32;
        const int off10 = ((mi + 1) * 4 + (ni + 0)) * 32;
        const int off11 = ((mi + 1) * 4 + (ni + 1)) * 32;

        MMUL C00, C01, C10, C11;

        auto a0_0 = aie::load_v<32>(pA + ((mi + 0) * 8 + 0) * 32);
        auto a1_0 = aie::load_v<32>(pA + ((mi + 1) * 8 + 0) * 32);
        auto b0_0 = aie::load_v<64>(pB + (0 * 4 + (ni + 0)) * 64);
        auto b1_0 = aie::load_v<64>(pB + (0 * 4 + (ni + 1)) * 64);

        if (is_first) {
          C00.mul(a0_0, b0_0);
          C01.mul(a0_0, b1_0);
          C10.mul(a1_0, b0_0);
          C11.mul(a1_0, b1_0);
        } else {
          C00 = MMUL(aie::load_v<32>(acc_mem + off00));
          C01 = MMUL(aie::load_v<32>(acc_mem + off01));
          C10 = MMUL(aie::load_v<32>(acc_mem + off10));
          C11 = MMUL(aie::load_v<32>(acc_mem + off11));
          C00.mac(a0_0, b0_0);
          C01.mac(a0_0, b1_0);
          C10.mac(a1_0, b0_0);
          C11.mac(a1_0, b1_0);
        }

        for (int ki = 1; ki < 8; ++ki)
          chess_prepare_for_pipelining
          chess_loop_range(7, 7) {
            auto a0 = aie::load_v<32>(pA + ((mi + 0) * 8 + ki) * 32);
            auto a1 = aie::load_v<32>(pA + ((mi + 1) * 8 + ki) * 32);
            auto b0 = aie::load_v<64>(pB + (ki * 4 + (ni + 0)) * 64);
            auto b1 = aie::load_v<64>(pB + (ki * 4 + (ni + 1)) * 64);
            C00.mac(a0, b0);
            C01.mac(a0, b1);
            C10.mac(a1, b0);
            C11.mac(a1, b1);
          }

        if (is_last) {
          aie::store_v(pC + off00, C00.template to_vector<bfloat16>());
          aie::store_v(pC + off01, C01.template to_vector<bfloat16>());
          aie::store_v(pC + off10, C10.template to_vector<bfloat16>());
          aie::store_v(pC + off11, C11.template to_vector<bfloat16>());
        } else {
          aie::store_v(acc_mem + off00, C00.template to_vector<float>());
          aie::store_v(acc_mem + off01, C01.template to_vector<float>());
          aie::store_v(acc_mem + off10, C10.template to_vector<float>());
          aie::store_v(acc_mem + off11, C11.template to_vector<float>());
        }
      }
    }

    if (is_last)
      outC.release();
    inA.release();
    inB.release();
  }
}
