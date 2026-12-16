#include "aie_bf16_gemm_v3.h"
#include <aie_api/aie.hpp>

// Tile-local FP32 accumulator in static data memory (4 KiB per core)
alignas(32) static float acc_mem[GEMM_M_TILE * GEMM_N_TILE];

// Common K-accumulation core: accumulates k_steps tiles of [32, 64] x [64, 32] into acc_mem[32*32]
// Completely independent across all 32 cores (zero cascade dependency during K-loop!).
static __attribute__((always_inline)) void accumulate_local_k(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    int32 k_steps) {
  using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;

  if (k_steps <= 0) {
    auto z = aie::zeros<float, 32>();
    for (int i = 0; i < (GEMM_M_TILE * GEMM_N_TILE) / 32; ++i)
      aie::store_v(acc_mem + i * 32, z);
    return;
  }

  for (int ks = 0; ks < k_steps; ++ks) {
    inA.acquire();
    inB.acquire();
    const bool is_first = (ks == 0);

    const bfloat16 *__restrict pA = inA.data();
    const bfloat16 *__restrict pB = inB.data();

    for (int mi = 0; mi < 8; mi += 2) {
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

        aie::store_v(acc_mem + off00, C00.template to_vector<float>());
        aie::store_v(acc_mem + off01, C01.template to_vector<float>());
        aie::store_v(acc_mem + off10, C10.template to_vector<float>());
        aie::store_v(acc_mem + off11, C11.template to_vector<float>());
      }
    }

    inA.release();
    inB.release();
  }
}

// K-stage 0 (first in 4-core K-cascade): accumulate locally, then stream 1,024 FP32s to outCasc (64 cycles!)
void aie_bf16_gemm_kfirst(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    output_cascade<accfloat> *__restrict outCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k(inA, inB, k_steps);

  for (int i = 0; i < (GEMM_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(64, 64) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem + i * 16);
      aie::accum<accfloat, 16> a;
      a.from_vector(v);
      writeincr(outCasc, a);
    }
}

// K-stages 1, 2 (middle in 4-core K-cascade): accumulate locally, add inCasc, stream to outCasc
void aie_bf16_gemm_kmid(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc,
    output_cascade<accfloat> *__restrict outCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k(inA, inB, k_steps);

  for (int i = 0; i < (GEMM_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(64, 64) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem + i * 16);
      aie::vector<float, 16> prev = readincr_v<16>(inCasc).to_vector<float>();
      aie::vector<float, 16> sum = aie::add(v, prev);
      aie::accum<accfloat, 16> a;
      a.from_vector(sum);
      writeincr(outCasc, a);
    }
}

// K-stage 3 (final in 4-core K-cascade): accumulate locally, add inCasc, convert FP32->BF16, release outC!
void aie_bf16_gemm_klast(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k(inA, inB, k_steps);

  outC.acquire();
  bfloat16 *__restrict pC = outC.data();
  for (int i = 0; i < (GEMM_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(64, 64) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem + i * 16);
      aie::vector<float, 16> prev = readincr_v<16>(inCasc).to_vector<float>();
      aie::accum<accfloat, 16> sum;
      sum.from_vector(aie::add(v, prev));
      aie::store_v(pC + i * 16, sum.to_vector<bfloat16>());
    }
  outC.release();
}

// Single-stage GEMM (k_cascade == 1): accumulate locally and write BF16 directly to outC
void aie_bf16_gemm_single(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k(inA, inB, k_steps);

  outC.acquire();
  bfloat16 *__restrict pC = outC.data();
  for (int i = 0; i < (GEMM_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(64, 64) {
      aie::accum<accfloat, 16> a;
      a.from_vector(aie::load_v<16>(acc_mem + i * 16));
      aie::store_v(pC + i * 16, a.to_vector<bfloat16>());
    }
  outC.release();
}

// ============================================================================
// Decode / Small-Batch M=4 GEMV/GEMM Kernels ([4, 64] x [64, 32] -> [4, 32])
// 8x less compute, 8x less activation PLIO, 8x less cascade/output traffic vs M=32!
// ============================================================================
alignas(32) static float acc_mem_m4[GEMV_M_TILE * GEMM_N_TILE];

static __attribute__((always_inline)) void accumulate_local_k_m4(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    int32 k_steps) {
  using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;

  if (k_steps <= 0) {
    auto z = aie::zeros<float, 32>();
    for (int i = 0; i < (GEMV_M_TILE * GEMM_N_TILE) / 32; ++i)
      aie::store_v(acc_mem_m4 + i * 32, z);
    return;
  }

  for (int ks = 0; ks < k_steps; ++ks) {
    inA.acquire();
    inB.acquire();
    const bool is_first = (ks == 0);

    const bfloat16 *__restrict pA = inA.data();
    const bfloat16 *__restrict pB = inB.data();

    // Only 1 M-block (mi = 0, 4 rows) x 4 N-blocks (ni = 0..3, 32 cols)
    MMUL C0, C1, C2, C3;
    auto a0 = aie::load_v<32>(pA + 0);
    auto b0_0 = aie::load_v<64>(pB + 0 * 64);
    auto b1_0 = aie::load_v<64>(pB + 1 * 64);
    auto b2_0 = aie::load_v<64>(pB + 2 * 64);
    auto b3_0 = aie::load_v<64>(pB + 3 * 64);

    if (is_first) {
      C0.mul(a0, b0_0);
      C1.mul(a0, b1_0);
      C2.mul(a0, b2_0);
      C3.mul(a0, b3_0);
    } else {
      C0 = MMUL(aie::load_v<32>(acc_mem_m4 + 0 * 32));
      C1 = MMUL(aie::load_v<32>(acc_mem_m4 + 1 * 32));
      C2 = MMUL(aie::load_v<32>(acc_mem_m4 + 2 * 32));
      C3 = MMUL(aie::load_v<32>(acc_mem_m4 + 3 * 32));
      C0.mac(a0, b0_0);
      C1.mac(a0, b1_0);
      C2.mac(a0, b2_0);
      C3.mac(a0, b3_0);
    }

    for (int ki = 1; ki < 8; ++ki)
      chess_prepare_for_pipelining
      chess_loop_range(7, 7) {
        auto ak = aie::load_v<32>(pA + ki * 32);
        auto b0 = aie::load_v<64>(pB + (ki * 4 + 0) * 64);
        auto b1 = aie::load_v<64>(pB + (ki * 4 + 1) * 64);
        auto b2 = aie::load_v<64>(pB + (ki * 4 + 2) * 64);
        auto b3 = aie::load_v<64>(pB + (ki * 4 + 3) * 64);
        C0.mac(ak, b0);
        C1.mac(ak, b1);
        C2.mac(ak, b2);
        C3.mac(ak, b3);
      }

    aie::store_v(acc_mem_m4 + 0 * 32, C0.template to_vector<float>());
    aie::store_v(acc_mem_m4 + 1 * 32, C1.template to_vector<float>());
    aie::store_v(acc_mem_m4 + 2 * 32, C2.template to_vector<float>());
    aie::store_v(acc_mem_m4 + 3 * 32, C3.template to_vector<float>());

    inA.release();
    inB.release();
  }
}

void aie_bf16_gemv_m4_kfirst(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    output_cascade<accfloat> *__restrict outCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k_m4(inA, inB, k_steps);

  for (int i = 0; i < (GEMV_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(8, 8) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem_m4 + i * 16);
      aie::accum<accfloat, 16> a;
      a.from_vector(v);
      writeincr(outCasc, a);
    }
}

void aie_bf16_gemv_m4_kmid(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc,
    output_cascade<accfloat> *__restrict outCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k_m4(inA, inB, k_steps);

  for (int i = 0; i < (GEMV_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(8, 8) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem_m4 + i * 16);
      aie::vector<float, 16> prev = readincr_v<16>(inCasc).to_vector<float>();
      aie::accum<accfloat, 16> a;
      a.from_vector(aie::add(v, prev));
      writeincr(outCasc, a);
    }
}

void aie_bf16_gemv_m4_klast(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k_m4(inA, inB, k_steps);

  outC.acquire();
  bfloat16 *__restrict pC = outC.data();
  for (int i = 0; i < (GEMV_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(8, 8) {
      aie::vector<float, 16> v = aie::load_v<16>(acc_mem_m4 + i * 16);
      aie::vector<float, 16> prev = readincr_v<16>(inCasc).to_vector<float>();
      aie::accum<accfloat, 16> sum;
      sum.from_vector(aie::add(v, prev));
      aie::store_v(pC + i * 16, sum.to_vector<bfloat16>());
    }
  outC.release();
}

void aie_bf16_gemv_m4_single(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg) {
  const int32 k_steps = readincr(inCfg);
  accumulate_local_k_m4(inA, inB, k_steps);

  outC.acquire();
  bfloat16 *__restrict pC = outC.data();
  for (int i = 0; i < (GEMV_M_TILE * GEMM_N_TILE) / 16; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(8, 8) {
      aie::accum<accfloat, 16> a;
      a.from_vector(aie::load_v<16>(acc_mem_m4 + i * 16));
      aie::store_v(pC + i * 16, a.to_vector<bfloat16>());
    }
  outC.release();
}
