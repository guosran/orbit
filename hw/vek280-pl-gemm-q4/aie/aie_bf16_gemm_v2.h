#pragma once
#include <adf.h>

static constexpr int GEMM_M_TILE = 32;
static constexpr int GEMM_K_TILE = 64;
static constexpr int GEMM_N_TILE = 32;

// Stream-fed k_steps (ZERO RTP locks -> infinite back-to-back K=2048 / K=11008 switches!)
void aie_bf16_gemm_core_v2(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg);
