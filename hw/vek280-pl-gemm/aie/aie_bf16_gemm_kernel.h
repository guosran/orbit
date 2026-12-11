#pragma once
#include <adf.h>

static constexpr int GEMM_M_TILE = 64;
static constexpr int GEMM_K_TILE = 64;
static constexpr int GEMM_N_TILE = 32;

void aie_bf16_gemm_core(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    int32 k_steps);
