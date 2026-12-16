#pragma once
#include <adf.h>

// Per-core tile: [32, 64] x [64, 32] -> [32, 32]
// Full 2D Cascade Array: 4 (K-cascade) x 8 (N-parallel) = 32 AIE-ML cores
// Super-tile per iteration: [M=32, K_SUPER=256] x [K_SUPER=256, N_BLOCK=256] -> [32, 256]
// Every Qwen2.5-3B layer has exact integer K/256 (8 or 43) and N/256 (1, 8, 43, 594)!
static constexpr int GEMM_M_TILE = 32;
static constexpr int GEMM_K_TILE = 64;
static constexpr int GEMM_N_TILE = 32;

void aie_bf16_gemm_kfirst(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    output_cascade<accfloat> *__restrict outCasc);

void aie_bf16_gemm_kmid(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc,
    output_cascade<accfloat> *__restrict outCasc);

void aie_bf16_gemm_klast(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc);

// Single-stage GEMM (k_cascade == 1): no cascade ports, writes directly to outC
void aie_bf16_gemm_single(
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMM_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg);

// Decode / Small-Batch GEMV/GEMM tile: [4, 64] x [64, 32] -> [4, 32]
// Eliminates 87.5% of wasted M=32 zero-padding compute, activation PLIO, cascade, and output drain!
static constexpr int GEMV_M_TILE = 4;

void aie_bf16_gemv_m4_kfirst(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    output_cascade<accfloat> *__restrict outCasc);

void aie_bf16_gemv_m4_kmid(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc,
    output_cascade<accfloat> *__restrict outCasc);

void aie_bf16_gemv_m4_klast(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg,
    input_cascade<accfloat> *__restrict inCasc);

void aie_bf16_gemv_m4_single(
    adf::input_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_K_TILE>> &__restrict inA,
    adf::input_async_buffer<bfloat16, adf::extents<GEMM_K_TILE * GEMM_N_TILE>> &__restrict inB,
    adf::output_async_buffer<bfloat16, adf::extents<GEMV_M_TILE * GEMM_N_TILE>> &__restrict outC,
    input_stream<int32> *__restrict inCfg);
