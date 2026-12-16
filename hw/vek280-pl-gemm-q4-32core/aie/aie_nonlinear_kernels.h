#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

// ORBIT VEK280 Reusable AIE-ML Non-Linear & Attention Kernel Primitives
//   - Pluggable with `taskflow-opt --emit-vek280` generated_aie_graph.h
//   - PL stays 100% focused on Layout / Q4_G32 Dequant / URAM Cache;
//     idle AIE-ML cores (256+ free on xcve2802) execute RMSNorm / SwiGLU / RoPE / GQA Attention
//     over zero-PLIO GMIO + MemTile channels.

// Compile-time parameterizable tile extents (override via -DORBIT_* for any model).
#ifndef ORBIT_RMSNORM_LEN
#define ORBIT_RMSNORM_LEN 2048
#endif
#ifndef ORBIT_SWIGLU_TILE
#define ORBIT_SWIGLU_TILE 256
#endif
#ifndef ORBIT_ATTN_HEAD_DIM
#define ORBIT_ATTN_HEAD_DIM 128
#endif
#ifndef ORBIT_ATTN_SEQ_TILE
#define ORBIT_ATTN_SEQ_TILE 32
#endif
static constexpr int ORBIT_ATTN_TILE_ELEMS = ORBIT_ATTN_SEQ_TILE * ORBIT_ATTN_HEAD_DIM;
static_assert(ORBIT_RMSNORM_LEN > 0 && (ORBIT_RMSNORM_LEN % 16) == 0,
              "ORBIT_RMSNORM_LEN must be a positive multiple of 16");
static_assert(ORBIT_SWIGLU_TILE > 0 && (ORBIT_SWIGLU_TILE % 16) == 0,
              "ORBIT_SWIGLU_TILE must be a positive multiple of 16");
static_assert(ORBIT_ATTN_HEAD_DIM > 0 && (ORBIT_ATTN_HEAD_DIM % 32) == 0,
              "ORBIT_ATTN_HEAD_DIM must be a positive multiple of 32");
static_assert(ORBIT_ATTN_SEQ_TILE > 0 && (ORBIT_ATTN_SEQ_TILE % 16) == 0,
              "ORBIT_ATTN_SEQ_TILE must be a positive multiple of 16");

// 1. Native AIE-ML BF16 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * gamma
void aie_bf16_rmsnorm_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict inX,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict inGamma,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict outY);

// 2. Native AIE-ML BF16 SwiGLU: out = (gate * sigmoid(gate)) * up
void aie_bf16_swiglu_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict inGate,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict inUp,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict outY);

// 3. Native AIE-ML BF16 Rotary Position Embedding (RoPE, NeoX half-split layout):
//    inCosSin[0..63] = cos(pos, d), inCosSin[64..127] = sin(pos, d)
void aie_bf16_rope_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inX,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inCosSin,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict outY);

// 4. Native AIE-ML BF16 Causal GQA Attention Tile (S=32, D=128):
//    O = Softmax(CausalMask(Q * K^T / sqrt(128))) * V in FP32 accumulation
//    Single-buffered L1 footprint: 4 x 8KB = 32KB (fits cleanly in 64KB L1 SRAM)
void aie_bf16_gqa_attn_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inQ,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inK,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inV,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict outO);
