#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

// ORBIT VEK280 Reusable AIE-ML Non-Linear Kernel Primitives
//   - Pluggable with `taskflow-opt --emit-vek280` generated_aie_graph.h
//   - PL stays 100% focused on Layout / Q4_G32 Dequant / URAM Cache;
//     idle AIE-ML cores (272 free on xcve2802) execute RMSNorm / SwiGLU / GQA.

static constexpr int ORBIT_RMSNORM_LEN = 2048; // Qwen2.5-3B hidden_size
static constexpr int ORBIT_SWIGLU_TILE = 256;  // 11008 = 43 x 256 (zero pad)
static constexpr int ORBIT_ATTN_HEAD_DIM = 128;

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

// 3. Native AIE-ML BF16 Attention Head Vector Norm / Softmax-Scale Primitive
void aie_bf16_gqa_attn_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inQ,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inK,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict outS);
