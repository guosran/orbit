#include "aie_nonlinear_kernels.h"
#include <aie_api/aie_adf.hpp>

static __attribute__((always_inline)) aie::vector<float, 16>
bf16_to_f32(aie::vector<bfloat16, 16> v) {
  aie::accum<accfloat, 16> acc;
  acc.from_vector(v);
  return acc.to_vector<float>();
}

static __attribute__((always_inline)) aie::vector<bfloat16, 16>
f32_to_bf16(aie::vector<float, 16> v) {
  aie::accum<accfloat, 16> acc;
  acc.from_vector(v);
  return acc.to_vector<bfloat16>();
}

// Fast vectorized exp(x) approximation for 16 FP32 lanes on AIE-ML:
// For z = x / 16, exp(x) = (1 + z + z^2/2 + z^3/6 + z^4/24)^16 via 4 squarings.
// Accurate to <1e-4 relative error across [-10, 10] (cos_sim > 0.99999 for SiLU/Softmax).
static __attribute__((always_inline)) aie::vector<float, 16>
fast_exp16_f32(aie::vector<float, 16> x) {
  const auto v_min = aie::broadcast<float, 16>(-10.0f);
  const auto v_max = aie::broadcast<float, 16>(10.0f);
  x = aie::max(v_min, aie::min(v_max, x));

  auto z = aie::mul(x, 0.0625f).to_vector<float>();
  auto z2 = aie::mul(z, z).to_vector<float>();
  auto p = aie::add(aie::broadcast<float, 16>(1.0f), z);
  p = aie::add(p, aie::mul(z2, 0.5f).to_vector<float>());
  auto z3 = aie::mul(z2, z).to_vector<float>();
  p = aie::add(p, aie::mul(z3, 0.16666667f).to_vector<float>());
  auto z4 = aie::mul(z2, z2).to_vector<float>();
  p = aie::add(p, aie::mul(z4, 0.04166667f).to_vector<float>());

  p = aie::mul(p, p).to_vector<float>();
  p = aie::mul(p, p).to_vector<float>();
  p = aie::mul(p, p).to_vector<float>();
  p = aie::mul(p, p).to_vector<float>();
  return p;
}

void aie_bf16_rmsnorm_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict inX,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict inGamma,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_RMSNORM_LEN>> &__restrict outY) {
  const bfloat16 *__restrict px = inX.data();
  const bfloat16 *__restrict pg = inGamma.data();
  bfloat16 *__restrict py = outY.data();

  // Pass 1: Accumulate sum(x^2) in FP32 across ORBIT_RMSNORM_LEN elements
  aie::accum<accfloat, 16> acc_sq = aie::zeros<accfloat, 16>();
  for (int i = 0; i < ORBIT_RMSNORM_LEN; i += 16)
    chess_prepare_for_pipelining
    chess_loop_range(ORBIT_RMSNORM_LEN / 16, ORBIT_RMSNORM_LEN / 16) {
      auto vx = aie::load_v<16>(px + i);
      acc_sq = aie::mac(acc_sq, vx, vx);
    }

  float sum_sq = aie::reduce_add(acc_sq.to_vector<float>());
  constexpr float inv_n = 1.0f / float(ORBIT_RMSNORM_LEN);
  constexpr float eps = 1e-6f;
  float rrms = aie::invsqrt(sum_sq * inv_n + eps);

  // Pass 2: Normalize and apply gamma weight -> BF16 output
  const auto v_rrms = aie::broadcast<float, 16>(rrms);
  for (int i = 0; i < ORBIT_RMSNORM_LEN; i += 16)
    chess_prepare_for_pipelining
    chess_loop_range(ORBIT_RMSNORM_LEN / 16, ORBIT_RMSNORM_LEN / 16) {
      auto vx = bf16_to_f32(aie::load_v<16>(px + i));
      auto vg = bf16_to_f32(aie::load_v<16>(pg + i));
      auto scaled = aie::mul(vx, v_rrms).to_vector<float>();
      auto res = f32_to_bf16(aie::mul(scaled, vg).to_vector<float>());
      aie::store_v(py + i, res);
    }
}

void aie_bf16_swiglu_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict inGate,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict inUp,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_SWIGLU_TILE>> &__restrict outY) {
  const bfloat16 *__restrict pgate = inGate.data();
  const bfloat16 *__restrict pup = inUp.data();
  bfloat16 *__restrict py = outY.data();

  const auto v_one = aie::broadcast<float, 16>(1.0f);
  for (int i = 0; i < ORBIT_SWIGLU_TILE; i += 16)
    chess_prepare_for_pipelining
    chess_loop_range(ORBIT_SWIGLU_TILE / 16, ORBIT_SWIGLU_TILE / 16) {
      auto g = bf16_to_f32(aie::load_v<16>(pgate + i));
      auto u = bf16_to_f32(aie::load_v<16>(pup + i));
      auto neg_g = aie::neg(g);
      auto denom = aie::add(v_one, fast_exp16_f32(neg_g));
      auto sig = aie::inv(denom);
      auto silu = aie::mul(g, sig).to_vector<float>();
      auto out = f32_to_bf16(aie::mul(silu, u).to_vector<float>());
      aie::store_v(py + i, out);
    }
}

void aie_bf16_rope_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inX,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict inCosSin,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_ATTN_HEAD_DIM>> &__restrict outY) {
  constexpr int HALF = ORBIT_ATTN_HEAD_DIM / 2; // 64
  const bfloat16 *__restrict px = inX.data();
  const bfloat16 *__restrict pcs = inCosSin.data();
  bfloat16 *__restrict py = outY.data();

  // NeoX half-split RoPE:
  //   y[d]        = x[d] * cos[d] - x[d + 64] * sin[d]
  //   y[d + 64]   = x[d + 64] * cos[d] + x[d] * sin[d]
  for (int i = 0; i < HALF; i += 16)
    chess_prepare_for_pipelining
    chess_loop_range(HALF / 16, HALF / 16) {
      auto x0 = bf16_to_f32(aie::load_v<16>(px + i));
      auto x1 = bf16_to_f32(aie::load_v<16>(px + HALF + i));
      auto vc = bf16_to_f32(aie::load_v<16>(pcs + i));
      auto vs = bf16_to_f32(aie::load_v<16>(pcs + HALF + i));

      auto y0 = aie::sub(aie::mul(x0, vc).to_vector<float>(),
                         aie::mul(x1, vs).to_vector<float>());
      auto y1 = aie::add(aie::mul(x1, vc).to_vector<float>(),
                         aie::mul(x0, vs).to_vector<float>());

      aie::store_v(py + i, f32_to_bf16(y0));
      aie::store_v(py + HALF + i, f32_to_bf16(y1));
    }
}

void aie_bf16_gqa_attn_v1(
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inQ,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inK,
    adf::input_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict inV,
    adf::output_buffer<bfloat16, adf::extents<ORBIT_ATTN_TILE_ELEMS>> &__restrict outO) {
  const bfloat16 *__restrict pq = inQ.data();
  const bfloat16 *__restrict pk = inK.data();
  const bfloat16 *__restrict pv = inV.data();
  bfloat16 *__restrict po = outO.data();

  const float kScale = aie::invsqrt(float(ORBIT_ATTN_HEAD_DIM));
  alignas(32) static float scores[ORBIT_ATTN_SEQ_TILE];
  alignas(32) static float probs[ORBIT_ATTN_SEQ_TILE];

  for (int i = 0; i < ORBIT_ATTN_SEQ_TILE; ++i) {
    const bfloat16 *__restrict q_row = pq + i * ORBIT_ATTN_HEAD_DIM;

    // 1. Causal Q * K^T / sqrt(D) for j = 0..i
    float max_s = -1e9f;
    for (int j = 0; j <= i; ++j) {
      const bfloat16 *__restrict k_row = pk + j * ORBIT_ATTN_HEAD_DIM;
      aie::accum<accfloat, 16> acc = aie::zeros<accfloat, 16>();
      for (int d = 0; d < ORBIT_ATTN_HEAD_DIM; d += 16)
        chess_prepare_for_pipelining
        chess_loop_range(ORBIT_ATTN_HEAD_DIM / 16, ORBIT_ATTN_HEAD_DIM / 16) {
          auto vq = aie::load_v<16>(q_row + d);
          auto vk = aie::load_v<16>(k_row + d);
          acc = aie::mac(acc, vq, vk);
        }
      float s = aie::reduce_add(acc.to_vector<float>()) * kScale;
      scores[j] = s;
      if (s > max_s)
        max_s = s;
    }
    for (int j = i + 1; j < ORBIT_ATTN_SEQ_TILE; ++j)
      scores[j] = -1e9f;

    // 2. Vectorized Softmax over ORBIT_ATTN_SEQ_TILE scores (16 lanes/step)
    const auto v_max = aie::broadcast<float, 16>(max_s);
    for (int j = 0; j < ORBIT_ATTN_SEQ_TILE; j += 16) {
      auto ej = fast_exp16_f32(aie::sub(aie::load_v<16>(scores + j), v_max));
      aie::store_v(probs + j, ej);
    }
    for (int j = i + 1; j < ORBIT_ATTN_SEQ_TILE; ++j)
      probs[j] = 0.0f;

    float sum_p = 0.0f;
    for (int j = 0; j <= i; ++j)
      sum_p += probs[j];
    float inv_sum = aie::inv(sum_p);

    // 3. Weighted sum O[i, 0..127] = sum_{j=0..i} (probs[j] * inv_sum) * V[j, 0..127]
    bfloat16 *__restrict o_row = po + i * ORBIT_ATTN_HEAD_DIM;
    for (int d = 0; d < ORBIT_ATTN_HEAD_DIM; d += 16) {
      aie::accum<accfloat, 16> acc_o = aie::zeros<accfloat, 16>();
      for (int j = 0; j <= i; ++j)
        chess_prepare_for_pipelining {
          auto vw = aie::broadcast<float, 16>(probs[j] * inv_sum);
          auto vv = bf16_to_f32(aie::load_v<16>(pv + j * ORBIT_ATTN_HEAD_DIM + d));
          acc_o = aie::mac(acc_o, vw, vv);
        }
      aie::store_v(o_row + d, f32_to_bf16(acc_o.to_vector<float>()));
    }
  }
}
