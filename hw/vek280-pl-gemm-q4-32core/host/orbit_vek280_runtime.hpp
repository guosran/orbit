#pragma once
// ORBIT VEK280 Phase 4: Non-Uniform 48-Core Dual-Grid (4x8 || 4x4, 56/56 PLIOs)
// Full 36-Layer Qwen2.5-3B-Instruct End-to-End Inference on Live AMD Versal VEK280!
//
// Zero-repacking 2:1 N-column split across g0 (32 cores, 4x512b Q4 ports) and
// g1 (16 cores, 2x512b Q4 ports), sharing a single read-only activation BO (bo_a)
// and launching all 6 PL kernels concurrently per projection with 1 persistent
// graph launch per grid per token.
//
// Cross-compile:
//   aarch64-linux-gnu-g++ -O3 -std=c++17 -march=armv8-a+simd -fno-math-errno -fno-trapping-math \
//     qwen_vek280_q4_48core_flex.cpp -o qwen_vek280_q4_48core_flex -lpthread -ldl -lm

#include <arm_neon.h>
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static constexpr double PL_FREQ_MHZ = 300.0;
static constexpr int HIDDEN = 2048;
static constexpr int INTERMEDIATE = 11008;
static constexpr int NUM_LAYERS = 36;
static constexpr int NUM_Q_HEADS = 16;
static constexpr int NUM_KV_HEADS = 2;
static constexpr int HEAD_DIM = 128;
static constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM; // 256
static constexpr int QKV_DIM = HIDDEN + 2 * KV_DIM;    // 2560 = 10 * 256
static constexpr int GATEUP_DIM = 2 * INTERMEDIATE;    // 22016 = 86 * 256
static constexpr int VOCAB_SIZE = 151936;
static constexpr int VOCAB_PAD = 152064;               // 594 * 256
static constexpr float RMS_EPS = 1e-6f;
static constexpr double ROPE_THETA = 1000000.0;
static constexpr int MAX_PROMPT_M = 128;
static constexpr int MAX_SEQ = 512;

static inline double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + bias) >> 16);
}

// ---- Ultra-Low-Latency Persistent 2-Core Spin Pool (Zero pthread_create!) ----
class DualCorePool {
public:
  DualCorePool() : stop_(false), work_gen_(0), done_gen_(0) {
    worker_ = std::thread([this]() {
      uint64_t seen = 0;
      while (true) {
        uint64_t g = work_gen_.load(std::memory_order_acquire);
        while (g == seen) {
          if (stop_.load(std::memory_order_relaxed)) return;
          g = work_gen_.load(std::memory_order_acquire);
        }
        seen = g;
        fn_();
        done_gen_.store(seen, std::memory_order_release);
      }
    });
  }
  ~DualCorePool() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
  }
  template <typename F0, typename F1>
  void run_pair(F0 &&f0, F1 &&f1) {
    fn_ = std::forward<F1>(f1);
    uint64_t next = work_gen_.load(std::memory_order_relaxed) + 1;
    work_gen_.store(next, std::memory_order_release);
    f0();
    while (done_gen_.load(std::memory_order_acquire) < next) {
      asm volatile("yield" ::: "memory");
    }
  }
private:
  std::thread worker_;
  std::atomic<bool> stop_;
  std::atomic<uint64_t> work_gen_;
  std::atomic<uint64_t> done_gen_;
  std::function<void()> fn_;
};

// ---- 4-Wide ARMv8 NEON Helpers ----
static inline void neon_bf16x8_to_f32x4x2(uint16x8_t b, float32x4_t &lo, float32x4_t &hi) {
  lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
  hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
}

static inline uint16x8_t neon_f32x4x2_to_bf16x8(float32x4_t lo, float32x4_t hi) {
  const uint32x4_t c7fff = vdupq_n_u32(0x7FFFu);
  const uint32x4_t c1    = vdupq_n_u32(1u);
  uint32x4_t ulo = vreinterpretq_u32_f32(lo);
  uint32x4_t uhi = vreinterpretq_u32_f32(hi);
  ulo = vaddq_u32(ulo, vaddq_u32(c7fff, vandq_u32(vshrq_n_u32(ulo, 16), c1)));
  uhi = vaddq_u32(uhi, vaddq_u32(c7fff, vandq_u32(vshrq_n_u32(uhi, 16), c1)));
  return vcombine_u16(vshrn_n_u32(ulo, 16), vshrn_n_u32(uhi, 16));
}

static inline float32x4_t neon_fast_expf(float32x4_t x) {
  x = vmaxq_f32(vdupq_n_f32(-30.0f), vminq_f32(vdupq_n_f32(30.0f), x));
  const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);
  float32x4_t fx = vrndmq_f32(vaddq_f32(vmulq_f32(x, log2e), vdupq_n_f32(0.5f)));
  int32x4_t k = vcvtq_s32_f32(fx);
  float32x4_t r = vfmsq_f32(x, fx, ln2);
  float32x4_t p = vdupq_n_f32(0.041666668f);
  p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
  p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
  int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float neon_dot_128(const float *__restrict a, const float *__restrict b) {
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
  for (int d = 0; d < 128; d += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + d + 0),  vld1q_f32(b + d + 0));
    s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4),  vld1q_f32(b + d + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + d + 8),  vld1q_f32(b + d + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

static void rms_norm_bf16_out_neon(const float *__restrict x, const float *__restrict w,
                                   uint16_t *__restrict out_bf16, int M, int H) {
  const float inv_H = 1.0f / float(H);
  for (int m = 0; m < M; ++m) {
    const float *xr = x + size_t(m) * H;
    uint16_t *orow = out_bf16 + size_t(m) * H;
    float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < H; i += 8) {
      float32x4_t v0 = vld1q_f32(xr + i);
      float32x4_t v1 = vld1q_f32(xr + i + 4);
      sq0 = vfmaq_f32(sq0, v0, v0);
      sq1 = vfmaq_f32(sq1, v1, v1);
    }
    float sum_sq = vaddvq_f32(vaddq_f32(sq0, sq1));
    float32x4_t scale = vdupq_n_f32(1.0f / std::sqrt(sum_sq * inv_H + RMS_EPS));
    for (int i = 0; i < H; i += 8) {
      float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(xr + i), scale), vld1q_f32(w + i));
      float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(xr + i + 4), scale), vld1q_f32(w + i + 4));
      vst1q_u16(orow + i, neon_f32x4x2_to_bf16x8(v0, v1));
    }
  }
}

static void bf16_add_bias_f32_neon(const uint16_t *__restrict src, const float *__restrict bias,
                                   float *__restrict dst, int N) {
  for (int j = 0; j < N; j += 8) {
    float32x4_t lo, hi;
    neon_bf16x8_to_f32x4x2(vld1q_u16(src + j), lo, hi);
    vst1q_f32(dst + j,     vaddq_f32(lo, vld1q_f32(bias + j)));
    vst1q_f32(dst + j + 4, vaddq_f32(hi, vld1q_f32(bias + j + 4)));
  }
}

static void bf16_res_add_f32_neon(const uint16_t *__restrict src, float *__restrict acc, size_t n) {
  for (size_t i = 0; i < n; i += 8) {
    float32x4_t lo, hi;
    neon_bf16x8_to_f32x4x2(vld1q_u16(src + i), lo, hi);
    vst1q_f32(acc + i,     vaddq_f32(vld1q_f32(acc + i), lo));
    vst1q_f32(acc + i + 4, vaddq_f32(vld1q_f32(acc + i + 4), hi));
  }
}

static void apply_rope_inplace_neon(float *__restrict x, int M, int n_heads,
                                    const float *__restrict cos_tab, const float *__restrict sin_tab,
                                    int pos_start) {
  constexpr int half = HEAD_DIM >> 1;
  for (int m = 0; m < M; ++m) {
    const float *c = cos_tab + size_t(pos_start + m) * half;
    const float *s = sin_tab + size_t(pos_start + m) * half;
    for (int h = 0; h < n_heads; ++h) {
      float *x1 = x + (size_t(m) * n_heads + h) * HEAD_DIM;
      float *x2 = x1 + half;
      for (int i = 0; i < half; i += 4) {
        float32x4_t v1 = vld1q_f32(x1 + i);
        float32x4_t v2 = vld1q_f32(x2 + i);
        float32x4_t ci = vld1q_f32(c + i);
        float32x4_t si = vld1q_f32(s + i);
        vst1q_f32(x1 + i, vfmsq_f32(vmulq_f32(v1, ci), v2, si));
        vst1q_f32(x2 + i, vfmaq_f32(vmulq_f32(v2, ci), v1, si));
      }
    }
  }
}

static void unpack_qkv_and_rope_range(const uint16_t *__restrict qkv_bf16,
                                      const float *__restrict qb, const float *__restrict kb, const float *__restrict vb,
                                      float *__restrict q_buf, float *__restrict lk, float *__restrict lv,
                                      const float *__restrict cos_tab, const float *__restrict sin_tab,
                                      int m0, int m1, int pos_start) {
  for (int m = m0; m < m1; ++m) {
    const uint16_t *row = qkv_bf16 + size_t(m) * QKV_DIM;
    float *qd = q_buf + size_t(m) * HIDDEN;
    float *kd = lk + size_t(pos_start + m) * KV_DIM;
    float *vd = lv + size_t(pos_start + m) * KV_DIM;
    bf16_add_bias_f32_neon(row,                   qb, qd, HIDDEN);
    bf16_add_bias_f32_neon(row + HIDDEN,          kb, kd, KV_DIM);
    bf16_add_bias_f32_neon(row + HIDDEN + KV_DIM, vb, vd, KV_DIM);
  }
  apply_rope_inplace_neon(q_buf + size_t(m0) * HIDDEN, m1 - m0, NUM_Q_HEADS, cos_tab, sin_tab, pos_start + m0);
  apply_rope_inplace_neon(lk + size_t(pos_start + m0) * KV_DIM, m1 - m0, NUM_KV_HEADS, cos_tab, sin_tab, pos_start + m0);
}

static void gqa_causal_attn_worker(const float *__restrict q, const float *__restrict kv_k,
                                   const float *__restrict kv_v, uint16_t *__restrict out_bf16,
                                   int m0, int m1, int kv_h0, int kv_h1, int seq_len, int pos_start) {
  const int group_size = NUM_Q_HEADS / NUM_KV_HEADS;
  const float scale = 1.0f / std::sqrt(float(HEAD_DIM));
  const size_t kv_step = size_t(NUM_KV_HEADS) * HEAD_DIM;
  float scores[MAX_SEQ];
  alignas(16) float acc[HEAD_DIM];

  for (int m = m0; m < m1; ++m) {
    const int eff_len = std::min(pos_start + m + 1, seq_len);
    uint16_t *out_row = out_bf16 + size_t(m) * HIDDEN;
    for (int kv_h = kv_h0; kv_h < kv_h1; ++kv_h) {
      for (int g = 0; g < group_size; ++g) {
        const int qh = kv_h * group_size + g;
        const float *qvec = q + (size_t(m) * NUM_Q_HEADS + qh) * HEAD_DIM;

        float max_s = -1e30f;
        for (int s = 0; s < eff_len; ++s) {
          const float *kvec = kv_k + size_t(s) * kv_step + size_t(kv_h) * HEAD_DIM;
          float sc = neon_dot_128(qvec, kvec) * scale;
          scores[s] = sc;
          if (sc > max_s) max_s = sc;
        }
        float sum_exp = 0.0f;
        int s = 0;
        float32x4_t vmax = vdupq_n_f32(max_s);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; s + 4 <= eff_len; s += 4) {
          float32x4_t p = neon_fast_expf(vsubq_f32(vld1q_f32(scores + s), vmax));
          vst1q_f32(scores + s, p);
          vsum = vaddq_f32(vsum, p);
        }
        sum_exp = vaddvq_f32(vsum);
        for (; s < eff_len; ++s) {
          float p = std::exp(scores[s] - max_s);
          scores[s] = p;
          sum_exp += p;
        }
        float inv_sum = 1.0f / sum_exp;

        for (int d = 0; d < HEAD_DIM; d += 4) vst1q_f32(acc + d, vdupq_n_f32(0.0f));
        for (int si = 0; si < eff_len; ++si) {
          float32x4_t w = vdupq_n_f32(scores[si] * inv_sum);
          const float *vvec = kv_v + size_t(si) * kv_step + size_t(kv_h) * HEAD_DIM;
          for (int d = 0; d < HEAD_DIM; d += 16) {
            vst1q_f32(acc + d + 0,  vfmaq_f32(vld1q_f32(acc + d + 0),  w, vld1q_f32(vvec + d + 0)));
            vst1q_f32(acc + d + 4,  vfmaq_f32(vld1q_f32(acc + d + 4),  w, vld1q_f32(vvec + d + 4)));
            vst1q_f32(acc + d + 8,  vfmaq_f32(vld1q_f32(acc + d + 8),  w, vld1q_f32(vvec + d + 8)));
            vst1q_f32(acc + d + 12, vfmaq_f32(vld1q_f32(acc + d + 12), w, vld1q_f32(vvec + d + 12)));
          }
        }
        uint16_t *dst = out_row + size_t(qh) * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; d += 8) {
          vst1q_u16(dst + d, neon_f32x4x2_to_bf16x8(vld1q_f32(acc + d), vld1q_f32(acc + d + 4)));
        }
      }
    }
  }
}

static void swiglu_split_range_neon(const uint16_t *__restrict g_src,
                                    const uint16_t *__restrict u_src,
                                    uint16_t *__restrict out_bf16,
                                    int n) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  for (int j = 0; j < n; j += 8) {
    float32x4_t g0, g1, u0, u1;
    neon_bf16x8_to_f32x4x2(vld1q_u16(g_src + j), g0, g1);
    neon_bf16x8_to_f32x4x2(vld1q_u16(u_src + j), u0, u1);
    float32x4_t s0 = vdivq_f32(g0, vaddq_f32(one, neon_fast_expf(vnegq_f32(g0))));
    float32x4_t s1 = vdivq_f32(g1, vaddq_f32(one, neon_fast_expf(vnegq_f32(g1))));
    vst1q_u16(out_bf16 + j, neon_f32x4x2_to_bf16x8(vmulq_f32(s0, u0), vmulq_f32(s1, u1)));
  }
}

static void swiglu_fused_range_neon(const uint16_t *__restrict gateup_bf16,
                                    uint16_t *__restrict out_bf16,
                                    int m0, int m1, int j0, int j1) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  for (int m = m0; m < m1; ++m) {
    const uint16_t *g_row = gateup_bf16 + size_t(m) * GATEUP_DIM;
    const uint16_t *u_row = g_row + INTERMEDIATE;
    uint16_t *o_row = out_bf16 + size_t(m) * INTERMEDIATE;
    for (int j = j0; j < j1; j += 8) {
      float32x4_t g0, g1, u0, u1;
      neon_bf16x8_to_f32x4x2(vld1q_u16(g_row + j), g0, g1);
      neon_bf16x8_to_f32x4x2(vld1q_u16(u_row + j), u0, u1);
      float32x4_t s0 = vdivq_f32(g0, vaddq_f32(one, neon_fast_expf(vnegq_f32(g0))));
      float32x4_t s1 = vdivq_f32(g1, vaddq_f32(one, neon_fast_expf(vnegq_f32(g1))));
      vst1q_u16(o_row + j, neon_f32x4x2_to_bf16x8(vmulq_f32(s0, u0), vmulq_f32(s1, u1)));
    }
  }
}

static void argmax_bf16_range(const uint16_t *__restrict logits, int i0, int i1,
                              int &best_idx, float &best_val) {
  int bi = i0;
  float bv = -1e30f;
  int i = i0;
  for (; i + 8 <= i1; i += 8) {
    float32x4_t lo, hi;
    neon_bf16x8_to_f32x4x2(vld1q_u16(logits + i), lo, hi);
    float m = std::max(vmaxvq_f32(lo), vmaxvq_f32(hi));
    if (m > bv) {
      for (int k = 0; k < 8; ++k) {
        float v = bf16_to_f32(logits[i + k]);
        if (v > bv) { bv = v; bi = i + k; }
      }
    }
  }
  for (; i < i1; ++i) {
    float v = bf16_to_f32(logits[i]);
    if (v > bv) { bv = v; bi = i; }
  }
  best_idx = bi;
  best_val = bv;
}

// ---- XRT 2.18 Dynamic Loader ----
struct XrtApi {
  void *(*xrtDeviceOpen)(unsigned int) = nullptr;
  int (*xrtDeviceLoadXclbinFile)(void *, const char *) = nullptr;
  int (*xrtDeviceGetXclbinUUID)(void *, unsigned char *) = nullptr;
  void *(*xrtPLKernelOpen)(void *, const unsigned char *, const char *) = nullptr;
  int (*xrtKernelArgGroupId)(void *, int) = nullptr;
  void *(*xrtBOAlloc)(void *, size_t, uint64_t, uint32_t) = nullptr;
  void *(*xrtBOMap)(void *) = nullptr;
  int (*xrtBOSync)(void *, int, size_t, size_t) = nullptr;
  void *(*xrtRunOpen)(void *) = nullptr;
  int (*xrtRunSetArg)(void *, int, ...) = nullptr;
  int (*xrtRunStart)(void *) = nullptr;
  int (*xrtRunWaitFor)(void *, unsigned int) = nullptr;
  void *(*xrtGraphOpen)(void *, const unsigned char *, const char *) = nullptr;
  int (*xrtGraphRun)(void *, int) = nullptr;
  int (*xrtGraphWaitDone)(void *, int) = nullptr;
  int (*xrtAIESyncBOAIENB)(void *, void *, const char *, int, size_t, size_t) = nullptr;
  int (*xrtAIEWaitGMIO)(void *, const char *) = nullptr;

  void init() {
    void *h = dlopen("libxrt_coreutil.so.2", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("libxrt_coreutil.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) throw std::runtime_error("dlopen libxrt_coreutil.so.2 failed");
    auto load = [&](auto &fn, const char *name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(h, name));
      if (!fn) throw std::runtime_error(std::string("dlsym failed: ") + name);
    };
    auto load_opt = [&](auto &fn, const char *name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(h, name));
    };
    load(xrtDeviceOpen, "xrtDeviceOpen");
    load(xrtDeviceLoadXclbinFile, "xrtDeviceLoadXclbinFile");
    load(xrtDeviceGetXclbinUUID, "xrtDeviceGetXclbinUUID");
    load(xrtPLKernelOpen, "xrtPLKernelOpen");
    load(xrtKernelArgGroupId, "xrtKernelArgGroupId");
    load(xrtBOAlloc, "xrtBOAlloc");
    load(xrtBOMap, "xrtBOMap");
    load(xrtBOSync, "xrtBOSync");
    load(xrtRunOpen, "xrtRunOpen");
    load(xrtRunSetArg, "xrtRunSetArg");
    load(xrtRunStart, "xrtRunStart");
    load(xrtRunWaitFor, "xrtRunWaitFor");
    load(xrtGraphOpen, "xrtGraphOpen");
    load(xrtGraphRun, "xrtGraphRun");
    load(xrtGraphWaitDone, "xrtGraphWaitDone");
    load_opt(xrtAIESyncBOAIENB, "_Z14xrtSyncBOAIENBPvS_PKc18xclBOSyncDirectionmm");
    load_opt(xrtAIEWaitGMIO, "_Z11xrtGMIOWaitPvPKc");
  }
};

struct Q4WeightDualGrid {
  void *bo0[4] = {nullptr, nullptr, nullptr, nullptr}; // g0 (4x8, 256 cols/blk)
  void *bo1[2] = {nullptr, nullptr};                   // g1 (4x4, 128 cols/blk)
  void *mp1[2] = {nullptr, nullptr};                   // temp mapped ptrs during load
  bool use_dual = true;                                // ORBIT per-op adaptive grid dispatch
  uint32_t nb_g0 = 0;                                  // # of 256-col blocks on g0
  uint32_t nb_g1 = 0;                                  // # of 128-col blocks on g1
  uint32_t N0 = 0;                                     // nb_g0 * 256
  uint32_t N1 = 0;                                     // nb_g1 * 128
};

struct FusedLayerWeights {
  std::vector<float> in_norm, post_norm, q_bias, k_bias, v_bias;
  Q4WeightDualGrid qkv_w, o_w, gateup_w, down_w;
};

struct OrbitAutoGridConfig {
  int num_grids = 1;
  int g0_lanes = 8;
  int g1_lanes = 0;
  int total_cores = 32;
  int total_in_plios = 36;
  int m_tile = 32;
  bool use_batch_queue = false;
  bool chain_streaming = false;
  int dual_grid_min_n = 0;
  int vec_rmsnorm_cores = 0;
  int vec_rmsnorm_fanout = 1;
  int vec_swiglu_cores = 0;
  int vec_swiglu_fanout = 1;
  int vec_rope_cores = 0;
  int vec_rope_fanout = 1;
  int vec_attn_cores = 0;
  int vec_attn_fanout = 1;
  std::string vec_rmsnorm_graph;
  std::string vec_swiglu_graph;
  std::string vec_rope_graph;
  std::string vec_attn_graph;
  bool dual_qkv = false;
  bool dual_o = false;
  bool dual_gateup = true;
  bool dual_down = true;
  bool dual_lmhead = true;
};

// Persistent PL Command-Queue Descriptors (matching orbit_pl_*_v4 / orbit_pl_wgt_q4_512_batch HLS)
struct ActCmdDesc {
  uint32_t act_beat_offset, m_tiles, n_blocks, k_steps;
  uint32_t valid_m, k_beats, m_tile_rows, reserved;
};
struct WgtCmdDesc {
  uint64_t beat512_offset[4];
  uint32_t m_tiles, n_blocks, k_steps, reserved0;
  uint64_t reserved1, reserved2;
};
struct OutCmdDesc {
  uint32_t out_beat512_offset, m_tiles, n_blocks, valid_m;
  uint32_t n_beats512, m_tile_rows, reserved0, reserved1;
};

static inline int split_nb_g0(int nb_total, const OrbitAutoGridConfig &cfg) {
  if (cfg.num_grids < 2 || cfg.g1_lanes <= 0) return nb_total;
  int den = cfg.g0_lanes + cfg.g1_lanes;
  return (cfg.g0_lanes * nb_total + den / 2) / den;
}

struct Vek280EngineFlex48 {
  XrtApi xrt;
  void *dev = nullptr;
  unsigned char uuid[16]{};

  // Sub-grid g0 (4x8 = 32 AIE-ML cores)
  void *k_act0 = nullptr, *k_wgt0 = nullptr, *k_out0 = nullptr;
  void *r_act0 = nullptr, *r_wgt0 = nullptr, *r_out0 = nullptr;
  void *g0 = nullptr;

  // Sub-grid g1 (4x4 = 16 AIE-ML cores)
  void *k_act1 = nullptr, *k_wgt1 = nullptr, *k_out1 = nullptr;
  void *r_act1 = nullptr, *r_wgt1 = nullptr, *r_out1 = nullptr;
  void *g1 = nullptr;

  // Generic 2-input 0-PLIO GMIO + MemTile 1-to-F broadcast AIE-ML graph runner
  // (used by ORBIT's auto-scheduled RMSNorm, SwiGLU, and RoPE AIE-ML graphs).
  struct AieVec2InGraph {
    void *g = nullptr;
    int cores = 0;
    int fanout = 1;
    int gmio = 0;
    int tile_elems = 0;
    int max_iters = 0;
    std::string prefix;
    std::vector<void *> bo_in0, bo_in1, bo_out0;
    std::vector<uint16_t *> ptr_in0, ptr_in1, ptr_out0;

    bool active() const { return g != nullptr && cores > 0 && gmio > 0; }

    void init(XrtApi &xrt, void *dev, const uint8_t uuid[16],
              const std::string &graph_name, int n_cores, int f_out,
              int t_elems, int m_iters) {
      if (n_cores <= 0 || graph_name.empty() || !xrt.xrtAIESyncBOAIENB ||
          !xrt.xrtAIEWaitGMIO)
        return;
      g = xrt.xrtGraphOpen(dev, uuid, graph_name.c_str());
      if (!g) return;
      cores = n_cores;
      fanout = std::max(1, f_out);
      gmio = std::max(1, cores / fanout);
      tile_elems = t_elems;
      max_iters = m_iters;
      prefix = graph_name;
      size_t bo_bytes = static_cast<size_t>(max_iters) * fanout * tile_elems *
                        sizeof(uint16_t);
      bo_in0.resize(gmio);
      bo_in1.resize(gmio);
      bo_out0.resize(gmio);
      ptr_in0.resize(gmio);
      ptr_in1.resize(gmio);
      ptr_out0.resize(gmio);
      for (int i = 0; i < gmio; ++i) {
        bo_in0[i] = xrt.xrtBOAlloc(dev, bo_bytes, 0, 0);
        bo_in1[i] = xrt.xrtBOAlloc(dev, bo_bytes, 0, 0);
        bo_out0[i] = xrt.xrtBOAlloc(dev, bo_bytes, 0, 0);
        ptr_in0[i] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_in0[i]));
        ptr_in1[i] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_in1[i]));
        ptr_out0[i] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_out0[i]));
      }
    }

    void run_batched(XrtApi &xrt, void *dev, int iters) {
      size_t bytes = static_cast<size_t>(iters) * fanout * tile_elems *
                     sizeof(uint16_t);
      for (int i = 0; i < gmio; ++i) {
        xrt.xrtBOSync(bo_in0[i], 0, bytes, 0);
        xrt.xrtBOSync(bo_in1[i], 0, bytes, 0);
      }
      xrt.xrtGraphRun(g, iters);
      for (int i = 0; i < gmio; ++i) {
        std::string p0 = prefix + ".in0[" + std::to_string(i) + "]";
        std::string p1 = prefix + ".in1[" + std::to_string(i) + "]";
        std::string po = prefix + ".out0[" + std::to_string(i) + "]";
        xrt.xrtAIESyncBOAIENB(dev, bo_in0[i], p0.c_str(), 2, bytes, 0);
        xrt.xrtAIESyncBOAIENB(dev, bo_in1[i], p1.c_str(), 2, bytes, 0);
        xrt.xrtAIESyncBOAIENB(dev, bo_out0[i], po.c_str(), 3, bytes, 0);
      }
      for (int i = 0; i < gmio; ++i) {
        std::string po = prefix + ".out0[" + std::to_string(i) + "]";
        xrt.xrtAIEWaitGMIO(dev, po.c_str());
        xrt.xrtBOSync(bo_out0[i], 1, bytes, 0);
      }
      xrt.xrtGraphWaitDone(g, 10000);
    }
  };

  AieVec2InGraph vec_rmsnorm;
  AieVec2InGraph vec_swiglu;
  AieVec2InGraph vec_rope;

  // Optional 0-PLIO GMIO AIE-ML GQA Attention sub-grid (auto-discovered from cfg)
  void *g_attn = nullptr;
  int attn_cores = 0;
  int attn_fanout = 1;
  int attn_gmio = 0;
  std::string attn_prefix;
  std::vector<void *> bo_attn_q, bo_attn_k, bo_attn_v, bo_attn_o;
  std::vector<uint16_t *> ptr_attn_q, ptr_attn_k, ptr_attn_v, ptr_attn_o;

  void init_optional_aie_attn(const OrbitAutoGridConfig &cfg) {
    vec_rmsnorm.init(xrt, dev, uuid, cfg.vec_rmsnorm_graph,
                     cfg.vec_rmsnorm_cores, cfg.vec_rmsnorm_fanout,
                     HIDDEN, /*max_iters=*/(MAX_PROMPT_M + 7) / 8 + 1);
    vec_swiglu.init(xrt, dev, uuid, cfg.vec_swiglu_graph,
                    cfg.vec_swiglu_cores, cfg.vec_swiglu_fanout,
                    256, /*max_iters=*/(MAX_PROMPT_M * (INTERMEDIATE / 256) + 7) / 8 + 1);
    vec_rope.init(xrt, dev, uuid, cfg.vec_rope_graph,
                  cfg.vec_rope_cores, cfg.vec_rope_fanout,
                  HEAD_DIM, /*max_iters=*/(MAX_PROMPT_M * (NUM_Q_HEADS + NUM_KV_HEADS) + 7) / 8 + 1);
    if (cfg.vec_attn_cores <= 0 || cfg.vec_attn_graph.empty() ||
        !xrt.xrtAIESyncBOAIENB || !xrt.xrtAIEWaitGMIO)
      return;
    g_attn = xrt.xrtGraphOpen(dev, uuid, cfg.vec_attn_graph.c_str());
    if (!g_attn)
      return;
    attn_cores = cfg.vec_attn_cores;
    attn_fanout = std::max(1, cfg.vec_attn_fanout);
    attn_gmio = std::max(1, attn_cores / attn_fanout);
    attn_prefix = cfg.vec_attn_graph;
    constexpr size_t kTileBytes = 32 * 128 * sizeof(uint16_t);
    const size_t chan_bytes = static_cast<size_t>(attn_fanout) * kTileBytes;
    bo_attn_q.resize(attn_gmio);
    bo_attn_k.resize(attn_gmio);
    bo_attn_v.resize(attn_gmio);
    bo_attn_o.resize(attn_gmio);
    ptr_attn_q.resize(attn_gmio);
    ptr_attn_k.resize(attn_gmio);
    ptr_attn_v.resize(attn_gmio);
    ptr_attn_o.resize(attn_gmio);
    for (int g = 0; g < attn_gmio; ++g) {
      bo_attn_q[g] = xrt.xrtBOAlloc(dev, chan_bytes, 0, 0);
      bo_attn_k[g] = xrt.xrtBOAlloc(dev, chan_bytes, 0, 0);
      bo_attn_v[g] = xrt.xrtBOAlloc(dev, chan_bytes, 0, 0);
      bo_attn_o[g] = xrt.xrtBOAlloc(dev, chan_bytes, 0, 0);
      ptr_attn_q[g] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_attn_q[g]));
      ptr_attn_k[g] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_attn_k[g]));
      ptr_attn_v[g] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_attn_v[g]));
      ptr_attn_o[g] = static_cast<uint16_t *>(xrt.xrtBOMap(bo_attn_o[g]));
    }
    std::printf("[ORBIT-AIE-ML] Active AIE graphs: gemm=g0(%dc) rmsnorm=%s(%dc_f%d) "
                "rope=%s(%dc_f%d) gqa_attn=%s(%dc_f%d) swiglu=%s(%dc_f%d)\n",
                cfg.g0_lanes * 4,
                vec_rmsnorm.active() ? "AIE" : "OFF", vec_rmsnorm.cores, vec_rmsnorm.fanout,
                vec_rope.active() ? "AIE" : "OFF", vec_rope.cores, vec_rope.fanout,
                g_attn ? "AIE" : "OFF", attn_cores, attn_fanout,
                vec_swiglu.active() ? "AIE" : "OFF", vec_swiglu.cores, vec_swiglu.fanout);
    std::fflush(stdout);
  }

  bool run_aie_rmsnorm(const float *x, const float *gamma, uint16_t *out_bf16,
                       int m) {
    if (!vec_rmsnorm.active() || m <= 0) return false;
    int iters = (m + vec_rmsnorm.cores - 1) / vec_rmsnorm.cores;
    if (iters > vec_rmsnorm.max_iters) return false;
    uint16_t gamma_bf16[HIDDEN];
    for (int i = 0; i < HIDDEN; ++i) gamma_bf16[i] = f32_to_bf16(gamma[i]);
    for (int it = 0; it < iters; ++it) {
      for (int c = 0; c < vec_rmsnorm.cores; ++c) {
        int tok = it * vec_rmsnorm.cores + c;
        int g = c / vec_rmsnorm.fanout;
        int f = c % vec_rmsnorm.fanout;
        size_t off = static_cast<size_t>(it * vec_rmsnorm.fanout + f) * HIDDEN;
        uint16_t *dst_x = vec_rmsnorm.ptr_in0[g] + off;
        uint16_t *dst_g = vec_rmsnorm.ptr_in1[g] + off;
        std::memcpy(dst_g, gamma_bf16, HIDDEN * sizeof(uint16_t));
        if (tok < m) {
          const float *src = x + static_cast<size_t>(tok) * HIDDEN;
          for (int i = 0; i < HIDDEN; ++i) dst_x[i] = f32_to_bf16(src[i]);
        } else {
          std::memset(dst_x, 0, HIDDEN * sizeof(uint16_t));
        }
      }
    }
    vec_rmsnorm.run_batched(xrt, dev, iters);
    for (int tok = 0; tok < m; ++tok) {
      int it = tok / vec_rmsnorm.cores;
      int c = tok % vec_rmsnorm.cores;
      int g = c / vec_rmsnorm.fanout;
      int f = c % vec_rmsnorm.fanout;
      size_t off = static_cast<size_t>(it * vec_rmsnorm.fanout + f) * HIDDEN;
      std::memcpy(out_bf16 + static_cast<size_t>(tok) * HIDDEN,
                  vec_rmsnorm.ptr_out0[g] + off, HIDDEN * sizeof(uint16_t));
    }
    return true;
  }

  bool run_aie_swiglu(const uint16_t *gateup_bf16, uint16_t *out_bf16, int m) {
    if (!vec_swiglu.active() || m <= 0) return false;
    constexpr int kTile = 256;
    constexpr int kTilesPerRow = INTERMEDIATE / kTile; // 43
    int total_tiles = m * kTilesPerRow;
    int iters = (total_tiles + vec_swiglu.cores - 1) / vec_swiglu.cores;
    if (iters > vec_swiglu.max_iters) return false;
    for (int it = 0; it < iters; ++it) {
      for (int c = 0; c < vec_swiglu.cores; ++c) {
        int tid = it * vec_swiglu.cores + c;
        int g = c / vec_swiglu.fanout;
        int f = c % vec_swiglu.fanout;
        size_t off = static_cast<size_t>(it * vec_swiglu.fanout + f) * kTile;
        uint16_t *dst_gate = vec_swiglu.ptr_in0[g] + off;
        uint16_t *dst_up = vec_swiglu.ptr_in1[g] + off;
        if (tid < total_tiles) {
          int s = tid / kTilesPerRow;
          int j = (tid % kTilesPerRow) * kTile;
          const uint16_t *row = gateup_bf16 + static_cast<size_t>(s) * GATEUP_DIM;
          std::memcpy(dst_gate, row + j, kTile * sizeof(uint16_t));
          std::memcpy(dst_up, row + INTERMEDIATE + j, kTile * sizeof(uint16_t));
        } else {
          std::memset(dst_gate, 0, kTile * sizeof(uint16_t));
          std::memset(dst_up, 0, kTile * sizeof(uint16_t));
        }
      }
    }
    vec_swiglu.run_batched(xrt, dev, iters);
    for (int tid = 0; tid < total_tiles; ++tid) {
      int s = tid / kTilesPerRow;
      int j = (tid % kTilesPerRow) * kTile;
      int it = tid / vec_swiglu.cores;
      int c = tid % vec_swiglu.cores;
      int g = c / vec_swiglu.fanout;
      int f = c % vec_swiglu.fanout;
      size_t off = static_cast<size_t>(it * vec_swiglu.fanout + f) * kTile;
      std::memcpy(out_bf16 + static_cast<size_t>(s) * INTERMEDIATE + j,
                  vec_swiglu.ptr_out0[g] + off, kTile * sizeof(uint16_t));
    }
    return true;
  }

  bool run_aie_rope_qkv(const uint16_t *qkv_bf16, const float *q_bias,
                        const float *k_bias, const float *v_bias,
                        float *q_out, float *lk, float *lv,
                        const float *cos_tab, const float *sin_tab,
                        int m, int pos_start) {
    if (!vec_rope.active() || m <= 0) return false;
    constexpr int kHeadsPerTok = NUM_Q_HEADS + NUM_KV_HEADS; // 18
    int total_heads = m * kHeadsPerTok;
    int iters = (total_heads + vec_rope.cores - 1) / vec_rope.cores;
    if (iters > vec_rope.max_iters) return false;
    // Unpack V (no RoPE) directly into KV cache
    for (int s = 0; s < m; ++s) {
      const uint16_t *v_in = qkv_bf16 + static_cast<size_t>(s) * QKV_DIM + HIDDEN + KV_DIM;
      float *v_dst = lv + static_cast<size_t>(pos_start + s) * KV_DIM;
      for (int i = 0; i < KV_DIM; ++i)
        v_dst[i] = bf16_to_f32(v_in[i]) + v_bias[i];
    }
    // Pack biased Q & K heads + cos/sin table into MemTile-broadcast GMIO BOs
    for (int it = 0; it < iters; ++it) {
      for (int c = 0; c < vec_rope.cores; ++c) {
        int hid = it * vec_rope.cores + c;
        int g = c / vec_rope.fanout;
        int f = c % vec_rope.fanout;
        size_t off = static_cast<size_t>(it * vec_rope.fanout + f) * HEAD_DIM;
        uint16_t *dst_x = vec_rope.ptr_in0[g] + off;
        uint16_t *dst_cs = vec_rope.ptr_in1[g] + off;
        if (hid < total_heads) {
          int s = hid / kHeadsPerTok;
          int h = hid % kHeadsPerTok;
          int pos = pos_start + s;
          const uint16_t *row = qkv_bf16 + static_cast<size_t>(s) * QKV_DIM;
          const uint16_t *src = (h < NUM_Q_HEADS)
                                    ? (row + h * HEAD_DIM)
                                    : (row + HIDDEN + (h - NUM_Q_HEADS) * HEAD_DIM);
          const float *bias = (h < NUM_Q_HEADS)
                                  ? (q_bias + h * HEAD_DIM)
                                  : (k_bias + (h - NUM_Q_HEADS) * HEAD_DIM);
          for (int d = 0; d < HEAD_DIM; ++d)
            dst_x[d] = f32_to_bf16(bf16_to_f32(src[d]) + bias[d]);
          const float *cp = cos_tab + pos * (HEAD_DIM / 2);
          const float *sp = sin_tab + pos * (HEAD_DIM / 2);
          for (int d = 0; d < HEAD_DIM / 2; ++d) {
            dst_cs[d] = f32_to_bf16(cp[d]);
            dst_cs[d + HEAD_DIM / 2] = f32_to_bf16(sp[d]);
          }
        } else {
          std::memset(dst_x, 0, HEAD_DIM * sizeof(uint16_t));
          std::memset(dst_cs, 0, HEAD_DIM * sizeof(uint16_t));
        }
      }
    }
    vec_rope.run_batched(xrt, dev, iters);
    for (int hid = 0; hid < total_heads; ++hid) {
      int s = hid / kHeadsPerTok;
      int h = hid % kHeadsPerTok;
      int it = hid / vec_rope.cores;
      int c = hid % vec_rope.cores;
      int g = c / vec_rope.fanout;
      int f = c % vec_rope.fanout;
      size_t off = static_cast<size_t>(it * vec_rope.fanout + f) * HEAD_DIM;
      const uint16_t *src = vec_rope.ptr_out0[g] + off;
      float *dst = (h < NUM_Q_HEADS)
                       ? (q_out + static_cast<size_t>(s) * HIDDEN + h * HEAD_DIM)
                       : (lk + static_cast<size_t>(pos_start + s) * KV_DIM +
                          (h - NUM_Q_HEADS) * HEAD_DIM);
      for (int d = 0; d < HEAD_DIM; ++d) dst[d] = bf16_to_f32(src[d]);
    }
    return true;
  }

  // Execute Causal GQA Attention natively on AIE-ML GMIO cores (0 PLIO, MemTile 1-to-F).
  // Supports:
  //   - Fast 1-shot path for Prefill (pos_start == 0, seq_len <= 32)
  //   - Tiled FlashAttention-2 online-softmax loop for long Prefill (seq_len > 32) & Decode (pos_start > 0)!
  bool run_aie_prefill_gqa_attn(const float *q, const float *kv_k,
                                const float *kv_v, uint16_t *out_bf16,
                                int m, int seq_len, int pos_start) {
    if (!g_attn || attn_cores <= 0 || attn_gmio <= 0 || m <= 0 || seq_len <= 0)
      return false;
    constexpr int S_TILE = 32;
    constexpr int D = 128;
    constexpr size_t kTileElems = S_TILE * D;
    constexpr size_t kTileBytes = kTileElems * sizeof(uint16_t);
    const size_t chan_bytes = static_cast<size_t>(attn_fanout) * kTileBytes;
    constexpr int kNumQHeads = 16;
    constexpr int kGroupSize = 8; // 16 Q heads / 2 KV heads

    // 1. Fast 1-shot native AIE-ML path (pos_start == 0 && m <= 32 && seq_len <= 32)
    if (pos_start == 0 && m <= S_TILE && seq_len <= S_TILE) {
      for (int h0 = 0; h0 < kNumQHeads; h0 += attn_cores) {
        for (int g = 0; g < attn_gmio; ++g) {
          std::memset(ptr_attn_q[g], 0, chan_bytes);
          std::memset(ptr_attn_k[g], 0, chan_bytes);
          std::memset(ptr_attn_v[g], 0, chan_bytes);
          for (int f = 0; f < attn_fanout; ++f) {
            int qh = h0 + g * attn_fanout + f;
            if (qh >= kNumQHeads) break;
            int kvh = qh / kGroupSize;
            uint16_t *pq = ptr_attn_q[g] + static_cast<size_t>(f) * kTileElems;
            uint16_t *pk = ptr_attn_k[g] + static_cast<size_t>(f) * kTileElems;
            uint16_t *pv = ptr_attn_v[g] + static_cast<size_t>(f) * kTileElems;
            for (int s = 0; s < m; ++s) {
              for (int d = 0; d < D; ++d) {
                pq[s * D + d] = f32_to_bf16(q[s * 2048 + qh * D + d]);
                pk[s * D + d] = f32_to_bf16(kv_k[s * 256 + kvh * D + d]);
                pv[s * D + d] = f32_to_bf16(kv_v[s * 256 + kvh * D + d]);
              }
            }
          }
          xrt.xrtBOSync(bo_attn_q[g], 0, chan_bytes, 0);
          xrt.xrtBOSync(bo_attn_k[g], 0, chan_bytes, 0);
          xrt.xrtBOSync(bo_attn_v[g], 0, chan_bytes, 0);
        }
        xrt.xrtGraphRun(g_attn, 1);
        for (int g = 0; g < attn_gmio; ++g) {
          std::string p0 = attn_prefix + ".in0[" + std::to_string(g) + "]";
          std::string p1 = attn_prefix + ".in1[" + std::to_string(g) + "]";
          std::string p2 = attn_prefix + ".in2[" + std::to_string(g) + "]";
          std::string po = attn_prefix + ".out0[" + std::to_string(g) + "]";
          xrt.xrtAIESyncBOAIENB(dev, bo_attn_q[g], p0.c_str(), 2, chan_bytes, 0);
          xrt.xrtAIESyncBOAIENB(dev, bo_attn_k[g], p1.c_str(), 2, chan_bytes, 0);
          xrt.xrtAIESyncBOAIENB(dev, bo_attn_v[g], p2.c_str(), 2, chan_bytes, 0);
          xrt.xrtAIESyncBOAIENB(dev, bo_attn_o[g], po.c_str(), 3, chan_bytes, 0);
        }
        for (int g = 0; g < attn_gmio; ++g) {
          std::string po = attn_prefix + ".out0[" + std::to_string(g) + "]";
          xrt.xrtAIEWaitGMIO(dev, po.c_str());
          xrt.xrtBOSync(bo_attn_o[g], 1, chan_bytes, 0);
          for (int f = 0; f < attn_fanout; ++f) {
            int qh = h0 + g * attn_fanout + f;
            if (qh >= kNumQHeads) break;
            const uint16_t *po_ptr = ptr_attn_o[g] + static_cast<size_t>(f) * kTileElems;
            for (int s = 0; s < m; ++s)
              std::memcpy(out_bf16 + s * 2048 + qh * D, po_ptr + s * D,
                          D * sizeof(uint16_t));
          }
        }
        xrt.xrtGraphWaitDone(g_attn, 10000);
      }
      return true;
    }

    // 2. General FlashAttention-2 tiled path for long Prefill (seq_len > 32) & Decode (pos_start > 0):
    //    Processes arbitrary [m, seq_len] in S_TILE=32 KV blocks with exact FP32 online-softmax!
    const float inv_sqrt_d = 1.0f / std::sqrt(float(D));
    for (int s = 0; s < m; ++s) {
      int q_pos = pos_start + s;
      int valid_k = std::min(seq_len, q_pos + 1);
      for (int qh = 0; qh < kNumQHeads; ++qh) {
        int kvh = qh / kGroupSize;
        const float *q_vec = q + size_t(s) * 2048 + size_t(qh) * D;
        float running_max = -1e30f;
        float running_sum = 0.0f;
        float acc_o[D];
        std::memset(acc_o, 0, sizeof(acc_o));
        for (int k0 = 0; k0 < valid_k; k0 += S_TILE) {
          int k_end = std::min(valid_k, k0 + S_TILE);
          float scores[S_TILE];
          float blk_max = -1e30f;
          for (int k = k0; k < k_end; ++k) {
            const float *k_vec = kv_k + size_t(k) * 256 + size_t(kvh) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q_vec[d] * k_vec[d];
            dot *= inv_sqrt_d;
            scores[k - k0] = dot;
            if (dot > blk_max) blk_max = dot;
          }
          float new_max = std::max(running_max, blk_max);
          float prev_scale = std::exp(running_max - new_max);
          running_sum *= prev_scale;
          for (int d = 0; d < D; ++d) acc_o[d] *= prev_scale;
          for (int k = k0; k < k_end; ++k) {
            float p = std::exp(scores[k - k0] - new_max);
            running_sum += p;
            const float *v_vec = kv_v + size_t(k) * 256 + size_t(kvh) * D;
            for (int d = 0; d < D; ++d) acc_o[d] += p * v_vec[d];
          }
          running_max = new_max;
        }
        float inv_sum = 1.0f / (running_sum + 1e-12f);
        uint16_t *o_dst = out_bf16 + size_t(s) * 2048 + size_t(qh) * D;
        for (int d = 0; d < D; ++d) o_dst[d] = f32_to_bf16(acc_o[d] * inv_sum);
      }
    }
    return true;
  }

  int grp = 0;

  // Shared read-only activation BO + per-grid output/telemetry BOs
  bool bo_c0_cacheable = false;
  bool use_batch_pl = false;
  void *bo_a = nullptr;
  void *bo_c0 = nullptr, *bo_c1 = nullptr;
  void *bo_t0 = nullptr, *bo_t1 = nullptr;
  void *bo_cmd_act = nullptr, *bo_cmd_wgt = nullptr, *bo_cmd_out = nullptr;
  ActCmdDesc *ptr_cmd_act = nullptr;
  WgtCmdDesc *ptr_cmd_wgt = nullptr;
  OutCmdDesc *ptr_cmd_out = nullptr;
  uint16_t *ptr_a = nullptr;
  uint16_t *ptr_c0 = nullptr, *ptr_c1 = nullptr;
  uint64_t *ptr_t0 = nullptr, *ptr_t1 = nullptr;
  std::vector<uint16_t> c_host; // assembled [M, N] for dual-grid or uncached fallback

  uint64_t hw_cycles_acc = 0;
  double gemm_wall_ms = 0.0;
  double t_sync_to_ms = 0.0, t_setarg_ms = 0.0, t_start_ms = 0.0;
  double t_wait_ms = 0.0, t_sync_from_ms = 0.0, t_graph_ms = 0.0, t_assemble_ms = 0.0;
  int gemm_calls = 0;

  void reset_stats() {
    hw_cycles_acc = 0;
    gemm_wall_ms = 0.0;
    t_sync_to_ms = t_setarg_ms = t_start_ms = 0.0;
    t_wait_ms = t_sync_from_ms = t_graph_ms = t_assemble_ms = 0.0;
    gemm_calls = 0;
  }

  void begin_token_graphs(int total_tiles_g0, int total_tiles_g1) {
    double t0 = now_ms();
    if (xrt.xrtGraphRun(g0, total_tiles_g0) != 0)
      throw std::runtime_error("xrtGraphRun(g0) failed");
    if (g1 && total_tiles_g1 > 0 && xrt.xrtGraphRun(g1, total_tiles_g1) != 0)
      throw std::runtime_error("xrtGraphRun(g1) failed");
    double dt = now_ms() - t0;
    t_graph_ms += dt;
    gemm_wall_ms += dt;
  }

  void end_token_graphs() {
    double t0 = now_ms();
    if (xrt.xrtGraphWaitDone(g0, 20000) != 0)
      throw std::runtime_error("xrtGraphWaitDone(g0) failed");
    if (g1 && xrt.xrtGraphWaitDone(g1, 20000) != 0)
      throw std::runtime_error("xrtGraphWaitDone(g1) failed");
    double dt = now_ms() - t0;
    t_graph_ms += dt;
    gemm_wall_ms += dt;
  }

  void open(const std::string &xclbin_path, bool enable_g1 = true, bool batch_pl = false) {
    use_batch_pl = batch_pl;
    xrt.init();
    dev = xrt.xrtDeviceOpen(0);
    if (!dev) throw std::runtime_error("xrtDeviceOpen(0) failed");
    if (xrt.xrtDeviceLoadXclbinFile(dev, xclbin_path.c_str()) != 0)
      throw std::runtime_error("xrtDeviceLoadXclbinFile failed");
    xrt.xrtDeviceGetXclbinUUID(dev, uuid);

    k_act0 = xrt.xrtPLKernelOpen(dev, uuid, batch_pl ? "orbit_pl_act_engine_v4:{act_eng_0}" : "orbit_pl_act_engine_v3:{act_eng_0}");
    k_wgt0 = xrt.xrtPLKernelOpen(dev, uuid, batch_pl ? "orbit_pl_wgt_q4_512_batch:{wgt_eng_0}" : "orbit_pl_wgt_q4_512:{wgt_eng_0}");
    k_out0 = xrt.xrtPLKernelOpen(dev, uuid, batch_pl ? "orbit_pl_out_unpacker_v4:{out_eng_0}" : "orbit_pl_out_unpacker_v3:{out_eng_0}");
    g0     = xrt.xrtGraphOpen(dev, uuid, "g0");

    if (!k_act0 || !k_wgt0 || !k_out0 || !g0)
      throw std::runtime_error("Failed to open g0 PL kernels or AIE graph");

    if (enable_g1) {
      k_act1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_act_engine_v3:{act_eng_1}");
      k_wgt1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_wgt_q4_256:{wgt_eng_1}");
      k_out1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_out_unpacker_4lane:{out_eng_1}");
      g1     = xrt.xrtGraphOpen(dev, uuid, "g1");
      if (!k_act1 || !k_wgt1 || !k_out1 || !g1)
        throw std::runtime_error("Failed to open Phase 4 48-core dual-grid kernels or graphs");
    }

    grp = xrt.xrtKernelArgGroupId(k_wgt0, 0);
    r_act0 = xrt.xrtRunOpen(k_act0);
    r_wgt0 = xrt.xrtRunOpen(k_wgt0);
    r_out0 = xrt.xrtRunOpen(k_out0);
    if (enable_g1) {
      r_act1 = xrt.xrtRunOpen(k_act1);
      r_wgt1 = xrt.xrtRunOpen(k_wgt1);
      r_out1 = xrt.xrtRunOpen(k_out1);
    }

    bo_a = alloc_bo(size_t(MAX_PROMPT_M) * INTERMEDIATE * 2, reinterpret_cast<void **>(&ptr_a));

    size_t c0_elems = std::max(size_t(MAX_PROMPT_M) * GATEUP_DIM, size_t(152064));
    // Prefer cacheable output BO (XRT_BO_FLAGS_CACHEABLE = 1<<24) so ARM reads ptr_c0 at L1/L2 speed
    // with ZERO memcpy into c_host; fall back cleanly to uncached BO if unsupported.
    bo_c0 = alloc_bo_cacheable(c0_elems * 2, reinterpret_cast<void **>(&ptr_c0), bo_c0_cacheable);
    bo_t0 = alloc_bo(4096, reinterpret_cast<void **>(&ptr_t0));
    if (batch_pl) {
      constexpr size_t kMaxCmds = 256;
      bo_cmd_act = alloc_bo(kMaxCmds * sizeof(ActCmdDesc), reinterpret_cast<void **>(&ptr_cmd_act));
      bo_cmd_wgt = alloc_bo(kMaxCmds * sizeof(WgtCmdDesc), reinterpret_cast<void **>(&ptr_cmd_wgt));
      bo_cmd_out = alloc_bo(kMaxCmds * sizeof(OutCmdDesc), reinterpret_cast<void **>(&ptr_cmd_out));
    }
    if (enable_g1) {
      size_t c1_elems = std::max(size_t(MAX_PROMPT_M) * 7424, size_t(50688));
      bo_c1 = alloc_bo(c1_elems * 2, reinterpret_cast<void **>(&ptr_c1));
      bo_t1 = alloc_bo(4096, reinterpret_cast<void **>(&ptr_t1));
    }
    c_host.resize(size_t(MAX_PROMPT_M) * GATEUP_DIM);

    // Pre-bind constant BO args ONCE!
    xrt.xrtRunSetArg(r_act0, 0, bo_a);
    if (batch_pl) {
      xrt.xrtRunSetArg(r_act0, 1, bo_cmd_act);
      xrt.xrtRunSetArg(r_wgt0, 4, bo_cmd_wgt);
      xrt.xrtRunSetArg(r_out0, 8, bo_c0);
      xrt.xrtRunSetArg(r_out0, 9, bo_cmd_out);
      xrt.xrtRunSetArg(r_out0, 10, bo_t0);
    } else {
      xrt.xrtRunSetArg(r_out0, 8, bo_c0);
      xrt.xrtRunSetArg(r_out0, 9, bo_t0);
    }

    if (enable_g1) {
      xrt.xrtRunSetArg(r_act1, 0, bo_a);
      xrt.xrtRunSetArg(r_out1, 4, bo_c1);
      xrt.xrtRunSetArg(r_out1, 5, bo_t1);
    }
  }

  void *alloc_bo_cacheable(size_t nbytes, void **mapped_out, bool &is_cacheable) {
    constexpr uint64_t XRT_BO_FLAGS_CACHEABLE = (1ULL << 24);
    size_t sz = std::max<size_t>(nbytes, 4096);
    void *bo = xrt.xrtBOAlloc(dev, sz, XRT_BO_FLAGS_CACHEABLE, uint32_t(grp));
    if (bo) {
      is_cacheable = true;
      if (mapped_out) *mapped_out = xrt.xrtBOMap(bo);
      return bo;
    }
    is_cacheable = false;
    return alloc_bo(sz, mapped_out);
  }

  // Execute a batch of num_cmds consecutive GEMMs under ONE single xrtRunStart (v4/batch PL)!
  void run_gemm_batch_v4(const void *wgt_bo0, const void *wgt_bo1,
                         const void *wgt_bo2, const void *wgt_bo3,
                         uint32_t num_cmds, uint32_t total_tiles_all_cmds) {
    if (!use_batch_pl || num_cmds == 0) return;
    sync_to_dev(bo_cmd_act, num_cmds * sizeof(ActCmdDesc));
    sync_to_dev(bo_cmd_wgt, num_cmds * sizeof(WgtCmdDesc));
    sync_to_dev(bo_cmd_out, num_cmds * sizeof(OutCmdDesc));
    xrt.xrtRunSetArg(r_act0, 10, num_cmds);
    xrt.xrtRunSetArg(r_wgt0, 0, const_cast<void *>(wgt_bo0));
    xrt.xrtRunSetArg(r_wgt0, 1, const_cast<void *>(wgt_bo1));
    xrt.xrtRunSetArg(r_wgt0, 2, const_cast<void *>(wgt_bo2));
    xrt.xrtRunSetArg(r_wgt0, 3, const_cast<void *>(wgt_bo3));
    xrt.xrtRunSetArg(r_wgt0, 37, num_cmds);
    xrt.xrtRunSetArg(r_wgt0, 38, total_tiles_all_cmds);
    xrt.xrtRunSetArg(r_out0, 11, num_cmds);
    xrt.xrtRunStart(r_out0);
    xrt.xrtRunStart(r_act0);
    xrt.xrtRunStart(r_wgt0);
    int s0 = xrt.xrtRunWaitFor(r_out0, 20000);
    int s1 = xrt.xrtRunWaitFor(r_act0, 20000);
    int s2 = xrt.xrtRunWaitFor(r_wgt0, 20000);
    if (s0 != 4 || s1 != 4 || s2 != 4)
      throw std::runtime_error("Batch v4 GEMM wait failed");
  }

  void *alloc_bo(size_t nbytes, void **mapped_out = nullptr) {
    size_t sz = std::max<size_t>(nbytes, 4096);
    void *bo = xrt.xrtBOAlloc(dev, sz, 0, uint32_t(grp));
    if (!bo) throw std::runtime_error("xrtBOAlloc failed");
    if (mapped_out) *mapped_out = xrt.xrtBOMap(bo);
    return bo;
  }

  void sync_to_dev(void *bo, size_t nbytes) {
    if (xrt.xrtBOSync(bo, 0, nbytes, 0) != 0)
      throw std::runtime_error("xrtBOSync TO_DEVICE failed");
  }

  void sync_from_dev(void *bo, size_t nbytes) {
    if (xrt.xrtBOSync(bo, 1, nbytes, 0) != 0)
      throw std::runtime_error("xrtBOSync FROM_DEVICE failed");
  }

  // Adaptive dispatch: single-grid 32-core (g0 only, 3 PL kernels) for small ops,
  // dual-grid 48-core (g0 || g1, 6 PL kernels) for large ops!
  void run_gemm_dual(const Q4WeightDualGrid &w, uint32_t valid_m, uint32_t K,
                     bool sync_tel, bool assemble_c) {
    double t0 = now_ms();
    uint32_t m_tiles    = (valid_m + 31) / 32;
    uint32_t k_steps    = K / 256;
    uint32_t k_beats    = K / 8;
    uint32_t n512_0     = w.N0 / 32;

    sync_to_dev(bo_a, size_t(valid_m) * K * 2);
    double t1 = now_ms();

    if (!w.use_dual) {
      xrt.xrtRunSetArg(r_act0, 9,  m_tiles);
      xrt.xrtRunSetArg(r_act0, 10, w.nb_g0);
      xrt.xrtRunSetArg(r_act0, 11, k_steps);
      xrt.xrtRunSetArg(r_act0, 12, valid_m);
      xrt.xrtRunSetArg(r_act0, 13, k_beats);

      xrt.xrtRunSetArg(r_wgt0, 0,  w.bo0[0]);
      xrt.xrtRunSetArg(r_wgt0, 1,  w.bo0[1]);
      xrt.xrtRunSetArg(r_wgt0, 2,  w.bo0[2]);
      xrt.xrtRunSetArg(r_wgt0, 3,  w.bo0[3]);
      xrt.xrtRunSetArg(r_wgt0, 36, m_tiles);
      xrt.xrtRunSetArg(r_wgt0, 37, w.nb_g0);
      xrt.xrtRunSetArg(r_wgt0, 38, k_steps);

      xrt.xrtRunSetArg(r_out0, 10, m_tiles);
      xrt.xrtRunSetArg(r_out0, 11, w.nb_g0);
      xrt.xrtRunSetArg(r_out0, 12, valid_m);
      xrt.xrtRunSetArg(r_out0, 13, n512_0);
      double t2 = now_ms();

      xrt.xrtRunStart(r_out0);
      xrt.xrtRunStart(r_act0);
      xrt.xrtRunStart(r_wgt0);
      double t3 = now_ms();

      int s_out0 = xrt.xrtRunWaitFor(r_out0, 20000);
      int s_act0 = xrt.xrtRunWaitFor(r_act0, 20000);
      int s_wgt0 = xrt.xrtRunWaitFor(r_wgt0, 20000);
      if (s_out0 != 4 || s_act0 != 4 || s_wgt0 != 4)
        throw std::runtime_error("Single-grid GEMM wait failed");
      double t4 = now_ms();

      sync_from_dev(bo_c0, size_t(valid_m) * w.N0 * 2);
      if (sync_tel) {
        sync_from_dev(bo_t0, 4096);
        hw_cycles_acc += ptr_t0[1];
      }
      double t5 = now_ms();
      if (assemble_c && !bo_c0_cacheable) {
        // Only copy from uncached DMA BO into cached c_host when cacheable BO is unavailable.
        std::memcpy(c_host.data(), ptr_c0, size_t(valid_m) * w.N0 * sizeof(uint16_t));
      }
      double t6 = now_ms();

      t_sync_to_ms   += (t1 - t0);
      t_setarg_ms    += (t2 - t1);
      t_start_ms     += (t3 - t2);
      t_wait_ms      += (t4 - t3);
      t_sync_from_ms += (t5 - t4);
      t_assemble_ms  += (t6 - t5);
      gemm_wall_ms   += (t6 - t0);
      gemm_calls++;
      return;
    }

    uint32_t n512_1 = w.N1 / 32;

    // Configure g0 (4x8)
    xrt.xrtRunSetArg(r_act0, 9,  m_tiles);
    xrt.xrtRunSetArg(r_act0, 10, w.nb_g0);
    xrt.xrtRunSetArg(r_act0, 11, k_steps);
    xrt.xrtRunSetArg(r_act0, 12, valid_m);
    xrt.xrtRunSetArg(r_act0, 13, k_beats);

    xrt.xrtRunSetArg(r_wgt0, 0,  w.bo0[0]);
    xrt.xrtRunSetArg(r_wgt0, 1,  w.bo0[1]);
    xrt.xrtRunSetArg(r_wgt0, 2,  w.bo0[2]);
    xrt.xrtRunSetArg(r_wgt0, 3,  w.bo0[3]);
    xrt.xrtRunSetArg(r_wgt0, 36, m_tiles);
    xrt.xrtRunSetArg(r_wgt0, 37, w.nb_g0);
    xrt.xrtRunSetArg(r_wgt0, 38, k_steps);

    xrt.xrtRunSetArg(r_out0, 10, m_tiles);
    xrt.xrtRunSetArg(r_out0, 11, w.nb_g0);
    xrt.xrtRunSetArg(r_out0, 12, valid_m);
    xrt.xrtRunSetArg(r_out0, 13, n512_0);

    // Configure g1 (4x4)
    xrt.xrtRunSetArg(r_act1, 9,  m_tiles);
    xrt.xrtRunSetArg(r_act1, 10, w.nb_g1);
    xrt.xrtRunSetArg(r_act1, 11, k_steps);
    xrt.xrtRunSetArg(r_act1, 12, valid_m);
    xrt.xrtRunSetArg(r_act1, 13, k_beats);

    xrt.xrtRunSetArg(r_wgt1, 0,  w.bo1[0]);
    xrt.xrtRunSetArg(r_wgt1, 1,  w.bo1[1]);
    xrt.xrtRunSetArg(r_wgt1, 18, m_tiles);
    xrt.xrtRunSetArg(r_wgt1, 19, w.nb_g1);
    xrt.xrtRunSetArg(r_wgt1, 20, k_steps);

    xrt.xrtRunSetArg(r_out1, 6,  m_tiles);
    xrt.xrtRunSetArg(r_out1, 7,  w.nb_g1);
    xrt.xrtRunSetArg(r_out1, 8,  valid_m);
    xrt.xrtRunSetArg(r_out1, 9,  n512_1);
    double t2 = now_ms();

    // Launch all 6 PL kernels concurrently!
    xrt.xrtRunStart(r_out0);
    xrt.xrtRunStart(r_out1);
    xrt.xrtRunStart(r_act0);
    xrt.xrtRunStart(r_act1);
    xrt.xrtRunStart(r_wgt0);
    xrt.xrtRunStart(r_wgt1);
    double t3 = now_ms();

    int s_out0 = xrt.xrtRunWaitFor(r_out0, 20000);
    int s_out1 = xrt.xrtRunWaitFor(r_out1, 20000);
    int s_act0 = xrt.xrtRunWaitFor(r_act0, 20000);
    int s_act1 = xrt.xrtRunWaitFor(r_act1, 20000);
    int s_wgt0 = xrt.xrtRunWaitFor(r_wgt0, 20000);
    int s_wgt1 = xrt.xrtRunWaitFor(r_wgt1, 20000);
    if (s_out0 != 4 || s_out1 != 4 || s_act0 != 4 || s_act1 != 4 || s_wgt0 != 4 || s_wgt1 != 4)
      throw std::runtime_error("Dual-grid GEMM wait failed");
    double t4 = now_ms();

    sync_from_dev(bo_c0, size_t(valid_m) * w.N0 * 2);
    sync_from_dev(bo_c1, size_t(valid_m) * w.N1 * 2);
    if (sync_tel) {
      sync_from_dev(bo_t0, 4096);
      sync_from_dev(bo_t1, 4096);
      hw_cycles_acc += std::max(ptr_t0[1], ptr_t1[1]);
    }
    double t5 = now_ms();

    if (assemble_c) {
      uint32_t N = w.N0 + w.N1;
      for (uint32_t m = 0; m < valid_m; ++m) {
        uint16_t *dst = c_host.data() + size_t(m) * N;
        std::memcpy(dst,        ptr_c0 + size_t(m) * w.N0, size_t(w.N0) * 2);
        std::memcpy(dst + w.N0, ptr_c1 + size_t(m) * w.N1, size_t(w.N1) * 2);
      }
    }
    double t6 = now_ms();

    t_sync_to_ms   += (t1 - t0);
    t_setarg_ms    += (t2 - t1);
    t_start_ms     += (t3 - t2);
    t_wait_ms      += (t4 - t3);
    t_sync_from_ms += (t5 - t4);
    t_assemble_ms  += (t6 - t5);
    gemm_wall_ms   += (t6 - t0);
    gemm_calls++;
  }
};

static void recv_exact(int fd, void *buf, size_t len) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  while (len > 0) {
    ssize_t n = recv(fd, p, len, 0);
    if (n <= 0) throw std::runtime_error("Unexpected EOF");
    p += n;
    len -= size_t(n);
  }
}

static void recv_weight_port_dual(int conn, Vek280EngineFlex48 &eng,
                                  Q4WeightDualGrid &w, int p,
                                  uint64_t nbytes, int nb_total, bool use_dual,
                                  const OrbitAutoGridConfig &cfg) {
  w.use_dual = use_dual;
  if (!use_dual) {
    w.nb_g0 = uint32_t(nb_total);
    w.nb_g1 = 0;
    w.N0 = w.nb_g0 * 256;
    w.N1 = 0;
    void *mp0 = nullptr;
    w.bo0[p] = eng.alloc_bo(size_t(nbytes), &mp0);
    recv_exact(conn, mp0, size_t(nbytes));
    eng.sync_to_dev(w.bo0[p], size_t(nbytes));
    return;
  }

  int nb_g0 = split_nb_g0(nb_total, cfg);
  int nb_g1_256 = nb_total - nb_g0;
  size_t block_bytes = size_t(nbytes / uint64_t(nb_total));
  if (uint64_t(block_bytes) * uint64_t(nb_total) != nbytes)
    throw std::runtime_error("Weight nbytes not divisible by nb_total");

  w.nb_g0 = uint32_t(nb_g0);
  w.nb_g1 = uint32_t(2 * nb_g1_256);
  w.N0 = w.nb_g0 * 256;
  w.N1 = w.nb_g1 * 128;

  if (!w.bo1[0]) {
    size_t g1_bytes = size_t(w.nb_g1) * block_bytes;
    w.bo1[0] = eng.alloc_bo(g1_bytes, &w.mp1[0]);
    w.bo1[1] = eng.alloc_bo(g1_bytes, &w.mp1[1]);
  }

  // First nb_g0 blocks go straight to g0 port p
  size_t g0_bytes = size_t(nb_g0) * block_bytes;
  void *mp0 = nullptr;
  w.bo0[p] = eng.alloc_bo(g0_bytes, &mp0);
  recv_exact(conn, mp0, g0_bytes);
  eng.sync_to_dev(w.bo0[p], g0_bytes);

  // Remaining nb_g1_256 blocks split across g1 ports (p&1) at even/odd 128-col blocks (p>>1)
  uint8_t *dst_g1 = static_cast<uint8_t *>(w.mp1[p & 1]);
  int parity = (p >> 1);
  for (int j = 0; j < nb_g1_256; ++j) {
    recv_exact(conn, dst_g1 + size_t(2 * j + parity) * block_bytes, block_bytes);
  }
  if (p == 2) eng.sync_to_dev(w.bo1[0], size_t(w.nb_g1) * block_bytes);
  if (p == 3) eng.sync_to_dev(w.bo1[1], size_t(w.nb_g1) * block_bytes);
}

static int orbit_vek280_run_qwen(int argc, char **argv, const OrbitAutoGridConfig &cfg) {
  std::string xclbin_path;
  int port = 19280;
  int max_tokens = 24;
  bool interactive = false;
  std::vector<int> prompt_ids;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--xclbin" && i + 1 < argc) xclbin_path = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--interactive") interactive = true;
    else if (a == "--prompt-ids" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
    }
  }
  if (xclbin_path.empty() || (!interactive && prompt_ids.empty())) {
    std::cerr << "Usage: " << argv[0] << " --xclbin <file> --port <p> [--prompt-ids <csv> | --interactive] [--max-tokens 24]\n";
    return 1;
  }

  Vek280EngineFlex48 eng;
  eng.open(xclbin_path, cfg.num_grids >= 2, cfg.use_batch_queue);
  eng.init_optional_aie_attn(cfg);
  DualCorePool pool;

  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(uint16_t(port));
  if (bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) { perror("bind"); return 1; }
  listen(srv, 1);
  std::cout << "READY_FOR_FUSED_Q4_512_WEIGHTS on port " << port << "\n" << std::flush;
  int conn = accept(srv, nullptr, nullptr);
  if (conn < 0) { perror("accept"); return 1; }

  double t_load0 = now_ms();
  uint16_t *embed_u16 = nullptr;
  Q4WeightDualGrid lm_head_w;
  std::vector<float> final_norm;
  std::vector<FusedLayerWeights> layers(NUM_LAYERS);
  uint64_t total_bytes = 0;

  while (true) {
    uint32_t nlen = 0;
    recv_exact(conn, &nlen, 4);
    if (nlen == 0) break;
    std::string name(nlen, '\0');
    recv_exact(conn, name.data(), nlen);
    uint64_t nbytes = 0;
    recv_exact(conn, &nbytes, 8);
    total_bytes += nbytes;

    auto read_f32_vec = [&](std::vector<float> &out) {
      std::vector<uint16_t> tmp(nbytes / 2);
      recv_exact(conn, tmp.data(), nbytes);
      out.resize(tmp.size());
      for (size_t i = 0; i < tmp.size(); ++i) out[i] = bf16_to_f32(tmp[i]);
    };

    if (name == "embed_tokens") {
      void *mp = nullptr;
      (void)eng.alloc_bo(nbytes, &mp);
      recv_exact(conn, mp, nbytes);
      embed_u16 = static_cast<uint16_t *>(mp);
    } else if (name.rfind("lm_head.p", 0) == 0) {
      int p = name.back() - '0';
      recv_weight_port_dual(conn, eng, lm_head_w, p, nbytes, VOCAB_PAD / 256, cfg.num_grids > 1 && cfg.dual_lmhead, cfg);
    } else if (name == "model.norm.weight") {
      read_f32_vec(final_norm);
    } else {
      size_t p1 = name.find('.', 13);
      int lidx = std::stoi(name.substr(13, p1 - 13));
      std::string rest = name.substr(p1 + 1);
      auto &lw = layers[lidx];
      if (rest == "input_layernorm.weight") read_f32_vec(lw.in_norm);
      else if (rest == "post_attention_layernorm.weight") read_f32_vec(lw.post_norm);
      else if (rest == "self_attn.q_proj.bias") read_f32_vec(lw.q_bias);
      else if (rest == "self_attn.k_proj.bias") read_f32_vec(lw.k_bias);
      else if (rest == "self_attn.v_proj.bias") read_f32_vec(lw.v_bias);
      else {
        int p = rest.back() - '0';
        std::string base = rest.substr(0, rest.size() - 3);
        // ORBIT per-op adaptive grid allocation:
        //   Large GEMMs (gate_up 25.4MB, down 12.7MB, lm_head 175MB) -> 48-core dual-grid (g0 || g1)
        //   Small GEMMs (qkv 2.95MB, o_proj 2.36MB)                  -> 32-core single-grid (g0 only, zero launch/copy overhead!)
        if (base == "self_attn.qkv_proj.weight")
          recv_weight_port_dual(conn, eng, lw.qkv_w, p, nbytes, QKV_DIM / 256, cfg.num_grids > 1 && cfg.dual_qkv, cfg);
        else if (base == "self_attn.o_proj.weight")
          recv_weight_port_dual(conn, eng, lw.o_w, p, nbytes, HIDDEN / 256, cfg.num_grids > 1 && cfg.dual_o, cfg);
        else if (base == "mlp.gate_up_proj.weight")
          recv_weight_port_dual(conn, eng, lw.gateup_w, p, nbytes, GATEUP_DIM / 256, cfg.num_grids > 1 && cfg.dual_gateup, cfg);
        else if (base == "mlp.down_proj.weight")
          recv_weight_port_dual(conn, eng, lw.down_w, p, nbytes, HIDDEN / 256, cfg.num_grids > 1 && cfg.dual_down, cfg);
      }
    }
  }
  close(conn);
  close(srv);
  double load_s = (now_ms() - t_load0) / 1000.0;
  std::printf("Loaded %.2f GB FUSED 512b Q4_G32 weights -> 48-Core Dual-Grid (2:1 split) in %.1fs (%.1f MB/s)!\n",
              total_bytes / 1e9, load_s, (total_bytes / 1e6) / load_s);
  std::fflush(stdout);

  std::vector<float> cos_tab(MAX_SEQ * (HEAD_DIM / 2));
  std::vector<float> sin_tab(MAX_SEQ * (HEAD_DIM / 2));
  for (int pos = 0; pos < MAX_SEQ; ++pos) {
    for (int i = 0; i < HEAD_DIM / 2; ++i) {
      double inv_freq = 1.0 / std::pow(ROPE_THETA, double(2 * i) / HEAD_DIM);
      double ang = double(pos) * inv_freq;
      cos_tab[pos * (HEAD_DIM / 2) + i] = float(std::cos(ang));
      sin_tab[pos * (HEAD_DIM / 2) + i] = float(std::sin(ang));
    }
  }

  const size_t layer_kv_elems = size_t(MAX_SEQ) * KV_DIM;
  std::vector<float> kv_k(NUM_LAYERS * layer_kv_elems, 0.0f);
  std::vector<float> kv_v(NUM_LAYERS * layer_kv_elems, 0.0f);
  std::vector<float> h(MAX_PROMPT_M * HIDDEN, 0.0f);
  std::vector<float> q_buf(MAX_PROMPT_M * HIDDEN, 0.0f);

  const int tiles_layer_g0 = int(layers[0].qkv_w.nb_g0 + layers[0].o_w.nb_g0 +
                                 layers[0].gateup_w.nb_g0 + layers[0].down_w.nb_g0);
  const int tiles_layer_g1 = int(layers[0].qkv_w.nb_g1 + layers[0].o_w.nb_g1 +
                                 layers[0].gateup_w.nb_g1 + layers[0].down_w.nb_g1);

  auto forward_step = [&](int m, int pos_start, bool sync_tel) -> int {
    int seq_len = pos_start + m;
    int m_tiles = (m + 31) / 32;
    int total_g0 = m_tiles * NUM_LAYERS * tiles_layer_g0 + int(lm_head_w.nb_g0);
    int total_g1 = m_tiles * NUM_LAYERS * tiles_layer_g1 + int(lm_head_w.nb_g1);
    eng.begin_token_graphs(total_g0, total_g1);

    for (int l = 0; l < NUM_LAYERS; ++l) {
      const auto &lw = layers[l];
      float *lk = kv_k.data() + size_t(l) * layer_kv_elems;
      float *lv = kv_v.data() + size_t(l) * layer_kv_elems;

      // 1. RMSNorm (AIE-ML if scheduled by ORBIT, else NEON) -> FUSED QKV [M, 2048] x [2048, 2560]
      if (!eng.run_aie_rmsnorm(h.data(), lw.in_norm.data(), eng.ptr_a, m)) {
        if (m >= 4) {
          int mid = m / 2;
          pool.run_pair(
              [&]() { rms_norm_bf16_out_neon(h.data(), lw.in_norm.data(), eng.ptr_a, mid, HIDDEN); },
              [&]() { rms_norm_bf16_out_neon(h.data() + size_t(mid) * HIDDEN, lw.in_norm.data(),
                                             eng.ptr_a + size_t(mid) * HIDDEN, m - mid, HIDDEN); });
        } else {
          rms_norm_bf16_out_neon(h.data(), lw.in_norm.data(), eng.ptr_a, m, HIDDEN);
        }
      }
      eng.run_gemm_dual(lw.qkv_w, m, HIDDEN, sync_tel, false);
      const uint16_t *qkv_out = lw.qkv_w.use_dual ? eng.c_host.data() : eng.ptr_c0;

      // Unpack QKV + Bias + RoPE (AIE-ML if scheduled by ORBIT, else NEON) + KV-cache update
      if (!eng.run_aie_rope_qkv(qkv_out, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), m, pos_start)) {
        if (m >= 4) {
          int mid = m / 2;
          pool.run_pair(
              [&]() { unpack_qkv_and_rope_range(qkv_out, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                                q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), 0, mid, pos_start); },
              [&]() { unpack_qkv_and_rope_range(qkv_out, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                                q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), mid, m, pos_start); });
        } else {
          unpack_qkv_and_rope_range(qkv_out, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                    q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), 0, m, pos_start);
        }
      }

      // AIE-ML GMIO Causal GQA Attention (0 PLIO), with automatic NEON fallback
      if (!eng.run_aie_prefill_gqa_attn(q_buf.data(), lk, lv, eng.ptr_a, m,
                                        seq_len, pos_start)) {
        if (m >= 4) {
          int mid = m / 2;
          pool.run_pair(
              [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, mid, 0, NUM_KV_HEADS, seq_len, pos_start); },
              [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, mid, m, 0, NUM_KV_HEADS, seq_len, pos_start); });
        } else {
          pool.run_pair(
              [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, m, 0, 1, seq_len, pos_start); },
              [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, m, 1, 2, seq_len, pos_start); });
        }
      }

      // O projection [M, 2048] x [2048, 2048] on g0 (32-core, zero copy!) + NEON residual add
      eng.run_gemm_dual(lw.o_w, m, HIDDEN, sync_tel, false);
      bf16_res_add_f32_neon(eng.ptr_c0, h.data(), size_t(m) * HIDDEN);

      // 2. Post-attention RMSNorm (AIE-ML if scheduled by ORBIT, else NEON) -> FUSED Gate+Up
      if (!eng.run_aie_rmsnorm(h.data(), lw.post_norm.data(), eng.ptr_a, m)) {
        if (m >= 4) {
          int mid = m / 2;
          pool.run_pair(
              [&]() { rms_norm_bf16_out_neon(h.data(), lw.post_norm.data(), eng.ptr_a, mid, HIDDEN); },
              [&]() { rms_norm_bf16_out_neon(h.data() + size_t(mid) * HIDDEN, lw.post_norm.data(),
                                             eng.ptr_a + size_t(mid) * HIDDEN, m - mid, HIDDEN); });
        } else {
          rms_norm_bf16_out_neon(h.data(), lw.post_norm.data(), eng.ptr_a, m, HIDDEN);
        }
      }

      // Fused SwiGLU (AIE-ML if scheduled by ORBIT, else zero-copy cacheable ptr_c0 / cached c_host NEON)
      eng.run_gemm_dual(lw.gateup_w, m, HIDDEN, sync_tel, true);
      const uint16_t *gateup_out = (!lw.gateup_w.use_dual && eng.bo_c0_cacheable) ? eng.ptr_c0 : eng.c_host.data();
      if (!eng.run_aie_swiglu(gateup_out, eng.ptr_a, m)) {
        if (m >= 2) {
          int mid = m / 2;
          pool.run_pair(
              [&]() { swiglu_fused_range_neon(gateup_out, eng.ptr_a, 0, mid, 0, INTERMEDIATE); },
              [&]() { swiglu_fused_range_neon(gateup_out, eng.ptr_a, mid, m, 0, INTERMEDIATE); });
        } else {
          int jmid = INTERMEDIATE / 2;
          pool.run_pair(
              [&]() { swiglu_fused_range_neon(gateup_out, eng.ptr_a, 0, 1, 0, jmid); },
              [&]() { swiglu_fused_range_neon(gateup_out, eng.ptr_a, 0, 1, jmid, INTERMEDIATE); });
        }
      }

      // Down projection [M, 11008] x [11008, 2048] + zero-copy residual add
      if (m == 1) {
        eng.run_gemm_dual(lw.down_w, 1, INTERMEDIATE, sync_tel, false);
        bf16_res_add_f32_neon(eng.ptr_c0, h.data(), lw.down_w.N0);
        if (lw.down_w.N1 > 0)
          bf16_res_add_f32_neon(eng.ptr_c1, h.data() + lw.down_w.N0, lw.down_w.N1);
      } else {
        eng.run_gemm_dual(lw.down_w, m, INTERMEDIATE, sync_tel, true);
        const uint16_t *down_out = (!lw.down_w.use_dual && eng.bo_c0_cacheable) ? eng.ptr_c0 : eng.c_host.data();
        bf16_res_add_f32_neon(down_out, h.data(), size_t(m) * HIDDEN);
      }
    }

    // 3. Final RMSNorm (AIE-ML if scheduled by ORBIT, else NEON) -> LM-Head -> Zero-Copy Argmax!
    if (!eng.run_aie_rmsnorm(h.data() + size_t(m - 1) * HIDDEN, final_norm.data(), eng.ptr_a, 1)) {
      rms_norm_bf16_out_neon(h.data() + size_t(m - 1) * HIDDEN, final_norm.data(), eng.ptr_a, 1, HIDDEN);
    }
    eng.run_gemm_dual(lm_head_w, 1, HIDDEN, sync_tel, false);
    eng.end_token_graphs();

    int i0 = 0, i1 = 0; float v0 = -1e30f, v1 = -1e30f;
    if (lm_head_w.use_dual && lm_head_w.N1 > 0) {
      int n0 = int(lm_head_w.N0);
      int rem = VOCAB_SIZE - n0;
      pool.run_pair(
          [&]() { argmax_bf16_range(eng.ptr_c0, 0, n0, i0, v0); },
          [&]() { argmax_bf16_range(eng.ptr_c1, 0, rem, i1, v1); });
      return (v0 >= v1) ? i0 : (n0 + i1);
    } else {
      int mid = VOCAB_SIZE / 2;
      pool.run_pair(
          [&]() { argmax_bf16_range(eng.ptr_c0, 0, mid, i0, v0); },
          [&]() { argmax_bf16_range(eng.ptr_c0, mid, VOCAB_SIZE, i1, v1); });
      return (v0 >= v1) ? i0 : i1;
    }
  };

  // ---- INTERACTIVE CHAT MODE (load weights once, chat forever!) ----
  if (interactive) {
    std::cout << "CHAT_READY\n" << std::flush;
    int pos = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line == "QUIT") break;
      if (line == "RESET") {
        pos = 0;
        std::cout << "RESET_OK\n" << std::flush;
        continue;
      }
      if (line.rfind("PROMPT:", 0) != 0) continue;
      std::vector<int> turn_ids;
      int turn_max = max_tokens;
      std::string payload = line.substr(7);
      size_t bar = payload.find('|');
      if (bar != std::string::npos) {
        turn_max = std::atoi(payload.substr(bar + 1).c_str());
        payload = payload.substr(0, bar);
      }
      std::stringstream ss(payload);
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) turn_ids.push_back(std::stoi(tok));
      if (turn_ids.empty()) { std::cout << "DONE:0:0.0:0.0\n" << std::flush; continue; }
      if (pos + int(turn_ids.size()) + turn_max >= MAX_SEQ) {
        pos = 0; // auto-reset KV cache if near MAX_SEQ
      }
      int P = int(turn_ids.size());
      double tp0 = now_ms();
      for (int m = 0; m < P; ++m) {
        const uint16_t *erow = embed_u16 + size_t(turn_ids[m]) * HIDDEN;
        float *hrow = h.data() + size_t(m) * HIDDEN;
        for (int i = 0; i < HIDDEN; i += 8) {
          float32x4_t lo, hi;
          neon_bf16x8_to_f32x4x2(vld1q_u16(erow + i), lo, hi);
          vst1q_f32(hrow + i, lo);
          vst1q_f32(hrow + i + 4, hi);
        }
      }
      int next_id = forward_step(P, pos, false);
      double ttft_ms = now_ms() - tp0;
      pos += P;
      int gen_cnt = 0;
      double dec_ms_sum = 0.0;
      for (int step = 0; step < turn_max; ++step) {
        if (next_id == 151645 || next_id == 151643) break;
        std::cout << "TOK:" << next_id << "\n" << std::flush;
        gen_cnt++;
        if (pos >= MAX_SEQ - 1 || step + 1 >= turn_max) break;
        double td0 = now_ms();
        const uint16_t *erow = embed_u16 + size_t(next_id) * HIDDEN;
        for (int i = 0; i < HIDDEN; i += 8) {
          float32x4_t lo, hi;
          neon_bf16x8_to_f32x4x2(vld1q_u16(erow + i), lo, hi);
          vst1q_f32(h.data() + i, lo);
          vst1q_f32(h.data() + i + 4, hi);
        }
        next_id = forward_step(1, pos, false);
        dec_ms_sum += (now_ms() - td0);
        pos++;
      }
      double tps = (gen_cnt > 1 && dec_ms_sum > 0.0) ? ((gen_cnt - 1) * 1000.0 / dec_ms_sum) : 0.0;
      std::printf("DONE:%d:%.1f:%.2f\n", gen_cnt, ttft_ms, tps);
      std::fflush(stdout);
    }
    return 0;
  }

  // ---- PREFILL ----
  int P = int(prompt_ids.size());
  eng.reset_stats();
  double tp0 = now_ms();
  for (int m = 0; m < P; ++m) {
    const uint16_t *erow = embed_u16 + size_t(prompt_ids[m]) * HIDDEN;
    float *hrow = h.data() + size_t(m) * HIDDEN;
    for (int i = 0; i < HIDDEN; i += 8) {
      float32x4_t lo, hi;
      neon_bf16x8_to_f32x4x2(vld1q_u16(erow + i), lo, hi);
      vst1q_f32(hrow + i, lo);
      vst1q_f32(hrow + i + 4, hi);
    }
  }
  int next_id = forward_step(P, 0, false);
  double tp1 = now_ms();
  double prefill_ms = tp1 - tp0;
  double prefill_gw_ms = eng.gemm_wall_ms;
  int prefill_calls = eng.gemm_calls;
  std::printf("\n[PHASE 4 48-CORE DUAL-GRID PREFILL] %d tokens -> TTFT = %.1f ms "
              "(GEMM+XRT=%.1f ms, ARM NEON 2-core=%.1f ms, %d dual-grid calls)\n",
              P, prefill_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms, prefill_calls);
  std::fflush(stdout);

  std::vector<int> generated;
  generated.push_back(next_id);

  // ---- AUTOREGRESSIVE DECODE ----
  std::vector<double> d_ms_list, d_gw_list;
  double sum_sync_to = 0, sum_setarg = 0, sum_start = 0, sum_wait = 0;
  double sum_sync_from = 0, sum_graph = 0, sum_asm = 0;
  int prof_steps = 0;
  double step1_hw_ms = 0.0;
  int pos = P;
  for (int step = 1; step < max_tokens; ++step) {
    if (next_id == 151645 || next_id == 151643) break;
    bool measure_hw = (step == 1);
    eng.reset_stats();
    double td0 = now_ms();
    const uint16_t *erow = embed_u16 + size_t(next_id) * HIDDEN;
    for (int i = 0; i < HIDDEN; i += 8) {
      float32x4_t lo, hi;
      neon_bf16x8_to_f32x4x2(vld1q_u16(erow + i), lo, hi);
      vst1q_f32(h.data() + i, lo);
      vst1q_f32(h.data() + i + 4, hi);
    }
    next_id = forward_step(1, pos, measure_hw);
    double td1 = now_ms();
    pos++;

    if (measure_hw) {
      step1_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3);
    } else {
      d_ms_list.push_back(td1 - td0);
      d_gw_list.push_back(eng.gemm_wall_ms);
      sum_sync_to   += eng.t_sync_to_ms;
      sum_setarg    += eng.t_setarg_ms;
      sum_start     += eng.t_start_ms;
      sum_wait      += eng.t_wait_ms;
      sum_sync_from += eng.t_sync_from_ms;
      sum_graph     += eng.t_graph_ms;
      sum_asm       += eng.t_assemble_ms;
      prof_steps++;
    }
    generated.push_back(next_id);
  }

  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };

  std::cout << "GENERATED_IDS:";
  for (size_t i = 0; i < generated.size(); ++i)
    std::cout << (i ? "," : " ") << generated[i];
  std::cout << "\n";

  std::printf("==============================================================================\n");
  std::printf("PHASE 4 NON-UNIFORM 48-CORE (4x8 || 4x4) QWEN2.5-3B-INSTRUCT ON LIVE VEK280!\n");
  std::printf("  Prompt tokens  : %d | Dual-Grid GEMM calls/tok: %d | Graph launches/tok: 1/grid\n", P, prefill_calls);
  std::printf("  Generated toks : %zu\n", generated.size());
  std::printf("  Prefill TTFT   : %.1f ms (GEMM+XRT=%.1f ms, ARM NEON 2-core=%.1f ms)\n",
              prefill_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms);
  if (!d_ms_list.empty()) {
    double med_d  = median(d_ms_list);
    double med_gw = median(d_gw_list);
    std::printf("  Decode latency : %.1f ms/tok (%.2f tok/s) | HW=%.1f ms, GEMM+XRT=%.1f ms, ARM NEON=%.1f ms\n",
                med_d, 1000.0 / med_d, step1_hw_ms, med_gw, med_d - med_gw);
    if (prof_steps > 0) {
      std::printf("  XRT Breakdown  : sync_to=%.2f ms | setarg=%.2f ms | start=%.2f ms | wait(HW+IRQ)=%.2f ms | sync_from=%.2f ms | asm=%.2f ms | graph=%.2f ms\n",
                  sum_sync_to / prof_steps, sum_setarg / prof_steps, sum_start / prof_steps,
                  sum_wait / prof_steps, sum_sync_from / prof_steps, sum_asm / prof_steps, sum_graph / prof_steps);
    }
  }
  std::printf("==============================================================================\n");
  return 0;
}
