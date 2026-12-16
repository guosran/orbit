// ORBIT VEK280 Phase 3.5: Zero-Rebuild Fused QKV + GateUp (145 HW calls/tok!)
// + Persistent 2-Core ARM64 Worker Pool + Explicit 128-bit ARMv8 NEON Intrinsics!
//
// Cross-compile:
//   aarch64-linux-gnu-g++ -O3 -std=c++17 -march=armv8-a+simd -fno-math-errno -fno-trapping-math \
//     qwen_vek280_q4_32core_fused.cpp -o qwen_vek280_q4_32core_fused -lpthread -ldl -lm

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

// ---- 4-Wide ARMv8 NEON Helpers (128-bit coalesced XRT DMA loads/stores!) ----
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

// 4-wide NEON minimax expf accurate to < 1.5e-5 on [-30, 30]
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

// Fused unpack of QKV[M, 2560] from bo_c -> Q[M,2048], KV_K[pos..], KV_V[pos..] + RoPE!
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
    bf16_add_bias_f32_neon(row,                 qb, qd, HIDDEN);
    bf16_add_bias_f32_neon(row + HIDDEN,        kb, kd, KV_DIM);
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

// Fused GateUp[M, 22016] -> SwiGLU[M, 11008] in 128-bit NEON!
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

// Dual-core 128-bit NEON argmax directly over BF16 logits!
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

  void init() {
    void *h = dlopen("libxrt_coreutil.so.2", RTLD_NOW | RTLD_GLOBAL);
    if (!h) throw std::runtime_error("dlopen libxrt_coreutil.so.2 failed");
    auto load = [&](auto &fn, const char *name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(h, name));
      if (!fn) throw std::runtime_error(std::string("dlsym failed: ") + name);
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
  }
};

struct Q4Weight4Port { void *bo[4] = {nullptr, nullptr, nullptr, nullptr}; };

struct FusedLayerWeights {
  std::vector<float> in_norm, post_norm, q_bias, k_bias, v_bias;
  Q4Weight4Port qkv_w, o_w, gateup_w, down_w;
};

struct Vek280EngineFused {
  XrtApi xrt;
  void *dev = nullptr;
  unsigned char uuid[16]{};
  void *k_act = nullptr, *k_wgt = nullptr, *k_out = nullptr;
  void *r_act = nullptr, *r_wgt = nullptr, *r_out = nullptr;
  void *graph = nullptr;
  int grp = 0;

  void *bo_a = nullptr, *bo_c = nullptr, *bo_t = nullptr;
  uint16_t *ptr_a = nullptr, *ptr_c = nullptr;
  uint64_t *ptr_t = nullptr;

  uint64_t hw_cycles_acc = 0;
  double gemm_wall_ms = 0.0;
  double t_sync_to_ms = 0.0, t_setarg_ms = 0.0, t_start_ms = 0.0;
  double t_wait_ms = 0.0, t_sync_from_ms = 0.0, t_graph_ms = 0.0;
  int gemm_calls = 0;

  void reset_stats() {
    hw_cycles_acc = 0;
    gemm_wall_ms = 0.0;
    t_sync_to_ms = t_setarg_ms = t_start_ms = 0.0;
    t_wait_ms = t_sync_from_ms = t_graph_ms = 0.0;
    gemm_calls = 0;
  }

  void begin_token_graph(int total_tiles) {
    double t0 = now_ms();
    if (xrt.xrtGraphRun(graph, total_tiles) != 0)
      throw std::runtime_error("xrtGraphRun(total_tiles) failed");
    double dt = now_ms() - t0;
    t_graph_ms += dt;
    gemm_wall_ms += dt;
  }

  void end_token_graph() {
    double t0 = now_ms();
    if (xrt.xrtGraphWaitDone(graph, 20000) != 0)
      throw std::runtime_error("xrtGraphWaitDone failed");
    double dt = now_ms() - t0;
    t_graph_ms += dt;
    gemm_wall_ms += dt;
  }

  void open(const std::string &xclbin_path) {
    xrt.init();
    dev = xrt.xrtDeviceOpen(0);
    if (!dev) throw std::runtime_error("xrtDeviceOpen(0) failed");
    if (xrt.xrtDeviceLoadXclbinFile(dev, xclbin_path.c_str()) != 0)
      throw std::runtime_error("xrtDeviceLoadXclbinFile failed");
    xrt.xrtDeviceGetXclbinUUID(dev, uuid);

    k_act = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_act_engine_v3:{act_eng_0}");
    k_wgt = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_wgt_q4_512:{wgt_eng_0}");
    k_out = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_out_unpacker_v3:{out_eng_0}");
    graph = xrt.xrtGraphOpen(dev, uuid, "orbit_gemm_q4_32core_graph");
    if (!k_act || !k_wgt || !k_out || !graph)
      throw std::runtime_error("Failed to open Phase 3 PL kernels or 32-core AIE graph");

    grp = xrt.xrtKernelArgGroupId(k_wgt, 0);
    r_act = xrt.xrtRunOpen(k_act);
    r_wgt = xrt.xrtRunOpen(k_wgt);
    r_out = xrt.xrtRunOpen(k_out);

    bo_a = alloc_bo(MAX_PROMPT_M * INTERMEDIATE * 2, reinterpret_cast<void **>(&ptr_a));
    size_t c_bytes = std::max(size_t(MAX_PROMPT_M) * GATEUP_DIM, size_t(VOCAB_PAD)) * 2;
    bo_c = alloc_bo(c_bytes, reinterpret_cast<void **>(&ptr_c));
    bo_t = alloc_bo(4096, reinterpret_cast<void **>(&ptr_t));

    // Pre-bind constant BO args ONCE!
    xrt.xrtRunSetArg(r_act, 0, bo_a);
    xrt.xrtRunSetArg(r_out, 8, bo_c);
    xrt.xrtRunSetArg(r_out, 9, bo_t);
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

  void run_gemm(const Q4Weight4Port &w, uint32_t valid_m, uint32_t K, uint32_t N, bool sync_tel) {
    double t0 = now_ms();
    uint32_t m_tiles    = (valid_m + 31) / 32;
    uint32_t n_blocks   = N / 256;
    uint32_t k_steps    = K / 256;
    uint32_t k_beats    = K / 8;
    uint32_t n_beats512 = N / 32;

    sync_to_dev(bo_a, size_t(valid_m) * K * 2);
    double t1 = now_ms();

    xrt.xrtRunSetArg(r_act, 9,  m_tiles);
    xrt.xrtRunSetArg(r_act, 10, n_blocks);
    xrt.xrtRunSetArg(r_act, 11, k_steps);
    xrt.xrtRunSetArg(r_act, 12, valid_m);
    xrt.xrtRunSetArg(r_act, 13, k_beats);

    xrt.xrtRunSetArg(r_wgt, 0,  w.bo[0]);
    xrt.xrtRunSetArg(r_wgt, 1,  w.bo[1]);
    xrt.xrtRunSetArg(r_wgt, 2,  w.bo[2]);
    xrt.xrtRunSetArg(r_wgt, 3,  w.bo[3]);
    xrt.xrtRunSetArg(r_wgt, 36, m_tiles);
    xrt.xrtRunSetArg(r_wgt, 37, n_blocks);
    xrt.xrtRunSetArg(r_wgt, 38, k_steps);

    xrt.xrtRunSetArg(r_out, 10, m_tiles);
    xrt.xrtRunSetArg(r_out, 11, n_blocks);
    xrt.xrtRunSetArg(r_out, 12, valid_m);
    xrt.xrtRunSetArg(r_out, 13, n_beats512);
    double t2 = now_ms();

    xrt.xrtRunStart(r_out);
    xrt.xrtRunStart(r_act);
    xrt.xrtRunStart(r_wgt);
    double t3 = now_ms();

    int s_out = xrt.xrtRunWaitFor(r_out, 20000);
    int s_act = xrt.xrtRunWaitFor(r_act, 20000);
    int s_wgt = xrt.xrtRunWaitFor(r_wgt, 20000);
    if (s_act != 4 || s_wgt != 4 || s_out != 4)
      throw std::runtime_error("GEMM wait failed");
    double t4 = now_ms();

    sync_from_dev(bo_c, size_t(valid_m) * N * 2);
    if (sync_tel) {
      sync_from_dev(bo_t, 4096);
      hw_cycles_acc += ptr_t[1];
    }
    double t5 = now_ms();

    t_sync_to_ms   += (t1 - t0);
    t_setarg_ms    += (t2 - t1);
    t_start_ms     += (t3 - t2);
    t_wait_ms      += (t4 - t3);
    t_sync_from_ms += (t5 - t4);
    gemm_wall_ms   += (t5 - t0);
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

int main(int argc, char **argv) {
  std::string xclbin_path;
  int port = 19280;
  int max_tokens = 24;
  std::vector<int> prompt_ids;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--xclbin" && i + 1 < argc) xclbin_path = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
    }
  }
  if (xclbin_path.empty() || prompt_ids.empty()) {
    std::cerr << "Usage: " << argv[0] << " --xclbin <file> --port <p> --prompt-ids <csv> [--max-tokens 24]\n";
    return 1;
  }

  Vek280EngineFused eng;
  eng.open(xclbin_path);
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
  Q4Weight4Port lm_head_w;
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
      void *mp = nullptr;
      void *bo = eng.alloc_bo(nbytes, &mp);
      recv_exact(conn, mp, nbytes);
      eng.sync_to_dev(bo, nbytes);
      lm_head_w.bo[p] = bo;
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
        void *mp = nullptr;
        void *bo = eng.alloc_bo(nbytes, &mp);
        recv_exact(conn, mp, nbytes);
        eng.sync_to_dev(bo, nbytes);
        if (base == "self_attn.qkv_proj.weight") lw.qkv_w.bo[p] = bo;
        else if (base == "self_attn.o_proj.weight") lw.o_w.bo[p] = bo;
        else if (base == "mlp.gate_up_proj.weight") lw.gateup_w.bo[p] = bo;
        else if (base == "mlp.down_proj.weight") lw.down_w.bo[p] = bo;
      }
    }
  }
  close(conn);
  close(srv);
  double load_s = (now_ms() - t_load0) / 1000.0;
  std::printf("Loaded %.2f GB FUSED 512b Q4_G32 weights in %.1fs (%.1f MB/s)!\n",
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

  auto forward_step = [&](int m, int pos_start, bool sync_tel) -> int {
    int seq_len = pos_start + m;
    int m_tiles = (m + 31) / 32;
    int total_tiles = m_tiles * NUM_LAYERS * ((QKV_DIM + HIDDEN + GATEUP_DIM + HIDDEN) / 256) + (VOCAB_PAD / 256);
    eng.begin_token_graph(total_tiles);
    for (int l = 0; l < NUM_LAYERS; ++l) {
      const auto &lw = layers[l];
      float *lk = kv_k.data() + size_t(l) * layer_kv_elems;
      float *lv = kv_v.data() + size_t(l) * layer_kv_elems;

      // 1. RMSNorm -> FUSED QKV [M, 2048] x [2048, 2560] (1 single HW call!)
      if (m >= 4) {
        int mid = m / 2;
        pool.run_pair(
            [&]() { rms_norm_bf16_out_neon(h.data(), lw.in_norm.data(), eng.ptr_a, mid, HIDDEN); },
            [&]() { rms_norm_bf16_out_neon(h.data() + size_t(mid) * HIDDEN, lw.in_norm.data(),
                                           eng.ptr_a + size_t(mid) * HIDDEN, m - mid, HIDDEN); });
      } else {
        rms_norm_bf16_out_neon(h.data(), lw.in_norm.data(), eng.ptr_a, m, HIDDEN);
      }
      eng.run_gemm(lw.qkv_w, m, HIDDEN, QKV_DIM, sync_tel);

      // Unpack QKV + Bias + RoPE + KV-cache update (2-core for prefill!)
      if (m >= 4) {
        int mid = m / 2;
        pool.run_pair(
            [&]() { unpack_qkv_and_rope_range(eng.ptr_c, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                              q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), 0, mid, pos_start); },
            [&]() { unpack_qkv_and_rope_range(eng.ptr_c, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                              q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), mid, m, pos_start); });
      } else {
        unpack_qkv_and_rope_range(eng.ptr_c, lw.q_bias.data(), lw.k_bias.data(), lw.v_bias.data(),
                                  q_buf.data(), lk, lv, cos_tab.data(), sin_tab.data(), 0, m, pos_start);
      }

      // 2-Core NEON GQA Attention -> direct BF16 into bo_a!
      if (m >= 4) {
        int mid = m / 2;
        pool.run_pair(
            [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, mid, 0, NUM_KV_HEADS, seq_len, pos_start); },
            [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, mid, m, 0, NUM_KV_HEADS, seq_len, pos_start); });
      } else {
        // Split the 2 KV head groups (8 Q heads each) across both ARM Cortex-A72 cores!
        pool.run_pair(
            [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, m, 0, 1, seq_len, pos_start); },
            [&]() { gqa_causal_attn_worker(q_buf.data(), lk, lv, eng.ptr_a, 0, m, 1, 2, seq_len, pos_start); });
      }

      // O projection + NEON residual add
      eng.run_gemm(lw.o_w, m, HIDDEN, HIDDEN, sync_tel);
      bf16_res_add_f32_neon(eng.ptr_c, h.data(), size_t(m) * HIDDEN);

      // 2. Post-attention RMSNorm -> FUSED Gate+Up [M, 2048] x [2048, 22016] (1 single HW call!)
      if (m >= 4) {
        int mid = m / 2;
        pool.run_pair(
            [&]() { rms_norm_bf16_out_neon(h.data(), lw.post_norm.data(), eng.ptr_a, mid, HIDDEN); },
            [&]() { rms_norm_bf16_out_neon(h.data() + size_t(mid) * HIDDEN, lw.post_norm.data(),
                                           eng.ptr_a + size_t(mid) * HIDDEN, m - mid, HIDDEN); });
      } else {
        rms_norm_bf16_out_neon(h.data(), lw.post_norm.data(), eng.ptr_a, m, HIDDEN);
      }
      eng.run_gemm(lw.gateup_w, m, HIDDEN, GATEUP_DIM, sync_tel);

      // 2-Core NEON Fused SwiGLU -> direct BF16 into bo_a!
      if (m >= 2) {
        int mid = m / 2;
        pool.run_pair(
            [&]() { swiglu_fused_range_neon(eng.ptr_c, eng.ptr_a, 0, mid, 0, INTERMEDIATE); },
            [&]() { swiglu_fused_range_neon(eng.ptr_c, eng.ptr_a, mid, m, 0, INTERMEDIATE); });
      } else {
        int jmid = INTERMEDIATE / 2; // 5504 (exact mult of 8!)
        pool.run_pair(
            [&]() { swiglu_fused_range_neon(eng.ptr_c, eng.ptr_a, 0, 1, 0, jmid); },
            [&]() { swiglu_fused_range_neon(eng.ptr_c, eng.ptr_a, 0, 1, jmid, INTERMEDIATE); });
      }

      // Down projection [M, 11008] x [11008, 2048] + NEON residual add
      eng.run_gemm(lw.down_w, m, INTERMEDIATE, HIDDEN, sync_tel);
      bf16_res_add_f32_neon(eng.ptr_c, h.data(), size_t(m) * HIDDEN);
    }

    // 3. Final RMSNorm -> LM-Head -> Dual-Core NEON BF16 Argmax
    rms_norm_bf16_out_neon(h.data() + size_t(m - 1) * HIDDEN, final_norm.data(), eng.ptr_a, 1, HIDDEN);
    eng.run_gemm(lm_head_w, 1, HIDDEN, VOCAB_PAD, sync_tel);
    eng.end_token_graph();

    int i0 = 0, i1 = 0; float v0 = -1e30f, v1 = -1e30f;
    int vmid = (VOCAB_SIZE / 2) & ~7;
    pool.run_pair(
        [&]() { argmax_bf16_range(eng.ptr_c, 0, vmid, i0, v0); },
        [&]() { argmax_bf16_range(eng.ptr_c, vmid, VOCAB_SIZE, i1, v1); });
    return (v0 >= v1) ? i0 : i1;
  };

  // ---- PREFILL (production: sync_tel=false) ----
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
  std::printf("\n[PHASE 3.5 FUSED PREFILL] %d tokens -> TTFT = %.1f ms "
              "(GEMM+XRT=%.1f ms, ARM NEON 2-core=%.1f ms, %d HW calls)\n",
              P, prefill_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms, prefill_calls);
  std::fflush(stdout);

  std::vector<int> generated;
  generated.push_back(next_id);

  // ---- AUTOREGRESSIVE DECODE (Step 1 measures exact HW cycles; Steps 2..N run full production speed!) ----
  std::vector<double> d_ms_list, d_gw_list;
  double sum_sync_to = 0, sum_setarg = 0, sum_start = 0, sum_wait = 0, sum_sync_from = 0, sum_graph = 0;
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
  std::printf("PHASE 3.6 PERSISTENT-GRAPH 32-CORE QWEN2.5-3B-INSTRUCT ON LIVE VEK280 SILICON!\n");
  std::printf("  Prompt tokens  : %d | PL calls/tok: %d | AIE Graph launches/tok: 1\n", P, prefill_calls);
  std::printf("  Generated toks : %zu\n", generated.size());
  std::printf("  Prefill TTFT   : %.1f ms (GEMM+XRT=%.1f ms, ARM NEON 2-core=%.1f ms)\n",
              prefill_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms);
  if (!d_ms_list.empty()) {
    double med_d  = median(d_ms_list);
    double med_gw = median(d_gw_list);
    std::printf("  Decode latency : %.1f ms/tok (%.2f tok/s) | HW=%.1f ms, GEMM+XRT=%.1f ms, ARM NEON=%.1f ms\n",
                med_d, 1000.0 / med_d, step1_hw_ms, med_gw, med_d - med_gw);
    if (prof_steps > 0) {
      std::printf("  XRT Breakdown  : sync_to=%.2f ms | setarg=%.2f ms | start=%.2f ms | wait(HW+IRQ)=%.2f ms | sync_from=%.2f ms | graph=%.2f ms\n",
                  sum_sync_to / prof_steps, sum_setarg / prof_steps, sum_start / prof_steps,
                  sum_wait / prof_steps, sum_sync_from / prof_steps, sum_graph / prof_steps);
    }
  }
  std::printf("==============================================================================\n");
  return 0;
}
