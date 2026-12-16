// ORBIT VEK280 Phase 3: Pure Native C++17 2-Core ARM64 Runtime for Qwen2.5-3B-Instruct
// Zero Python runtime overhead! Directly drives:
//   - 4x512-bit PL Zero-DSP Q4_G32 Online Dequantizer (153.6 GB/s BF16 @ 300 MHz)
//   - On-Chip URAM Activation Cache (0 DDR reads across n_blocks!)
//   - 32-Core 2D K-Cascade AIE-ML BF16 GEMM (4 K-cascade x 8 N-parallel)
//   - 8-Lane Parallel 512-bit Output Unpacker
//   - Async HW/ARM overlap for QKV bias + RoPE & 2-core pthreads for Prefill SwiGLU/GQA
//
// Cross-compile:
//   aarch64-linux-gnu-g++ -O3 -std=c++17 -march=armv8-a+simd -fno-math-errno -fno-trapping-math \
//     qwen_vek280_q4_32core_e2e.cpp -o qwen_vek280_q4_32core_e2e -lpthread -ldl -lm

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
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
static constexpr int VOCAB_SIZE = 151936;
static constexpr int VOCAB_PAD = 152064; // 594 * 256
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

static inline float fast_expf_neon(float x) {
  x = (x < -30.0f) ? -30.0f : ((x > 30.0f) ? 30.0f : x);
  const float log2e = 1.4426950408889634f;
  const float ln2   = 0.6931471805599453f;
  float fx = std::floor(x * log2e + 0.5f);
  int32_t k = int32_t(fx);
  float r = x - fx * ln2;
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
  uint32_t exp_bits = uint32_t(k + 127) << 23;
  float pow2k;
  std::memcpy(&pow2k, &exp_bits, 4);
  return p * pow2k;
}

// ---- XRT 2.18 Dynamic Loader ----
struct XrtApi {
  void *(*xrtDeviceOpen)(unsigned int) = nullptr;
  int (*xrtDeviceClose)(void *) = nullptr;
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
    load(xrtDeviceClose, "xrtDeviceClose");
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

struct Q4Weight4Port {
  void *bo[4] = {nullptr, nullptr, nullptr, nullptr};
};

struct LayerWeights {
  std::vector<float> in_norm;
  std::vector<float> post_norm;
  std::vector<float> q_bias;
  std::vector<float> k_bias;
  std::vector<float> v_bias;
  Q4Weight4Port q_w, k_w, v_w, o_w;
  Q4Weight4Port gate_w, up_w, down_w;
};

struct Vek280Engine32 {
  XrtApi xrt;
  void *dev = nullptr;
  unsigned char uuid[16]{};
  void *k_act = nullptr, *k_wgt = nullptr, *k_out = nullptr;
  void *r_act = nullptr, *r_wgt = nullptr, *r_out = nullptr;
  void *graph = nullptr;
  int grp = 0;

  void *bo_a = nullptr, *bo_c = nullptr, *bo_c2 = nullptr, *bo_t = nullptr;
  uint16_t *ptr_a = nullptr, *ptr_c = nullptr, *ptr_c2 = nullptr;
  uint64_t *ptr_t = nullptr;

  uint64_t hw_cycles_acc = 0;
  double gemm_wall_ms = 0.0;
  int gemm_calls = 0;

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

    bo_a  = alloc_bo(MAX_PROMPT_M * INTERMEDIATE * 2, reinterpret_cast<void **>(&ptr_a));
    size_t c_bytes = std::max(size_t(MAX_PROMPT_M) * INTERMEDIATE, size_t(VOCAB_PAD)) * 2;
    bo_c  = alloc_bo(c_bytes, reinterpret_cast<void **>(&ptr_c));
    bo_c2 = alloc_bo(MAX_PROMPT_M * INTERMEDIATE * 2, reinterpret_cast<void **>(&ptr_c2));
    bo_t  = alloc_bo(4096, reinterpret_cast<void **>(&ptr_t));
  }

  void *alloc_bo(size_t nbytes, void **mapped_out = nullptr) {
    size_t sz = std::max<size_t>(nbytes, 4096);
    void *bo = xrt.xrtBOAlloc(dev, sz, 0, uint32_t(grp));
    if (!bo) throw std::runtime_error("xrtBOAlloc failed for " + std::to_string(sz));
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

  // Launch GEMM asynchronously so ARM can overlap bias+RoPE while HW executes!
  double launch_gemm_async(const Q4Weight4Port &w, uint32_t valid_m, uint32_t K, uint32_t N,
                           bool sync_a, int out_slot) {
    double t0 = now_ms();
    uint32_t m_tiles    = (valid_m + 31) / 32;
    uint32_t n_blocks   = N / 256;
    uint32_t k_steps    = K / 256;
    uint32_t k_beats    = K / 8;
    uint32_t n_beats512 = N / 32;
    void *bo_out = (out_slot == 0) ? bo_c : bo_c2;

    if (sync_a)
      sync_to_dev(bo_a, size_t(valid_m) * K * 2);

    // orbit_pl_act_engine_v3: 0=ddr_a, 9=m_tiles, 10=n_blocks, 11=k_steps, 12=valid_m, 13=k_beats
    xrt.xrtRunSetArg(r_act, 0, bo_a);
    xrt.xrtRunSetArg(r_act, 9, m_tiles);
    xrt.xrtRunSetArg(r_act, 10, n_blocks);
    xrt.xrtRunSetArg(r_act, 11, k_steps);
    xrt.xrtRunSetArg(r_act, 12, valid_m);
    xrt.xrtRunSetArg(r_act, 13, k_beats);

    // orbit_pl_wgt_q4_512: 0..3=ddr_q4_0..3, 36=m_tiles, 37=n_blocks, 38=k_steps
    xrt.xrtRunSetArg(r_wgt, 0, w.bo[0]);
    xrt.xrtRunSetArg(r_wgt, 1, w.bo[1]);
    xrt.xrtRunSetArg(r_wgt, 2, w.bo[2]);
    xrt.xrtRunSetArg(r_wgt, 3, w.bo[3]);
    xrt.xrtRunSetArg(r_wgt, 36, m_tiles);
    xrt.xrtRunSetArg(r_wgt, 37, n_blocks);
    xrt.xrtRunSetArg(r_wgt, 38, k_steps);

    // orbit_pl_out_unpacker_v3: 8=ddr_c, 9=telemetry, 10=m_tiles, 11=n_blocks, 12=valid_m, 13=n_beats512
    xrt.xrtRunSetArg(r_out, 8, bo_out);
    xrt.xrtRunSetArg(r_out, 9, bo_t);
    xrt.xrtRunSetArg(r_out, 10, m_tiles);
    xrt.xrtRunSetArg(r_out, 11, n_blocks);
    xrt.xrtRunSetArg(r_out, 12, valid_m);
    xrt.xrtRunSetArg(r_out, 13, n_beats512);

    if (xrt.xrtGraphRun(graph, int(m_tiles * n_blocks)) != 0)
      throw std::runtime_error("xrtGraphRun failed");
    xrt.xrtRunStart(r_out);
    xrt.xrtRunStart(r_act);
    xrt.xrtRunStart(r_wgt);
    return t0;
  }

  void wait_gemm(double t0, uint32_t valid_m, uint32_t N, int out_slot) {
    void *bo_out = (out_slot == 0) ? bo_c : bo_c2;
    int s_act = xrt.xrtRunWaitFor(r_act, 20000);
    int s_wgt = xrt.xrtRunWaitFor(r_wgt, 20000);
    int s_out = xrt.xrtRunWaitFor(r_out, 20000);
    int rc_g  = xrt.xrtGraphWaitDone(graph, 20000);
    if (s_act != 4 || s_wgt != 4 || s_out != 4 || rc_g != 0)
      throw std::runtime_error("GEMM wait failed: act=" + std::to_string(s_act) +
                               " wgt=" + std::to_string(s_wgt) +
                               " out=" + std::to_string(s_out) +
                               " g=" + std::to_string(rc_g));
    sync_from_dev(bo_out, size_t(valid_m) * N * 2);
    sync_from_dev(bo_t, 4096);
    double t1 = now_ms();
    hw_cycles_acc += ptr_t[1];
    gemm_wall_ms += (t1 - t0);
    gemm_calls++;
  }

  void run_gemm(const Q4Weight4Port &w, uint32_t valid_m, uint32_t K, uint32_t N,
                bool sync_a, int out_slot) {
    double t0 = launch_gemm_async(w, valid_m, K, N, sync_a, out_slot);
    wait_gemm(t0, valid_m, N, out_slot);
  }
};

// ---- ARM64 NEON + 2-Core Parallel Non-Linear Ops ----
static void rms_norm_bf16_out(const float *__restrict x, const float *__restrict w,
                              uint16_t *__restrict out_bf16, int M, int H) {
  const float inv_H = 1.0f / float(H);
  for (int m = 0; m < M; ++m) {
    const float *xr = x + size_t(m) * H;
    uint16_t *orow = out_bf16 + size_t(m) * H;
    float sum_sq = 0.0f;
    for (int i = 0; i < H; ++i) sum_sq += xr[i] * xr[i];
    float inv_rms = 1.0f / std::sqrt(sum_sq * inv_H + RMS_EPS);
    for (int i = 0; i < H; ++i) orow[i] = f32_to_bf16(xr[i] * inv_rms * w[i]);
  }
}

static void bf16_add_bias_f32(const uint16_t *__restrict src, const float *__restrict bias,
                              float *__restrict dst, int M, int N) {
  for (int m = 0; m < M; ++m) {
    const uint16_t *sr = src + size_t(m) * N;
    float *dr = dst + size_t(m) * N;
    for (int j = 0; j < N; ++j) dr[j] = bf16_to_f32(sr[j]) + bias[j];
  }
}

static void bf16_res_add_f32(const uint16_t *__restrict src, float *__restrict acc, size_t n) {
  for (size_t i = 0; i < n; ++i) acc[i] += bf16_to_f32(src[i]);
}

static void apply_rope_inplace(float *__restrict x, int M, int n_heads, int head_dim,
                               const float *__restrict cos_tab, const float *__restrict sin_tab,
                               int pos_start) {
  const int half = head_dim >> 1;
  for (int m = 0; m < M; ++m) {
    const float *c = cos_tab + size_t(pos_start + m) * half;
    const float *s = sin_tab + size_t(pos_start + m) * half;
    for (int h = 0; h < n_heads; ++h) {
      float *xh = x + (size_t(m) * n_heads + h) * head_dim;
      float *x1 = xh, *x2 = xh + half;
      for (int i = 0; i < half; ++i) {
        float v1 = x1[i], v2 = x2[i], ci = c[i], si = s[i];
        x1[i] = v1 * ci - v2 * si;
        x2[i] = v2 * ci + v1 * si;
      }
    }
  }
}

static void gqa_causal_attn_range(const float *__restrict q, const float *__restrict kv_k,
                                  const float *__restrict kv_v, uint16_t *__restrict out_bf16,
                                  int m0, int m1, int seq_len, int pos_start) {
  const int group_size = NUM_Q_HEADS / NUM_KV_HEADS;
  const float scale = 1.0f / std::sqrt(float(HEAD_DIM));
  const size_t kv_step = size_t(NUM_KV_HEADS) * HEAD_DIM;
  float scores[MAX_SEQ];
  float acc[HEAD_DIM];

  for (int m = m0; m < m1; ++m) {
    const int eff_len = std::min(pos_start + m + 1, seq_len);
    uint16_t *out_row = out_bf16 + size_t(m) * HIDDEN;
    for (int kv_h = 0; kv_h < NUM_KV_HEADS; ++kv_h) {
      for (int g = 0; g < group_size; ++g) {
        const int qh = kv_h * group_size + g;
        const float *qvec = q + (size_t(m) * NUM_Q_HEADS + qh) * HEAD_DIM;

        float max_s = -1e30f;
        for (int s = 0; s < eff_len; ++s) {
          const float *kvec = kv_k + size_t(s) * kv_step + size_t(kv_h) * HEAD_DIM;
          float dot = 0.0f;
          for (int d = 0; d < HEAD_DIM; ++d) dot += qvec[d] * kvec[d];
          float sc = dot * scale;
          scores[s] = sc;
          if (sc > max_s) max_s = sc;
        }
        float sum_exp = 0.0f;
        for (int s = 0; s < eff_len; ++s) {
          float p = fast_expf_neon(scores[s] - max_s);
          scores[s] = p;
          sum_exp += p;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int d = 0; d < HEAD_DIM; ++d) acc[d] = 0.0f;
        for (int s = 0; s < eff_len; ++s) {
          float w = scores[s] * inv_sum;
          const float *vvec = kv_v + size_t(s) * kv_step + size_t(kv_h) * HEAD_DIM;
          for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * vvec[d];
        }
        uint16_t *dst = out_row + size_t(qh) * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; ++d) dst[d] = f32_to_bf16(acc[d]);
      }
    }
  }
}

static void gqa_causal_attn_bf16_out(const float *q, const float *kv_k, const float *kv_v,
                                     uint16_t *out_bf16, int M, int seq_len, int pos_start) {
  if (M >= 8) {
    int mid = M / 2;
    std::thread t1(gqa_causal_attn_range, q, kv_k, kv_v, out_bf16, 0, mid, seq_len, pos_start);
    gqa_causal_attn_range(q, kv_k, kv_v, out_bf16, mid, M, seq_len, pos_start);
    t1.join();
  } else {
    gqa_causal_attn_range(q, kv_k, kv_v, out_bf16, 0, M, seq_len, pos_start);
  }
}

static void swiglu_range(const uint16_t *__restrict gate, const uint16_t *__restrict up,
                         uint16_t *__restrict out, size_t i0, size_t i1) {
  for (size_t i = i0; i < i1; ++i) {
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    float silu = g / (1.0f + fast_expf_neon(-g));
    out[i] = f32_to_bf16(silu * u);
  }
}

static void swiglu_bf16_out(const uint16_t *gate, const uint16_t *up, uint16_t *out, size_t n) {
  if (n >= 32768) {
    size_t mid = n / 2;
    std::thread t1(swiglu_range, gate, up, out, 0, mid);
    swiglu_range(gate, up, out, mid, n);
    t1.join();
  } else {
    swiglu_range(gate, up, out, 0, n);
  }
}

static int argmax_bf16(const uint16_t *__restrict logits, int n) {
  int best_i = 0;
  float best_v = -1e30f;
  for (int i = 0; i < n; ++i) {
    float v = bf16_to_f32(logits[i]);
    if (v > best_v) { best_v = v; best_i = i; }
  }
  return best_i;
}

static void recv_exact(int fd, void *buf, size_t len) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  while (len > 0) {
    ssize_t n = recv(fd, p, len, 0);
    if (n <= 0) throw std::runtime_error("Unexpected EOF receiving weights");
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
    std::cerr << "Usage: " << argv[0] << " --xclbin <file> --port <p> --prompt-ids <id1,id2,...> [--max-tokens 24]\n";
    return 1;
  }

  Vek280Engine32 eng;
  eng.open(xclbin_path);

  // ---- Receive 2.36 GB 512-bit Q4_G32 weights directly into VEK280 8 GB XRT LPDDR4 ----
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(uint16_t(port));
  if (bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) { perror("bind"); return 1; }
  listen(srv, 1);
  std::cout << "READY_FOR_Q4_512_WEIGHTS on port " << port << "\n" << std::flush;
  int conn = accept(srv, nullptr, nullptr);
  if (conn < 0) { perror("accept"); return 1; }

  double t_load0 = now_ms();
  uint16_t *embed_u16 = nullptr;
  Q4Weight4Port lm_head_w;
  std::vector<float> final_norm;
  std::vector<LayerWeights> layers(NUM_LAYERS);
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
      // model.layers.<idx>.<rest>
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
        if (base == "self_attn.q_proj.weight") lw.q_w.bo[p] = bo;
        else if (base == "self_attn.k_proj.weight") lw.k_w.bo[p] = bo;
        else if (base == "self_attn.v_proj.weight") lw.v_w.bo[p] = bo;
        else if (base == "self_attn.o_proj.weight") lw.o_w.bo[p] = bo;
        else if (base == "mlp.gate_proj.weight") lw.gate_w.bo[p] = bo;
        else if (base == "mlp.up_proj.weight") lw.up_w.bo[p] = bo;
        else if (base == "mlp.down_proj.weight") lw.down_w.bo[p] = bo;
      }
    }
  }
  close(conn);
  close(srv);
  double load_s = (now_ms() - t_load0) / 1000.0;
  std::printf("Loaded %.2f GB 512b Q4_G32 weights in %.1fs (%.1f MB/s)!\n",
              total_bytes / 1e9, load_s, (total_bytes / 1e6) / load_s);
  std::fflush(stdout);

  // ---- Precompute RoPE cos/sin table ----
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

  // ---- Allocate persistent KV cache & scratch buffers ----
  const size_t layer_kv_elems = size_t(MAX_SEQ) * NUM_KV_HEADS * HEAD_DIM;
  std::vector<float> kv_k(NUM_LAYERS * layer_kv_elems, 0.0f);
  std::vector<float> kv_v(NUM_LAYERS * layer_kv_elems, 0.0f);
  std::vector<float> h(MAX_PROMPT_M * HIDDEN, 0.0f);
  std::vector<float> q_buf(MAX_PROMPT_M * HIDDEN, 0.0f);
  std::vector<float> k_buf(MAX_PROMPT_M * KV_DIM, 0.0f);
  std::vector<float> v_buf(MAX_PROMPT_M * KV_DIM, 0.0f);

  auto forward_step = [&](int m, int pos_start) -> int {
    int seq_len = pos_start + m;
    for (int l = 0; l < NUM_LAYERS; ++l) {
      const auto &lw = layers[l];
      float *lk = kv_k.data() + size_t(l) * layer_kv_elems;
      float *lv = kv_v.data() + size_t(l) * layer_kv_elems;

      // 1. RMSNorm -> bo_a, then Q/K/V with async ARM bias+RoPE overlap!
      rms_norm_bf16_out(h.data(), lw.in_norm.data(), eng.ptr_a, m, HIDDEN);

      // Q -> bo_c
      eng.run_gemm(lw.q_w, m, HIDDEN, HIDDEN, true, 0);

      // Kick off K -> bo_c2 while ARM finishes Q bias + RoPE!
      double tk = eng.launch_gemm_async(lw.k_w, m, HIDDEN, KV_DIM, false, 1);
      bf16_add_bias_f32(eng.ptr_c, lw.q_bias.data(), q_buf.data(), m, HIDDEN);
      apply_rope_inplace(q_buf.data(), m, NUM_Q_HEADS, HEAD_DIM, cos_tab.data(), sin_tab.data(), pos_start);
      eng.wait_gemm(tk, m, KV_DIM, 1);

      // Kick off V -> bo_c while ARM finishes K bias + RoPE + KV write!
      double tv = eng.launch_gemm_async(lw.v_w, m, HIDDEN, KV_DIM, false, 0);
      bf16_add_bias_f32(eng.ptr_c2, lw.k_bias.data(), k_buf.data(), m, KV_DIM);
      apply_rope_inplace(k_buf.data(), m, NUM_KV_HEADS, HEAD_DIM, cos_tab.data(), sin_tab.data(), pos_start);
      std::memcpy(lk + size_t(pos_start) * KV_DIM, k_buf.data(), size_t(m) * KV_DIM * sizeof(float));
      eng.wait_gemm(tv, m, KV_DIM, 0);

      bf16_add_bias_f32(eng.ptr_c, lw.v_bias.data(), v_buf.data(), m, KV_DIM);
      std::memcpy(lv + size_t(pos_start) * KV_DIM, v_buf.data(), size_t(m) * KV_DIM * sizeof(float));

      // GQA Attention -> direct BF16 into bo_a -> O proj + residual add
      gqa_causal_attn_bf16_out(q_buf.data(), lk, lv, eng.ptr_a, m, seq_len, pos_start);
      eng.run_gemm(lw.o_w, m, HIDDEN, HIDDEN, true, 0);
      bf16_res_add_f32(eng.ptr_c, h.data(), size_t(m) * HIDDEN);

      // 2. Post-attention RMSNorm -> Gate (bo_c) + Up (bo_c2) -> SwiGLU (bo_a) -> Down (bo_c) + residual
      rms_norm_bf16_out(h.data(), lw.post_norm.data(), eng.ptr_a, m, HIDDEN);
      eng.run_gemm(lw.gate_w, m, HIDDEN, INTERMEDIATE, true, 0);
      eng.run_gemm(lw.up_w, m, HIDDEN, INTERMEDIATE, false, 1);
      swiglu_bf16_out(eng.ptr_c, eng.ptr_c2, eng.ptr_a, size_t(m) * INTERMEDIATE);
      eng.run_gemm(lw.down_w, m, INTERMEDIATE, HIDDEN, true, 0);
      bf16_res_add_f32(eng.ptr_c, h.data(), size_t(m) * HIDDEN);
    }

    // 3. Final RMSNorm on last token -> LM-Head -> BF16 argmax
    rms_norm_bf16_out(h.data() + size_t(m - 1) * HIDDEN, final_norm.data(), eng.ptr_a, 1, HIDDEN);
    eng.run_gemm(lm_head_w, 1, HIDDEN, VOCAB_PAD, true, 0);
    return argmax_bf16(eng.ptr_c, VOCAB_SIZE);
  };

  // ---- PREFILL ----
  int P = int(prompt_ids.size());
  eng.hw_cycles_acc = 0; eng.gemm_wall_ms = 0.0; eng.gemm_calls = 0;
  double tp0 = now_ms();
  for (int m = 0; m < P; ++m) {
    const uint16_t *erow = embed_u16 + size_t(prompt_ids[m]) * HIDDEN;
    float *hrow = h.data() + size_t(m) * HIDDEN;
    for (int i = 0; i < HIDDEN; ++i) hrow[i] = bf16_to_f32(erow[i]);
  }
  int next_id = forward_step(P, 0);
  double tp1 = now_ms();
  double prefill_ms = tp1 - tp0;
  double prefill_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3);
  double prefill_gw_ms = eng.gemm_wall_ms;
  std::printf("\n[PHASE 3 PREFILL] %d tokens -> TTFT = %.1f ms "
              "(32-Core AIE+PL HW=%.1f ms, GEMM+XRT=%.1f ms, ARM C++=%.1f ms, %d HW calls)\n",
              P, prefill_ms, prefill_hw_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms, eng.gemm_calls);
  std::fflush(stdout);

  std::vector<int> generated;
  generated.push_back(next_id);

  // ---- AUTOREGRESSIVE DECODE ----
  std::vector<double> d_ms_list, d_hw_list, d_gw_list;
  int pos = P;
  for (int step = 1; step < max_tokens; ++step) {
    if (next_id == 151645 || next_id == 151643) break;
    eng.hw_cycles_acc = 0; eng.gemm_wall_ms = 0.0; eng.gemm_calls = 0;
    double td0 = now_ms();
    const uint16_t *erow = embed_u16 + size_t(next_id) * HIDDEN;
    for (int i = 0; i < HIDDEN; ++i) h[i] = bf16_to_f32(erow[i]);
    next_id = forward_step(1, pos);
    double td1 = now_ms();
    pos++;

    d_ms_list.push_back(td1 - td0);
    d_hw_list.push_back(eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3));
    d_gw_list.push_back(eng.gemm_wall_ms);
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

  std::printf("============================================================================\n");
  std::printf("PHASE 3 32-CORE QWEN2.5-3B-INSTRUCT E2E ON LIVE VEK280 SILICON COMPLETE!\n");
  std::printf("  Prompt tokens  : %d\n", P);
  std::printf("  Generated toks : %zu\n", generated.size());
  std::printf("  Prefill TTFT   : %.1f ms (HW=%.1f ms, GEMM+XRT=%.1f ms, ARM C++=%.1f ms)\n",
              prefill_ms, prefill_hw_ms, prefill_gw_ms, prefill_ms - prefill_gw_ms);
  if (!d_ms_list.empty()) {
    double med_d = median(d_ms_list);
    double med_hw = median(d_hw_list);
    double med_gw = median(d_gw_list);
    std::printf("  Decode latency : %.1f ms/tok (%.2f tok/s) | HW=%.1f ms, GEMM+XRT=%.1f ms, ARM C++=%.1f ms\n",
                med_d, 1000.0 / med_d, med_hw, med_gw, med_d - med_gw);
  }
  std::printf("============================================================================\n");
  return 0;
}
