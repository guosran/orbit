// Live AMD Versal VEK280 Silicon Benchmark:
//   ORBIT Phase 4 Non-Uniform 48-Core Dual-Grid (4x8 + 4x4 = 48 AIE-ML cores, 56/56 in-PLIOs)
//   vs. Uniform Single 32-Core 4x8 Grid (Phase 3.7 baseline, max that fits uniform 4x8 under 56 PLIOs).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct XrtApi {
  void *lib = nullptr;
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
  int (*xrtRunWait)(void *) = nullptr;
  void *(*xrtGraphOpen)(void *, const unsigned char *, const char *) = nullptr;
  int (*xrtGraphRun)(void *, int) = nullptr;
  int (*xrtGraphWaitDone)(void *, int) = nullptr;

  template <typename T>
  void load(T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) throw std::runtime_error(std::string("dlsym failed: ") + name);
  }
  void init() {
    lib = dlopen("libxrt_coreutil.so", RTLD_LAZY);
    if (!lib) lib = dlopen("/usr/lib/libxrt_coreutil.so.2", RTLD_LAZY);
    if (!lib) throw std::runtime_error("dlopen libxrt_coreutil.so failed");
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
    load(xrtRunWait, "xrtRunWait");
    load(xrtGraphOpen, "xrtGraphOpen");
    load(xrtGraphRun, "xrtGraphRun");
    load(xrtGraphWaitDone, "xrtGraphWaitDone");
  }
};

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

int main(int argc, char **argv) {
  std::string xclbin = (argc > 1) ? argv[1] : "/home/petalinux/orbit_flex48.xclbin";
  XrtApi xrt;
  xrt.init();

  void *dev = xrt.xrtDeviceOpen(0);
  if (!dev) throw std::runtime_error("xrtDeviceOpen(0) failed");
  if (xrt.xrtDeviceLoadXclbinFile(dev, xclbin.c_str()) != 0)
    throw std::runtime_error("xrtDeviceLoadXclbinFile failed");
  unsigned char uuid[16];
  xrt.xrtDeviceGetXclbinUUID(dev, uuid);

  // Open Sub-grid g0 (4x8 = 32 cores) and Sub-grid g1 (4x4 = 16 cores)
  void *k_act0 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_act_engine_v3:{act_eng_0}");
  void *k_wgt0 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_wgt_q4_512:{wgt_eng_0}");
  void *k_out0 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_out_unpacker_v3:{out_eng_0}");
  void *g0     = xrt.xrtGraphOpen(dev, uuid, "g0");

  void *k_act1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_act_engine_v3:{act_eng_1}");
  void *k_wgt1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_wgt_q4_256:{wgt_eng_1}");
  void *k_out1 = xrt.xrtPLKernelOpen(dev, uuid, "orbit_pl_out_unpacker_4lane:{out_eng_1}");
  void *g1     = xrt.xrtGraphOpen(dev, uuid, "g1");

  if (!k_act0 || !k_wgt0 || !k_out0 || !g0 || !k_act1 || !k_wgt1 || !k_out1 || !g1)
    throw std::runtime_error("Failed to open 48-core dual-grid kernels or AIE graphs");

  int grp = xrt.xrtKernelArgGroupId(k_wgt0, 0);
  auto alloc = [&](size_t bytes) {
    void *bo = xrt.xrtBOAlloc(dev, std::max<size_t>(bytes, 4096), 0, uint32_t(grp));
    if (!bo) throw std::runtime_error("xrtBOAlloc failed");
    return bo;
  };

  // Allocate generous reusable buffers (up to M=64, K=2048, N=22016)
  // Q4_G32 per worker: 144 beats * 64B = 9216 bytes per (n_blk, k_step)
  const size_t max_w_per_port = 100ULL * 16ULL * 9216ULL;
  void *bo_a0 = alloc(64ULL * 2048 * 2);
  void *bo_a1 = alloc(64ULL * 2048 * 2);
  void *bo_c0 = alloc(64ULL * 22016 * 2);
  void *bo_c1 = alloc(64ULL * 11008 * 2);
  void *bo_t0 = alloc(4096);
  void *bo_t1 = alloc(4096);
  void *bo_w0[4], *bo_w1[2];
  for (int i = 0; i < 4; ++i) bo_w0[i] = alloc(max_w_per_port);
  for (int i = 0; i < 2; ++i) bo_w1[i] = alloc(max_w_per_port);

  // Initialize non-zero activations & Q4 weights
  auto *pa0 = reinterpret_cast<uint16_t *>(xrt.xrtBOMap(bo_a0));
  auto *pa1 = reinterpret_cast<uint16_t *>(xrt.xrtBOMap(bo_a1));
  for (size_t i = 0; i < 64ULL * 2048; ++i) {
    uint16_t v = f32_to_bf16(0.05f * float((i % 17) - 8));
    pa0[i] = v;
    pa1[i] = v;
  }
  xrt.xrtBOSync(bo_a0, 0, 64ULL * 2048 * 2, 0);
  xrt.xrtBOSync(bo_a1, 0, 64ULL * 2048 * 2, 0);
  for (int i = 0; i < 4; ++i) {
    std::memset(xrt.xrtBOMap(bo_w0[i]), 0x22, max_w_per_port);
    xrt.xrtBOSync(bo_w0[i], 0, max_w_per_port, 0);
  }
  for (int i = 0; i < 2; ++i) {
    std::memset(xrt.xrtBOMap(bo_w1[i]), 0x22, max_w_per_port);
    xrt.xrtBOSync(bo_w1[i], 0, max_w_per_port, 0);
  }

  void *r_act0 = xrt.xrtRunOpen(k_act0);
  void *r_wgt0 = xrt.xrtRunOpen(k_wgt0);
  void *r_out0 = xrt.xrtRunOpen(k_out0);
  void *r_act1 = xrt.xrtRunOpen(k_act1);
  void *r_wgt1 = xrt.xrtRunOpen(k_wgt1);
  void *r_out1 = xrt.xrtRunOpen(k_out1);

  // Pre-bind constant BO args
  xrt.xrtRunSetArg(r_act0, 0, bo_a0);
  for (int i = 0; i < 4; ++i) xrt.xrtRunSetArg(r_wgt0, i, bo_w0[i]);
  xrt.xrtRunSetArg(r_out0, 8, bo_c0);
  xrt.xrtRunSetArg(r_out0, 9, bo_t0);

  xrt.xrtRunSetArg(r_act1, 0, bo_a1);
  for (int i = 0; i < 2; ++i) xrt.xrtRunSetArg(r_wgt1, i, bo_w1[i]);
  xrt.xrtRunSetArg(r_out1, 4, bo_c1);
  xrt.xrtRunSetArg(r_out1, 5, bo_t1);

  // Start BOTH graphs in infinite persistent mode (0 = run forever in XRT C API!)
  std::printf("[1] xclbin loaded & all 6 PL kernels + 2 AIE graphs opened OK!\n");
  std::fflush(stdout);
  if (xrt.xrtGraphRun(g0, 0) != 0) throw std::runtime_error("xrtGraphRun(g0, 0) failed");
  if (xrt.xrtGraphRun(g1, 0) != 0) throw std::runtime_error("xrtGraphRun(g1, 0) failed");
  std::printf("[2] Both g0 (32-core 4x8) and g1 (16-core 4x4) started in persistent mode!\n");
  std::fflush(stdout);

  auto run_g0_only = [&](uint32_t M, uint32_t K, uint32_t N, int iters) {
    uint32_t m_tiles = (M + 31) / 32, n_blks = N / 256, k_steps = K / 256;
    uint32_t k_beats = K / 8, n_beats512 = N / 32;
    xrt.xrtRunSetArg(r_act0, 9, m_tiles);  xrt.xrtRunSetArg(r_act0, 10, n_blks);
    xrt.xrtRunSetArg(r_act0, 11, k_steps); xrt.xrtRunSetArg(r_act0, 12, M);
    xrt.xrtRunSetArg(r_act0, 13, k_beats);
    xrt.xrtRunSetArg(r_wgt0, 36, m_tiles); xrt.xrtRunSetArg(r_wgt0, 37, n_blks);
    xrt.xrtRunSetArg(r_wgt0, 38, k_steps);
    xrt.xrtRunSetArg(r_out0, 10, m_tiles); xrt.xrtRunSetArg(r_out0, 11, n_blks);
    xrt.xrtRunSetArg(r_out0, 12, M);       xrt.xrtRunSetArg(r_out0, 13, n_beats512);

    for (int i = 0; i < 3; ++i) {
      xrt.xrtRunStart(r_out0); xrt.xrtRunStart(r_act0); xrt.xrtRunStart(r_wgt0);
      xrt.xrtRunWait(r_out0);  xrt.xrtRunWait(r_act0);  xrt.xrtRunWait(r_wgt0);
    }
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
      double t0 = now_ms();
      xrt.xrtRunStart(r_out0); xrt.xrtRunStart(r_act0); xrt.xrtRunStart(r_wgt0);
      xrt.xrtRunWait(r_out0);  xrt.xrtRunWait(r_act0);  xrt.xrtRunWait(r_wgt0);
      ts.push_back(now_ms() - t0);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };

  auto run_dual_concurrent = [&](uint32_t M, uint32_t K, uint32_t N0, uint32_t N1, int iters) {
    uint32_t m_tiles = (M + 31) / 32, k_steps = K / 256, k_beats = K / 8;
    uint32_t nb0 = N0 / 256, n512_0 = N0 / 32;
    uint32_t nb1 = N1 / 128, n512_1 = N1 / 32;

    xrt.xrtRunSetArg(r_act0, 9, m_tiles);  xrt.xrtRunSetArg(r_act0, 10, nb0);
    xrt.xrtRunSetArg(r_act0, 11, k_steps); xrt.xrtRunSetArg(r_act0, 12, M);
    xrt.xrtRunSetArg(r_act0, 13, k_beats);
    xrt.xrtRunSetArg(r_wgt0, 36, m_tiles); xrt.xrtRunSetArg(r_wgt0, 37, nb0);
    xrt.xrtRunSetArg(r_wgt0, 38, k_steps);
    xrt.xrtRunSetArg(r_out0, 10, m_tiles); xrt.xrtRunSetArg(r_out0, 11, nb0);
    xrt.xrtRunSetArg(r_out0, 12, M);       xrt.xrtRunSetArg(r_out0, 13, n512_0);

    xrt.xrtRunSetArg(r_act1, 9, m_tiles);  xrt.xrtRunSetArg(r_act1, 10, nb1);
    xrt.xrtRunSetArg(r_act1, 11, k_steps); xrt.xrtRunSetArg(r_act1, 12, M);
    xrt.xrtRunSetArg(r_act1, 13, k_beats);
    xrt.xrtRunSetArg(r_wgt1, 18, m_tiles); xrt.xrtRunSetArg(r_wgt1, 19, nb1);
    xrt.xrtRunSetArg(r_wgt1, 20, k_steps);
    xrt.xrtRunSetArg(r_out1, 6, m_tiles);  xrt.xrtRunSetArg(r_out1, 7, nb1);
    xrt.xrtRunSetArg(r_out1, 8, M);        xrt.xrtRunSetArg(r_out1, 9, n512_1);

    auto step = [&]() {
      // Launch ALL 6 PL kernels concurrently across g0 (32 cores) || g1 (16 cores)!
      xrt.xrtRunStart(r_out0); xrt.xrtRunStart(r_out1);
      xrt.xrtRunStart(r_act0); xrt.xrtRunStart(r_act1);
      xrt.xrtRunStart(r_wgt0); xrt.xrtRunStart(r_wgt1);
      xrt.xrtRunWait(r_out0);  xrt.xrtRunWait(r_out1);
      xrt.xrtRunWait(r_act0);  xrt.xrtRunWait(r_act1);
      xrt.xrtRunWait(r_wgt0);  xrt.xrtRunWait(r_wgt1);
    };
    for (int i = 0; i < 3; ++i) step();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
      double t0 = now_ms();
      step();
      ts.push_back(now_ms() - t0);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };

  std::printf("=========================================================================================\n");
  std::printf("LIVE VEK280 SILICON: Uniform 32-Core (4x8) vs ORBIT Non-Uniform 48-Core (4x8 || 4x4)\n");
  std::printf("  56/56 Physical Incoming 128-bit PLIOs (100%% Saturation), 300 MHz WNS=+0.051 ns\n");
  std::printf("=========================================================================================\n");

  struct Case { const char *name; uint32_t M, K, N_tot, N0, N1; };
  Case cases[] = {
      {"Qwen2.5 Decode  gate+up (M=1)",   1,  2048, 22016, 14592, 7424},
      {"Qwen2.5 Prefill gate+up (M=32)",  32, 2048, 22016, 14592, 7424},
      {"Qwen2.5 Prefill gate+up (M=64)",  64, 2048, 22016, 14592, 7424},
      {"Qwen2.5 Decode  q+k+v   (M=1)",   1,  2048,  2560,  2048,  512},
      {"Qwen2.5 Prefill q+k+v   (M=32)",  32, 2048,  2560,  2048,  512},
      {"BERT-L  Prefill ffn_up  (M=64)",  64, 1024,  4096,  2816, 1280},
  };

  for (const auto &c : cases) {
    double t_uni = run_g0_only(c.M, c.K, c.N_tot, 20);
    double t_flx = run_dual_concurrent(c.M, c.K, c.N0, c.N1, 20);
    double spd = t_uni / t_flx;
    double q4_bytes = double(c.K) * double(c.N_tot) * (9.0 / 16.0);
    double q4_gbps_uni = (q4_bytes / (t_uni * 1e-3)) / 1e9;
    double q4_gbps_flx = (q4_bytes / (t_flx * 1e-3)) / 1e9;
    double bf16_gbps_flx = (double(c.K) * double(c.N_tot) * 2.0 / (t_flx * 1e-3)) / 1e9;
    std::printf("  %-30s | Uni-32c: %6.3f ms (%5.1f GB/s Q4) | Flex-48c: %6.3f ms (%5.1f GB/s Q4, %5.1f GB/s BF16) | Speedup: %.2fx\n",
                c.name, t_uni, q4_gbps_uni, t_flx, q4_gbps_flx, bf16_gbps_flx, spd);
  }
  return 0;
}
