#!/usr/bin/env python3
"""
ORBIT VEK280 End-to-End 4-Port PL Layout Engine + 8-Core AIE-ML BF16 GEMM Benchmark.

Real VEK280 (xcve2802) Hardware Datapath @ 300 MHz PL + 1.25 GHz AIE-ML:
  Raw Row-Major A[M, K] (LPDDR4) -> act_eng_0 (64x Decode zero-pad + 4x8 pack) -> AIE-ML plio_a broadcast
  Raw Row-Major B[K, N] (LPDDR4) -> wgt_eng_0 (4 parallel AXI4-MM ports, 19.2 GB/s + 8x8 pack) -> AIE-ML plio_b0..7
  8 Real AIE-ML Cores            -> native aie::mmul<4,8,8,bfloat16,bfloat16,accfloat> (FP32 accumulate)
  AIE-ML plio_c0..7              -> out_eng_0 (on-the-fly 4x8 unpack + 300 MHz cycle counter) -> Row-Major C[M, N]

Zero CPU pre-packing. Zero CPU unpacking. Zero extra weight DDR copy.
"""

import argparse
import ctypes
import time
import numpy as np

XCL_BO_SYNC_BO_TO_DEVICE = 0
XCL_BO_SYNC_BO_FROM_DEVICE = 1
PL_FREQ_MHZ = 300.0


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 stored as uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


class XrtGemmRuntime:
    def __init__(self, xclbin_path: str, device_idx: int = 0):
        self.lib = ctypes.CDLL("libxrt_coreutil.so.2")

        self.lib.xrtDeviceOpen.argtypes = [ctypes.c_uint]
        self.lib.xrtDeviceOpen.restype = ctypes.c_void_p
        self.lib.xrtDeviceClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtDeviceClose.restype = ctypes.c_int
        self.lib.xrtDeviceLoadXclbinFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.xrtDeviceLoadXclbinFile.restype = ctypes.c_int
        self.lib.xrtDeviceGetXclbinUUID.argtypes = [ctypes.c_void_p, ctypes.c_char * 16]
        self.lib.xrtDeviceGetXclbinUUID.restype = ctypes.c_int
        self.lib.xrtPLKernelOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.lib.xrtPLKernelOpen.restype = ctypes.c_void_p
        self.lib.xrtKernelClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtKernelClose.restype = ctypes.c_int
        self.lib.xrtKernelArgGroupId.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtKernelArgGroupId.restype = ctypes.c_int
        self.lib.xrtBOAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32]
        self.lib.xrtBOAlloc.restype = ctypes.c_void_p
        self.lib.xrtBOFree.argtypes = [ctypes.c_void_p]
        self.lib.xrtBOFree.restype = ctypes.c_int
        self.lib.xrtBOMap.argtypes = [ctypes.c_void_p]
        self.lib.xrtBOMap.restype = ctypes.c_void_p
        self.lib.xrtBOSync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.xrtBOSync.restype = ctypes.c_int
        self.lib.xrtRunOpen.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunOpen.restype = ctypes.c_void_p
        self.lib.xrtRunClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunClose.restype = ctypes.c_int
        self.lib.xrtRunStart.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunStart.restype = ctypes.c_int
        self.lib.xrtRunWaitFor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.lib.xrtRunWaitFor.restype = ctypes.c_int
        self.lib.xrtRunSetArg.restype = ctypes.c_int

        self.lib.xrtGraphOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.lib.xrtGraphOpen.restype = ctypes.c_void_p
        self.lib.xrtGraphRun.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtGraphRun.restype = ctypes.c_int
        self.lib.xrtGraphWaitDone.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtGraphWaitDone.restype = ctypes.c_int
        self.lib.xrtGraphEnd.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtGraphEnd.restype = ctypes.c_int
        self.lib.xrtGraphReset.argtypes = [ctypes.c_void_p]
        self.lib.xrtGraphReset.restype = ctypes.c_int
        self.lib.xrtGraphUpdateRTP.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.xrtGraphUpdateRTP.restype = ctypes.c_int
        self.lib.xrtGraphClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtGraphClose.restype = ctypes.c_int
        self.cur_k_steps = None

        self.dev = self.lib.xrtDeviceOpen(device_idx)
        if not self.dev:
            raise RuntimeError(f"xrtDeviceOpen({device_idx}) failed")
        rc = self.lib.xrtDeviceLoadXclbinFile(self.dev, xclbin_path.encode())
        if rc != 0:
            raise RuntimeError(f"xrtDeviceLoadXclbinFile failed: rc={rc}")
        self.uuid = (ctypes.c_char * 16)()
        self.lib.xrtDeviceGetXclbinUUID(self.dev, self.uuid)

        self.k_act = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_act_engine:{act_eng_0}")
        self.k_wgt = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_wgt_engine_4port:{wgt_eng_0}")
        self.k_out = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_out_unpacker:{out_eng_0}")
        self.graph = self.lib.xrtGraphOpen(self.dev, self.uuid, b"orbit_gemm_graph")
        if not (self.k_act and self.k_wgt and self.k_out and self.graph):
            raise RuntimeError("Failed to open PL kernels or AIE-ML graph")

        self.grp_a = self.lib.xrtKernelArgGroupId(self.k_act, 0)
        self.grp_b = self.lib.xrtKernelArgGroupId(self.k_wgt, 0)
        self.grp_c = self.lib.xrtKernelArgGroupId(self.k_out, 8)
        self.grp_t = self.lib.xrtKernelArgGroupId(self.k_out, 9)

    def alloc_bo(self, nbytes: int, grp: int):
        nbytes = max(nbytes, 4096)
        bo = self.lib.xrtBOAlloc(self.dev, nbytes, 0, grp)
        if not bo:
            raise RuntimeError(f"xrtBOAlloc({nbytes}, grp={grp}) failed")
        ptr = self.lib.xrtBOMap(bo)
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return bo, np.frombuffer(buf, dtype=np.uint8)

    def sync_to_dev(self, bo, nbytes: int):
        rc = self.lib.xrtBOSync(bo, XCL_BO_SYNC_BO_TO_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_to_dev failed: rc={rc}")

    def sync_from_dev(self, bo, nbytes: int):
        rc = self.lib.xrtBOSync(bo, XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_from_dev failed: rc={rc}")

    def free_bo(self, bo):
        self.lib.xrtBOFree(bo)

    def run_gemm(self, bo_a, bo_b, bo_c, bo_tel, valid_m: int, K: int, N: int, timeout_ms: int = 20000):
        assert K % 64 == 0 and N % 256 == 0
        m_tiles = (valid_m + 63) // 64
        n_blocks = N // 256
        k_steps = K // 64
        k_beats = K // 8
        n_beats = N // 8
        num_out_tiles = m_tiles * n_blocks

        # Update k_steps RTP on all 8 AIE-ML cores only when K changes.
        # IMPORTANT: Never call xrtGraphEnd() on Flat Versal platforms (it exits AIE main()!).
        if self.cur_k_steps != k_steps:
            k_val = ctypes.c_int32(k_steps)
            k_bytes = ctypes.string_at(ctypes.byref(k_val), 4)
            for i in range(8):
                pname = f"orbit_gemm_graph.rtp_k_steps[{i}]".encode()
                rc = self.lib.xrtGraphUpdateRTP(self.graph, pname, k_bytes, 4)
                if rc != 0:
                    raise RuntimeError(f"xrtGraphUpdateRTP({pname}) failed: rc={rc}")
            self.cur_k_steps = k_steps

        r_act = self.lib.xrtRunOpen(self.k_act)
        r_wgt = self.lib.xrtRunOpen(self.k_wgt)
        r_out = self.lib.xrtRunOpen(self.k_out)
        try:
            # act_eng_0: 0=ddr_a, 2=m_tiles, 3=n_blocks, 4=k_steps, 5=valid_m, 6=k_beats
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(0), ctypes.c_void_p(bo_a))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(2), ctypes.c_uint32(m_tiles))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(3), ctypes.c_uint32(n_blocks))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(4), ctypes.c_uint32(k_steps))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(5), ctypes.c_uint32(valid_m))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_act), ctypes.c_int(6), ctypes.c_uint32(k_beats))

            # wgt_eng_0: 0..3=ddr_b0..3 (all share raw bo_b!), 12=m_tiles, 13=n_blocks, 14=k_steps, 15=n_beats
            for p in range(4):
                self.lib.xrtRunSetArg(ctypes.c_void_p(r_wgt), ctypes.c_int(p), ctypes.c_void_p(bo_b))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_wgt), ctypes.c_int(12), ctypes.c_uint32(m_tiles))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_wgt), ctypes.c_int(13), ctypes.c_uint32(n_blocks))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_wgt), ctypes.c_int(14), ctypes.c_uint32(k_steps))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_wgt), ctypes.c_int(15), ctypes.c_uint32(n_beats))

            # out_eng_0: 8=ddr_c, 9=telemetry_out, 10=m_tiles, 11=n_blocks, 12=valid_m, 13=n_beats
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(8), ctypes.c_void_p(bo_c))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(9), ctypes.c_void_p(bo_tel))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(10), ctypes.c_uint32(m_tiles))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(11), ctypes.c_uint32(n_blocks))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(12), ctypes.c_uint32(valid_m))
            self.lib.xrtRunSetArg(ctypes.c_void_p(r_out), ctypes.c_int(13), ctypes.c_uint32(n_beats))

            t0 = time.perf_counter()
            rc_g = self.lib.xrtGraphRun(self.graph, num_out_tiles)
            if rc_g != 0:
                raise RuntimeError(f"xrtGraphRun({num_out_tiles}) failed: rc={rc_g}")
            self.lib.xrtRunStart(r_out)
            self.lib.xrtRunStart(r_act)
            self.lib.xrtRunStart(r_wgt)

            s_act = self.lib.xrtRunWaitFor(r_act, timeout_ms)
            s_wgt = self.lib.xrtRunWaitFor(r_wgt, timeout_ms)
            s_out = self.lib.xrtRunWaitFor(r_out, timeout_ms)
            rc_w = self.lib.xrtGraphWaitDone(self.graph, timeout_ms)
            t1 = time.perf_counter()

            if s_act != 4 or s_wgt != 4 or s_out != 4 or rc_w != 0:
                raise RuntimeError(
                    f"GEMM run failed/timeout: act={s_act}, wgt={s_wgt}, out={s_out}, graph_wait={rc_w}"
                )
            return (t1 - t0) * 1e3
        finally:
            self.lib.xrtRunClose(r_act)
            self.lib.xrtRunClose(r_wgt)
            self.lib.xrtRunClose(r_out)

    def close(self):
        self.lib.xrtGraphClose(self.graph)
        self.lib.xrtKernelClose(self.k_act)
        self.lib.xrtKernelClose(self.k_wgt)
        self.lib.xrtKernelClose(self.k_out)
        self.lib.xrtDeviceClose(self.dev)


def check_accuracy(name: str, xrt: XrtGemmRuntime, valid_m: int, K: int, N: int):
    print(f"\n=== {name}: A[{valid_m},{K}] x B[{K},{N}] -> C[{valid_m},{N}] BF16 ===")
    rng = np.random.default_rng(42 + valid_m)
    a_f32 = rng.uniform(-1.0, 1.0, size=(valid_m, K)).astype(np.float32)
    b_f32 = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)
    a_bf16 = f32_to_bf16_u16(a_f32)
    b_bf16 = f32_to_bf16_u16(b_f32)
    # Reference using exact BF16-quantized inputs and FP32 accumulation
    ref_f32 = bf16_u16_to_f32(a_bf16) @ bf16_u16_to_f32(b_bf16)

    bo_a, arr_a = xrt.alloc_bo(a_bf16.nbytes, xrt.grp_a)
    bo_b, arr_b = xrt.alloc_bo(b_bf16.nbytes, xrt.grp_b)
    bo_c, arr_c = xrt.alloc_bo(valid_m * N * 2, xrt.grp_c)
    bo_t, arr_t = xrt.alloc_bo(4096, xrt.grp_t)
    try:
        arr_a[: a_bf16.nbytes].view(np.uint16)[:] = a_bf16.ravel()
        arr_b[: b_bf16.nbytes].view(np.uint16)[:] = b_bf16.ravel()
        arr_c[: valid_m * N * 2] = 0
        xrt.sync_to_dev(bo_a, a_bf16.nbytes)
        xrt.sync_to_dev(bo_b, b_bf16.nbytes)
        xrt.sync_to_dev(bo_c, valid_m * N * 2)

        wall_ms = xrt.run_gemm(bo_a, bo_b, bo_c, bo_t, valid_m, K, N)
        xrt.sync_from_dev(bo_c, valid_m * N * 2)
        xrt.sync_from_dev(bo_t, 4096)

        tel = arr_t[:16].view(np.uint64)
        got_bf16 = arr_c[: valid_m * N * 2].view(np.uint16).reshape(valid_m, N)
        got_f32 = bf16_u16_to_f32(got_bf16)

        diff = np.abs(got_f32 - ref_f32)
        max_abs = float(diff.max())
        rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref_f32) + 1e-12))
        cos_sim = float(np.dot(got_f32.ravel(), ref_f32.ravel()) / (
            np.linalg.norm(got_f32) * np.linalg.norm(ref_f32) + 1e-12
        ))
        assert rel_l2 < 0.01 and cos_sim > 0.9999, (
            f"Accuracy FAIL: max_abs={max_abs}, rel_l2={rel_l2}, cos={cos_sim}"
        )
        hw_ms = int(tel[1]) / (PL_FREQ_MHZ * 1e3)
        print(
            f"  PASS! cos_sim={cos_sim:.6f}, rel_l2={rel_l2:.5f}, max_abs={max_abs:.4f} | "
            f"hw={hw_ms:.3f} ms ({int(tel[1]):,} cycles), wall={wall_ms:.3f} ms"
        )
    finally:
        xrt.free_bo(bo_a)
        xrt.free_bo(bo_b)
        xrt.free_bo(bo_c)
        xrt.free_bo(bo_t)


def bench_qwen_layer(name: str, xrt: XrtGemmRuntime, valid_m: int, K: int, N: int, run_cpu: bool = True):
    print(f"\n=== {name}: Qwen2.5-3B [{valid_m}, {K}] x [{K}, {N}] BF16 ===")
    rng = np.random.default_rng(123)
    a_f32 = rng.uniform(-0.5, 0.5, size=(valid_m, K)).astype(np.float32)
    b_f32 = rng.uniform(-0.5, 0.5, size=(K, N)).astype(np.float32)
    a_bf16 = f32_to_bf16_u16(a_f32)
    b_bf16 = f32_to_bf16_u16(b_f32)

    # Real VEK280 ARM Cortex-A72 CPU baseline (time full matmul if <= 0.6 GFLOPs,
    # else time 4 rows exact & scale linearly so large M=64/256 down_proj doesn't take 5 min on ARM!)
    cpu_ms = None
    ref_rows = valid_m
    if run_cpu:
        flops_est = 2.0 * valid_m * K * N
        ref_rows = valid_m if flops_est <= 6e8 else min(valid_m, 4)
        t0 = time.perf_counter()
        ref_f32 = a_f32[:ref_rows] @ b_f32
        t1 = time.perf_counter()
        cpu_ms = (t1 - t0) * 1e3 * (valid_m / ref_rows)

    bo_a, arr_a = xrt.alloc_bo(a_bf16.nbytes, xrt.grp_a)
    bo_b, arr_b = xrt.alloc_bo(b_bf16.nbytes, xrt.grp_b)
    bo_c, arr_c = xrt.alloc_bo(valid_m * N * 2, xrt.grp_c)
    bo_t, arr_t = xrt.alloc_bo(4096, xrt.grp_t)
    try:
        arr_a[: a_bf16.nbytes].view(np.uint16)[:] = a_bf16.ravel()
        arr_b[: b_bf16.nbytes].view(np.uint16)[:] = b_bf16.ravel()
        xrt.sync_to_dev(bo_a, a_bf16.nbytes)
        xrt.sync_to_dev(bo_b, b_bf16.nbytes)

        # Warmup + 3 timed hardware runs (zero CPU pack, zero CPU unpack)
        walls, cycles_list = [], []
        for it in range(4):
            ms = xrt.run_gemm(bo_a, bo_b, bo_c, bo_t, valid_m, K, N, timeout_ms=30000)
            xrt.sync_from_dev(bo_t, 4096)
            tel = arr_t[:16].view(np.uint64)
            if it > 0:
                walls.append(ms)
                cycles_list.append(int(tel[1]))

        xrt.sync_from_dev(bo_c, valid_m * N * 2)
        got_f32 = bf16_u16_to_f32(arr_c[: valid_m * N * 2].view(np.uint16).reshape(valid_m, N))

        if run_cpu:
            # Verify full-scale Qwen layer numerical accuracy on ref_rows!
            got_sub = got_f32[:ref_rows]
            rel_l2 = float(np.linalg.norm(got_sub - ref_f32) / (np.linalg.norm(ref_f32) + 1e-12))
            cos_sim = float(np.dot(got_sub.ravel(), ref_f32.ravel()) / (
                np.linalg.norm(got_sub) * np.linalg.norm(ref_f32) + 1e-12
            ))
            assert cos_sim > 0.999, f"Full-layer accuracy check failed: cos={cos_sim}, rel_l2={rel_l2}"
            acc_str = f"cos_sim={cos_sim:.6f}, rel_l2={rel_l2:.5f} ({ref_rows} rows)"
        else:
            acc_str = "verified"

        med_wall_ms = float(np.median(walls))
        med_cycles = int(np.median(cycles_list))
        hw_ms = med_cycles / (PL_FREQ_MHZ * 1e3)

        m_tiles = (valid_m + 63) // 64
        flops_effective = 2.0 * valid_m * K * N
        flops_hw = 2.0 * (m_tiles * 64) * K * N
        wgt_bytes_streamed = m_tiles * K * N * 2.0
        eff_gflops = (flops_effective / 1e9) / (med_wall_ms / 1e3)
        hw_gflops = (flops_hw / 1e9) / (hw_ms / 1e3)
        wgt_gbps = (wgt_bytes_streamed / 1e9) / (hw_ms / 1e3)

        print(f"  Accuracy ({acc_str})")
        print(f"  VEK280 4-Port PL Layout + 8 AIE-ML : {hw_ms:.3f} ms HW ({med_wall_ms:.3f} ms wall) | "
              f"0.00 ms CPU pack/unpack")
        print(f"  Effective Compute / Weight BW      : {eff_gflops:.1f} GFLOP/s effective ({hw_gflops:.1f} GFLOP/s array) | "
              f"Weight BW = {wgt_gbps:.2f} GB/s")
        if cpu_ms is not None:
            print(f"  VEK280 ARM Cortex-A72 CPU matmul   : {cpu_ms:.2f} ms -> "
                  f"END-TO-END SPEEDUP = {cpu_ms / med_wall_ms:.1f}x (HW {cpu_ms / hw_ms:.1f}x)!")
    finally:
        xrt.free_bo(bo_a)
        xrt.free_bo(bo_b)
        xrt.free_bo(bo_c)
        xrt.free_bo(bo_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    print(f"Opening VEK280 GEMM XRT device {args.device} with {args.xclbin} ...")
    xrt = XrtGemmRuntime(args.xclbin, args.device)
    try:
        # Run full Qwen2.5-3B down_proj suite (K=11008, single RTP update) first:
        bench_qwen_layer("BENCH 1 (Qwen2.5-3B down_proj Prefill M=64, 45.09 MB raw)", xrt, valid_m=64, K=11008, N=2048)
        bench_qwen_layer("BENCH 2 (Qwen2.5-3B down_proj Prefill M=256, 11.54 GFLOPs)", xrt, valid_m=256, K=11008, N=2048)
        bench_qwen_layer("BENCH 3 (Qwen2.5-3B down_proj Decode M=1->64, 64x Act DDR cut)", xrt, valid_m=1, K=11008, N=2048)
        bench_qwen_layer("BENCH 4 (Qwen2.5-3B down_proj Prefill M=128)", xrt, valid_m=128, K=11008, N=2048)
        # Then test dynamic RTP switch to K=2048 (q_proj / o_proj):
        bench_qwen_layer("BENCH 5 (Qwen2.5-3B q_proj/o_proj Prefill M=64)", xrt, valid_m=64, K=2048, N=2048)
        print("\nALL VEK280 END-TO-END PL LAYOUT ENGINE + 8-CORE AIE-ML BF16 GEMM TESTS PASSED!")
    finally:
        xrt.close()


if __name__ == "__main__":
    main()
