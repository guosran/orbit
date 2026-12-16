#!/usr/bin/env python3
"""
ORBIT VEK280 Phase 2 Live Silicon Benchmark & Verification:
  - 4-Port PL Zero-DSP Q4_G32 Online Dequantizer (38.4 GB/s BF16 peak @ 300 MHz)
  - Stream-Fed Dynamic k_steps (ZERO RTP locks!)
  - 8-Core AIE-ML Native mmul<4,8,8> BF16 GEMM (M_TILE=32, K_TILE=64, N_TILE=32)
"""

import argparse
import ctypes
import os
import time
import numpy as np

XCL_BO_SYNC_BO_TO_DEVICE = 0
XCL_BO_SYNC_BO_FROM_DEVICE = 1
PL_FREQ_MHZ = 300.0


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_b_kn_to_q4_4ports(b_f32: np.ndarray):
    """
    Quantize B[K, N] (FP32) into 4 sequential Q4_G32 port buffers matching
    orbit_pl_wgt_q4_4port.cpp bit-for-bit, and also return the exact dequantized
    BF16 reference B_deq[K, N] (as FP32) for accuracy verification!
    """
    K, N = b_f32.shape
    assert K % 64 == 0 and N % 256 == 0
    k_steps = K // 64
    n_blocks = N // 256

    # Reshape B into [k_steps, 64, n_blocks, 4_ports, 2_sides, 32_cols]
    b_view = b_f32.reshape(k_steps, 64, n_blocks, 4, 2, 32)
    # Transpose to [4_ports, n_blocks, k_steps, 64_rows, 2_sides, 32_cols]
    bt = np.transpose(b_view, (3, 2, 0, 1, 4, 5))

    max_abs = np.max(np.abs(bt), axis=-1)  # [4, nb, ks, 64, 2]
    sc_u16 = f32_to_bf16_u16(np.where(max_abs > 0.0, max_abs / 7.0, 0.0))
    sc_f32 = bf16_u16_to_f32(sc_u16)
    inv_sc = np.where(sc_f32 > 0.0, 1.0 / sc_f32, 0.0)

    q = np.clip(np.rint(bt * inv_sc[..., None]), -8, 7).astype(np.int8)
    # Exact dequantized BF16 reference (zero-DSP IEEE-754 matches round-to-BF16(q * sc))
    b_deq_t = bf16_u16_to_f32(f32_to_bf16_u16(q.astype(np.float32) * sc_f32[..., None]))
    b_deq = np.transpose(b_deq_t, (2, 3, 1, 0, 4, 5)).reshape(K, N)

    # Pack nibbles: 32 int4 -> 16 bytes (beat) per (row, side)
    q_u8 = (q & 0xF).astype(np.uint8)
    packed = q_u8[..., 0::2] | (q_u8[..., 1::2] << np.uint8(4))  # [4, nb, ks, 64, 2, 16]
    q_bytes = packed.reshape(4, n_blocks, k_steps, 128 * 16)
    sc_bytes = sc_u16.reshape(4, n_blocks, k_steps, 128).view(np.uint8)  # [4, nb, ks, 256]
    tiles = np.concatenate([q_bytes, sc_bytes], axis=-1)  # [4, nb, ks, 2304]

    port_bufs = [np.ascontiguousarray(tiles[p].ravel()) for p in range(4)]
    return port_bufs, b_deq


class Vek280Q4Engine:
    def __init__(self, xclbin_path: str, ops_so_path: str):
        self.xrt = ctypes.CDLL("libxrt_coreutil.so.2")
        self.ops = ctypes.CDLL(ops_so_path)

        self.xrt.xrtDeviceOpen.argtypes = [ctypes.c_uint]
        self.xrt.xrtDeviceOpen.restype = ctypes.c_void_p
        self.xrt.xrtDeviceLoadXclbinFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.xrt.xrtDeviceLoadXclbinFile.restype = ctypes.c_int
        self.xrt.xrtDeviceGetXclbinUUID.argtypes = [ctypes.c_void_p, ctypes.c_char * 16]
        self.xrt.xrtDeviceGetXclbinUUID.restype = ctypes.c_int
        self.xrt.xrtPLKernelOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.xrt.xrtPLKernelOpen.restype = ctypes.c_void_p
        self.xrt.xrtKernelArgGroupId.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.xrt.xrtKernelArgGroupId.restype = ctypes.c_int
        self.xrt.xrtBOAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32]
        self.xrt.xrtBOAlloc.restype = ctypes.c_void_p
        self.xrt.xrtBOFree.argtypes = [ctypes.c_void_p]
        self.xrt.xrtBOFree.restype = ctypes.c_int
        self.xrt.xrtBOMap.argtypes = [ctypes.c_void_p]
        self.xrt.xrtBOMap.restype = ctypes.c_void_p
        self.xrt.xrtBOSync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
        self.xrt.xrtBOSync.restype = ctypes.c_int
        self.xrt.xrtRunOpen.argtypes = [ctypes.c_void_p]
        self.xrt.xrtRunOpen.restype = ctypes.c_void_p
        self.xrt.xrtGraphOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.xrt.xrtGraphOpen.restype = ctypes.c_void_p

        self.ops.xrt_fast_init.restype = ctypes.c_int
        self.ops.xrt_run_gemm_q4.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ]
        self.ops.xrt_run_gemm_q4.restype = ctypes.c_int
        if self.ops.xrt_fast_init() != 0:
            raise RuntimeError("xrt_fast_init failed")

        self.dev = self.xrt.xrtDeviceOpen(0)
        rc = self.xrt.xrtDeviceLoadXclbinFile(self.dev, xclbin_path.encode())
        if rc != 0:
            raise RuntimeError(f"xrtDeviceLoadXclbinFile failed: rc={rc}")
        self.uuid = (ctypes.c_char * 16)()
        self.xrt.xrtDeviceGetXclbinUUID(self.dev, self.uuid)

        self.k_act = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_act_engine_v2:{act_eng_0}")
        self.k_wgt = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_wgt_q4_4port:{wgt_eng_0}")
        self.k_out = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_out_unpacker_v2:{out_eng_0}")
        self.graph = self.xrt.xrtGraphOpen(self.dev, self.uuid, b"orbit_gemm_q4_graph")
        self.grp = self.xrt.xrtKernelArgGroupId(self.k_wgt, 0)

        self.r_act = self.xrt.xrtRunOpen(self.k_act)
        self.r_wgt = self.xrt.xrtRunOpen(self.k_wgt)
        self.r_out = self.xrt.xrtRunOpen(self.k_out)

        self.bo_t, self.arr_t = self.alloc_bo(4096)

    def alloc_bo(self, nbytes: int):
        nbytes = max(nbytes, 4096)
        bo = self.xrt.xrtBOAlloc(self.dev, nbytes, 0, self.grp)
        if not bo:
            raise RuntimeError(f"xrtBOAlloc({nbytes}) failed")
        ptr = self.xrt.xrtBOMap(bo)
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return bo, np.frombuffer(buf, dtype=np.uint8)

    def sync_to_dev(self, bo, nbytes: int):
        rc = self.xrt.xrtBOSync(bo, XCL_BO_SYNC_BO_TO_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_to_dev failed: rc={rc}")

    def run_gemm(self, bo_a, q4_bos, bo_c, valid_m: int, K: int, N: int, sync_a: bool = True):
        m_tiles = (valid_m + 31) // 32
        n_blocks = N // 256
        k_steps = K // 64
        k_beats = K // 8
        n_beats = N // 8
        nbytes_a = valid_m * K * 2
        nbytes_c = valid_m * N * 2

        t0 = time.perf_counter()
        rc = self.ops.xrt_run_gemm_q4(
            self.graph, self.r_act, self.r_wgt, self.r_out,
            bo_a, q4_bos[0], q4_bos[1], q4_bos[2], q4_bos[3], bo_c, self.bo_t,
            m_tiles, n_blocks, k_steps, valid_m, k_beats, n_beats,
            nbytes_a, nbytes_c, 1 if sync_a else 0, 1,
        )
        t1 = time.perf_counter()
        if rc != 0:
            raise RuntimeError(f"xrt_run_gemm_q4 failed: rc={rc}")
        beats = int(self.arr_t[:16].view(np.uint64)[0])
        cycles = int(self.arr_t[:16].view(np.uint64)[1])
        return beats, cycles, (t1 - t0) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--ops-so", default=os.path.join(os.path.dirname(__file__), "libqwen_arm_ops.so"))
    args = ap.parse_args()

    eng = Vek280Q4Engine(args.xclbin, args.ops_so)
    rng = np.random.default_rng(42)

    print("=" * 78)
    print("ORBIT VEK280 PHASE 2 LIVE SILICON TEST: Q4_G32 PL DEQUANT + STREAM k_steps")
    print("=" * 78)

    # ---- Test 1: Accuracy on q_proj [32, 2048] x [2048, 2048] ----
    M, K, N = 32, 2048, 2048
    a_f32 = rng.standard_normal((M, K), dtype=np.float32) * 0.25
    b_f32 = rng.standard_normal((K, N), dtype=np.float32) * 0.05
    a_u16 = f32_to_bf16_u16(a_f32)
    a_bf = bf16_u16_to_f32(a_u16)
    port_bufs, b_deq = quantize_b_kn_to_q4_4ports(b_f32)

    bo_a, arr_a = eng.alloc_bo(128 * 11008 * 2)
    bo_c, arr_c = eng.alloc_bo(128 * 11008 * 2)
    q4_q = []
    for p in range(4):
        bo, arr = eng.alloc_bo(port_bufs[p].nbytes)
        arr[: port_bufs[p].nbytes] = port_bufs[p]
        eng.sync_to_dev(bo, port_bufs[p].nbytes)
        q4_q.append(bo)

    arr_a[: a_u16.nbytes].view(np.uint16)[:] = a_u16.ravel()
    beats, cyc, wall_ms = eng.run_gemm(bo_a, q4_q, bo_c, M, K, N, sync_a=True)
    c_hw = bf16_u16_to_f32(arr_c[: M * N * 2].view(np.uint16).reshape(M, N))

    # Compare 4 rows against exact FP32 & Q4-dequantized references
    ref_fp32 = a_bf[:4] @ b_f32
    ref_q4 = a_bf[:4] @ b_deq
    def cos_sim(x, y):
        return float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    cs_q4 = cos_sim(c_hw[:4], ref_q4)
    cs_fp32 = cos_sim(c_hw[:4], ref_fp32)
    max_abs_q4 = float(np.max(np.abs(c_hw[:4] - ref_q4)))
    print(f"[Test 1] q_proj [32,2048]x[2048,2048] (k_steps=32):")
    print(f"  HW = {cyc/(PL_FREQ_MHZ*1e3):.3f} ms ({cyc} cyc, {beats} beats) | Wall = {wall_ms:.3f} ms")
    print(f"  cos_sim vs Q4_G32 exact ref = {cs_q4:.6f} (max_abs={max_abs_q4:.4f}) | vs FP32 = {cs_fp32:.6f}")
    assert cs_q4 > 0.9999, f"Q4 accuracy mismatch! cos_sim={cs_q4}"

    # ---- Test 2: Dynamic k_steps=172 (down_proj K=11008) alternating with k_steps=32 ----
    M2, K2, N2 = 32, 11008, 2048
    a2_f32 = rng.standard_normal((M2, K2), dtype=np.float32) * 0.25
    b2_f32 = rng.standard_normal((K2, N2), dtype=np.float32) * 0.03
    a2_u16 = f32_to_bf16_u16(a2_f32)
    a2_bf = bf16_u16_to_f32(a2_u16)
    port_bufs2, b2_deq = quantize_b_kn_to_q4_4ports(b2_f32)
    q4_down = []
    for p in range(4):
        bo, arr = eng.alloc_bo(port_bufs2[p].nbytes)
        arr[: port_bufs2[p].nbytes] = port_bufs2[p]
        eng.sync_to_dev(bo, port_bufs2[p].nbytes)
        q4_down.append(bo)

    print(f"\n[Test 2] Dynamic Stream-Fed k_steps Switching (32 <-> 172, 10 back-to-back calls, ZERO RTP!):")
    for it in range(5):
        arr_a[: a2_u16.nbytes].view(np.uint16)[:] = a2_u16.ravel()
        b_d, c_d, w_d = eng.run_gemm(bo_a, q4_down, bo_c, M2, K2, N2, sync_a=True)
        if it == 0:
            c2_hw = bf16_u16_to_f32(arr_c[: M2 * N2 * 2].view(np.uint16).reshape(M2, N2))
            cs2_q4 = cos_sim(c2_hw[:2], a2_bf[:2] @ b2_deq)
            cs2_fp32 = cos_sim(c2_hw[:2], a2_bf[:2] @ b2_f32)
            print(f"  down_proj [32,11008]x[11008,2048] (k_steps=172): HW={c_d/(PL_FREQ_MHZ*1e3):.3f} ms, Wall={w_d:.3f} ms, cos_q4={cs2_q4:.6f}, cos_fp32={cs2_fp32:.6f}")
            assert cs2_q4 > 0.9999, f"down_proj Q4 mismatch: {cs2_q4}"
        arr_a[: a_u16.nbytes].view(np.uint16)[:] = a_u16.ravel()
        eng.run_gemm(bo_a, q4_q, bo_c, M, K, N, sync_a=True)
    print("  10/10 alternating k_steps=172 <-> k_steps=32 calls PASSED with ZERO hangs!")

    # ---- Test 3: All 7 Qwen2.5-3B Projections (Prefill M=32 & Decode M=1) ----
    projs = [
        ("q_proj",    2048,  2048),
        ("k_proj",    2048,   256),
        ("v_proj",    2048,   256),
        ("o_proj",    2048,  2048),
        ("gate_proj", 2048, 11008),
        ("up_proj",   2048, 11008),
        ("down_proj", 11008, 2048),
    ]
    # Allocate max Q4 port buffer once (11008*2048/4 * 0.5625 = 3.17 MB per port)
    max_port_bytes = (11008 // 256) * (2048 // 64) * 144 * 16
    dummy_q4 = [eng.alloc_bo(max_port_bytes)[0] for _ in range(4)]

    for mode_name, valid_m in [("PREFILL M=32", 32), ("DECODE M=1 (32x zero-pad)", 1)]:
        print(f"\n[Test 3 — {mode_name}] All 7 Qwen2.5-3B Projections (median of 5 runs):")
        print(f"  {'Proj':<10} {'Shape [K,N]':<14} {'HW ms':>8} {'Wall ms':>8} {'Q4 DDR GB/s':>12} {'PL BF16 GB/s':>13} {'GFLOP/s':>9}")
        tot_hw = 0.0
        tot_wall = 0.0
        for name, pk, pn in projs:
            hws, walls = [], []
            for _ in range(5):
                _, cyc, wms = eng.run_gemm(bo_a, dummy_q4, bo_c, valid_m, pk, pn, sync_a=True)
                hws.append(cyc / (PL_FREQ_MHZ * 1e3))
                walls.append(wms)
            hw_ms = float(np.median(hws))
            w_ms = float(np.median(walls))
            tot_hw += hw_ms
            tot_wall += w_ms
            q4_bytes = (pn // 256) * (pk // 64) * 4 * 144 * 16
            bf16_bytes = pk * pn * 2
            flops = 2.0 * valid_m * pk * pn
            print(
                f"  {name:<10} [{pk:>5},{pn:>5}] {hw_ms:>8.3f} {w_ms:>8.3f} "
                f"{q4_bytes/(hw_ms*1e6):>12.2f} {bf16_bytes/(hw_ms*1e6):>13.2f} {flops/(hw_ms*1e6):>9.1f}"
            )
        print(f"  -> 1 Layer total  : HW = {tot_hw:.3f} ms | Wall = {tot_wall:.3f} ms")
        print(f"  -> 36 Layers proj : HW = {tot_hw*36:.1f} ms | Wall = {tot_wall*36:.1f} ms")


if __name__ == "__main__":
    main()
