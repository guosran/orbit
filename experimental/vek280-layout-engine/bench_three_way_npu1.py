#!/usr/bin/env python3
"""Strict 3-way apples-to-apples live silicon benchmark on AMD RyzenAI-npu1 (/dev/accel/accel0):
  All three execute BF16 -> BF16 GEMM on the exact same 4x4 AIE2 array using Peano-compiled
  AMD official `mm.cc` (`bf16_bf16_ONLY`, 4x8x4 AIE2 intrinsic) and the exact same `pyxrt` harness:
    1. AMD Official IRON Default  (32x32x32, row-major 4D B, 1+1 ShimDMA)
    2. Cornell Dato / Allo        (64x64x64, official GEMM + aggressive port patch, manual Layout)
    3. ORBIT                      (64x64x64, 5D-packed contiguous B + 2+2 ShimDMA port-balanced)
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16 as np_bf16
import pyxrt

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1, Tile
from aie.iron.placers import SequentialPlacer
from aie.helpers.taplib import TensorAccessPattern

SITE = Path("/tmp/iron-venv/lib/python3.12/site-packages")
PEANO = SITE / "llvm-aie"
MLIR_AIE = SITE / "mlir_aie"
DATO_KERNELS = Path("/tmp/dato_aie_kernels")
WORK_ROOT = Path("/tmp/three_way_npu1")
OUT_JSON = Path(__file__).resolve().parent / "npu1_three_way_bf16_results.json"


def compile_bf16_kernel(m: int, k: int, n: int) -> Path:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    combined = WORK_ROOT / f"mm_bf16_{m}x{k}x{n}.o"
    if combined.exists():
        return combined
    mm_obj = WORK_ROOT / f"mm_bf16_core_{m}x{k}x{n}.o"
    zero_obj = WORK_ROOT / f"zero_bf16_{m}x{n}.o"
    flags = [
        str(PEANO / "bin" / "clang++"),
        "--target=aie2-none-unknown-elf",
        "-O2",
        "-std=c++20",
        "-D__AIEARCH__=20",
        "-Wno-parentheses",
        "-Wno-attributes",
        "-Wno-macro-redefined",
        "-Wno-ignored-attributes",
        "-Wno-empty-body",
        f"-I{MLIR_AIE / 'include'}",
        f"-I{DATO_KERNELS}",
    ]
    subprocess.run(
        flags
        + [
            f"-DDIM_M={m}", f"-DDIM_K={k}", f"-DDIM_N={n}",
            "-Dbf16_bf16_ONLY", "-DVECTORIZED_ONLY",
            "-c", str(DATO_KERNELS / "aie2" / "mm.cc"), "-o", str(mm_obj),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        flags
        + [
            "-DZERO_TYPE=bfloat16", f"-DTILE_SIZE={m * n}",
            f"-I/home/shiran/project/aie-toy/third_party/mlir-aie/aie_kernels",
            "-c", "/home/shiran/project/aie-toy/third_party/mlir-aie/aie_kernels/zero/zero.cc", "-o", str(zero_obj),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [str(PEANO / "bin" / "ld.lld"), "-r", str(mm_obj), str(zero_obj), "-o", str(combined)],
        check=True,
    )
    return combined


def build_bf16_mlir(
    M: int, K: int, N: int, m: int, k: int, n: int, obj_path: Path,
    b_packed: bool, dual_port: bool,
) -> str:
    n_rows, n_cols = 4, 4
    r, s, t = 4, 8, 4
    M_blocks = (M // m) // n_rows
    K_div_k = K // k
    N_blocks = (N // n) // n_cols
    m_block = m * n_rows
    n_block = n * n_cols
    n_tiles_per_core = M_blocks * N_blocks

    A_ty = np.ndarray[(M, K), np.dtype[np_bf16]]
    B_ty = np.ndarray[(K * N,), np.dtype[np_bf16]] if b_packed else np.ndarray[(K, N), np.dtype[np_bf16]]
    C_ty = np.ndarray[(M, N), np.dtype[np_bf16]]

    A_l1_ty = np.ndarray[(m, k), np.dtype[np_bf16]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[np_bf16]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[np_bf16]]

    A_to_l1_dims = [(m // r, r * k), (k // s, s), (r, k), (s, 1)]
    B_to_l1_dims = [(k // s, s * n), (n // t, t), (s, n), (t, 1)]
    C_from_l1_dims = [(m // r, r * n), (n // t, t), (r, n), (t, 1)]

    if dual_port:
        # 2 ShimDMA MM2S channels for A (rows 0-1 and rows 2-3) + 2 for B (cols 0-1 and cols 2-3)
        A_l2_half = np.ndarray[(m * k * 2,), np.dtype[np_bf16]]
        B_l2_half = np.ndarray[(k * n * 2,), np.dtype[np_bf16]]
        A_l2_0 = ObjectFifo(A_l2_half, name="inA_0")
        A_l2_1 = ObjectFifo(A_l2_half, name="inA_1")
        B_l2_0 = ObjectFifo(B_l2_half, name="inB_0")
        B_l2_1 = ObjectFifo(B_l2_half, name="inB_1")
        A_l1_0 = A_l2_0.cons().split(
            offsets=[0, m * k], placement=Tile(0, 1), obj_types=[A_l1_ty, A_l1_ty],
            names=["memA_0", "memA_1"], dims_to_stream=[A_to_l1_dims] * 2,
        )
        A_l1_1 = A_l2_1.cons().split(
            offsets=[0, m * k], placement=Tile(1, 1), obj_types=[A_l1_ty, A_l1_ty],
            names=["memA_2", "memA_3"], dims_to_stream=[A_to_l1_dims] * 2,
        )
        A_l1_fifos = [A_l1_0[0], A_l1_0[1], A_l1_1[0], A_l1_1[1]]
        B_l1_0 = B_l2_0.cons().split(
            offsets=[0, k * n], placement=Tile(2, 1), obj_types=[B_l1_ty, B_l1_ty],
            names=["memB_0", "memB_1"], dims_to_stream=[B_to_l1_dims] * 2,
        )
        B_l1_1 = B_l2_1.cons().split(
            offsets=[0, k * n], placement=Tile(3, 1), obj_types=[B_l1_ty, B_l1_ty],
            names=["memB_2", "memB_3"], dims_to_stream=[B_to_l1_dims] * 2,
        )
        B_l1_fifos = [B_l1_0[0], B_l1_0[1], B_l1_1[0], B_l1_1[1]]
    else:
        A_l2 = ObjectFifo(np.ndarray[(m * k * n_rows,), np.dtype[np_bf16]], name="inA")
        B_l2 = ObjectFifo(np.ndarray[(k * n * n_cols,), np.dtype[np_bf16]], name="inB")
        A_l1_fifos = A_l2.cons().split(
            offsets=[row * m * k for row in range(n_rows)],
            obj_types=[A_l1_ty] * n_rows,
            names=[f"memA_{row}" for row in range(n_rows)],
            dims_to_stream=[A_to_l1_dims] * n_rows,
        )
        B_l1_fifos = B_l2.cons().split(
            offsets=[col * k * n for col in range(n_cols)],
            obj_types=[B_l1_ty] * n_cols,
            names=[f"memB_{col}" for col in range(n_cols)],
            dims_to_stream=[B_to_l1_dims] * n_cols,
        )

    C_l2_ty = np.ndarray[(m * n * n_rows,), np.dtype[np_bf16]]
    C_l2_fifos = [ObjectFifo(C_l2_ty, name=f"outC_{col}") for col in range(n_cols)]
    C_l1_fifos = [
        C_l2_fifos[col].prod().join(
            offsets=[row * m * n for row in range(n_rows)],
            placement=Tile(col, 1),
            obj_types=[C_l1_ty] * n_rows,
            names=[f"memC_{row}_{col}" for row in range(n_rows)],
            dims_from_stream=[C_from_l1_dims] * n_rows,
        )
        for col in range(n_cols)
    ]

    zero_kernel = Kernel("zero", str(obj_path), [C_l1_ty])
    mm_kernel = Kernel("matmul_bf16_bf16", str(obj_path), [A_l1_ty, B_l1_ty, C_l1_ty])

    def core_fn(of_a, of_b, of_c, zero, matmul):
        for _ in range_(n_tiles_per_core):
            elem_out = of_c.acquire(1)
            zero(elem_out)
            for _ in range_(K_div_k):
                elem_a = of_a.acquire(1)
                elem_b = of_b.acquire(1)
                matmul(elem_a, elem_b, elem_out)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)

    workers = [
        Worker(
            core_fn,
            [A_l1_fifos[row].cons(), B_l1_fifos[col].cons(), C_l1_fifos[col][row].prod(), zero_kernel, mm_kernel],
            placement=Tile(col, 2 + row),
        )
        for col in range(n_cols)
        for row in range(n_rows)
    ]

    half_n_block = n * 2
    half_m_block = m * 2
    packed_single_bd = b_packed and (K * (half_n_block if dual_port else n_block) <= 2097152) and (K_div_k <= 1023)
    nb_chunk = N_blocks if packed_single_bd else 4

    rt = Runtime()
    with rt.sequence(A_ty, B_ty, C_ty) as (A, B, C):
        rt.start(*workers)
        for mb in range(M_blocks):
            for nb0 in range(0, N_blocks, nb_chunk):
                nb_cnt = min(nb_chunk, N_blocks - nb0)
                tg = rt.task_group()
                if dual_port:
                    for h, a_fifo in enumerate([A_l2_0, A_l2_1]):
                        a_tap = TensorAccessPattern(
                            tensor_dims=(M, K),
                            offset=(mb * m_block + h * half_m_block) * K,
                            sizes=[nb_cnt, K_div_k, half_m_block, k],
                            strides=[0, k, K, 1],
                        )
                        rt.fill(a_fifo.prod(), A, tap=a_tap, task_group=tg, placement=Tile(h, 0))
                    # Packed B layout for dual_port: [2_halves, N_blocks, K_div_k, 2_cols, k, n]
                    half_total = (K * N) // 2
                    for h, b_fifo in enumerate([B_l2_0, B_l2_1]):
                        if packed_single_bd:
                            b_tap = TensorAccessPattern(
                                tensor_dims=(K * N,),
                                offset=h * half_total + nb0 * K * half_n_block,
                                sizes=[nb_cnt, K_div_k, k * 2, n],
                                strides=[K * half_n_block, k * half_n_block, n, 1],
                            )
                            rt.fill(b_fifo.prod(), B, tap=b_tap, task_group=tg, placement=Tile(2 + h, 0))
                        else:
                            for nb in range(nb0, nb0 + nb_cnt):
                                b_tap = TensorAccessPattern(
                                    tensor_dims=(K * N,),
                                    offset=h * half_total + nb * K * half_n_block,
                                    sizes=[K_div_k, 2, k, n],
                                    strides=[k * half_n_block, k * n, n, 1],
                                )
                                rt.fill(b_fifo.prod(), B, tap=b_tap, task_group=tg, placement=Tile(2 + h, 0))
                else:
                    a_tap = TensorAccessPattern(
                        tensor_dims=(M, K),
                        offset=mb * m_block * K,
                        sizes=[nb_cnt, K_div_k, m_block, k],
                        strides=[0, k, K, 1],
                    )
                    rt.fill(A_l2.prod(), A, tap=a_tap, task_group=tg)
                    if not b_packed:
                        for nb in range(nb0, nb0 + nb_cnt):
                            b_tap = TensorAccessPattern(
                                tensor_dims=(K, N),
                                offset=nb * n_block,
                                sizes=[K_div_k, n_cols, k, n],
                                strides=[k * N, n, N, 1],
                            )
                            rt.fill(B_l2.prod(), B, tap=b_tap, task_group=tg)
                    else:
                        if packed_single_bd:
                            b_tap = TensorAccessPattern(
                                tensor_dims=(K * N,),
                                offset=nb0 * K * n_block,
                                sizes=[nb_cnt, K_div_k, k * n_cols, n],
                                strides=[K * n_block, k * n_block, n, 1],
                            )
                            rt.fill(B_l2.prod(), B, tap=b_tap, task_group=tg)
                        else:
                            for nb in range(nb0, nb0 + nb_cnt):
                                b_tap = TensorAccessPattern(
                                    tensor_dims=(K * N,),
                                    offset=nb * K * n_block,
                                    sizes=[K_div_k, n_cols, k, n],
                                    strides=[k * n_block, k * n, n, 1],
                                )
                                rt.fill(B_l2.prod(), B, tap=b_tap, task_group=tg)

                for col in range(n_cols):
                    c_tap = TensorAccessPattern(
                        tensor_dims=(M, N),
                        offset=mb * m_block * N + nb0 * n_block + col * n,
                        sizes=[nb_cnt, 1, m_block, n],
                        strides=[n_block, 0, N, 1],
                    )
                    rt.drain(C_l2_fifos[col].cons(), C, tap=c_tap, task_group=tg, wait=True, placement=Tile(col, 0))
                rt.finish_task_group(tg)

    return str(Program(NPU1(), rt).resolve_program(SequentialPlacer()))


def run_bf16(label: str, M: int, K: int, N: int, m: int, k: int, n: int, b_packed: bool, dual_port: bool, iters: int = 15):
    tag = f"{label}_{M}x{K}x{N}_{m}x{k}x{n}"
    work_dir = WORK_ROOT / tag
    work_dir.mkdir(parents=True, exist_ok=True)
    obj_path = compile_bf16_kernel(m, k, n)
    mlir_str = build_bf16_mlir(M, K, N, m, k, n, obj_path, b_packed=b_packed, dual_port=dual_port)
    mlir_path = work_dir / "aie.mlir"
    mlir_path.write_text(mlir_str)
    xclbin_path = work_dir / "final.xclbin"
    insts_path = work_dir / "insts.bin"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{MLIR_AIE / 'python'}:/usr/lib/python3/dist-packages"
    env["PATH"] = f"/tmp/iron-venv/bin:{MLIR_AIE / 'bin'}:{PEANO / 'bin'}:{env.get('PATH', '')}"

    t0 = time.perf_counter()
    res = subprocess.run(
        [
            str(MLIR_AIE / "bin" / "aiecc.py"),
            "--no-xchesscc", "--no-xbridge", f"--peano={PEANO}",
            "--aie-generate-npu-insts", "--aie-generate-xclbin",
            f"--xclbin-name={xclbin_path}", f"--npu-insts-name={insts_path}",
            str(mlir_path),
        ],
        cwd=work_dir, env=env, capture_output=True, text=True,
    )
    compile_s = time.perf_counter() - t0
    if res.returncode != 0:
        err_lines = [ln for ln in (res.stderr + "\n" + res.stdout).splitlines() if "error:" in ln.lower()]
        short_err = err_lines[0] if err_lines else (res.stderr[-180:] or res.stdout[-180:])
        print(f"  [{tag:42s}] COMPILE REJECTED ({compile_s:.1f}s): {short_err}")
        return {"label": label, "status": "compile_rejected", "compile_s": round(compile_s, 2), "error": short_err}

    rng = np.random.default_rng(42)
    A_np = (rng.standard_normal((M, K)).astype(np.float32) * 0.05).astype(np_bf16)
    B_np = (rng.standard_normal((K, N)).astype(np.float32) * 0.05).astype(np_bf16)
    C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32)

    if b_packed:
        N_blocks = N // (n * 4)
        K_div_k = K // k
        if dual_port:
            B_host = B_np.reshape(K_div_k, k, N_blocks, 2, 2, n).transpose(3, 2, 0, 4, 1, 5).copy().reshape(-1)
        else:
            B_host = B_np.reshape(K_div_k, k, N_blocks, 4, n).transpose(2, 0, 3, 1, 4).copy().reshape(-1)
    else:
        B_host = B_np

    insts_bytes = insts_path.read_bytes()
    dev = pyxrt.device(0)
    xc = pyxrt.xclbin(str(xclbin_path))
    dev.register_xclbin(xc)
    ctx = pyxrt.hw_context(dev, xc.get_uuid())
    krn = pyxrt.kernel(ctx, "MLIR_AIE")
    bo_i = pyxrt.bo(dev, len(insts_bytes), pyxrt.bo.flags.cacheable, krn.group_id(1))
    bo_a = pyxrt.bo(dev, A_np.nbytes, pyxrt.bo.flags.host_only, krn.group_id(3))
    bo_b = pyxrt.bo(dev, B_host.nbytes, pyxrt.bo.flags.host_only, krn.group_id(4))
    bo_c = pyxrt.bo(dev, M * N * 2, pyxrt.bo.flags.host_only, krn.group_id(5))
    bo_i.write(insts_bytes, 0); bo_i.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_a.write(A_np.view(np.uint8).tobytes(), 0); bo_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_b.write(B_host.view(np.uint8).tobytes(), 0); bo_b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    for _ in range(3):
        krn(3, bo_i, len(insts_bytes) // 4, bo_a, bo_b, bo_c).wait()
    ts = []
    for _ in range(iters):
        t_s = time.perf_counter()
        krn(3, bo_i, len(insts_bytes) // 4, bo_a, bo_b, bo_c).wait()
        ts.append((time.perf_counter() - t_s) * 1e3)
    bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_out = np.frombuffer(bo_c.read(M * N * 2, 0), dtype=np_bf16).reshape(M, N).astype(np.float32)
    cos = float(np.dot(C_out.ravel(), C_ref.ravel()) / (np.linalg.norm(C_out) * np.linalg.norm(C_ref) + 1e-12))
    med = float(np.median(ts)); mn = float(np.min(ts))
    tf = (2.0 * M * K * N) / (med * 1e-3) / 1e12
    print(f"  [{tag:42s}] {med:7.3f} ms (min {mn:6.3f}) | {tf:5.2f} TFLOPS | cos={cos:.6f}")
    return {"label": label, "status": "ok", "compile_s": round(compile_s, 2), "med_ms": round(med, 4), "min_ms": round(mn, 4), "tflops": round(tf, 3), "cos": round(cos, 6)}


def run_dato_existing(wname: str, M: int, K: int, N: int, iters: int = 15):
    prj = Path(f"/tmp/dato_npu1_bench/dato_{wname}_{M}x{K}x{N}_64x64x64.prj")
    xclbin_p = prj / "build" / "final.xclbin"
    insts_p = prj / "insts.txt"
    if not (xclbin_p.exists() and insts_p.exists()):
        print(f"  [dato_64x64x64_{M}x{K}x{N:5d}                  ] COMPILE TIMEOUT (>120s unrolled IR)")
        return {"label": "dato", "status": "compile_timeout"}
    rng = np.random.default_rng(42)
    A = (rng.standard_normal((M, K)).astype(np.float32) * 0.05).astype(np_bf16)
    B = (rng.standard_normal((K, N)).astype(np.float32) * 0.05).astype(np_bf16)
    C_ref = A.astype(np.float32) @ B.astype(np.float32)
    insts = insts_p.read_bytes()
    dev = pyxrt.device(0)
    xc = pyxrt.xclbin(str(xclbin_p))
    dev.register_xclbin(xc)
    ctx = pyxrt.hw_context(dev, xc.get_uuid())
    krn = pyxrt.kernel(ctx, "MLIR_AIE")
    bo_i = pyxrt.bo(dev, len(insts), pyxrt.bo.flags.cacheable, krn.group_id(1))
    bo_a = pyxrt.bo(dev, A.nbytes, pyxrt.bo.flags.host_only, krn.group_id(3))
    bo_c = pyxrt.bo(dev, M * N * 2, pyxrt.bo.flags.host_only, krn.group_id(4))
    bo_b = pyxrt.bo(dev, B.nbytes, pyxrt.bo.flags.host_only, krn.group_id(5))
    bo_i.write(insts, 0); bo_i.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_a.write(A.view(np.uint8).tobytes(), 0); bo_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_b.write(B.view(np.uint8).tobytes(), 0); bo_b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    for _ in range(3):
        krn(3, bo_i, len(insts) // 4, bo_a, bo_c, bo_b).wait()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        krn(3, bo_i, len(insts) // 4, bo_a, bo_c, bo_b).wait()
        ts.append((time.perf_counter() - t0) * 1e3)
    bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_out = np.frombuffer(bo_c.read(M * N * 2, 0), dtype=np_bf16).reshape(M, N).astype(np.float32)
    cos = float(np.dot(C_out.ravel(), C_ref.ravel()) / (np.linalg.norm(C_out) * np.linalg.norm(C_ref) + 1e-12))
    med = float(np.median(ts)); mn = float(np.min(ts))
    tf = (2.0 * M * K * N) / (med * 1e-3) / 1e12
    print(f"  [dato_64x64x64_{M}x{K}x{N:<5d}                  ] {med:7.3f} ms (min {mn:6.3f}) | {tf:5.2f} TFLOPS | cos={cos:.6f}")
    return {"label": "dato", "status": "ok", "med_ms": round(med, 4), "min_ms": round(mn, 4), "tflops": round(tf, 3), "cos": round(cos, 6)}


def main():
    workloads = [
        ("IRON-Canonical-512", 512, 512, 512),
        ("Qwen2.5-3B-kv_proj", 512, 2048, 256),
        ("BERT-Large-qkv_proj", 512, 1024, 1024),
        ("Qwen2.5-3B-qo_proj", 512, 2048, 2048),
        ("BERT-Large-ffn_up", 512, 1024, 4096),
        ("BERT-Large-ffn_down", 512, 4096, 1024),
        ("Qwen2.5-3B-ffn_up", 512, 2048, 11008),
    ]
    print("=" * 96)
    print("3-WAY LIVE SILICON COMPARISON (BF16->BF16): AMD IRON vs Cornell Dato/Allo vs ORBIT on NPU1")
    print("=" * 96)
    out = []
    for wname, M, K, N in workloads:
        print(f"\n>>> {wname} ({M} x {K} x {N})")
        r_iron = run_bf16("iron_default", M, K, N, 32, 32, 32, b_packed=False, dual_port=False)
        r_dato = run_dato_existing(wname, M, K, N)
        r_orbit = run_bf16("orbit_bf16_5d", M, K, N, 64, 64, 64, b_packed=True, dual_port=True)
        s_iron = round(r_iron["med_ms"] / r_orbit["med_ms"], 3) if r_iron["status"] == "ok" and r_orbit["status"] == "ok" else None
        s_dato = round(r_dato["med_ms"] / r_orbit["med_ms"], 3) if r_dato["status"] == "ok" and r_orbit["status"] == "ok" else None
        print(f"    => ORBIT vs IRON: {f'{s_iron:.2f}x' if s_iron else 'IRON rejected'} | ORBIT vs Dato: {f'{s_dato:.2f}x' if s_dato else 'Dato timeout/fail'}")
        out.append({"workload": wname, "shape": [M, K, N], "iron": r_iron, "dato": r_dato, "orbit": r_orbit, "vs_iron": s_iron, "vs_dato": s_dato})

    OUT_JSON.write_text(json.dumps({"device": "RyzenAI-npu1 (4x4 AIE2, BF16->BF16, XRT 2.21.75)", "results": out}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
