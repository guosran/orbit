#!/usr/bin/env python3
"""Live same-board silicon comparison on AMD RyzenAI-npu1 (/dev/accel/accel0):
  1. AMD Official IRON Default (4x4 whole-array, m=32, k=32, n=32, row-major 4D B)
  2. IRON + ORBIT Tile Only    (4x4 whole-array, ORBIT-selected L1 tile, row-major B)
  3. ORBIT Full (Tile + 5D Layout) (4x4 whole-array, ORBIT-selected L1 tile + 5D-packed contiguous B)

All three use the EXACT same Peano-compiled AMD official `mm.cc` (`matmul_vectorized_4x8x4_bf16_f32`)
and `zero.cc`, compiled by `aiecc.py` and executed on the exact same live RyzenAI-npu1 silicon via `pyxrt`.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1
from aie.iron.placers import SequentialPlacer
from aie.helpers.taplib import TensorAccessPattern
import pyxrt

SITE = Path("/tmp/iron-venv/lib/python3.12/site-packages")
PEANO = SITE / "llvm-aie"
MLIR_AIE = SITE / "mlir_aie"
AIE_KERNELS = Path("/home/shiran/project/aie-toy/third_party/mlir-aie/aie_kernels")
WORK_ROOT = Path("/tmp/iron_npu1_bench")
OUT_JSON = Path(__file__).resolve().parent / "npu1_iron_vs_orbit_results.json"


def compile_kernel(m: int, k: int, n: int) -> Path:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    combined_obj = WORK_ROOT / f"mm_combined_{m}x{k}x{n}.o"
    if combined_obj.exists():
        return combined_obj
    mm_obj = WORK_ROOT / f"mm_{m}x{k}x{n}.o"
    zero_obj = WORK_ROOT / f"zero_{m}x{n}.o"

    common_flags = [
        str(PEANO / "bin" / "clang++"),
        "--target=aie2-none-unknown-elf",
        "-O2",
        "-std=c++20",
        "-D__AIEARCH__=20",
        "-DAIE_ARCH_AIE2=1",
        "-Wno-parentheses",
        "-Wno-attributes",
        "-Wno-macro-redefined",
        "-Wno-ignored-attributes",
        "-Wno-empty-body",
        f"-I{MLIR_AIE / 'include'}",
        f"-I{AIE_KERNELS}",
    ]
    subprocess.run(
        common_flags
        + [
            f"-DDIM_M={m}",
            f"-DDIM_K={k}",
            f"-DDIM_N={n}",
            "-Dbf16_f32_ONLY",
            "-DVECTORIZED_ONLY",
            "-c",
            str(AIE_KERNELS / "linalg" / "mm.cc"),
            "-o",
            str(mm_obj),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        common_flags
        + [
            "-DZERO_TYPE=float",
            f"-DTILE_SIZE={m * n}",
            "-c",
            str(AIE_KERNELS / "zero" / "zero.cc"),
            "-o",
            str(zero_obj),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [str(PEANO / "bin" / "ld.lld"), "-r", str(mm_obj), str(zero_obj), "-o", str(combined_obj)],
        check=True,
    )
    return combined_obj


def build_mlir(
    M: int,
    K: int,
    N: int,
    m: int,
    k: int,
    n: int,
    n_cols: int,
    obj_path: Path,
    b_packed: bool,
) -> str:
    n_rows = 4
    r, s, t = 4, 8, 4  # AIE2 bf16->f32 intrinsic micro-tile
    assert M % (m * n_rows) == 0
    assert K % k == 0
    assert N % (n * n_cols) == 0

    M_div_m = M // m
    K_div_k = K // k
    N_div_n = N // n
    M_blocks = M_div_m // n_rows
    N_blocks = N_div_n // n_cols
    m_block = m * n_rows
    n_block = n * n_cols
    n_tiles_per_core = M_blocks * N_blocks

    A_ty = np.ndarray[(M, K), np.dtype[bfloat16]]
    B_ty = np.ndarray[(K * N,), np.dtype[bfloat16]] if b_packed else np.ndarray[(K, N), np.dtype[bfloat16]]
    C_ty = np.ndarray[(M, N), np.dtype[np.float32]]

    A_l2_ty = np.ndarray[(m * k * n_rows,), np.dtype[bfloat16]]
    B_l2_ty = np.ndarray[(k * n * n_cols,), np.dtype[bfloat16]]
    C_l2_ty = np.ndarray[(m * n * n_rows,), np.dtype[np.float32]]

    A_l1_ty = np.ndarray[(m, k), np.dtype[bfloat16]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[bfloat16]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[np.float32]]

    A_to_l1_dims = [(m // r, r * k), (k // s, s), (r, k), (s, 1)]
    B_to_l1_dims = [(k // s, s * n), (n // t, t), (s, n), (t, 1)]
    C_from_l1_dims = [(m // r, r * n), (n // t, t), (r, n), (t, 1)]

    A_l2 = ObjectFifo(A_l2_ty, name="inA")
    B_l2 = ObjectFifo(B_l2_ty, name="inB")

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

    C_l2_fifos = [ObjectFifo(C_l2_ty, name=f"outC_{col}") for col in range(n_cols)]
    C_l1_fifos = [
        C_l2_fifos[col].prod().join(
            offsets=[row * m * n for row in range(n_rows)],
            obj_types=[C_l1_ty] * n_rows,
            names=[f"memC_{row}_{col}" for row in range(n_rows)],
            dims_from_stream=[C_from_l1_dims] * n_rows,
        )
        for col in range(n_cols)
    ]

    zero_kernel = Kernel("zero", str(obj_path), [C_l1_ty])
    mm_kernel = Kernel("matmul_bf16_f32", str(obj_path), [A_l1_ty, B_l1_ty, C_l1_ty])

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

    workers = []
    for col in range(n_cols):
        for row in range(n_rows):
            workers.append(
                Worker(
                    core_fn,
                    [A_l1_fifos[row].cons(), B_l1_fifos[col].cons(), C_l1_fifos[col][row].prod(), zero_kernel, mm_kernel],
                )
            )

    # ShimDMA MM2S hardware task queue depth is 4 on AIE2 (NPU1):
    # row-major B emits 1 BD per N_block, so it must chunk at nb_chunk=4.
    # ORBIT 5D-packed B emits 1 single contiguous BD across ALL N_blocks when stride fits 4 MiB,
    # otherwise chunks at nb_chunk=4 with contiguous 1D bursts.
    packed_single_bd = b_packed and (K * n_block <= 2097152) and (K_div_k <= 1023)
    nb_chunk = N_blocks if packed_single_bd else 4
    # For packed B, also ensure stride_0 = K * n_block <= 2^21 bf16 elements (4 MiB = 2^20 32-bit words).
    # If K * n_block > 2^21, split into per-nb_group chunks of contiguous 1D streams!
    rt = Runtime()
    with rt.sequence(A_ty, B_ty, C_ty) as (A, B, C):
        rt.start(*workers)
        for mb in range(M_blocks):
            for nb0 in range(0, N_blocks, nb_chunk):
                nb_cnt = min(nb_chunk, N_blocks - nb0)
                tg = rt.task_group()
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
                    # ORBIT 5D-packed B: contiguous 1D unit-stride stream!
                    # Each nb block is K * n_block contiguous bf16 elements.
                    # Factor into 4D with all sizes <= 1023 and strides <= 2^20 words.
                    if K * n_block <= 2097152 and K_div_k <= 1023:
                        b_tap = TensorAccessPattern(
                            tensor_dims=(K * N,),
                            offset=nb0 * K * n_block,
                            sizes=[nb_cnt, K_div_k, k * n_cols, n],
                            strides=[K * n_block, k * n_block, n, 1],
                        )
                        rt.fill(B_l2.prod(), B, tap=b_tap, task_group=tg)
                    else:
                        # Contiguous 1D burst per nb (respecting 4-deep ShimDMA queue)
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
                    rt.drain(C_l2_fifos[col].cons(), C, tap=c_tap, task_group=tg, wait=True)
                rt.finish_task_group(tg)

    prog = Program(NPU1(), rt)
    return str(prog.resolve_program(SequentialPlacer()))


def run_case(label: str, M: int, K: int, N: int, m: int, k: int, n: int, b_packed: bool, iters: int = 15):
    n_cols = 4
    tag = f"{label}_{M}x{K}x{N}_{m}x{k}x{n}"
    work_dir = WORK_ROOT / tag
    work_dir.mkdir(parents=True, exist_ok=True)

    obj_path = compile_kernel(m, k, n)
    try:
        mlir_str = build_mlir(M, K, N, m, k, n, n_cols, obj_path, b_packed=b_packed)
    except Exception as e:
        print(f"  [{tag}] MLIR GEN FAILED: {e}")
        return {"label": label, "M": M, "K": K, "N": N, "tile": [m, k, n], "b_packed": b_packed, "status": "mlir_fail", "error": str(e)}

    mlir_path = work_dir / "aie.mlir"
    mlir_path.write_text(mlir_str)
    xclbin_path = work_dir / "final.xclbin"
    insts_path = work_dir / "insts.bin"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{MLIR_AIE / 'python'}:/usr/lib/python3/dist-packages"
    env["PATH"] = f"/tmp/iron-venv/bin:{MLIR_AIE / 'bin'}:{PEANO / 'bin'}:{env.get('PATH', '')}"

    t0 = time.perf_counter()
    cmd = [
        str(MLIR_AIE / "bin" / "aiecc.py"),
        "--no-xchesscc",
        "--no-xbridge",
        f"--peano={PEANO}",
        "--aie-generate-npu-insts",
        "--aie-generate-xclbin",
        f"--xclbin-name={xclbin_path}",
        f"--npu-insts-name={insts_path}",
        str(mlir_path),
    ]
    res = subprocess.run(cmd, cwd=work_dir, env=env, capture_output=True, text=True)
    compile_s = time.perf_counter() - t0
    if res.returncode != 0:
        err_lines = [ln for ln in (res.stderr + "\n" + res.stdout).splitlines() if "error:" in ln.lower()]
        short_err = err_lines[0] if err_lines else (res.stderr[-200:] or res.stdout[-200:])
        print(f"  [{tag}] COMPILE REJECTED ({compile_s:.1f}s): {short_err}")
        return {
            "label": label, "M": M, "K": K, "N": N, "tile": [m, k, n], "b_packed": b_packed,
            "status": "compile_rejected", "compile_s": round(compile_s, 2), "error": short_err,
        }

    # Prepare host buffers & reference
    rng = np.random.default_rng(42)
    A_np = (rng.standard_normal((M, K)).astype(np.float32) * 0.05).astype(bfloat16)
    B_np = (rng.standard_normal((K, N)).astype(np.float32) * 0.05).astype(bfloat16)
    C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32)

    if b_packed:
        N_blocks = N // (n * n_cols)
        K_div_k = K // k
        B_host = B_np.reshape(K_div_k, k, N_blocks, n_cols, n).transpose(2, 0, 3, 1, 4).copy().reshape(-1)
    else:
        B_host = B_np

    insts_bytes = insts_path.read_bytes()
    n_insts = len(insts_bytes) // 4

    device = pyxrt.device(0)
    xclbin = pyxrt.xclbin(str(xclbin_path))
    device.register_xclbin(xclbin)
    context = pyxrt.hw_context(device, xclbin.get_uuid())
    kernel = pyxrt.kernel(context, "MLIR_AIE")

    bo_insts = pyxrt.bo(device, len(insts_bytes), pyxrt.bo.flags.cacheable, kernel.group_id(1))
    bo_a = pyxrt.bo(device, A_np.nbytes, pyxrt.bo.flags.host_only, kernel.group_id(3))
    bo_b = pyxrt.bo(device, B_host.nbytes, pyxrt.bo.flags.host_only, kernel.group_id(4))
    bo_c = pyxrt.bo(device, M * N * 4, pyxrt.bo.flags.host_only, kernel.group_id(5))

    bo_insts.write(insts_bytes, 0)
    bo_insts.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_a.write(A_np.view(np.uint8).tobytes(), 0)
    bo_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_b.write(B_host.view(np.uint8).tobytes(), 0)
    bo_b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    opcode = 3
    for _ in range(3):
        run = kernel(opcode, bo_insts, n_insts, bo_a, bo_b, bo_c)
        run.wait()

    times_ms = []
    for _ in range(iters):
        ts = time.perf_counter()
        run = kernel(opcode, bo_insts, n_insts, bo_a, bo_b, bo_c)
        run.wait()
        times_ms.append((time.perf_counter() - ts) * 1e3)

    bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_out = np.frombuffer(bo_c.read(M * N * 4, 0), dtype=np.float32).reshape(M, N)
    cos = float(np.dot(C_out.ravel(), C_ref.ravel()) / (np.linalg.norm(C_out) * np.linalg.norm(C_ref) + 1e-12))
    max_err = float(np.max(np.abs(C_out - C_ref)))
    med_ms = float(np.median(times_ms))
    min_ms = float(np.min(times_ms))
    tflops = (2.0 * M * K * N) / (med_ms * 1e-3) / 1e12

    print(f"  [{tag:42s}] {med_ms:7.3f} ms (min {min_ms:6.3f}) | {tflops:5.2f} TFLOPS | cos={cos:.6f}")
    return {
        "label": label, "M": M, "K": K, "N": N, "tile": [m, k, n], "b_packed": b_packed,
        "status": "ok", "compile_s": round(compile_s, 2),
        "med_ms": round(med_ms, 4), "min_ms": round(min_ms, 4),
        "tflops": round(tflops, 3), "cos": round(cos, 6), "max_err": float(f"{max_err:.3e}"),
    }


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

    all_results = []
    print("=" * 92)
    print("LIVE SAME-BOARD SILICON COMPARISON: AMD Official IRON vs ORBIT on RyzenAI-npu1 (4x4 AIE2)")
    print("=" * 92)

    for wname, M, K, N in workloads:
        print(f"\n>>> Workload: {wname}  ({M} x {K} x {N})")
        # 1. AMD official IRON default: m=32, k=32, n=32, row-major B
        r_iron = run_case("iron_default", M, K, N, 32, 32, 32, b_packed=False)
        # 2. IRON + ORBIT L1 tile only: m=64, k=32, n=64, row-major B
        r_tile = run_case("iron_tile64", M, K, N, 64, 32, 64, b_packed=False)
        # 3. ORBIT Full: m=64, k=32, n=64 + 5D-packed contiguous B
        r_orbit = run_case("orbit_full", M, K, N, 64, 32, 64, b_packed=True)

        spd_vs_iron = (
            round(r_iron["med_ms"] / r_orbit["med_ms"], 3)
            if r_iron["status"] == "ok" and r_orbit["status"] == "ok"
            else None
        )
        spd_vs_tile = (
            round(r_tile["med_ms"] / r_orbit["med_ms"], 3)
            if r_tile["status"] == "ok" and r_orbit["status"] == "ok"
            else None
        )
        if spd_vs_iron:
            print(f"    => ORBIT Speedup vs IRON Default: {spd_vs_iron:.2f}x  |  vs Tile-Only (5D Layout gain): {spd_vs_tile:.2f}x")
        all_results.append({
            "workload": wname, "shape": [M, K, N],
            "iron_default": r_iron, "iron_tile64": r_tile, "orbit_full": r_orbit,
            "speedup_vs_iron_default": spd_vs_iron, "speedup_vs_tile_only": spd_vs_tile,
        })

    OUT_JSON.write_text(json.dumps({"device": "RyzenAI-npu1 (4x4 AIE2, XRT 2.21.75)", "results": all_results}, indent=2))
    print(f"\nSaved live silicon results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
