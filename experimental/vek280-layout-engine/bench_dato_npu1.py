#!/usr/bin/env python3
"""Live same-board silicon benchmark of Cornell Dato/Allo on AMD RyzenAI-npu1 (/dev/accel/accel0).

Uses Dato/Allo's official `allo.library.aie.modules.gemm.GEMM` + `df.build(target="aie",
device_type="npu1_4col", mapping_primitives=mp)` with `ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH=1`,
then executes the resulting `build/final.xclbin` + `insts.txt` on live RyzenAI-npu1 via the
exact same `pyxrt` harness used for AMD IRON and ORBIT.
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16 as np_bf16
import pyxrt

from allo.ir.types import bfloat16
import allo.dataflow as df
from allo.library.aie.modules.gemm import GEMM

OUT_JSON = Path(__file__).resolve().parent / "npu1_dato_results.json"
WORK_ROOT = Path("/tmp/dato_npu1_bench")


def load_insts_txt(path: Path) -> bytes:
    words = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s:
            words.append(int(s, 16))
    return np.array(words, dtype=np.uint32).tobytes()


def run_dato_case(wname: str, M: int, K: int, N: int, m: int = 64, k: int = 64, n: int = 64, iters: int = 15):
    prj = WORK_ROOT / f"dato_{wname}_{M}x{K}x{N}_{m}x{k}x{n}.prj"
    if prj.exists():
        shutil.rmtree(prj)
    prj.parent.mkdir(parents=True, exist_ok=True)

    os.environ["ENABLE_AGGRESSIVE_PORT_UTILIZATION_PATCH"] = "1"
    t0 = time.perf_counter()
    build_err = None
    try:
        top, mp = GEMM(M, N, K, M // m, N // n, K // k, bfloat16, bfloat16)
        df.build(
            top,
            project=str(prj),
            target="aie",
            device_type="npu1_4col",
            mapping_primitives=mp,
            profile=False,
        )
    except Exception as e:
        build_err = str(e)

    compile_s = time.perf_counter() - t0
    xclbin_path = prj / "build" / "final.xclbin"
    insts_path = prj / "insts.txt"

    if not (xclbin_path.exists() and insts_path.exists()):
        print(f"  [dato {wname:20s} {M}x{K}x{N}] COMPILE REJECTED ({compile_s:.1f}s): {build_err}")
        return {
            "workload": wname, "shape": [M, K, N], "tile": [m, k, n],
            "status": "compile_rejected", "compile_s": round(compile_s, 2),
            "error": build_err or "missing xclbin/insts",
        }

    # Execute Dato's generated xclbin + insts on live RyzenAI-npu1 via identical pyxrt harness
    rng = np.random.default_rng(42)
    A_np = (rng.standard_normal((M, K)).astype(np.float32) * 0.05).astype(np_bf16)
    B_np = (rng.standard_normal((K, N)).astype(np.float32) * 0.05).astype(np_bf16)
    C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32)

    insts_bytes = insts_path.read_bytes()
    n_insts = len(insts_bytes) // 4

    device = pyxrt.device(0)
    xclbin = pyxrt.xclbin(str(xclbin_path))
    device.register_xclbin(xclbin)
    context = pyxrt.hw_context(device, xclbin.get_uuid())
    kernel = pyxrt.kernel(context, "MLIR_AIE")

    bo_insts = pyxrt.bo(device, len(insts_bytes), pyxrt.bo.flags.cacheable, kernel.group_id(1))
    bo_a = pyxrt.bo(device, A_np.nbytes, pyxrt.bo.flags.host_only, kernel.group_id(3))
    bo_b = pyxrt.bo(device, B_np.nbytes, pyxrt.bo.flags.host_only, kernel.group_id(4))
    bo_c = pyxrt.bo(device, M * N * 2, pyxrt.bo.flags.host_only, kernel.group_id(5))

    bo_insts.write(insts_bytes, 0)
    bo_insts.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_a.write(A_np.view(np.uint8).tobytes(), 0)
    bo_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_b.write(B_np.view(np.uint8).tobytes(), 0)
    bo_b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    opcode = 3
    try:
        for _ in range(3):
            run = kernel(opcode, bo_insts, n_insts, bo_a, bo_b, bo_c)
            run.wait()
        times_ms = []
        for _ in range(iters):
            ts = time.perf_counter()
            run = kernel(opcode, bo_insts, n_insts, bo_a, bo_b, bo_c)
            run.wait()
            times_ms.append((time.perf_counter() - ts) * 1e3)
    except Exception as e:
        print(f"  [dato {wname:20s} {M}x{K}x{N}] RUNTIME ERROR: {e}")
        return {
            "workload": wname, "shape": [M, K, N], "tile": [m, k, n],
            "status": "runtime_error", "compile_s": round(compile_s, 2), "error": str(e),
        }

    bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_out = np.frombuffer(bo_c.read(M * N * 2, 0), dtype=np_bf16).reshape(M, N).astype(np.float32)
    cos = float(np.dot(C_out.ravel(), C_ref.ravel()) / (np.linalg.norm(C_out) * np.linalg.norm(C_ref) + 1e-12))
    med_ms = float(np.median(times_ms))
    min_ms = float(np.min(times_ms))
    tflops = (2.0 * M * K * N) / (med_ms * 1e-3) / 1e12

    print(f"  [dato {wname:20s} {M}x{K}x{N}] {med_ms:7.3f} ms (min {min_ms:6.3f}) | {tflops:5.2f} TFLOPS | cos={cos:.6f}")
    return {
        "workload": wname, "shape": [M, K, N], "tile": [m, k, n],
        "status": "ok", "compile_s": round(compile_s, 2),
        "med_ms": round(med_ms, 4), "min_ms": round(min_ms, 4),
        "tflops": round(tflops, 3), "cos": round(cos, 6),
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
    print("=" * 92)
    print("LIVE SAME-BOARD SILICON BENCHMARK: Cornell Dato/Allo on RyzenAI-npu1 (4x4 AIE2)")
    print("=" * 92)
    results = []
    for wname, M, K, N in workloads:
        # Dato official gemm.py uses m=64, k=64, n=64 (bf16->bf16)
        r = run_dato_case(wname, M, K, N, 64, 64, 64)
        results.append(r)

    OUT_JSON.write_text(json.dumps({"device": "RyzenAI-npu1 (4x4 AIE2, XRT 2.21.75)", "results": results}, indent=2))
    print(f"\nSaved Dato live silicon results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
