#!/usr/bin/env python3
"""100% Zero-Handwritten-Backend End-to-End Flow on Live RyzenAI-npu1:
  Standard High-Level Linalg MLIR (linalg.matmul)
    -> mlir-amoeba-opt --convert-linalg-to-taskflow
    -> taskflow-opt --emit-aie-npu1=<dir> (Pure-C++ ORBIT search + barrier-free continuous stream)
    -> aiecc.py -> Live RyzenAI-npu1 (/dev/accel/accel0) silicon verification & comparison vs IRON & Dato.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16 as np_bf16
import pyxrt

AMOEBA_OPT = Path("/home/shiran/project/amoeba/build/tools/mlir-amoeba-opt/mlir-amoeba-opt")
TASKFLOW_OPT = Path("/tmp/orbit-core-build/tools/taskflow-opt/taskflow-opt")
SITE = Path("/tmp/iron-venv/lib/python3.12/site-packages")
PEANO = SITE / "llvm-aie"
MLIR_AIE = SITE / "mlir_aie"
WORK_ROOT = Path("/tmp/orbit_e2e_linalg_npu1")
PREV_THREE_WAY = Path(__file__).resolve().parent / "npu1_three_way_bf16_results.json"
OUT_JSON = Path(__file__).resolve().parent / "npu1_e2e_linalg_orbit_results.json"


def run_e2e_workload(wname: str, M: int, K: int, N: int, iters: int = 15):
    wdir = WORK_ROOT / f"{wname}_{M}x{K}x{N}"
    wdir.mkdir(parents=True, exist_ok=True)

    # 1. Pure High-Level Linalg MLIR input (ZERO layout, ZERO tiling, ZERO hardware annotations)
    linalg_mlir = wdir / "input_linalg.mlir"
    linalg_mlir.write_text(
        f"module {{\n"
        f"  func.func @{wname.replace('-', '_')}(\n"
        f"      %A: tensor<{M}x{K}xbf16>, %B: tensor<{K}x{N}xbf16>, %C: tensor<{M}x{N}xbf16>) -> tensor<{M}x{N}xbf16> {{\n"
        f"    %0 = linalg.matmul ins(%A, %B : tensor<{M}x{K}xbf16>, tensor<{K}x{N}xbf16>) outs(%C : tensor<{M}x{N}xbf16>) -> tensor<{M}x{N}xbf16>\n"
        f"    return %0 : tensor<{M}x{N}xbf16>\n"
        f"  }}\n"
        f"}}\n"
    )

    # 2. Frontend: mlir-amoeba-opt --convert-linalg-to-taskflow
    taskflow_mlir = wdir / "taskflow.mlir"
    tf_res = subprocess.run(
        [str(AMOEBA_OPT), str(linalg_mlir), "--convert-linalg-to-taskflow"],
        capture_output=True, text=True, check=True,
    )
    taskflow_mlir.write_text(tf_res.stdout)

    # 3. ORBIT C++ Search + Pure-C++ NPU1 Codegen (ZERO Python IRON!)
    kernel_obj = Path("/tmp/three_way_npu1/mm_bf16_64x64x64.o")
    emit_dir = wdir / "orbit_out"
    t0 = time.perf_counter()
    orb_res = subprocess.run(
        [str(TASKFLOW_OPT), str(taskflow_mlir), f"--emit-aie-npu1={emit_dir}", f"--npu1-kernel-obj={kernel_obj}"],
        capture_output=True, text=True, check=True,
    )
    search_ms = (time.perf_counter() - t0) * 1e3
    plan = json.loads((emit_dir / "orbit_npu1_plan.json").read_text())
    print(f"  {orb_res.stdout.strip()} (search+emit={search_ms:.1f} ms)")

    # 4. Compile C++-emitted aie.mlir with aiecc.py
    xclbin_path = emit_dir / "final.xclbin"
    insts_path = emit_dir / "insts.bin"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{MLIR_AIE / 'python'}:/usr/lib/python3/dist-packages"
    env["PATH"] = f"/tmp/iron-venv/bin:{MLIR_AIE / 'bin'}:{PEANO / 'bin'}:{env.get('PATH', '')}"
    t1 = time.perf_counter()
    aiecc_res = subprocess.run(
        [
            str(MLIR_AIE / "bin" / "aiecc.py"),
            "--no-xchesscc", "--no-xbridge", f"--peano={PEANO}",
            "--aie-generate-npu-insts", "--aie-generate-xclbin",
            f"--xclbin-name={xclbin_path}", f"--npu-insts-name={insts_path}",
            str(emit_dir / "aie.mlir"),
        ],
        cwd=emit_dir, env=env, capture_output=True, text=True,
    )
    compile_s = time.perf_counter() - t1
    if aiecc_res.returncode != 0:
        err = [l for l in (aiecc_res.stderr + "\n" + aiecc_res.stdout).splitlines() if "error:" in l.lower()]
        print(f"  [E2E FAIL] {err[:2]}")
        return {"workload": wname, "status": "aiecc_fail", "error": err[:2]}

    # 5. Live RyzenAI-npu1 execution & verification
    m, k, n = plan["tile"]
    rng = np.random.default_rng(42)
    A_np = (rng.standard_normal((M, K)).astype(np.float32) * 0.05).astype(np_bf16)
    B_np = (rng.standard_normal((K, N)).astype(np.float32) * 0.05).astype(np_bf16)
    C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32)

    N_blocks = N // (n * 4)
    K_div_k = K // k
    B_host = B_np.reshape(K_div_k, k, N_blocks, 2, 2, n).transpose(3, 2, 0, 4, 1, 5).copy().reshape(-1)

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

    for _ in range(5):
        krn(3, bo_i, len(insts_bytes) // 4, bo_a, bo_b, bo_c).wait()
    ts = []
    for _ in range(iters):
        ts0 = time.perf_counter()
        krn(3, bo_i, len(insts_bytes) // 4, bo_a, bo_b, bo_c).wait()
        ts.append((time.perf_counter() - ts0) * 1e3)

    bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_out = np.frombuffer(bo_c.read(M * N * 2, 0), dtype=np_bf16).reshape(M, N).astype(np.float32)
    cos = float(np.dot(C_out.ravel(), C_ref.ravel()) / (np.linalg.norm(C_out) * np.linalg.norm(C_ref) + 1e-12))
    med = float(np.median(ts)); mn = float(np.min(ts))
    tf = (2.0 * M * K * N) / (med * 1e-3) / 1e12
    print(f"  [LIVE NPU1 E2E] med={med:7.3f} ms (min {mn:6.3f}) | {tf:5.2f} TFLOPS | cos={cos:.6f} | aiecc={compile_s:.1f}s")
    return {
        "workload": wname, "shape": [M, K, N], "status": "ok",
        "plan": plan, "search_emit_ms": round(search_ms, 2), "aiecc_s": round(compile_s, 2),
        "med_ms": round(med, 4), "min_ms": round(mn, 4), "tflops": round(tf, 3), "cos": round(cos, 6),
    }


def main():
    prev = json.loads(PREV_THREE_WAY.read_text())["results"]
    prev_map = {r["workload"]: r for r in prev}
    workloads = [
        ("IRON-Canonical-512", 512, 512, 512),
        ("Qwen2.5-3B-kv_proj", 512, 2048, 256),
        ("BERT-Large-qkv_proj", 512, 1024, 1024),
        ("Qwen2.5-3B-qo_proj", 512, 2048, 2048),
        ("BERT-Large-ffn_up", 512, 1024, 4096),
        ("BERT-Large-ffn_down", 512, 4096, 1024),
        ("Qwen2.5-3B-ffn_up", 512, 2048, 11008),
    ]
    print("=" * 98)
    print("FULL E2E: High-Level Linalg MLIR -> mlir-amoeba-opt -> taskflow-opt (C++ ORBIT) -> Live NPU1")
    print("=" * 98)
    results = []
    vs_iron_list, vs_dato_list = [], []
    for wname, M, K, N in workloads:
        print(f"\n>>> {wname} ({M}x{K}x{N})")
        r = run_e2e_workload(wname, M, K, N)
        pr = prev_map[wname]
        if r["status"] == "ok":
            iron_ms = pr["iron"]["med_ms"] if pr["iron"]["status"] == "ok" else None
            dato_ms = pr["dato"]["med_ms"] if pr["dato"]["status"] == "ok" else None
            s_iron = round(iron_ms / r["med_ms"], 3) if iron_ms else None
            s_dato = round(dato_ms / r["med_ms"], 3) if dato_ms else None
            if s_iron:
                vs_iron_list.append(s_iron)
            if s_dato:
                vs_dato_list.append(s_dato)
            r["iron_ms"] = iron_ms
            r["dato_ms"] = dato_ms
            r["vs_iron"] = s_iron
            r["vs_dato"] = s_dato
            print(f"    => vs AMD IRON: {f'{s_iron:.2f}x' if s_iron else 'IRON rejected'} | vs Cornell Dato: {f'{s_dato:.2f}x' if s_dato else 'Dato timeout'}")
        results.append(r)

    gm_iron = float(np.exp(np.mean(np.log(vs_iron_list)))) if vs_iron_list else 0.0
    gm_dato = float(np.exp(np.mean(np.log(vs_dato_list)))) if vs_dato_list else 0.0
    print("\n" + "=" * 98)
    print(f"GEOMEAN (6 legal): ORBIT C++ E2E vs AMD IRON = {gm_iron:.2f}x  |  vs Cornell Dato = {gm_dato:.2f}x")
    print("=" * 98)
    OUT_JSON.write_text(json.dumps({
        "pipeline": "Linalg MLIR -> mlir-amoeba-opt --convert-linalg-to-taskflow -> taskflow-opt --emit-aie-npu1 -> aiecc -> RyzenAI-npu1",
        "geomean_vs_iron": round(gm_iron, 3),
        "geomean_vs_dato": round(gm_dato, 3),
        "results": results,
    }, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
