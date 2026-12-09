"""Measure a complete device FFN entry; importing this module opens no device.

Each invocation binds one ELF, typed layout candidate and immutable case. Input
uploads, host packing, reference checks and full Y downloads are outside the
host:sequence start/wait interval. A fresh process owns repeated-run isolation.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import fcntl
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROLES = ["X", "Wgate", "Wup", "Wdown", "intermediate", "Y"]
CALLS = [{"design": "front", "argument_indices": [0, 1, 2, 4]},
         {"design": "down", "argument_indices": [4, 3, 5]}]


def _write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": _digest(path), "bytes": path.stat().st_size}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _raw_hash(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _positive(value, name):
    if type(value) is not int or not 0 < value < 1 << 63:
        raise ValueError(f"{name} must be a positive bounded integer")
    return value


def _abi(recipe):
    if recipe.get("roles") != ROLES or recipe.get("calls") != CALLS:
        raise ValueError("requires complete six-buffer front/down full-5op FFN ABI")
    shapes = recipe.get("arguments")
    if not isinstance(shapes, list) or len(shapes) != len(ROLES):
        raise ValueError("recipe arguments must cover all six FFN roles")
    for shape in shapes:
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError("FFN ABI arguments must be rank-two static shapes")
        for dimension in shape:
            _positive(dimension, "ABI dimension")
        if math.prod(shape) * 2 >= 1 << 63:
            raise ValueError("ABI buffer exceeds bounded byte address space")
    tokens, hidden = shapes[0]
    width = shapes[1][1]
    expected = [[tokens, hidden], [hidden, width], [hidden, width],
                [width, hidden], [tokens, width], [tokens, hidden]]
    if shapes != expected:
        raise ValueError("recipe shapes do not describe complete compatible FFN matrices")
    return shapes


def _load_case(case, shapes):
    case = Path(case).resolve(strict=True)
    manifest_path = case / "manifest.json"
    manifest_record = _record(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    descriptions = manifest.get("arrays")
    if not isinstance(descriptions, dict):
        raise ValueError("case manifest needs arrays")
    arrays, records = {}, {}
    for name, item in descriptions.items():
        if not isinstance(item, dict):
            raise ValueError("invalid array manifest record")
        path = (case / item["file"]).resolve(strict=True)
        if not path.is_relative_to(case):
            raise ValueError("case array escapes its manifest directory")
        record = _record(path)
        if record["sha256"] != item["file_sha256"]:
            raise ValueError(f"{name}: file hash mismatch")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if (list(value.shape) != item["shape"] or value.dtype.str != item["dtype"]
                or value.dtype.hasobject or not value.flags.c_contiguous):
            raise ValueError(f"{name}: shape/dtype/contiguity mismatch")
        if _raw_hash(value) != item["raw_sha256"]:
            raise ValueError(f"{name}: raw hash mismatch")
        arrays[name] = value
        records[name] = {**record, "shape": list(value.shape), "dtype": value.dtype.str,
                         "raw_sha256": item["raw_sha256"]}
    required = {**{role: (shapes[i], np.dtype("<u2"))
                   for i, role in enumerate(ROLES[:4])},
                "canonical_fp32_Y": (shapes[-1], np.dtype("<f4")),
                "staged_exact_bf16_Y": (shapes[-1], np.dtype("<u2"))}
    for name, (shape, dtype) in required.items():
        if name not in arrays or list(arrays[name].shape) != shape or arrays[name].dtype != dtype:
            raise ValueError(f"{name}: missing or incompatible case array")
    return arrays, {"manifest": manifest_record, "arrays": records}


def _pack(array, layout):
    if not isinstance(layout, dict) or set(layout) != {"kind", "axis_factors", "axis_order"}:
        raise ValueError("layout needs kind/axis_factors/axis_order")
    if layout["kind"] != "split-permutation":
        raise ValueError("only typed split-permutation weight layouts are supported")
    factors = layout["axis_factors"]
    if not isinstance(factors, list) or len(factors) != array.ndim:
        raise ValueError("layout factor rank mismatch")
    flattened = []
    for dimension, split in zip(array.shape, factors):
        if not isinstance(split, list) or not split:
            raise ValueError("layout axis needs nonempty factors")
        for factor in split:
            _positive(factor, "layout factor")
        if math.prod(split) != dimension:
            raise ValueError("layout factors do not preserve logical dimension")
        flattened.extend(split)
    order = layout["axis_order"]
    if (not isinstance(order, list) or any(type(axis) is not int for axis in order)
            or sorted(order) != list(range(len(flattened)))):
        raise ValueError("layout axis_order must be a complete permutation")
    view = array.reshape(flattened).transpose(order)
    if view.flags.c_contiguous and np.shares_memory(view, array):
        return array, 0
    start = time.perf_counter_ns()
    packed = view.copy(order="C")
    copy_ns = time.perf_counter_ns() - start
    return packed.reshape(array.shape), copy_ns


def _decode(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _errors(actual, reference):
    x, y = np.asarray(actual, np.float64), np.asarray(reference, np.float64)
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    if not finite:
        return {"finite": False, "pass": False, "relative_L2": None,
                "bad_elements": int(x.size), "max_abs": None}
    difference = x - y
    numerator = float(np.sum(difference * difference))
    denominator = float(np.sum(y * y))
    relative = math.sqrt(numerator / denominator) if denominator else (0.0 if numerator == 0 else None)
    bad = int(np.count_nonzero(np.abs(difference) > .05 + .05 * np.abs(y)))
    return {"finite": True, "pass": bad == 0 and relative is not None and relative <= .03,
            "relative_L2": relative, "bad_elements": bad,
            "max_abs": float(np.max(np.abs(difference)))}


def _runtime():
    if "/usr/lib/python3/dist-packages" not in sys.path:
        sys.path.append("/usr/lib/python3/dist-packages")
    return importlib.import_module("pyxrt")


def measure(elf: Path, recipe: dict, candidate: dict, case: Path, out: Path,
            warmup=3, calls=20, expected: Path | None = None) -> dict:
    """Return actual complete-entry timing and full-output correctness evidence.

    Math failures return pass=false with retained captures. Setup/runtime errors
    retain failure evidence and raise. No previous audit or ELF allowlist is used.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    phase, captures, durations = "preflight", [], []
    result = {"schema": "orbit.ffn-layout-measurement.v1", "pass": False,
              "median_ms": None, "packing_copy_ms": None, "output_path": None,
              "warmup": warmup, "calls": calls, "priming_calls": 1,
              "captures": captures,
              "boundary": "one complete host:sequence run.start+wait; uploads, packing, output downloads and checks excluded",
              "host_intermediate_computation": False}
    bos, runtime, lock = None, None, None
    run = kernel = context = executable = device = None
    original_affinity = None
    shapes = None
    try:
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        _positive(calls, "calls")
        shapes = _abi(recipe)
        bindings = {"elf": _record(elf), "recipe_sha256": _json_hash(recipe),
                    "candidate_sha256": _json_hash(candidate), "runner": _record(__file__)}
        arrays, case_bindings = _load_case(case, shapes)
        bindings["case"] = case_bindings
        expected_bits = None
        if expected is not None:
            bindings["expected"] = _record(expected)
            expected_bits = np.load(expected, mmap_mode="r", allow_pickle=False)
            if list(expected_bits.shape) != shapes[-1] or expected_bits.dtype != np.dtype("<u2"):
                raise ValueError("expected must contain the full BF16 uint16 Y array")
            if not expected_bits.flags.c_contiguous:
                raise ValueError("expected array must be C contiguous")
            bindings["expected"]["raw_sha256"] = _raw_hash(expected_bits)
        if not isinstance(candidate, dict) or not isinstance(candidate.get("weights"), list):
            raise ValueError("candidate needs typed weights")
        packed_inputs, packing = {}, []
        for weight in candidate["weights"]:
            index = weight.get("argument_index")
            if type(index) is not int or index not in (1, 2, 3) or index in packed_inputs:
                raise ValueError("candidate weight argument_index must uniquely identify an ABI weight")
            packed, copy_ns = _pack(arrays[ROLES[index]], weight["layout"])
            packed_inputs[index] = packed
            packing.append({"argument_index": index, "role": ROLES[index],
                            "layout": weight["layout"], "copy_ns": copy_ns,
                            "bytes": packed.nbytes, "raw_sha256": _raw_hash(packed)})
        packing_ns = sum(row["copy_ns"] for row in packing)
        result["packing_copy_ms"] = packing_ns / 1e6
        result["packing"] = packing
        result["sources"] = bindings
        _write(out / "recipe.json", recipe)
        _write(out / "candidate.json", candidate)
        _write(out / "provenance.json", bindings)
        _write(out / "packing.json", {"copy_only_ns": packing_ns, "records": packing,
                                     "excluded_from_steady_timing": True})
        references = {"canonical_fp32": arrays["canonical_fp32_Y"],
                      "staged_exact_bf16": _decode(arrays["staged_exact_bf16_Y"])}
        first_bits = None

        def capture(label):
            nonlocal first_bits
            bos[-1].sync(runtime.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            bits = np.frombuffer(bos[-1].map(), np.dtype("<u2"),
                                 count=math.prod(shapes[-1])).reshape(shapes[-1]).copy()
            path = out / f"{label}-Y-bf16.npy"
            # Persist the complete output before any correctness gate can fail.
            np.save(path, bits, allow_pickle=False)
            result["output_path"] = str(path.resolve())
            saved = np.load(path, mmap_mode="r", allow_pickle=False)
            if saved.dtype != bits.dtype or not np.array_equal(saved, bits):
                raise IOError("full Y capture readback mismatch")
            decoded = _decode(bits)
            metrics = {name: _errors(decoded, ref) for name, ref in references.items()}
            exact = bool(np.array_equal(bits, expected_bits)) if expected_bits is not None else None
            stable = first_bits is None or bool(np.array_equal(bits, first_bits))
            if first_bits is None:
                first_bits = bits
            passed = all(row["pass"] for row in metrics.values()) and stable and exact is not False
            row = {"phase": label, "file": _record(path), "raw_sha256": _raw_hash(bits),
                   "shape": list(bits.shape), "dtype": bits.dtype.str, "raw_bytes": bits.nbytes,
                   "references": metrics, "bitexact_to_expected": exact,
                   "bitexact_to_first_capture": stable, "pass": passed}
            captures.append(row)
            _write(out / f"{label}-capture.json", row)
            return passed

        def submit():
            start = time.perf_counter_ns()
            run.start()
            state = run.wait(10000)
            elapsed = time.perf_counter_ns() - start
            if state != runtime.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                raise RuntimeError(f"complete FFN entry did not complete: {state}")
            return elapsed

        def finalize():
            np.save(out / "durations-ns.npy", np.asarray(durations, np.int64), allow_pickle=False)
            result["timing_ns"] = list(durations)
            result["timing_file"] = _record(out / "durations-ns.npy")
            result["timed_calls_completed"] = len(durations)
            result["median_ms"] = float(np.median(durations)) / 1e6 if durations else None
            result["correctness"] = {"pass": bool(captures) and all(row["pass"] for row in captures),
                                     "math_oracles": list(references),
                                     "expected_required": expected_bits is not None,
                                     "full_Y_captures": len(captures)}
            result["pass"] = result["correctness"]["pass"] and len(durations) == calls
            result["cost"] = {"median_ms": result["median_ms"],
                              "packing_copy_ms": result["packing_copy_ms"]}
            _write(out / "summary.json", result)
            return result

        # The shared lock covers all hardware use, including context creation.
        lock = open("/tmp/npu.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        original_affinity = os.sched_getaffinity(0)
        cpu = min(original_affinity)
        os.sched_setaffinity(0, {cpu})
        result["cpu_affinity"] = {"allowed_before": sorted(original_affinity), "pinned": cpu}
        phase = "context_and_upload"
        runtime = _runtime()
        device = runtime.device(0)
        executable = runtime.elf(str(Path(elf).resolve()))
        context = runtime.hw_context(device, executable)
        kernel = runtime.ext.kernel(context, "host:sequence")
        bos = [runtime.ext.bo(device, math.prod(shape) * 2) for shape in shapes]
        run = runtime.run(kernel)
        for index, bo in enumerate(bos):
            run.set_arg(index, bo)
        upload_start = time.perf_counter_ns()
        for index, role in enumerate(ROLES[:4]):
            destination = np.frombuffer(bos[index].map(), np.dtype("<u2"),
                                        count=math.prod(shapes[index])).reshape(shapes[index])
            np.copyto(destination, packed_inputs.get(index, arrays[role]))
            bos[index].sync(runtime.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        result["input_weight_upload_ns_excluded"] = time.perf_counter_ns() - upload_start
        phase = "priming"
        submit()
        if not capture("before-warmup"):
            return finalize()
        phase = "warmup"
        for _ in range(warmup):
            submit()
        if not capture("after-warmup") or not capture("before-timing"):
            return finalize()
        phase = "timing"
        for _ in range(calls):
            durations.append(submit())
        phase = "after-timing"
        capture("after-timing")
        # Recheck immutable file identities after all actual executions.
        if _record(elf) != bindings["elf"] or _record(__file__) != bindings["runner"]:
            raise RuntimeError("artifact or measurement runner changed during measurement")
        if _record(Path(case) / "manifest.json") != bindings["case"]["manifest"]:
            raise RuntimeError("case manifest changed during measurement")
        for item in bindings["case"]["arrays"].values():
            if _record(item["path"]) != {key: item[key] for key in ("path", "sha256", "bytes")}:
                raise RuntimeError("case array changed during measurement")
        if expected is not None and _record(expected)["sha256"] != bindings["expected"]["sha256"]:
            raise RuntimeError("expected output changed during measurement")
        result["post_identities_verified"] = True
        return finalize()
    except BaseException as exc:
        # A runtime failure can still leave a useful full output. Keep it even
        # when the normal capture/check path cannot complete.
        if bos is not None and runtime is not None and shapes is not None:
            try:
                bos[-1].sync(runtime.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                bits = np.frombuffer(bos[-1].map(), np.dtype("<u2"),
                                     count=math.prod(shapes[-1])).reshape(shapes[-1]).copy()
                np.save(out / "failure-Y-bf16.npy", bits, allow_pickle=False)
            except BaseException:
                pass
        np.save(out / "durations-ns.npy", np.asarray(durations, np.int64), allow_pickle=False)
        _write(out / "failure.json", {"phase": phase, "exception": type(exc).__name__,
                                      "message": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        # Retain lock ownership through failure capture and runtime teardown.
        destination = bo = None
        run = kernel = None
        bos = None
        context = executable = device = None
        try:
            if original_affinity is not None:
                os.sched_setaffinity(0, original_affinity)
        finally:
            if lock is not None:
                try:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                finally:
                    lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--expected", type=Path)
    args = parser.parse_args()
    try:
        result = measure(args.elf, json.loads(args.recipe.read_text()),
                         json.loads(args.candidate.read_text()), args.case,
                         args.out, args.warmup, args.calls, args.expected)
    except Exception as exc:
        print(f"FFN measurement failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
