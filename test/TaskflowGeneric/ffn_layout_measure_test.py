"""CPU-only evaluator contract; fake pyxrt never imports or opens a device."""
import builtins
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("ffn_measure", ROOT / "experimental/ffn-layout-search/measure.py")
measure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeXRT:
    def __init__(self, shapes, fail_call=None, output_bits=0x3f80):
        self.shapes, self.fail_call, self.output_bits = shapes, fail_call, output_bits
        self.bos, self.events = [], []
        self.calls = 0
        self.xclBOSyncDirection = types.SimpleNamespace(
            XCL_BO_SYNC_BO_TO_DEVICE="to", XCL_BO_SYNC_BO_FROM_DEVICE="from")
        self.ert_cmd_state = types.SimpleNamespace(ERT_CMD_STATE_COMPLETED="complete")
        self.ext = types.SimpleNamespace(bo=self.bo, kernel=self.kernel)

    def device(self, index):
        self.events.append(("device", index))
        return object()

    def elf(self, path):
        self.events.append(("elf", path))
        return object()

    def hw_context(self, device, elf):
        return object()

    def kernel(self, context, name):
        if name != "host:sequence":
            raise AssertionError("must use complete host entry")
        return object()

    def bo(self, device, size):
        runtime, index = self, len(self.bos)
        class BO:
            def __init__(self):
                self.memory = bytearray(size)
            def map(self):
                return self.memory
            def sync(self, direction):
                runtime.events.append(("sync", index, direction))
        value = BO()
        self.bos.append(value)
        return value

    def run(self, kernel):
        runtime = self
        class Run:
            def set_arg(self, index, bo):
                if bo is not runtime.bos[index]:
                    raise AssertionError("ABI binding mismatch")
                runtime.events.append(("arg", index))
            def start(self):
                runtime.calls += 1
                runtime.events.append(("start", runtime.calls))
                output = np.frombuffer(runtime.bos[-1].memory, dtype="<u2")
                output[:] = runtime.output_bits
            def wait(self, timeout):
                runtime.events.append(("wait", timeout))
                return "failed" if runtime.calls == runtime.fail_call else "complete"
        return Run()


class MeasurementContract(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.case = self.root / "case"
        self.case.mkdir()
        self.shapes = [[2, 4], [4, 6], [4, 6], [6, 4], [2, 6], [2, 4]]
        self.recipe = {"roles": measure.ROLES, "arguments": self.shapes, "calls": measure.CALLS}
        self.candidate = {"id": "new-artifact", "source_identity": "new-source",
                          "weights": [{"argument_index": index,
                            "layout": {"kind": "split-permutation", "axis_factors": [[2, 2], [2, 3]],
                                       "axis_order": [2, 0, 3, 1]}, "walks": []} for index in (1, 2)]}
        self.arrays = {role: np.arange(np.prod(self.shapes[i]), dtype="<u2").reshape(self.shapes[i])
                       for i, role in enumerate(measure.ROLES[:4])}
        self.arrays["canonical_fp32_Y"] = np.ones(self.shapes[-1], dtype="<f4")
        self.arrays["staged_exact_bf16_Y"] = np.full(self.shapes[-1], 0x3f80, dtype="<u2")
        manifest = {"arrays": {}}
        for name, array in self.arrays.items():
            path = self.case / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            manifest["arrays"][name] = {"file": path.name, "file_sha256": digest(path),
                "raw_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                "shape": list(array.shape), "dtype": array.dtype.str}
        self.manifest = manifest
        self.save_manifest()
        self.elf = self.root / "entirely-new.elf"
        self.elf.write_bytes(b"a new artifact that is not in any historical allowlist")
        self.expected = self.root / "expected.npy"
        np.save(self.expected, self.arrays["staged_exact_bf16_Y"], allow_pickle=False)

    def tearDown(self):
        self.temporary.cleanup()

    def save_manifest(self):
        (self.case / "manifest.json").write_text(json.dumps(self.manifest))

    def invoke(self, runtime=None, expected=True, candidate=None):
        runtime = runtime or FakeXRT(self.shapes)
        affinity, locks = [], []
        clock = itertools.count(0, 1_000_000)
        with mock.patch.object(measure, "_runtime", return_value=runtime) as load, \
             mock.patch.object(measure.os, "sched_getaffinity", return_value={2, 4}), \
             mock.patch.object(measure.os, "sched_setaffinity", side_effect=lambda pid, cpus: affinity.append(set(cpus))), \
             mock.patch.object(measure.fcntl, "flock", side_effect=lambda fd, op: locks.append(op)), \
             mock.patch.object(measure, "open", side_effect=lambda path, mode: builtins.open(self.root / "mock-npu.lock", mode), create=True), \
             mock.patch.object(measure.time, "perf_counter_ns", side_effect=lambda: next(clock)):
            result = measure.measure(self.elf, self.recipe, candidate or self.candidate,
                                     self.case, self.root / "out", warmup=2, calls=3,
                                     expected=self.expected if expected else None)
        return result, runtime, affinity, locks, load.call_count

    def test_new_elf_complete_entry_packing_timing_and_full_captures(self):
        result, runtime, affinity, locks, loads = self.invoke()
        self.assertTrue(result["pass"])
        self.assertEqual(runtime.calls, 1 + 2 + 3)
        self.assertEqual(loads, 1)
        self.assertEqual(result["median_ms"], 1.0)
        self.assertEqual(result["packing_copy_ms"], 2.0)
        self.assertEqual(result["timing_ns"], [1_000_000] * 3)
        self.assertEqual(affinity, [{2}, {2, 4}])
        self.assertEqual(locks, [measure.fcntl.LOCK_EX, measure.fcntl.LOCK_UN])
        self.assertEqual([row["phase"] for row in result["captures"]],
            ["before-warmup", "after-warmup", "before-timing", "after-timing"])
        for capture in result["captures"]:
            self.assertTrue(capture["bitexact_to_expected"])
            self.assertTrue(np.array_equal(np.load(capture["file"]["path"]),
                                          self.arrays["staged_exact_bf16_Y"]))
        self.assertEqual(Path(result["output_path"]).name, "after-timing-Y-bf16.npy")
        self.assertEqual(result["sources"]["elf"]["sha256"], digest(self.elf))
        for i in (1, 2):
            actual = np.frombuffer(runtime.bos[i].memory, dtype="<u2")
            packed = self.arrays[measure.ROLES[i]].reshape(2, 2, 2, 3).transpose(2, 0, 3, 1).copy()
            np.testing.assert_array_equal(actual, packed.reshape(-1))
        first_start = runtime.events.index(("start", 1))
        uploads = [event for event in runtime.events if event[0] == "sync" and event[2] == "to"]
        self.assertEqual(uploads, [("sync", i, "to") for i in range(4)])
        self.assertTrue(all(runtime.events.index(event) < first_start for event in uploads))
        self.assertEqual(len([event for event in runtime.events if event[0] == "wait"]), 6)

    def test_identity_and_unit_dimension_equivalence_have_zero_packing_cost(self):
        array = np.arange(24, dtype="<u2").reshape(4, 6)
        layouts = [
            {"kind": "split-permutation", "axis_factors": [[2, 2], [2, 3]], "axis_order": [0, 1, 2, 3]},
            {"kind": "split-permutation", "axis_factors": [[1, 4], [1, 6]], "axis_order": [2, 1, 0, 3]}]
        with mock.patch.object(measure.time, "perf_counter_ns") as clock:
            for layout in layouts:
                packed, elapsed = measure._pack(array, layout)
                self.assertIs(packed, array)
                self.assertEqual(elapsed, 0)
                np.testing.assert_array_equal(packed, array)
            clock.assert_not_called()

    def test_hash_tampering_rejected_before_device_import(self):
        self.manifest["arrays"]["X"]["raw_sha256"] = "0" * 64
        self.save_manifest()
        with mock.patch.object(measure, "_runtime") as runtime:
            with self.assertRaisesRegex(ValueError, "raw hash mismatch"):
                measure.measure(self.elf, self.recipe, self.candidate, self.case, self.root / "out")
            runtime.assert_not_called()
        self.assertTrue((self.root / "out/failure.json").exists())

    def test_layout_malformed_permutation_and_factor_bounds(self):
        for factors, order in [([[2, 3], [2, 3]], [0, 1, 2, 3]),
                               ([[2, 2], [2, 3]], [0, 1, 1, 3]),
                               ([[True, 4], [2, 3]], [0, 1, 2, 3])]:
            with self.assertRaises(ValueError):
                measure._pack(self.arrays["Wgate"], {"kind": "split-permutation",
                    "axis_factors": factors, "axis_order": order})

    def test_expected_requires_full_bitexact_even_when_math_passes(self):
        result, runtime, _, _, _ = self.invoke(FakeXRT(self.shapes, output_bits=0x3f81))
        self.assertFalse(result["pass"])
        self.assertTrue(all(row["pass"] for row in result["captures"][0]["references"].values()))
        self.assertFalse(result["captures"][0]["bitexact_to_expected"])
        self.assertEqual(runtime.calls, 1)
        self.assertTrue(Path(result["output_path"]).exists())

    def test_math_and_finite_failures_retain_actual_output(self):
        for bits in (0x4000, 0x7fc0):
            self.root.joinpath("out").exists() and __import__("shutil").rmtree(self.root / "out")
            result, _, _, _, _ = self.invoke(FakeXRT(self.shapes, output_bits=bits), expected=False)
            self.assertFalse(result["pass"])
            self.assertTrue(Path(result["output_path"]).exists())
            self.assertEqual(int(np.load(result["output_path"])[0, 0]), bits)

    def test_runtime_failure_retains_capture_timing_and_restores_affinity(self):
        runtime = FakeXRT(self.shapes, fail_call=4)
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            self.invoke(runtime)
        self.assertTrue((self.root / "out/failure-Y-bf16.npy").exists())
        self.assertEqual(json.loads((self.root / "out/failure.json").read_text())["phase"], "timing")
        self.assertTrue((self.root / "out/durations-ns.npy").exists())

    def test_zero_reference_gate_and_exact_dtype(self):
        self.assertFalse(measure._errors(np.ones((2, 2)), np.zeros((2, 2)))["pass"])
        self.assertTrue(measure._errors(np.zeros((2, 2)), np.zeros((2, 2)))["pass"])
        self.manifest["arrays"]["X"]["dtype"] = "<f4"
        self.save_manifest()
        with mock.patch.object(measure, "_runtime") as runtime:
            with self.assertRaisesRegex(ValueError, "shape/dtype"):
                measure.measure(self.elf, self.recipe, self.candidate, self.case, self.root / "out")
            runtime.assert_not_called()


if __name__ == "__main__":
    unittest.main()
