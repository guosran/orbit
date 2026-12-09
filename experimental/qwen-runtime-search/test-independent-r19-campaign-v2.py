#!/usr/bin/env python3
"""Verify actual SHA bytes, read-only cache advice, and unchanged failure policy."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("cache_neutral_driver", HERE / "run-independent-r19-campaign-v2.py")
DRIVER = HERE / "run-independent-r19-campaign-v2.py"


def record(path):
    requested = Path(path).absolute()
    resolved = requested.resolve(strict=True)
    return {"file": str(resolved), "requested_file": str(requested),
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest()}


class IndependentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dependency = self.root / "sealed.txt"
        self.dependency.write_text("original")

    def cohort(self, name, code=0, gate=0, script=None):
        return {"name": name, "purpose": "training",
                "command": [sys.executable, "-c", script or f"raise SystemExit({code})"],
                "admission_command": [sys.executable, "-c", f"raise SystemExit({gate})"]}

    def execute(self, rows):
        manifest = {"schema": "orbit.qwen-r19-sealed-campaign.v1", "cohorts": rows,
                    "dependencies": [record(self.dependency), record(DRIVER)],
                    "independent_execution_policy": {
                        "failure_policy": "continue-hardware-or-gate-failure-stop-on-seal-drift",
                        "driver": record(DRIVER), "execution_order": [row["name"] for row in rows]}}
        path = self.root / "campaign.json"
        path.write_text(json.dumps(manifest))
        output = self.root / "receipts"
        result = subprocess.run([sys.executable, str(DRIVER), "--manifest", str(path),
                                 "--manifest-sha256", record(path)["sha256"],
                                 "--output", str(output)], capture_output=True, text=True)
        return result, json.loads((output / "summary.json").read_text()), manifest, path

    def test_multiple_failures_then_success_all_retained_and_nonzero(self):
        result, receipts, manifest, path = self.execute([
            self.cohort("hardware-fail", code=2), self.cohort("gate-fail", gate=3),
            self.cohort("success")])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual([row["name"] for row in receipts], [row["name"] for row in manifest["cohorts"]])
        self.assertEqual([row["included_in_prices"] for row in receipts], [False, False, True])
        self.assertTrue(all(row["sealed_dependencies_unchanged"] for row in receipts))

    def test_seal_drift_stops_before_gate_or_next_independent_cohort(self):
        script = "from pathlib import Path; Path(" + repr(str(self.dependency)) + ").write_text('changed')"
        result, receipts, _, _ = self.execute([
            self.cohort("drift", script=script), self.cohort("never-start")])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(receipts), 1)
        self.assertFalse(receipts[0]["sealed_dependencies_unchanged"])
        self.assertNotIn("admission_returncode", receipts[0])
        self.assertFalse((self.root / "receipts/never-start.started.json").exists())
        status = json.loads((self.root / "receipts/campaign-status.json").read_text())
        self.assertTrue(status["stopped_on_seal_drift"])

    def test_all_success_returns_zero(self):
        result, receipts, _, _ = self.execute([self.cohort("ok1"), self.cohort("ok2")])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(row["included_in_prices"] for row in receipts))



class CacheAdviceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "bytes.bin"
        self.payload = bytes(range(64))
        self.path.write_bytes(self.payload)
        driver.CACHE_ADVICE_EVENTS.clear()

    def test_hash_is_actual_bytes_and_advice_uses_same_readonly_descriptor(self):
        descriptors = []

        def advise(fd, offset, length, advice):
            self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
            self.assertEqual((offset, length, advice), (0, 0, os.POSIX_FADV_DONTNEED))
            self.assertEqual(os.fstat(fd).st_ino, self.path.stat().st_ino)
            self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), len(self.payload))
            descriptors.append(fd)

        with mock.patch.object(driver, "CACHE_ADVICE_THRESHOLD", len(self.payload)), \
                mock.patch.object(driver.os, "posix_fadvise", side_effect=advise):
            actual = driver.checksum(self.path)
        self.assertEqual(actual, hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(len(descriptors), 1)
        self.assertTrue(driver.CACHE_ADVICE_EVENTS[-1]["success"])
        self.assertEqual(driver.CACHE_ADVICE_EVENTS[-1]["bytes"], len(self.payload))

    def test_small_file_keeps_actual_hash_without_advice(self):
        with mock.patch.object(driver.os, "posix_fadvise") as advise:
            actual = driver.checksum(self.path)
        advise.assert_not_called()
        self.assertEqual(actual, hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(driver.CACHE_ADVICE_EVENTS, [])

    def test_unsupported_or_failed_advice_is_explicit_and_fail_closed(self):
        for error in (OSError("unsupported advice"), AttributeError("missing API")):
            with self.subTest(error=error), \
                    mock.patch.object(driver, "CACHE_ADVICE_THRESHOLD", 1), \
                    mock.patch.object(driver.os, "posix_fadvise", side_effect=error), \
                    mock.patch.object(driver.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "cache advice failed"):
                    driver.checksum(self.path)
                run.assert_not_called()
                self.assertFalse(driver.CACHE_ADVICE_EVENTS[-1]["success"])
                self.assertIn("error", driver.CACHE_ADVICE_EVENTS[-1])


if __name__ == "__main__":
    unittest.main()
