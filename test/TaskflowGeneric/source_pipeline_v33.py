#!/usr/bin/env python3
"""Exercise public source actions through normalization, search and AIR.

The explicit theoretical coefficients only make this a deterministic contract
test. They are never a measured speedup or an NPU calibration.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--air", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="orbit-source-v33-"))
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    fixture = root / "test/TaskflowGeneric/fixtures/tiling-task-public-factors.mlir"
    source = output / "pointwise.mlir"
    source.write_text(fixture.read_text().split("// THREE-COUNT")[0]
                      .replace("xi32", "xf32").replace(" : i32", " : f32")
                      .replace("arith.addi", "arith.addf"))
    config = {
        "generic_air": {
            "capacity_bytes": 1048576,
            "capabilities": {"tile_alignment": [1, 1, 1],
                             "implementations": [{"kind": "scalar", "lanes": 1}]},
            "theoretical": {"launch_ms": 0.1,
                            "per_scalar_operation_ms": 0.000001,
                            "per_transfer_byte_ms": 0.0000001},
        }
    }
    target = output / "target.json"
    target.write_text(json.dumps(config))
    checks = []

    def run(name, extra, diagnostic=None):
        command = [str(args.tool.resolve()), str(source), *extra]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        (output / (name + ".command.json")).write_text(json.dumps(command, indent=2))
        (output / (name + ".stderr")).write_text(result.stderr)
        assert (result.returncode == 0) if diagnostic is None else (
            result.returncode != 0 and diagnostic in result.stderr
        ), (name, result.returncode, result.stderr)
        checks.append(name)

    pipeline = "builtin.module(func.func(tile-task{task-name=Pointwise axis=0 factor=3}))"
    common = [f"--source-pass-pipeline={pipeline}", "--normalize-taskflow-source",
              f"--source-normalization-witness={output / 'normalization.json'}",
              f"--target-config={target}"]
    run("tile-normalize-map", common + ["--generic-map",
        f"--mapping-output={output / 'mapping.json'}",
        f"--emit-mlir={output / 'normalized.mlir'}"])
    witness = json.loads((output / "normalization.json").read_text())
    assert witness["source_replay_verified"] and witness["normalized_tasks"] == 3
    assert witness["source_fingerprint"] != witness["normalized_fingerprint"]
    mapping = json.loads((output / "mapping.json").read_text())
    assert len(mapping["tasks"]) == 3
    if args.air:
        air = output / "lowered.air.mlir"
        run("tile-normalize-air", common + ["--lower-to-air", f"--air-output={air}"])
        run("tile-check-air", common + [f"--check-air={air}"])
    config["source_auto_candidates"] = {
        "function": "pointwise", "rows": 2, "cols": 2,
        "max_fission_actions": 8,
    }
    target.write_text(json.dumps(config))
    # The evaluator receives a filtered copy; the receipt binds the complete
    # original target, including its source proposal declaration.
    target_bytes = target.read_bytes()
    search = output / "search"
    run("source-search", ["--search", "--backend=air", f"--target-config={target}",
                          f"--search-output={search}", "--max-rounds=2",
                          "--max-candidates=24", "--beam-width=3"])
    report = json.loads((search / "search.json").read_text())
    assert report["has_best"] and report["physical_execution"] is False
    assert report["complete_domain"] is False and report["global_optimality_claim"] is False
    observations = report["observations"]
    assert any(x["status"] == "scored" for x in observations)
    placed = [x for x in observations
              if x.get("evaluation", {}).get("best_plan", {}).get("schema")
              == "orbit.npu-placed-program-waves.v1"]
    if placed:
        # AIR-enabled tools now lower concrete source placements. Successful
        # lowering without calibrated costs must stay unpriced, never scored.
        assert all(x["status"] == "unpriced" for x in placed)
        assert all("estimated_ms" not in x["evaluation"]["best_plan"]
                   for x in placed)
        assert all(x["evaluation"]["physical_execution"] is False for x in placed)
    else:
        assert any(x["status"] == "unsupported-capability" for x in observations)
    assert target.read_bytes() == target_bytes
    assert (search / "target.json").read_bytes() == target_bytes
    assert all(x["source_replay_verified"] for x in observations)
    assert report["task_action_scope"] == "replica-and-tiling"
    assert {"native-mapping", "native-task-tile", "tiling"} <= {
        x["family"] for x in observations
    }
    assert not {"fusion", "fission"} & {x["family"] for x in observations}
    replay = json.loads((search / "replay.json").read_text())
    assert replay["source_fingerprint"] == report["source_fingerprint"]
    run("existing-output", ["--search", "--backend=air", f"--target-config={target}",
                           f"--search-output={search}"], "must be new")
    print(json.dumps({"status": "passed", "checks": checks,
                      "device_submissions": 0, "costs": "theoretical contract only"}))


if __name__ == "__main__":
    main()
