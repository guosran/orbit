#!/usr/bin/env python3
"""Whole-task reuse CLI regression with explicit synthetic CPU cost models.

Usage: data_reuse_cli.py taskflow-opt data-reuse-search-test
The C++ test supplies its executable source fixture through --print-source.
"""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def configuration():
    placements = [dict(task=task, resource="cpu" if task < 2 else "npu",
                       memory="dram" if task < 2 else "sram",
                       implementation="scalar") for task in range(6)]
    estimates = [dict(
        task=p["task"], resource=p["resource"], implementation="scalar",
        duration=1, unit="ms", model="synthetic", model_version="1",
        provenance="CPU regression explicit duration; not measured hardware",
        boundary="compute only, supplied inputs",
        transfer_accounting="excludes_inter_task_transfers",
        supply_conditions_verified=True, included_costs=["body compute"],
        excluded_costs=["inter-task transfer"]) for p in placements]
    architecture = dict(
        resources=[dict(id=name, kind=kind, device=device, capacity=1)
                   for name, kind, device in [("cpu", "compute", "cpu"),
                                             ("npu", "compute", "accel"),
                                             ("dma", "transfer", "system")]],
        memories=[dict(id="dram", capacity_bytes=4096,
                       accessible_devices=["cpu", "accel"]),
                  dict(id="sram", capacity_bytes=128,
                       accessible_devices=["accel"])],
        links=[dict(id="import", source="dram", target="sram", resource="dma",
                    latency_ms=.1, bandwidth_bytes_per_ms=64,
                    provenance=dict(kind="synthetic", source="CPU regression constants; no hardware measurements"))],
        assumptions=dict(initial_locations={"A": "dram"}, output_locations={"B": "sram"}))
    return dict(program_graph=dict(
        adapter="whole-task", architecture=architecture,
        choice=dict(policy="phase-local", placements=placements,
                    compute_estimates=estimates)))


def near(actual, expected):
    assert isinstance(actual, (float, int)) and math.isclose(actual, expected, abs_tol=1e-9), (actual, expected)


def main():
    tool, fixture = [Path(argument).resolve() for argument in sys.argv[1:3]]
    generated = subprocess.run([str(fixture), "--print-source"],
                               capture_output=True, text=True, timeout=30)
    assert generated.returncode == 0, generated.stderr
    assert generated.stdout.count("taskflow.task @") == 6
    with tempfile.TemporaryDirectory(prefix="orbit-data-reuse-cli-") as temp:
        root = Path(temp)
        source = root / "reuse.mlir"
        source.write_text(generated.stdout)

        def run(name, config, search=True, success=True):
            cfg, graph, mapping, report = [root / (name + suffix) for suffix in
                                            ["-config.json", "-graph.json",
                                             "-mapping.json", "-report.json"]]
            cfg.write_text(json.dumps(config))
            command = [str(tool), str(source), "--program-graph",
                       "--target-config=" + str(cfg),
                       "--program-graph-output=" + str(graph),
                       "--mapping-output=" + str(mapping)]
            if search:
                command.append("--data-reuse-search-output=" + str(report))
            process = subprocess.run(command, capture_output=True, text=True, timeout=60)
            assert (process.returncode == 0) == success, (name, process.stderr)
            if not success:
                assert not graph.exists() and not mapping.exists(), name
                return None
            graph_json = json.loads(graph.read_text())
            assert graph_json == json.loads(mapping.read_text()), "mapping must export the selected graph"
            assert graph_json["schema"] == "orbit.program-graph.v1"
            assert len(graph_json["instances"]) == 6
            return graph_json, json.loads(report.read_text()) if search else None

        base_config = configuration()
        baseline, _ = run("baseline", base_config, search=False)
        graph, report = run("selected", base_config)
        assert report["has_best"]
        assert report["baseline_transfer_bytes"] == 256
        assert report["selected_transfer_bytes"] == 192
        near(report["baseline_cost_ms"], 10.4)
        near(report["selected_cost_ms"], 9.3)
        assert report["search"]["has_best"]
        assert report["search"]["finite_domain_optimality_proved"] is False
        assert report["search"]["task_graph_rewritten"] is False
        assert report["search"]["infeasible_evaluations"] > 0
        assert graph["cost"]["planned_transfer_bytes"] == 192
        assert graph["cost"]["peak_memory_bytes"]["sram"] == 128
        assert baseline["cost"]["planned_transfer_bytes"] == 256
        assert graph["id"] != baseline["id"]

        # Replay only the explicit selected data choices; no optimizer executes.
        replay_config = copy.deepcopy(base_config)
        replay_config["program_graph"]["choice"]["retention_choices"] = report["selected_retention_choices"]
        replay, _ = run("replay", replay_config, search=False)
        assert replay["id"] == graph["id"], "selected graph fingerprint must replay exactly"
        assert replay == graph

        # One evaluation pins the checked baseline and reports budget exhaustion.
        limited_config = copy.deepcopy(base_config)
        limited_config["program_graph"]["reuse_search_options"] = dict(max_evaluations=1)
        limited, limited_report = run("one-evaluation", limited_config)
        assert limited_report["has_best"]
        assert limited_report["selected_transfer_bytes"] == 256
        near(limited_report["selected_cost_ms"], 10.4)
        assert limited_report["search"]["evaluations"] == 1
        assert limited_report["search"]["termination"] == "evaluation-budget"
        assert limited_report["search"]["finite_domain_optimality_proved"] is False
        # Search serializes explicit local rules, so graph identity can differ
        # from an equivalent default policy. Replaying those rules is exact.
        replay_config["program_graph"]["choice"]["retention_choices"] = limited_report["selected_retention_choices"]
        limited_replay, _ = run("limited-replay", replay_config, search=False)
        assert limited_replay["id"] == limited["id"]

        for name, options in [
                ("unknown-option", {"typo": 1}),
                ("zero-evaluations", {"max_evaluations": 0}),
                ("negative-rounds", {"max_rounds": -1}),
                ("wrong-type", "opaque")]:
            bad = copy.deepcopy(base_config)
            bad["program_graph"]["reuse_search_options"] = options
            run(name, bad, success=False)
        # Global retain-all still fails real capacity checking through the CLI.
        bad = copy.deepcopy(base_config)
        bad["program_graph"]["choice"]["policy"] = "retain-across-users"
        run("retain-all-overflow", bad, search=False, success=False)
    print("data reuse CLI: selective retention, budget baseline, exact replay and rejection contracts PASS")


if __name__ == "__main__":
    main()
