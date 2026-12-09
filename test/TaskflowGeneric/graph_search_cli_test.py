#!/usr/bin/env python3
"""CPU process integration for the production unified graph search CLI.

The provider is intentionally a separate process, consumes the exact emitted
source/normalization files, and prices complete coupled assignments. Its cost
is synthetic, not hardware timing. No search algorithm is implemented here.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


VERSION = "immutable-fixture-input-v9"
SOURCE = "cpu-whole-task-data-v1"


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def space(names, source=SOURCE, normalized="finite-contract"):
    return {"dimensions": [
        {"id": name, "scope": source,
         "choices": [{"id": label, "binding": {
             "enabled": enabled, "input_version": VERSION,
             "source": source, "normalized": normalized}}
             for label, enabled in (("baseline", False), ("alternate", True))]}
        for name in names],
        "constraints": [{"dimensions": list(range(len(names))),
                         "allowed_tuples": list(itertools.product((0, 1), repeat=len(names)))}]}


def provider(scenario, log_path, mode, request_path, result_path):
    raw = Path(request_path).read_bytes()
    request = json.loads(raw)
    response = {"request_sha256": sha256(raw)}
    observation = {"mode": mode, "request_sha256": sha256(raw), "request": request}
    source = request.get("source_fingerprint", SOURCE)
    normalized = request.get("normalized_fingerprint", "finite-contract")
    task_count = 1
    if "source" in request:
        # Validate actual emitted artifacts, rather than trusting the witness.
        source_bytes = Path(request["source"]).read_bytes()
        normalized_bytes = Path(request["normalized"]).read_bytes()
        assert sha256(source_bytes) == request["source_sha256"]
        assert sha256(normalized_bytes) == request["normalized_sha256"]
        task_count = len(re.findall(rb'"taskflow\.task"', source_bytes))
        assert task_count >= 1
        for operation in (b"memref.load", b"arith.addi", b"memref.store"):
            assert operation in normalized_bytes, operation
        observation["task_count"] = task_count
    if mode == "domain":
        response.update(identity="whole-plan:" + source + ":" + normalized,
                        source_fingerprint=source, normalized_fingerprint=normalized,
                        space=space(("layout", "copy-retention"), source, normalized))
        if scenario == "activation":
            response["space"]["activation_constraints"] = [
                {"dimension": 1, "any_of": [{"dimension": 0, "choices": [1]}]}]
    else:
        assert mode == "evaluate"
        choices = request["choices"]
        assert len(choices) == (3 if scenario in ("context-bootstrap", "priced-local") else 2)
        assignment = []
        for choice in choices:
            binding = choice["binding"]
            assert binding["source"] == source
            assert binding["normalized"] == normalized
            assert binding["input_version"] == VERSION
            assignment.append(int(binding["enabled"]))
        observation["assignment"] = assignment
        if "source" in request:
            assert request["domain_identity"] == "whole-plan:" + source + ":" + normalized
            changed = task_count > 1
            cost = (1.0 if all(assignment) else 20.0) if changed else (
                10.0 if not any(assignment) else 25.0)
        else:
            assert request["source_identity"] == SOURCE
            # Both local changes alone lose; a shared-resource interaction
            # makes their complete combination win. Additive prepricing fails.
            if scenario in ("context-bootstrap", "priced-local"):
                cost = 840.0 if assignment[0] == 0 else 1500.0 - 100.0 * assignment[1]
            else:
                task, data = assignment
                cost = 10.0 + 10.0 * task + 15.0 * data - 34.0 * task * data
                if scenario == "context":
                    cost = 840.0 if task == 0 else 1500.0 - 100.0 * data
        response.update(feasibility_known=True, feasible=True, cost_ms=cost,
                        plan={"assignment": assignment, "task_count": task_count,
                              "source": source, "normalized": normalized,
                              "input_version": VERSION},
                        message="CPU synthetic complete-plan cost; no device execution",
                        device_executed=False)
        if scenario == "unknown":
            response.update(feasibility_known=False, cost_ms=0.0)
        if scenario in ("context-bootstrap", "priced-local") and assignment == [1, 1, 1]:
            response.update(feasibility_known=False, cost_ms=0.0,
                            message="synthetic compile admission unknown; no usable price")
        if scenario == "wrong-binding" and any(assignment):
            response.update(request_sha256="0" * 64, cost_ms=0.0)
        if scenario == "source-tamper":
            with Path(request["source"]).open("ab") as stream:
                stream.write(b"\n// provider tampered with its bound source\n")
            response["cost_ms"] = 0.0
        if scenario == "dependency-tamper":
            (Path(log_path).parent / "mutable-dependency.txt").write_text("changed dependency\n")
    with Path(log_path).open("a") as stream:
        stream.write(json.dumps(observation) + "\n")
    if scenario == "worker-failure":
        raise SystemExit(17)
    write(result_path, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).resolve().parents[2] /
                        "test/TaskflowGeneric/fixtures/tiling-task-public-factors.mlir")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tool, fixture = args.tool.resolve(strict=True), args.fixture.resolve(strict=True)
    root = args.output or Path(tempfile.mkdtemp(prefix="orbit-graph-search-cli-"))
    root.mkdir(parents=True, exist_ok=True)
    fixture_digest = sha256(fixture.read_bytes())
    checks = []

    def run(name, mode, scenario="priced", max_evaluations=20, callback_timeout=10, extra=None):
        output, log, config = root / name, root / (name + ".callbacks.jsonl"), root / (name + ".json")
        configuration = {
            "mode": mode, "output": str(output), "max_evaluations": max_evaluations,
            "wall_seconds": 30, "callback_timeout_seconds": callback_timeout,
            "provider_command": [sys.executable, str(Path(__file__).resolve()),
                                 "--provider", scenario, str(log)]}
        if mode == "finite-task-data":
            configuration.update(source_identity=SOURCE, space=space(("task-partition", "layout")))
            if scenario == "activation":
                configuration["space"]["activation_constraints"] = [
                    {"dimension": 1, "any_of": [{"dimension": 0, "choices": [1]}]}]
            if scenario == "context":
                configuration["space"]["constraints"] = [
                    {"dimensions": [0, 1], "allowed_tuples": [[0, 0], [1, 0], [1, 1]]}]
            if scenario == "context-bootstrap":
                configuration["space"] = space(("execution", "task", "data"))
                configuration["space"]["constraints"] = [
                    {"dimensions": [0, 1, 2],
                     "allowed_tuples": [[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]]}]
            if scenario == "priced-local":
                configuration["space"] = space(("execution", "task", "data"))
                task = configuration["space"]["dimensions"][1]
                third = json.loads(json.dumps(task["choices"][1]))
                third["id"] = "third-source-choice"
                third["binding"]["enabled"] = 2
                task["choices"].append(third)
                configuration["space"]["constraints"] = [
                    {"dimensions": [0, 1, 2], "allowed_tuples": [
                        [0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 2, 0]]}]
        else:
            configuration.update(source=str(fixture), function="pointwise", rounds=1,
                                 beam_width=1, max_expansions=12, data_evaluations_per_graph=4,
                                 resource_rows=1, resource_cols=1)
        if scenario == "dependency-tamper":
            dependency = root / "mutable-dependency.txt"
            dependency.write_text("original dependency\n")
            configuration["dependencies"] = [str(dependency)]
        if extra:
            configuration.update(extra)
        write(config, configuration)
        process = subprocess.run([str(tool), str(config)], capture_output=True, text=True, timeout=60)
        (root / (name + ".stdout")).write_text(process.stdout)
        (root / (name + ".stderr")).write_text(process.stderr)
        assert process.returncode in (0, 1), (name, process.returncode, process.stderr)
        assert (output / "search.json").exists(), (name, process.stderr)
        result = json.loads((output / "search.json").read_text())
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        evaluations = [row for row in rows if row["mode"] == "evaluate"]
        assert evaluations and evaluations[0]["assignment"] == [0] * (3 if scenario in ("context-bootstrap", "priced-local") else 2), name
        for row in rows:
            request = row["request"]
            assert request["provider_identity"] == result["provider_identity"]
        profiles = list(output.glob("provider-*/protocol-profile.json"))
        assert len(profiles) >= len(rows), (name, "missing failure/success protocol receipt")
        for path in profiles:
            profile = json.loads(path.read_text())
            phases = profile["phases_seconds"]
            assert profile["schema"] == "orbit.provider-protocol-profile.v1"
            assert profile["worker_timeout_seconds"] == callback_timeout
            assert profile["worker_termination"] == ("hard-process-timeout" if callback_timeout else "provider-cooperative")
            assert "dependencies_before" in phases
            assert all(math.isfinite(v) and v >= 0 for v in phases.values())
            assert math.isclose(sum(phases.values()), profile["seconds"], rel_tol=1e-9, abs_tol=1e-9)
            assert profile["dependency_bytes_hashed"] > 0 and profile["dependency_file_checks"] > 0
            if profile["response_validated"]:
                assert {"worker_process", "dependencies_after", "response_validation"} <= set(phases)
            else:
                assert profile["error"], path
        checks.append(name)
        return process, result, rows, evaluations

    _, finite, _, rows = run("finite-coupled", "finite-task-data")
    report = finite["report"]
    assert report["algorithm"] == "joint-cp-sat-branch-and-check"
    assert report["complete_plan_prepricing"] is False
    assert finite["has_best"] and report["best_cost_ms"] == 1.0
    assert finite["best_result"]["plan"]["assignment"] == [1, 1]
    assert {tuple(row["assignment"]) for row in rows} == set(itertools.product((0, 1), repeat=2))
    assert report["finite_domain_optimality_proved"] is True

    # The ranker intentionally prefers a slower real assignment. Predictions
    # can change the order, but must never replace the complete provider cost.
    ranking = {
        "candidate_pool_size": 3, "prediction_exploration_period": 5,
        "prediction_model": {
            "schema": "orbit.analytical-cost-model.v1", "id": "misleading-fixture-v1",
            "description": "Synthetic ranking only; not a device cost model",
            "expression": {"op": "add", "args": [
                {"op": "choice", "dimension": 0, "values": [0, 4]},
                {"op": "choice", "dimension": 1, "values": [5, 0]}]}}}
    _, ranked, _, ranked_rows = run("ranked-pending", "finite-task-data", max_evaluations=2, extra=ranking)
    ranked_report = ranked["report"]
    assert [row["assignment"] for row in ranked_rows] == [[0, 0], [0, 1]]
    assert ranked_report["best_cost_ms"] == 10.0
    assert ranked_report["pending_candidates"] == 2
    assert ranked_report["evaluation_quota_exhausted"] is True
    assert ranked_report["budget_exhausted"] is True
    assert ranked_report["finite_domain_exhausted"] is False
    assert ranked_report["finite_domain_optimality_proved"] is False
    assert ranked_report["prediction_calls"] == 3
    assert ranked_report["prediction_model"]["id"] == "misleading-fixture-v1"
    assert len(ranked_report["prediction_model_sha256"]) == 64
    trace = ranked_report["evaluation_trace"][-1]
    assert trace["predicted_cost_ms"] == 0.0 and trace["cost_ms"] == 25.0
    assert trace["selection_policy"] == "predicted-cost"
    assert sum(row["measured"] for row in ranked_report["prediction_trace"]) == 1

    _, ranked_all, _, ranked_rows = run("ranked-exhaustive", "finite-task-data", max_evaluations=4, extra=ranking)
    assert len(ranked_rows) == 4 and len({tuple(row["assignment"]) for row in ranked_rows}) == 4
    assert ranked_all["report"]["best_cost_ms"] == 1.0
    assert ranked_all["report"]["finite_domain_optimality_proved"] is True
    assert ranked_all["report"]["pending_candidates"] == 0
    assert ranked_all["report"]["evaluation_quota_exhausted"] is False
    assert ranked_all["report"]["budget_exhausted"] is False

    _, ranked_unknown, _, _ = run("ranked-unknown-measurements", "finite-task-data", "unknown", extra=ranking)
    assert ranked_unknown["has_best"] is False
    assert ranked_unknown["report"]["finite_domain_optimality_proved"] is False
    assert all(row["cost_ms"] is None for row in ranked_unknown["report"]["evaluation_trace"])

    zero_divisor = json.loads(json.dumps(ranking))
    zero_divisor["prediction_model"]["expression"] = {
        "op": "div", "args": [{"op": "constant", "value": 1},
                                  {"op": "choice", "dimension": 0, "values": [0, 0]}]}
    _, unknown_predictions, _, predicted_rows = run("ranked-unknown-predictions", "finite-task-data", extra=zero_divisor)
    assert unknown_predictions["report"]["unknown_predictions"] == 3
    assert unknown_predictions["report"]["best_cost_ms"] == 1.0
    assert len(predicted_rows) == 4

    _, context_result, _, context_rows = run(
        "context-centers", "finite-task-data", "context",
        extra={"proposal_policy": "multiscale-neighborhood", "proposal_context_dimension": 0})
    context_report = context_result["report"]
    assert context_report["proposal_context_dimension"] == 0
    assert context_report["best_cost_ms"] == 840.0
    assert {tuple(row["assignment"]) for row in context_rows} == {(0, 0), (1, 0), (1, 1)}
    centers = {row["context"]: row for row in context_report["proposal_context_centers"]}
    assert centers[0]["singleton_proved"] is True
    assert centers[1]["singleton_proved"] is False and centers[1]["cost_ms"] == 1400.0
    for row in context_report["solve_trace"]:
        if row["context_preference_active"]:
            assert row["preferred_context"] == 1
            assert row["center_evaluation_call"] <= row["evaluations_completed"]
            assert context_rows[row["center_evaluation_call"] - 1]["assignment"][0] == 1

    _, bootstrap_result, _, bootstrap_rows = run(
        "context-bootstrap", "finite-task-data", "context-bootstrap",
        extra={"proposal_policy": "multiscale-neighborhood", "proposal_context_dimension": 0})
    assert [row["assignment"] for row in bootstrap_rows] == [[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]]
    bootstrap_report = bootstrap_result["report"]
    assert bootstrap_report["best_cost_ms"] == 840.0
    assert bootstrap_report["evaluation_trace"][1]["cost_ms"] is None
    bootstrap = bootstrap_report["solve_trace"][1]
    assert bootstrap["center_kind"] == "global-incumbent-bootstrap"
    assert bootstrap["context_fallback_reason"] == "no-measured-non-singleton-context"
    assert bootstrap["center_evaluation_call"] == 1 and bootstrap["preferred_context"] is None
    assert bootstrap["neighborhood_preference_active"] is True and bootstrap["context_preference_active"] is False
    assert bootstrap["actual_context"] == 1 and "preferred_scope" not in bootstrap
    family = bootstrap_report["solve_trace"][2]
    assert family["center_kind"] == "measured-context" and family["center_evaluation_call"] == 3
    assert family["preferred_context"] == 1 and family["context_preference_active"] is True
    assert bootstrap_report["proposal_context_centers"][1]["cost_ms"] == 1400.0

    local_options = {"proposal_policy": "multiscale-neighborhood",
                     "proposal_context_dimension": 0}
    _, legacy_local, _, legacy_rows = run(
        "local-default-attempt", "finite-task-data", "priced-local",
        max_evaluations=4, extra=local_options)
    _, explicit_attempt, _, explicit_rows = run(
        "local-explicit-attempt", "finite-task-data", "priced-local",
        max_evaluations=4, extra=dict(local_options, local_coverage_policy="attempt"))
    _, priced_local, _, local_rows = run(
        "local-priced-source", "finite-task-data", "priced-local",
        max_evaluations=4, extra=dict(local_options, local_coverage_policy="priced-source"))
    assert [r["assignment"] for r in legacy_rows] == [
        [0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 2, 0]]
    assert [r["assignment"] for r in explicit_rows] == [r["assignment"] for r in legacy_rows]
    assert [r["assignment"] for r in local_rows] == [
        [0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]]
    assert legacy_local["report"]["local_coverage_policy"] == "attempt"
    assert explicit_attempt["report"]["local_coverage_policy"] == "attempt"
    local_report = priced_local["report"]
    assert local_report["local_coverage_policy"] == "priced-source"
    assert local_report["local_priced_coverage_cell_bound"] == 7
    assert local_report["best_cost_ms"] == 840.0
    assert local_report["choice_coverage"][1]["choice_exposures"][1] == 2
    assert local_report["evaluation_trace"][1]["cost_ms"] is None
    for local in local_report["solve_trace"]:
        if local.get("local_coverage_policy") != "priced-source":
            continue
        center = local_rows[local["center_evaluation_call"] - 1]["assignment"]
        rows_before = local_report["evaluation_trace"][:local["evaluations_completed"]]
        valid = [r for r in rows_before if r["feasible"] and r["feasibility_known"]
                 and r["cost_ms"] is not None and r["assignment"][0] == center[0]]
        assert local["local_priced_context"] == center[0]
        assert local["local_priced_row_count"] == len(valid)
        assert local["local_hamming_weight"] > local["local_exposure_weight"] > 0

    # Invalid or unbound models must fail before any expensive provider starts.
    def reject_ranking(name, patch):
        configuration = json.loads((root / "ranked-pending.json").read_text())
        configuration.update(output=str(root / name))
        log = root / (name + ".callbacks.jsonl")
        configuration["provider_command"][-1] = str(log)
        configuration.update(patch)
        path = root / (name + ".json")
        write(path, configuration)
        process = subprocess.run([str(tool), str(path)], capture_output=True, text=True, timeout=60)
        assert process.returncode == 2, (name, process.stderr)
        assert not log.exists(), name
        checks.append(name)

    malformed = json.loads(json.dumps(ranking["prediction_model"]))
    malformed["expression"]["args"][0]["values"] = [0]
    reject_ranking("rank-model-cardinality", {"prediction_model": malformed})
    reject_ranking("rank-model-unbound-source", {"mode": "source-data"})
    reject_ranking("rank-pool-limit", {"candidate_pool_size": 65})
    reject_ranking("rank-pool-wrong-type", {"candidate_pool_size": "3"})
    for label, value in (("bool", True), ("string", "0"), ("null", None),
                         ("float", 0.0), ("negative", -1), ("range", 2),
                         ("unsigned-overflow", 2**64 - 1)):
        reject_ranking("context-index-" + label, {
            "proposal_policy": "adaptive-neighborhood", "proposal_context_dimension": value})
    reject_ranking("context-coverage-policy", {"proposal_context_dimension": 0})
    reject_ranking("context-source-mode", {"mode": "source-data",
        "proposal_policy": "adaptive-neighborhood", "proposal_context_dimension": 0})

    for label, value in (("bool", True), ("int", 1), ("null", None),
                         ("empty", ""), ("unknown", "priced")):
        reject_ranking("local-policy-" + label, {
            "proposal_policy": "adaptive-neighborhood", "local_coverage_policy": value})
    reject_ranking("local-policy-coverage", {"local_coverage_policy": "priced-source"})
    reject_ranking("local-policy-source-mode", {"mode": "source-data",
        "proposal_policy": "adaptive-neighborhood", "local_coverage_policy": "priced-source"})

    _, guarded, _, rows = run("activation-finite", "finite-task-data", "activation")
    assert {tuple(row["assignment"]) for row in rows} == {(0, 0), (1, 0), (1, 1)}
    assert guarded["report"]["best_cost_ms"] == 1.0
    assert guarded["report"]["activation_constraint_count"] == 1
    assert guarded["report"]["activation_literal_cells"] == 2
    assert guarded["report"]["finite_domain_optimality_proved"] is True

    _, guarded_source, _, rows = run("activation-source", "source-data", "activation")
    assert all(row["assignment"] != [0, 1] for row in rows)
    assert any(row["assignment"] == [1, 1] for row in rows)

    _, cooperative, _, _ = run("cooperative-provider", "finite-task-data", callback_timeout=0)
    assert cooperative["has_best"] and cooperative["report"]["best_cost_ms"] == 1.0
    assert cooperative["report"]["finite_domain_optimality_proved"] is True

    _, bound, _, _ = run("request-binding-failure", "finite-task-data", "wrong-binding")
    report = bound["report"]
    assert bound["has_best"] and report["best_cost_ms"] == 10.0
    assert report["unknown_feasibility_evaluations"] == 3
    assert report["finite_domain_optimality_proved"] is False
    assert any("not bound" in row["message"] for row in report["evaluation_trace"])

    process, changed, _, rows = run("dependency-tamper", "finite-task-data", "dependency-tamper")
    assert process.returncode == 1 and not changed["has_best"]
    assert changed["report"]["unknown_feasibility_evaluations"] == 4
    assert len(rows) == 1  # Subsequent before-checks reject without launching a worker.
    assert all("dependency changed" in row["message"] for row in changed["report"]["evaluation_trace"])

    process, failed, _, _ = run("worker-failure", "finite-task-data", "worker-failure")
    assert process.returncode == 1 and not failed["has_best"]
    assert failed["report"]["unknown_feasibility_evaluations"] == 4
    assert all("provider failed/timeout" in row["message"] for row in failed["report"]["evaluation_trace"])

    process, unknown, _, _ = run("finite-unknown", "finite-task-data", "unknown")
    assert process.returncode == 1 and unknown["has_best"] is False
    assert unknown["report"]["finite_domain_optimality_proved"] is False
    assert unknown["report"]["unknown_feasibility_evaluations"] == 4
    assert all(row["cost_ms"] is None for row in unknown["report"]["evaluation_trace"])

    _, source, observations, rows = run("source-coupled", "source-data")
    report = source["report"]
    assert source["has_best"] and source["replay_verified"]
    assert report["best_cost_ms"] == 1.0
    assert source["best_result"]["plan"]["assignment"] == [1, 1]
    assert source["best_result"]["plan"]["task_count"] > 1
    assert report["standalone_task_prepricing"] is False
    assert report["data_domain_regenerated_per_task_graph"] is True
    assert report["global_optimality_claim"] is False
    assert report["evaluations"] == len(rows) <= 20
    assert len({row["request"]["source_fingerprint"] for row in observations if row["mode"] == "domain"}) > 1
    first = set()
    for row in rows:
        key = (row["request"]["source_fingerprint"], row["request"]["normalized_fingerprint"])
        if key not in first:
            assert row["assignment"] == [0, 0]
            first.add(key)
    replay = json.loads((root / "source-coupled/replay.json").read_text())
    assert replay["core_replay"]["assignment"] == [1, 1]
    assert replay["core_replay"]["source"]["source_fingerprint"]
    assert (root / "source-coupled/best.source.mlir").exists()
    assert (root / "source-coupled/best.normalized.mlir").exists()

    process, source_unknown, _, _ = run("source-unknown", "source-data", "unknown", 8)
    assert process.returncode == 1 and source_unknown["has_best"] is False
    assert source_unknown["report"]["unknown"] == 8
    assert source_unknown["report"]["evaluations"] == 8
    assert source_unknown["report"]["global_optimality_claim"] is False

    process, tamper, _, _ = run("source-artifact-tamper", "source-data", "source-tamper", 8)
    assert process.returncode == 1 and tamper["has_best"] is False
    assert tamper["report"]["global_optimality_claim"] is False
    assert any("source artifact" in row["message"] for row in tamper["report"]["data_assignments"])
    assert sha256(fixture.read_bytes()) == fixture_digest

    write(root / "summary.json", {"checks": checks, "device_executed": False,
                                  "cost_kind": "synthetic-complete-plan", "passed": True})
    print(f"PASS {len(checks)} unified graph CLI CPU checks: {root}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--provider":
        provider(*sys.argv[2:])
    else:
        main()
