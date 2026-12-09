#!/usr/bin/env python3
"""CPU-only executable layout CLI integration with an independent full plan.

The fake backend consumes both tensors through their actual generated DMA
walks. Its deliberately coupled objective rewards one alternate and penalizes
two: independent per-tensor minimization would choose the wrong plan. There is
no device use, archived timing, compiler substitution, or hardware speed claim.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


SOURCE = "cpu-layout-two-consumer-contract-v1"
VERSIONS = {"left": "immutable-left-bits-v7", "right": "immutable-right-bits-v11"}
SHAPE = [4, 12]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def physical_index(logical, factors, order):
    """Independent mixed-radix packing oracle, unrelated to the C++ proof."""
    digits, extents = [], []
    for coordinate, split in zip(logical, factors):
        dimension_digits = []
        for factor in reversed(split):
            dimension_digits.append(coordinate % factor)
            coordinate //= factor
        assert coordinate == 0
        digits.extend(reversed(dimension_digits))
        extents.extend(split)
    position = 0
    for axis in order:
        position = position * extents[axis] + digits[axis]
    return position


def full_plan(candidate):
    assert candidate["source_identity"] == SOURCE
    assert candidate["input_versions"] == VERSIONS
    assert candidate["source_version_keys"] == [SOURCE + ":" + VERSIONS[role]
                                                   for role in ("left", "right")]
    assert candidate["invocations"] == 7
    assert [weight["role"] for weight in candidate["weights"]] == ["left", "right"]
    alternates, consumed = [], []
    for group, weight in enumerate(candidate["weights"]):
        assert weight["argument_index"] == group + 1
        layout = weight["layout"]
        factors, order = layout["axis_factors"], layout["axis_order"]
        assert layout["kind"] == "split-permutation"
        assert [math.prod(split) for split in factors] == SHAPE
        assert sorted(order) == list(range(sum(map(len, factors))))
        original = [(i + 1) * (group + 3) for i in range(SHAPE[0] * SHAPE[1])]
        packed = [None] * len(original)
        for row, column in itertools.product(range(SHAPE[0]), range(SHAPE[1])):
            packed[physical_index([row, column], factors, order)] = original[row * SHAPE[1] + column]
        assert all(value is not None for value in packed)
        alternates.append(packed != original)
        # The description has one genuine consumer walk for each tensor.
        assert len(weight["walks"]) == 1
        walk = weight["walks"][0]
        assert walk["index"] == 10 + group
        assert walk["sizes"] == [3, 2, 2, 2]
        expected_reads, actual_reads = [], []
        for digits in itertools.product(*(range(size) for size in walk["sizes"])):
            old = sum(index * stride for index, stride in zip(digits, [4, 24, 12, 1]))
            new = walk["offset"] + sum(index * stride for index, stride in zip(digits, walk["strides"]))
            expected_reads.append(original[old])
            actual_reads.append(packed[new])
        assert actual_reads == expected_reads
        consumed.append(sum(actual_reads))
    # A shared-resource penalty makes the full plan nonadditive. The two
    # independent improvements would suggest [1,1], whose actual cost is 200.
    costs = {(False, False): 100.0, (True, False): 30.0,
             (False, True): 20.0, (True, True): 200.0}
    return alternates, consumed, costs[tuple(alternates)]


def evaluate(mode, log, candidate_path, result_path):
    candidate = json.loads(Path(candidate_path).read_text())
    alternate, consumed, cost = full_plan(candidate)
    observation = {"candidate": candidate, "alternate": alternate,
                   "consumed_checksum": consumed}
    with Path(log).open("a") as stream:
        stream.write(json.dumps(observation) + "\n")
    result = {"feasibility_known": True, "feasible": True, "cost_ms": cost,
              "message": "CPU checked complete two-consumer plan",
              "proof": observation, "device_executed": False}
    if all(alternate) and mode == "unknown":
        result.update(feasibility_known=False, cost_ms=0.0,
                      message="synthetic backend timeout; zero is not a feasible price")
    if all(alternate) and mode == "unpriced":
        del result["cost_ms"]
        result["message"] = "complete plan is feasible but the cost is unknown"
    write(result_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.output or Path(tempfile.mkdtemp(prefix="orbit-access-layout-cli-"))
    root.mkdir(exist_ok=True, parents=True)
    tool = args.tool.resolve(strict=True)
    description = root / "description.json"
    weights = []
    for group, role in enumerate(("left", "right")):
        weights.append({"role": role, "argument_index": group + 1,
                        "shape": SHAPE, "dtype": "bf16",
                        "walks": [{"index": 10 + group, "offset": 0,
                                   "sizes": [3, 2, 2, 2], "strides": [4, 24, 12, 1]}]})
    write(description, {"source_identity": SOURCE, "weights": weights})
    checks = []

    def run(name, mode="priced", max_evaluations=8, capacity=4096):
        output, log = root / name, root / (name + ".callbacks.jsonl")
        config = root / (name + ".json")
        write(config, {"description": str(description), "output": str(output),
                       "input_versions": VERSIONS, "max_choices_per_weight": 2,
                       "invocations": 7, "extra_capacity_bytes": capacity,
                       "max_evaluations": max_evaluations, "wall_seconds": 30,
                       "evaluator_command": [sys.executable, str(Path(__file__).resolve()),
                                             "--evaluate", mode, str(log)]})
        process = subprocess.run([str(tool), str(config)], capture_output=True,
                                 text=True, timeout=60)
        (root / (name + ".stdout")).write_text(process.stdout)
        (root / (name + ".stderr")).write_text(process.stderr)
        assert process.returncode == 0, (name, process.returncode, process.stderr)
        report = json.loads((output / "search.json").read_text())
        domain = json.loads((output / "domain.json").read_text())
        observed = [json.loads(line) for line in log.read_text().splitlines()]
        assert observed[0]["alternate"] == [False, False], "baseline callback must be first"
        assert domain["all_generated_candidates_searched"] is False
        assert report["all_generated_candidates_searched"] is False
        assert all(group["selected_choices"] == 2 and group["proved_candidates"] > 2
                   for group in domain["groups"])
        assert "locality only proposes" in domain["selection"]
        production = report["report"]
        assert production["algorithm"] == "joint-cp-sat-branch-and-check"
        assert production["complete_plan_prepricing"] is False
        assert production["objective"] == "full-checked-evaluator-cost-ms"
        assert production["layout_objective"] == "complete-plan-invocation-horizon-cost-ms"
        assert int(production["layout_full_plan_calls"]) == len(observed)
        for observation in observed:
            assert observation["candidate"]["input_versions"] == VERSIONS
            assert observation["candidate"]["source_version_keys"] == [SOURCE + ":" + VERSIONS[r]
                                                                         for r in ("left", "right")]
        checks.append(name)
        return report, observed

    priced, observations = run("coupled-full-plan")
    assert {tuple(row["alternate"]) for row in observations} == set(itertools.product((False, True), repeat=2))
    assert priced["best_assignment"] == [0, 1]
    assert priced["report"]["best_cost_ms"] == 20.0
    assert priced["best_evaluation"]["proof"]["alternate"] == [False, True]
    assert priced["report"]["finite_domain_optimality_proved"] is True
    assert priced["all_generated_candidates_searched"] is False, "optimum is limited to the explicit top-K subdomain"
    for mode in ("unknown", "unpriced"):
        report, observed = run(mode, mode)
        assert len(observed) == 4 and report["best_assignment"] == [0, 1]
        assert report["report"]["best_cost_ms"] == 20.0
        assert report["report"]["finite_domain_optimality_proved"] is False
        counter = "unknown_feasibility_evaluations" if mode == "unknown" else "unknown_cost_evaluations"
        assert report["report"][counter] == 1
    budget, observed = run("baseline-only-budget", max_evaluations=1)
    assert len(observed) == 1 and budget["best_assignment"] == [0, 0]
    assert budget["report"]["finite_domain_optimality_proved"] is False
    guarded, observed = run("capacity-before-callback", capacity=0)
    assert len(observed) == 1 and guarded["best_assignment"] == [0, 0]
    print(json.dumps({"status": "passed", "checks": checks,
                      "device_submissions": 0, "cost_scope": "CPU synthetic full-plan contract"}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--evaluate":
        assert len(sys.argv) == 6
        evaluate(*sys.argv[2:])
    else:
        main()
