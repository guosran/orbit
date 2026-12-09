#!/usr/bin/env python3
"""Check actual repeated runtime BDs and reject forged transfer proofs.

Inputs are a real compiled static four-dimensional AIE descriptor and its
normalized source. No graph search, recompilation or NPU execution occurs.

Local AIEX implementation evidence (aie-toy/vendor/mlir-aie):
- lib/Dialect/AIEX/Transforms/AIESplitLongRepeats.cpp:92-101 computes
  ``runs = repeat_count + 1`` and writes the residual count as ``runs - 1``.
- lib/Dialect/AIEX/Utils/BdLowering.cpp:498-538 proves explicit descriptor
  length equals the inner d0*d1*d2 extent; :554-562 encodes the outer size
  as the biased queue repeat count (N - 1). Input dimension order is reversed
  at :365-375, so the public four-dimensional array's first axis is outer.
These source semantics explain why adding static_len once was insufficient;
the byte count and the complete strided address multiset must both agree.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tool", "source", "aie", "target", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    original = args.aie.read_text()
    configure = re.search(
        r'"aiex.dma_configure_task_for"[^\n]+repeat_count = ([1-9]\d*) : i32',
        original)
    if not configure:
        raise ValueError("fixture needs an actual repeated runtime DMA task")
    descriptor = re.search(
        r'"aie.dma_bd"\(%arg\d+\)[^\n]*static_len = (\d+) : i32[^\n]*'
        r'static_sizes = array<i64: ([^>]+)>[^\n]*'
        r'static_strides = array<i64: ([^>]+)>', original[configure.end():])
    if not descriptor:
        raise ValueError("fixture needs an actual static host-buffer descriptor")
    # Convert the descriptor's local offsets to offsets in the original file.
    base = configure.end()
    spans = {i: (base + descriptor.start(i), base + descriptor.end(i))
             for i in (1, 2, 3)}
    sizes = [int(x.strip()) for x in descriptor[2].split(",")]
    assert len(sizes) == 4 and sizes[0] == int(configure[1]) + 1
    checks = []

    def replace(span, value):
        return original[:span[0]] + str(value) + original[span[1]:]

    def check(name, text, expected):
        source = args.output / (name + ".mlir")
        receipt = args.output / (name + ".json")
        source.write_text(text)
        command = [str(args.tool.resolve()), str(args.source.resolve()),
                   "--target-config=" + str(args.target.resolve()),
                   "--check-aie=" + str(source.resolve()),
                   "--implementation-output=" + str(receipt.resolve()),
                   "--analysis-output=" + str(args.output / (name + "-analysis.json")),
                   "--implementation-facts-output=" + str(args.output / (name + "-facts.json"))]
        result = subprocess.run(command, text=True, capture_output=True, timeout=60)
        (args.output / (name + ".stderr")).write_text(result.stderr)
        assert (result.returncode == 0) == expected, (name, result.returncode, result.stderr)
        assert json.loads(receipt.read_text())["valid"] == expected
        checks.append(name)

    check("actual-repeated-descriptor", original, True)
    repeat_span = configure.span(1)
    for name, value in (("missing-runs", 0), ("extra-runs", int(configure[1]) + 1),
                        ("negative-repeat", -1)):
        check(name, replace(repeat_span, value), False)
    overflow = replace(repeat_span, 9223372036854775807).replace(
        "repeat_count = 9223372036854775807 : i32",
        "repeat_count = 9223372036854775807 : i64", 1)
    check("repeat-overflow", overflow, False)
    # The old checker accepted this length because it matched requested bytes
    # while sizes still claimed the full repeated region. Actual BD inner
    # length must agree with the independently checked outer run count.
    check("forged-full-length", replace(spans[1], int(descriptor[1]) * sizes[0]), False)
    changed = sizes.copy()
    changed[0] += 1
    check("forged-outer-dimension", replace(spans[2], ", ".join(map(str, changed))), False)
    changed[0] = sizes[0]
    changed[-1] = -1
    check("negative-dimension", replace(spans[2], ", ".join(map(str, changed))), False)
    strides = [int(x.strip()) for x in descriptor[3].split(",")]
    strides[0] = 9223372036854775807
    check("address-overflow", replace(spans[3], ", ".join(map(str, strides))), False)
    strides[0] = 0
    check("overlapping-repetitions", replace(spans[3], ", ".join(map(str, strides))), False)
    save = {"status": "passed", "checks": checks, "device_submissions": 0,
            "scope": "actual AIE static runtime descriptor byte/address proof"}
    (args.output / "summary.json").write_text(json.dumps(save, indent=2) + "\n")
    print(json.dumps(save))


if __name__ == "__main__":
    main()
