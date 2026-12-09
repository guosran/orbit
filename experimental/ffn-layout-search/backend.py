"""Static-DMA layout lowering for the frozen two-configuration FFN ABI.

This module never opens a device. Shapes, factors and DMA strides come from
the bound recipe/IR and a typed candidate; no packed layout is built in here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


DESCRIPTION_SCHEMA = "orbit.ffn-layout-backend-description.v1"
DEFAULT_PYTHON = "/home/shiran/project/aie-toy/.venv/bin/python"


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _record(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return dict(path=str(path), sha256=h.hexdigest(), bytes=path.stat().st_size)


def _load(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)


def _write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum or value >= 1 << 63:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**63)")
    return value


def _integers(values, name, minimum=0):
    if not isinstance(values, list):
        raise ValueError(f"{name} must be an integer array")
    return [_integer(value, name, minimum) for value in values]


def _numbers(text):
    if not text.strip():
        return []
    return [int(entry.strip()) for entry in text.split(",")]


def _block_end(text, start):
    """Match braces outside MLIR strings/comments, including property braces."""
    depth, quoted, escaped, comment = 0, False, False, False
    for index in range(start, len(text)):
        char = text[index]
        if comment:
            if char == "\n":
                comment = False
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if text[index:index + 2] == "//":
            comment = True
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("unterminated runtime sequence")


# The installed source fixture uses generic DMA op syntax. Accept only this
# explicit, static grammar; unsupported dynamic/custom syntax fails closed.
_RUNTIME = re.compile(r"aie\.runtime_sequence(?:\s+@[\w.$-]+)?\s*\((?P<args>[^{}]*?)\)\s*\{")
_ARG = re.compile(r"\s*(?P<ssa>%[\w.$-]+)\s*:\s*memref<(?P<shape>(?:\d+x)+)(?P<dtype>[\w]+)>\s*(?:,|$)")
_DMA = re.compile(r'(?m)^[ \t]*"aie\.dma_bd"\((?P<ssa>%[\w.$-]+)\)\s*<\{(?P<attrs>[^{}\n]*)\}>\s*:\s*\(memref<(?P<shape>(?:\d+x)+)(?P<dtype>[\w]+)>\)\s*->\s*\(\)[ \t]*$')
_OFFSET = re.compile(r"\bstatic_offset\s*=\s*(?P<value>\d+)\s*:\s*i32\b")
_LENGTH = re.compile(r"\bstatic_len\s*=\s*(?P<value>\d+)\s*:\s*i32\b")
_SIZES = re.compile(r"\bstatic_sizes\s*=\s*array<i64:\s*(?P<value>[\d,\s]*)>")
_STRIDES = re.compile(r"\bstatic_strides\s*=\s*array<i64:\s*(?P<value>[\d,\s]*)>")


def _parse_design(text):
    runtimes = list(_RUNTIME.finditer(text))
    if len(runtimes) != 1:
        raise ValueError("supported design must contain exactly one plain static runtime sequence")
    runtime = runtimes[0]
    end = _block_end(text, runtime.end() - 1)
    arguments, position = [], 0
    argument_text = runtime.group("args")
    while position < len(argument_text):
        argument = _ARG.match(argument_text, position)
        if not argument:
            raise ValueError("unsupported runtime argument grammar")
        arguments.append(dict(index=len(arguments), ssa=argument["ssa"],
                              shape=[int(n) for n in argument["shape"].split("x")[:-1]],
                              dtype=argument["dtype"]))
        position = argument.end()
    by_ssa = {a["ssa"]: a for a in arguments}
    body = text[runtime.end():end - 1]
    matches = list(_DMA.finditer(body))
    if body.count('"aie.dma_bd"') != len(matches) or re.search(r"(?m)^\s*aie\.dma_bd\b", body):
        raise ValueError("unsupported or dynamic runtime DMA syntax")
    walks = []
    for match in matches:
        argument = by_ssa.get(match["ssa"])
        shape = [int(n) for n in match["shape"].split("x")[:-1]]
        if not argument or shape != argument["shape"] or match["dtype"] != argument["dtype"]:
            raise ValueError("runtime DMA operand does not match a declared argument")
        fields = {}
        for name, pattern in [("offset", _OFFSET), ("length", _LENGTH),
                              ("sizes", _SIZES), ("strides", _STRIDES)]:
            values = list(pattern.finditer(match["attrs"]))
            if len(values) != 1:
                raise ValueError(f"DMA needs exactly one static {name}")
            fields[name] = (_numbers(values[0]["value"]) if name in ("sizes", "strides")
                            else int(values[0]["value"]))
        if not fields["sizes"] or len(fields["sizes"]) != len(fields["strides"]) or any(n <= 0 for n in fields["sizes"]):
            raise ValueError("invalid DMA sizes/strides")
        absolute_start = runtime.end() + match.start()
        absolute_end = runtime.end() + match.end()
        walks.append(dict(index=len(walks), argument_index=argument["index"],
                          **fields, _start=absolute_start, _end=absolute_end))
    return arguments, walks


def describe(recipe):
    """Describe and hash-bind source arguments and every static weight DMA walk."""
    recipe_path = Path(recipe).resolve(strict=True)
    value = _load(recipe_path)
    # This is an explicit realization boundary, not a general graph compiler.
    roles = ["X", "Wgate", "Wup", "Wdown", "intermediate", "Y"]
    calls = [dict(design="front", argument_indices=[0, 1, 2, 4]),
             dict(design="down", argument_indices=[4, 3, 5])]
    if value.get("roles") != roles or value.get("calls") != calls or len(value.get("arguments", [])) != len(roles):
        raise ValueError("backend requires the frozen six-buffer, front/down two-configuration ABI")
    shapes = [_integers(shape, "ABI shape", 1) for shape in value["arguments"]]
    if any(not shape or math.prod(shape) >= 1 << 63 for shape in shapes):
        raise ValueError("ABI shape exceeds bounded element address space")
    if [d.get("name") for d in value.get("designs", [])] != ["front", "down"]:
        raise ValueError("recipe designs must be exactly front then down")
    description = dict(schema=DESCRIPTION_SCHEMA, recipe=_record(recipe_path),
                       backend=_record(__file__),
                       abi=dict(roles=roles, arguments=shapes, calls=calls),
                       designs=[], weights=[], arithmetic_objects=[])
    object_names = set()
    for design, call in zip(value["designs"], calls):
        records = {}
        for key in ["mlir", "kernels"]:
            expected = design[key]
            actual = _record(expected["path"])
            if any(actual.get(field) != expected.get(field) for field in ["sha256", "bytes"]):
                raise ValueError(f"recipe {design['name']} {key} identity differs from source")
            records[key] = actual
        text = Path(records["mlir"]["path"]).read_text()
        object_names.update(re.findall(r'\blink_with\s*=\s*"([^"\n]+)"', text))
        arguments, walks = _parse_design(text)
        if len(arguments) != len(call["argument_indices"]):
            raise ValueError("runtime/recipe argument count differs")
        for argument, global_index in zip(arguments, call["argument_indices"]):
            if argument["shape"] != shapes[global_index] or argument["dtype"] != "bf16":
                raise ValueError("runtime arguments must match the frozen BF16 ABI")
        description["designs"].append(dict(name=design["name"], **records,
                                           runtime_arguments=arguments))
        if design["name"] == "front":
            for role in ["Wgate", "Wup"]:
                global_index = roles.index(role)
                local_index = call["argument_indices"].index(global_index)
                weight_walks = [{k: v for k, v in walk.items()
                                 if not k.startswith("_") and k != "argument_index"}
                                for walk in walks if walk["argument_index"] == local_index]
                if not weight_walks:
                    raise ValueError("static weight has no runtime DMA reads")
                description["weights"].append(dict(role=role, argument_index=global_index,
                                                    design="front", local_argument_index=local_index,
                                                    shape=shapes[global_index], dtype="bf16", walks=weight_walks))
    for name in sorted(object_names):
        if Path(name).name != name or not name.endswith(".o"):
            raise ValueError("frozen ABI requires basename-only external object references")
        description["arithmetic_objects"].append(dict(name=name, **_record(recipe_path.parent / "full-reset-elf" / name)))
    description["helper_scripts"] = {name: _record(recipe_path.parent / filename)
                                      for name, filename in [("compose", "compose.py"),
                                                             ("compile", "compile_full_reset.py")]}
    description["source_identity"] = _json_hash(description)
    return description


def _verify_arithmetic_objects(baseline_objects, directory):
    comparisons = []
    for original in baseline_objects:
        built = _record(Path(directory) / original["name"])
        if any(built[field] != original[field] for field in ["sha256", "bytes"]):
            raise ValueError(f"compiled arithmetic object differs from baseline: {original['name']}")
        comparisons.append(dict(name=original["name"], original=original,
                                compiled=built, byte_identical=True))
    return comparisons


def _layout_map(layout, shape):
    if not isinstance(layout, dict) or set(layout) != {"kind", "axis_factors", "axis_order"} or layout["kind"] != "split-permutation":
        raise ValueError("candidate needs a typed integer split-permutation layout")
    factors = layout["axis_factors"]
    if not isinstance(factors, list) or len(factors) != len(shape):
        raise ValueError("candidate factor rank differs from logical shape")
    canonical, dimensions, divisors = [], [], []
    for dimension, (extent, entries) in enumerate(zip(shape, factors)):
        entries = _integers(entries, "axis factors", 1)
        if not entries or math.prod(entries) != extent:
            raise ValueError("candidate factors do not preserve original logical dimensions")
        divisor = extent
        for factor in entries:
            divisor //= factor
            canonical.append(factor)
            dimensions.append(dimension)
            divisors.append(divisor)
    order = _integers(layout["axis_order"], "axis order")
    if sorted(order) != list(range(len(canonical))):
        raise ValueError("candidate axis order is not a complete permutation")
    physical_strides, stride = {}, 1
    for axis in reversed(order):
        physical_strides[axis] = stride
        stride *= canonical[axis]
    logical_strides, stride = [], 1
    for extent in reversed(shape):
        logical_strides.append(stride)
        stride *= extent
    logical_strides.reverse()
    return canonical, dimensions, divisors, physical_strides, logical_strides


def _prove_walk(shape, layout, old, new, chunk_elements):
    """Exhaustive independent mixed-radix address oracle; bounded host memory."""
    import numpy as np

    canonical, dimensions, divisors, physical_strides, logical_strides = _layout_map(layout, shape)
    sizes = old["sizes"]
    elements, count = math.prod(shape), math.prod(sizes)
    if count >= 1 << 63:
        raise ValueError("DMA iteration domain exceeds bounded signed address arithmetic")
    for walk in [old, new]:
        if walk["offset"] + sum((size - 1) * stride for size, stride in zip(sizes, walk["strides"])) >= elements:
            raise ValueError("DMA walk escapes its complete weight allocation")
    for begin in range(0, count, chunk_elements):
        residual = np.arange(begin, min(begin + chunk_elements, count), dtype=np.int64)
        logical = np.full(residual.shape, old["offset"], dtype=np.int64)
        actual = np.full(residual.shape, new["offset"], dtype=np.int64)
        for size, old_stride, new_stride in zip(reversed(sizes), reversed(old["strides"]), reversed(new["strides"])):
            digit = residual % size
            residual //= size
            logical += digit * old_stride
            actual += digit * new_stride
        expected = np.zeros(logical.shape, dtype=np.int64)
        for axis, factor in enumerate(canonical):
            dimension = dimensions[axis]
            coordinate = (logical // logical_strides[dimension]) % shape[dimension]
            expected += ((coordinate // divisors[axis]) % factor) * physical_strides[axis]
        if not np.array_equal(expected, actual):
            mismatch = int(np.flatnonzero(expected != actual)[0])
            raise ValueError(f"rewritten DMA differs from typed layout at walk ordinal {begin + mismatch}")
    return count


_VERIFY_AIE = r'''
from pathlib import Path
import sys
from aie.ir import Context, Location, Module
from aie.dialects.aie import DeviceOp, RuntimeSequenceOp
with Context(), Location.unknown():
    modules = [Module.parse(Path(path).read_text()) for path in sys.argv[1:]]
    for module in modules:
        assert module.operation.verify()
    def nonruntime(module):
        devices = [op for op in module.body.operations if isinstance(op, DeviceOp)]
        assert len(devices) == 1
        return [str(op) for op in devices[0].regions[0].blocks[0].operations
                if not isinstance(op, RuntimeSequenceOp)]
    assert nonruntime(modules[0]) == nonruntime(modules[1])
'''


def materialize(recipe, candidateJSON, out, compile=False, *, python=None,
                timeout_seconds=120, chunk_elements=1 << 18):
    """Rewrite/prove the complete typed candidate, optionally compose+compile.

    out must be a new directory (the caller can place it on tmpfs). No packed
    weights or device executions are produced. All subprocesses use argv lists.
    """
    description = describe(recipe)
    candidate = _load(candidateJSON)
    if not isinstance(candidate, dict) or set(candidate) - {"id", "source_identity", "weights"}:
        raise ValueError("unknown candidate fields")
    if candidate.get("source_identity") != description["source_identity"]:
        raise ValueError("candidate is not bound to this recipe/source identity")
    weights = candidate.get("weights")
    if not isinstance(weights, list) or len(weights) != len(description["weights"]):
        raise ValueError("candidate must cover every static front weight")
    by_argument = {}
    for weight in weights:
        if not isinstance(weight, dict) or set(weight) != {"argument_index", "layout", "walks"}:
            raise ValueError("candidate weight needs argument_index/layout/walks")
        argument = _integer(weight["argument_index"], "weight argument index")
        if argument in by_argument:
            raise ValueError("duplicate candidate weight argument")
        by_argument[argument] = weight
    if set(by_argument) != {weight["argument_index"] for weight in description["weights"]}:
        raise ValueError("candidate targets an unsupported ABI argument")
    _integer(chunk_elements, "proof chunk size", 1)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    python = str(python or os.environ.get("ORBIT_FFN_PYTHON", DEFAULT_PYTHON))
    receipt = dict(schema="orbit.ffn-layout-materialization.v1", status="validating",
                   source_identity=description["source_identity"], candidate_identity=_json_hash(candidate),
                   device_executed=False, compiled=False, proof=[], stages=[], sources=description)
    _write(out / "candidate.json", candidate)
    _write(out / "description.json", description)
    started = time.monotonic()

    def unchanged():
        if describe(recipe)["source_identity"] != description["source_identity"]:
            raise ValueError("bound recipe/IR/kernel/helper source changed during materialization")

    def run(stage, argv):
        unchanged()
        begin = time.monotonic()
        with (out / (stage + ".log")).open("w") as log:
            process = subprocess.run(argv, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=timeout_seconds, check=False)
        receipt["stages"].append(dict(stage=stage, argv=argv, exit_code=process.returncode,
                                       elapsed_seconds=time.monotonic() - begin))
        unchanged()
        if process.returncode:
            raise RuntimeError(f"{stage} failed; see {out / (stage + '.log')}")

    try:
        front = description["designs"][0]
        original = Path(front["mlir"]["path"]).read_text()
        _, parsed = _parse_design(original)
        by_index = {walk["index"]: walk for walk in parsed}
        replacements, proof_cache = {}, {}
        for weight in description["weights"]:
            chosen = by_argument[weight["argument_index"]]
            _layout_map(chosen["layout"], weight["shape"])
            new_walks = chosen["walks"]
            if not isinstance(new_walks, list) or len(new_walks) != len(weight["walks"]):
                raise ValueError("candidate must rewrite every walk of each selected weight")
            indexed = {}
            for walk in new_walks:
                if not isinstance(walk, dict) or set(walk) != {"index", "offset", "sizes", "strides"}:
                    raise ValueError("candidate walk needs index/offset/sizes/strides")
                index = _integer(walk["index"], "DMA index")
                if index in indexed:
                    raise ValueError("duplicate candidate DMA index")
                indexed[index] = walk
            if set(indexed) != {walk["index"] for walk in weight["walks"]}:
                raise ValueError("candidate cannot change or omit DMA ownership")
            for old in weight["walks"]:
                new = indexed[old["index"]]
                _integer(new["offset"], "DMA offset")
                _integers(new["sizes"], "DMA sizes", 1)
                _integers(new["strides"], "DMA strides")
                if new["sizes"] != old["sizes"] or len(new["strides"]) != len(old["strides"]):
                    raise ValueError("candidate must preserve DMA sizes and dimensionality")
                key = _json_hash(dict(shape=weight["shape"], layout=chosen["layout"],
                                      old={k: old[k] for k in ["offset", "sizes", "strides"]},
                                      new={k: new[k] for k in ["offset", "sizes", "strides"]}))
                cached = key in proof_cache
                if not cached:
                    proof_cache[key] = _prove_walk(weight["shape"], chosen["layout"], old, new, chunk_elements)
                receipt["proof"].append(dict(argument_index=weight["argument_index"], index=old["index"],
                                              proof_identity=key, elements=proof_cache[key], reused=cached))
                raw = by_index[old["index"]]
                old_text = original[raw["_start"]:raw["_end"]]
                new_text = _OFFSET.sub(lambda m: m.group(0).replace(m["value"], str(new["offset"]), 1), old_text, count=1)
                new_text = _STRIDES.sub(lambda m: "static_strides = array<i64: " + ", ".join(map(str, new["strides"])) + ">", new_text, count=1)
                # Only the permitted numeric offset/stride fields can differ.
                def skeleton(text):
                    return _STRIDES.sub("static_strides = <rewritten>", _OFFSET.sub("static_offset = <rewritten>", text))
                if skeleton(old_text) != skeleton(new_text):
                    raise ValueError("rewrite changed fields outside offset/strides")
                replacements[old["index"]] = new_text
        modified = original
        for index in sorted(replacements, key=lambda index: by_index[index]["_start"], reverse=True):
            walk = by_index[index]
            modified = modified[:walk["_start"]] + replacements[index] + modified[walk["_end"]:]
        _, reparsed = _parse_design(modified)
        if len(reparsed) != len(parsed):
            raise ValueError("rewrite changed DMA operation count")
        for old, new in zip(parsed, reparsed):
            for field in ["argument_index", "length", "sizes"]:
                if old[field] != new[field]:
                    raise ValueError("rewrite changed immutable DMA semantics")
            if old["index"] not in replacements and any(old[k] != new[k] for k in ["offset", "strides"]):
                raise ValueError("rewrite changed an untargeted DMA")
        rewritten_path = out / "front.mlir"
        rewritten_path.write_text(modified)
        run("verify-aie", [python, "-c", _VERIFY_AIE, front["mlir"]["path"], str(rewritten_path)])
        new_recipe = _load(recipe)
        new_recipe["designs"][0]["mlir"] = _record(rewritten_path)
        # Bind unchanged down IR and both kernel manifests by their real paths.
        for design, bound in zip(new_recipe["designs"], description["designs"]):
            design["kernels"] = bound["kernels"]
            if design["name"] == "down":
                design["mlir"] = bound["mlir"]
        recipe_out = out / "recipe.json"
        _write(recipe_out, new_recipe)
        receipt.update(status="proved", rewritten_front=_record(rewritten_path),
                       recipe=_record(recipe_out), unique_proof_walks=len(proof_cache),
                       unique_proof_elements=sum(proof_cache.values()),
                       immutable_nonruntime_ops_verified=True,
                       runtime_change_scope="target weight DMA offset/strides only; other source bytes identical")
        if compile:
            run("compose", [python, description["helper_scripts"]["compose"]["path"],
                            "--recipe", str(recipe_out), "--out", str(out / "composition")])
            run("compile", [python, description["helper_scripts"]["compile"]["path"],
                            "--mlir", str(out / "composition" / "composed.mlir"), "--kernels",
                            *[design["kernels"]["path"] for design in description["designs"]],
                            "--out", str(out / "full-reset-elf")])
            object_comparisons = _verify_arithmetic_objects(
                description["arithmetic_objects"], out / "full-reset-elf")
            receipt.update(status="compiled", compiled=True,
                           elf=_record(out / "full-reset-elf" / "design.elf"),
                           arithmetic_objects=object_comparisons)
        unchanged()
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        _write(out / "materialization.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    describe_parser = commands.add_parser("describe")
    describe_parser.add_argument("recipe", type=Path)
    describe_parser.add_argument("--out", type=Path)
    materialize_parser = commands.add_parser("materialize")
    materialize_parser.add_argument("recipe", type=Path)
    materialize_parser.add_argument("candidate", type=Path)
    materialize_parser.add_argument("out", type=Path)
    materialize_parser.add_argument("--compile", action="store_true")
    materialize_parser.add_argument("--python", default=DEFAULT_PYTHON)
    args = parser.parse_args()
    if args.command == "describe":
        result = describe(args.recipe)
        if args.out:
            _write(args.out, result)
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
    else:
        result = materialize(args.recipe, args.candidate, args.out, compile=args.compile, python=args.python)
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
