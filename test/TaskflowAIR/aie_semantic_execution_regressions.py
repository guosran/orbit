#!/usr/bin/env python3
"""CPU-only arithmetic equivalence and unconditional execution regressions.

The concrete AIE fixture supplies a complete valid DMA/lock/runtime protocol.
Only its scalar body changes; negative cases must reach the semantic checker.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


SOURCE = r'''module {
 func.func @copy(%A: memref<1x2048xf32> {orbit.role="input", orbit.name="A"},
                 %C: memref<1x2048xf32> {orbit.role="output", orbit.name="C"}) attributes {orbit.noalias} {
  %done = taskflow.task @copy will_reads(%A:memref<1x2048xf32>) will_writes(%C:memref<1x2048xf32>) [original_read_memrefs(%A:memref<1x2048xf32>),original_write_memrefs(%C:memref<1x2048xf32>)] :(memref<1x2048xf32>,memref<1x2048xf32>)->memref<1x2048xf32> {
  ^bb0(%a:memref<1x2048xf32>,%c:memref<1x2048xf32>):
   affine.for %i=0 to 1 { affine.for %j=0 to 2048 {
    %v=affine.load %a[%i,%j]:memref<1x2048xf32>
    EXPRESSION
    affine.store %sum,%c[%i,%j]:memref<1x2048xf32>
   }}
   taskflow.yield done_writes(%c:memref<1x2048xf32>)
  }
  return
 }
}
'''
RELU_SOURCE = """%zero = arith.constant 0.0 : f32
    %positive = arith.cmpf ogt, %v, %zero : f32
    %sum = arith.select %positive, %v, %zero : f32"""
RELU_ACTUAL = """%zero = "arith.constant"() <{value = 0.0 : f32}> : () -> f32
          %positive = "arith.cmpf"(%21, %zero) <{predicate = 2 : i64, fastmath = #arith.fastmath<none>}> : (f32, f32) -> i1
          %sum = "arith.select"(%positive, %21, %zero) : (i1, f32, f32) -> f32"""
ARITHMETIC_GUARD = "actual scalar arithmetic/dataflow/constants differ"
CONTROL_GUARD = "unsupported actual core control flow"


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    assert old != new
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix='orbit-aie-semantics-'))
    output.mkdir(parents=True, exist_ok=True)
    fixture = (Path(__file__).parent / 'fixtures/serial-copy-final.mlir').read_text()
    store = '"memref.store"(%21, %20, %18, %arg5)'

    def implementation(expression):
        return replace_once(fixture, store, expression + '\n          ' + store.replace('%21', '%sum', 1))

    config = output / 'config.json'
    config.write_text(json.dumps(dict(generic_air=dict(tile_sizes=[1, 256]))))
    checks = []

    def run(name, source_expression, actual, diagnostic=None):
        source = output / (name + '.source.mlir')
        source.write_text(SOURCE.replace('EXPRESSION', source_expression))
        candidate = output / (name + '.aie.mlir')
        candidate.write_text(actual)
        receipt = output / (name + '.json')
        command = [str(args.tool.resolve()), str(source), '--target-config=' + str(config),
                   '--check-aie=' + str(candidate), '--implementation-output=' + str(receipt)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        (output / (name + '.command.json')).write_text(json.dumps(command, indent=2) + '\n')
        (output / (name + '.stderr')).write_text(result.stderr)
        if diagnostic is None:
            assert result.returncode == 0, (name, result.stderr)
            assert json.loads(receipt.read_text())['valid']
        else:
            assert result.returncode > 0 and diagnostic in result.stderr, (name, result.returncode, result.stderr)
        checks.append(name)

    relu = implementation(RELU_ACTUAL)
    run('relu-valid', RELU_SOURCE, relu)
    run('relu-predicate', RELU_SOURCE,
        replace_once(relu, 'predicate = 2 : i64', 'predicate = 4 : i64'), ARITHMETIC_GUARD)
    run('relu-fastmath', RELU_SOURCE,
        replace_once(relu, '#arith.fastmath<none>', '#arith.fastmath<fast>'), ARITHMETIC_GUARD)
    run('relu-metadata', RELU_SOURCE,
        replace_once(relu, '>}> : (f32, f32) -> i1', '>}> {orbit.debug = "lowered"} : (f32, f32) -> i1'))

    double_source = '%sum = arith.addf %v, %v : f32'
    double_actual = '%sum = "arith.addf"(%21, %21) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32'
    double = implementation(double_actual)
    run('add-valid', double_source, double)
    run('add-fastmath', double_source,
        replace_once(double, '#arith.fastmath<none>', '#arith.fastmath<fast>'), ARITHMETIC_GUARD)
    run('matching-fastmath', double_source.replace(' : f32', ' fastmath<fast> : f32'),
        replace_once(double, '#arith.fastmath<none>', '#arith.fastmath<fast>'))

    narrow_source = '%narrow = arith.truncf %v : f32 to f16\n    %sum = arith.extf %narrow : f16 to f32'
    narrow_actual = '%narrow = "arith.truncf"(%21) : (f32) -> f16\n          %sum = "arith.extf"(%narrow) : (f16) -> f32'
    narrow = implementation(narrow_actual)
    run('narrow-valid', narrow_source, narrow)
    run('narrow-result-type', narrow_source, narrow.replace('f16', 'bf16'), ARITHMETIC_GUARD)

    start = '        "aie.use_lock"(%4, %14)'
    end = '        "aie.use_lock"(%5, %14) <{action = 1 : i32}> : (index, i32) -> ()'
    for value in ['false', 'true']:
        guarded = replace_once(relu, start,
                               '        %condition = arith.constant ' + value + '\n        scf.if %condition {\n' + start)
        guarded = replace_once(guarded, end, end + '\n        }')
        run('conditional-' + value, RELU_SOURCE, guarded, CONTROL_GUARD)
    run('unknown-side-effect', RELU_SOURCE,
        replace_once(relu, start, '        "orbit.unmodeled_side_effect"() : () -> ()\n' + start), CONTROL_GUARD)
    run('unreachable-extra-block', RELU_SOURCE,
        replace_once(relu, '    }) {air.herd_local_id',
                     '    ^unused:\n      "aie.end"() : () -> ()\n    }) {air.herd_local_id'), CONTROL_GUARD)
    summary = dict(status='passed', checks=checks, device_submissions=0)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
