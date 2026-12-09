"""Fresh-process full-plan cost callback for orbit-layout-search.

Never imports archived timing numbers. A candidate is lowered/proved/compiled,
then its whole FFN entry is measured. This adapter targets the explicitly bound
STREAM front/down ABI, not arbitrary ProgramGraph operators.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
import backend


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def load(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('result', type=Path)
    a = parser.parse_args()
    started = time.monotonic()
    result = dict(feasibility_known=False, feasible=False, message='incomplete', evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        config, candidate = load(a.config), load(a.candidate)
        recipe = Path(config['recipe'])
        case = Path(config['case'])
        manifest_path = case / 'manifest.json'
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != config['case_manifest_sha256']:
            raise ValueError('bound input manifest changed')
        manifest = load(manifest_path)
        description = backend.describe(recipe)
        if description['source_identity'] != candidate['source_identity']:
            raise ValueError('candidate source does not match actual code and helper identities')
        versions = {w['role']: manifest['arrays'][w['role']]['raw_sha256'] for w in description['weights']}
        if candidate['input_versions'] != versions:
            raise ValueError('candidate input versions do not match measured immutable tensors')
        keys = [description['source_identity'] + ':' + versions[w['role']] for w in description['weights']]
        if candidate['source_version_keys'] != keys:
            raise ValueError('production search version keys changed')
        # Keep backend acceptance intentionally strict; search metadata is not IR.
        lowered = {k: candidate[k] for k in ['id', 'source_identity']}
        lowered['weights'] = [dict(argument_index=w['argument_index'], layout=w['layout'],
                                  walks=[{k: v[k] for k in ['index', 'offset', 'sizes', 'strides']}
                                         for v in w['walks']]) for w in candidate['weights']]
        write(a.result.parent / 'backend-candidate.json', lowered)
        before = time.monotonic()
        receipt = backend.materialize(recipe, lowered, a.result.parent / 'artifact', compile=True)
        result['materialization_seconds'] = time.monotonic() - before
        result['materialization'] = str(a.result.parent / 'artifact' / 'materialization.json')
        from measure import measure
        baseline = all(w['layout']['axis_order'] == list(range(sum(len(f) for f in w['layout']['axis_factors'])))
                       for w in lowered['weights'])
        expected = Path(config['baseline_output'])
        provenance_path = expected.with_suffix('.provenance.json')
        baseline_binding = dict(source_identity=description['source_identity'], input_versions=versions,
                                case_manifest_sha256=config['case_manifest_sha256'])
        if baseline and (expected.exists() or provenance_path.exists()):
            raise ValueError('baseline output must be fresh for this campaign')
        if not baseline:
            if not expected.is_file() or not provenance_path.is_file():
                raise ValueError('baseline was not successfully measured in this campaign')
            previous = load(provenance_path)
            if (any(previous.get(k) != v for k, v in baseline_binding.items()) or
                    previous['output_sha256'] != hashlib.sha256(expected.read_bytes()).hexdigest()):
                raise ValueError('baseline provenance does not match source/case/versions/output')
        measurement = measure(Path(receipt['elf']['path']), load(receipt['recipe']['path']), lowered,
                              case, a.result.parent / 'measurement', warmup=config.get('warmup', 3),
                              calls=config.get('calls', 20), expected=None if baseline else expected)
        write(a.result.parent / 'measurement-result.json', measurement)
        # The measurement schema is verified here, rather than assuming a timing
        # returned from a process means that its numerical gates passed.
        passed = measurement['pass']
        if passed and baseline:
            expected.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(measurement['output_path'], expected)
            write(provenance_path, {**baseline_binding, 'output_sha256':hashlib.sha256(expected.read_bytes()).hexdigest(),
                                    'elf':receipt['elf'], 'measurement':str(a.result.parent / 'measurement-result.json')})
        result.update(feasibility_known=True, feasible=passed,
                      message='full-address proof, compiled complete FFN, full output/math gates passed' if passed else 'actual numerical gate failed',
                      measurement=str(a.result.parent / 'measurement-result.json'),
                      elf=receipt['elf'], median_ms=measurement['median_ms'],
                      packing_copy_ms=measurement['packing_copy_ms'])
        if passed:
            horizon = candidate['invocations']
            result['cost_ms'] = measurement['packing_copy_ms'] + horizon * measurement['median_ms']
            result['objective'] = dict(invocations=horizon, scope='once pack + N times preuploaded complete host:sequence; upload/download excluded',
                                       actual_single_request_cold_latency=False)
    except Exception as exc:
        result.update(message=str(exc), exception=type(exc).__name__, traceback=traceback.format_exc())
        # Compiler/runtime/IO failures are unknown, not infeasibility proofs.
    finally:
        result['worker_seconds'] = time.monotonic() - started
        write(a.result, result)
        print(json.dumps({k: v for k, v in result.items() if k in ['feasible', 'cost_ms', 'message', 'worker_seconds']}), flush=True)


if __name__ == '__main__':
    main()
