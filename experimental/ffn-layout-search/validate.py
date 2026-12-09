"""Freeze a searched layout and compare fresh full-FFN processes on held-out cases.

The selected layout is never retuned here. Numerical qualification uses two
profiles x three seeds. A cancellation-stress case is retained separately as a
precision diagnostic, not silently removed from the results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--search', type=Path, required=True)
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--calls', type=int, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = load(args.search / 'search.json')
    if not report['has_best']:
        raise ValueError('search has no measured incumbent')
    best = report['best_assignment']
    winner = next(e for e in report['evaluations'] if e['choice_indices'] == best)
    baseline = next(e for e in report['evaluations'] if all(i == 0 for i in e['choice_indices']))
    arms = {'baseline': args.search / baseline['id'], 'orbit': args.search / winner['id']}
    domain = load(args.search / 'domain.json')
    greedy = [min(range(len(g['candidates'])), key=lambda i:g['candidates'][i]['hint_contiguous_runs']) for g in domain['groups']]
    greedy_record = next((e for e in report['evaluations'] if e['choice_indices'] == greedy), None)
    if greedy_record is not None and greedy != best:
        arms['access-greedy'] = args.search / greedy_record['id']
    if arms['baseline'] == arms['orbit']:
        raise ValueError('search did not find a different candidate')
    records = []
    frozen = {}
    for arm, root in arms.items():
        receipt = load(root / 'artifact/materialization.json')
        if receipt['status'] != 'compiled':
            raise ValueError('missing compiled artifact')
        elf = Path(receipt['elf']['path'])
        if hashlib.sha256(elf.read_bytes()).hexdigest() != receipt['elf']['sha256']:
            raise ValueError('compiled ELF changed')
        frozen[arm] = dict(elf=receipt['elf'], recipe=receipt['recipe']['path'],
                           candidate=str(root / 'backend-candidate.json'))
    save(args.out / 'frozen.json', dict(arms=frozen, selected_assignment=best,
          search_sha256=hashlib.sha256((args.search/'search.json').read_bytes()).hexdigest()))
    profiles = ['small-normal', 'signed-sparse-noncancelling-routing']
    cases = [(p, seed, False) for p in profiles for seed in [20261130, 20261131, 20261132]]
    cases += [('balanced-four-branch-cancellation-stress', seed, True) for seed in [20261130, 20261131, 20261132]]
    start = time.monotonic()
    for profile, seed, diagnostic in cases:
        case = args.inputs / f'{profile}-{seed}'
        expected = None
        order = ['baseline'] + ([a for a in arms if a != 'baseline'] if seed % 2 == 0 else
                                  list(reversed([a for a in arms if a != 'baseline'])))
        for arm in order:
            out = args.out / f'{profile}-{seed}-{arm}'
            f = frozen[arm]
            argv = [sys.executable, '-B', str(Path(__file__).with_name('measure.py')),
                    '--elf', f['elf']['path'], '--recipe', f['recipe'],
                    '--candidate', f['candidate'], '--case', str(case), '--out', str(out),
                    '--warmup', '0' if diagnostic else '10', '--calls', '2' if diagnostic else str(args.calls)]
            if expected is not None:
                argv += ['--expected', expected]
            with (args.out / (out.name + '.log')).open('w') as log:
                proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            summary = load(out/'summary.json') if (out/'summary.json').exists() else None
            row = dict(profile=profile, seed=seed, arm=arm, diagnostic=diagnostic,
                       exit_code=proc.returncode, summary=str(out/'summary.json'), result=summary)
            records.append(row)
            save(args.out / 'results.json', dict(records=records, wall_seconds=time.monotonic()-start,
                 scope='frozen layouts; full FFN, three seeds per profile; stress failures retained separately'))
            print(json.dumps(dict(profile=profile,seed=seed,arm=arm,diagnostic=diagnostic,
                  passed=summary['pass'] if summary else False,median_ms=summary['median_ms'] if summary else None)),flush=True)
            if summary is None or (not diagnostic and (proc.returncode or not summary['pass'])):
                raise RuntimeError('held-out validation failed; campaign stopped with full evidence')
            if arm == 'baseline':
                expected = summary['output_path']
    save(args.out/'complete.json',dict(qualified=all(r['result']['pass'] for r in records if not r['diagnostic']),
         stress_pass=all(r['result']['pass'] for r in records if r['diagnostic']),
         cases=len(cases), processes=len(records), wall_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
