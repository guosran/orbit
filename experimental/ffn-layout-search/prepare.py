"""Prepare a fresh source/input-bound campaign for orbit-layout-search."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import backend


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--recipe',type=Path,required=True)
    ap.add_argument('--case',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--choices',type=int,default=3)
    ap.add_argument('--evaluations',type=int,default=9)
    ap.add_argument('--invocations',type=int,default=64)
    ap.add_argument('--calls',type=int,default=20)
    ap.add_argument('--wall-seconds',type=float,default=900)
    ap.add_argument('--extra-capacity-bytes',type=int,default=512*1024**2)
    a=ap.parse_args()
    if not 1<=a.choices<=256 or min(a.evaluations,a.invocations,a.calls)<=0 or a.wall_seconds<=0 or a.extra_capacity_bytes<0:
        raise ValueError('invalid campaign budgets')
    description=backend.describe(a.recipe)
    manifest_path=a.case.resolve()/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    versions={w['role']:manifest['arrays'][w['role']]['raw_sha256'] for w in description['weights']}
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    def save(name,v):(a.out/name).write_text(json.dumps(v,indent=2)+'\n')
    save('description.json',description)
    save('evaluator-config.json',dict(recipe=str(a.recipe.resolve()),case=str(a.case.resolve()),
         case_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
         baseline_output=str(a.out/'baseline-Y.npy'),warmup=3,calls=a.calls))
    save('search-config.json',dict(description=str(a.out/'description.json'),output=str(a.out/'search'),
         input_versions=versions,max_choices_per_weight=a.choices,max_evaluations=a.evaluations,
         invocations=a.invocations,wall_seconds=a.wall_seconds,extra_capacity_bytes=a.extra_capacity_bytes,
         evaluator_command=[sys.executable,'-B',str(Path(__file__).with_name('evaluate.py').resolve()),
                            '--config',str(a.out/'evaluator-config.json')]))
    print(a.out/'search-config.json')


if __name__=='__main__':main()
