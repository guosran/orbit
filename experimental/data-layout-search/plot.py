#!/usr/bin/env python3
"""Run the actual C++ planner and plot a conditional, archived-profile model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tool', type=Path, required=True)
parser.add_argument('--output', type=Path, default=root / 'docs/evidence/orbit-data-layout-search-20261201')
args = parser.parse_args()
source = root / 'docs/evidence/orbit-sda-data-motivation-20261201/results.json'
parameters = json.loads(source.read_text())['amortization']
result = json.loads(subprocess.check_output([str(args.tool.resolve())], text=True))
assert len(result['rows']) == 256
for row in result['rows']:
    setup = max(parameters['pack_hash_ms_range'] if row['include_hash'] else parameters['pack_ms_range'])
    baseline = parameters['baseline_ms'] * row['invocations']
    packed = setup + parameters['packed_ms'] * row['invocations']
    expected = min(baseline, packed) if row['extra_copy_space'] else baseline
    assert abs(row['setup_ms'] - setup) < 1e-9
    assert abs(row['scenario_ms'] - expected) < 1e-8
    assert row['evaluated'] == 2 and row['finite_domain_optimum']
result['parameter_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
result['executable_sha256'] = hashlib.sha256(args.tool.read_bytes()).hexdigest()
result['first_packed_call'] = {
    'copy_only': min(row['invocations'] for row in result['rows']
                     if row['extra_copy_space'] and not row['include_hash'] and row['selected'] == 'packed'),
    'copy_and_hash': min(row['invocations'] for row in result['rows']
                         if row['extra_copy_space'] and row['include_hash'] and row['selected'] == 'packed')}
args.output.mkdir(parents=True, exist_ok=True)
(args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), layout='constrained')
for include_hash, label, color in [(False, 'Packing only', '#2563eb'), (True, 'Packing + validation hash', '#d97706')]:
    rows = [row for row in result['rows'] if row['extra_copy_space'] and row['include_hash'] == include_hash]
    axes[0].plot([r['invocations'] for r in rows], [r['baseline_ms'] - r['scenario_ms'] for r in rows], label=label, color=color)
    axes[1].step([r['invocations'] for r in rows], [r['selected'] == 'packed' for r in rows], where='post', label=label, color=color)
axes[0].set(xlabel='Repeated invocations', ylabel='Modeled total time saved (ms)', title='Actual planner result; archived timing inputs')
axes[0].legend(frameon=False)
axes[1].axhline(0, color='#64748b', linestyle='--', label='No space for additional copy')
axes[1].set(xlabel='Repeated invocations', yticks=[0, 1], yticklabels=['Row-major', 'Packed'], ylim=(-0.15, 1.35), title='Chosen layout changes with setup and capacity')
axes[1].legend(frameon=False, loc='upper left', fontsize=8)
for ax in axes:
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Conditional serial model — no new device measurement', fontsize=11)
fig.savefig(args.output / 'choices.png', dpi=170)
fig.savefig(args.output / 'choices.pdf')
print(json.dumps({'verified_scenarios': 256, 'first_packed_call': result['first_packed_call'], 'max_search_wall_ms': max(r['search_wall_ms'] for r in result['rows'])}))
