#!/usr/bin/env python3
"""Run the native search driver: task/axis pages, local choices and replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--tool', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
root = Path(__file__).resolve().parents[2]
source = a.output / 'source.mlir'
text = (root / 'test/TaskflowGeneric/fixtures/heterogeneous-matrix-relu.mlir').read_text()
source.write_text(text.replace('16x16', '12x12').replace('to 16', 'to 12'))
config = {
    'target_version': 'task-local-search-domain-v1',
    'generic_air': {
        'capacity_bytes': 1048576,
        'capabilities': {'tile_alignment': [1, 1, 1],
                         'implementations': [{'kind': 'scalar', 'lanes': 1}]},
        'theoretical': {'launch_ms': .1, 'per_scalar_operation_ms': .000001,
                        'per_transfer_byte_ms': .0000001},
    },
    'native_auto_candidates': {'mode': 'tiling-only', 'tile_scope': 'task',
                               'max_tile_proposals': 5},
}
path = a.output / 'target.json'
path.write_text(json.dumps(config))
directory = a.output / 'search'
command = [str(a.tool), str(source), '--search', '--backend=air',
           '--tile-m=12', '--tile-n=12', '--tile-k=12',
           f'--target-config={path}', f'--search-output={directory}',
           '--max-rounds=11', '--max-candidates=128', '--beam-width=1']

def run(name, cmd, success=True):
    result = subprocess.run(cmd, text=True, capture_output=True)
    (a.output / f'{name}.stderr').write_text(result.stderr)
    assert (result.returncode == 0) == success, (name, result.stderr)

run('search', command)
report = json.loads((directory / 'search.json').read_text())
# Round one contains only unchanged whole extents. That empty page must not
# terminate the search before the other sizes and tasks become visible.
assert len(report['selections']) == 11
rows = {row['search_key']: row for row in report['archive']}
assert any(row['round'] >= 10 for row in rows.values())
assert all(not row['parent'] or row['action'].startswith('auto_task_tiles_')
           for row in rows.values())
ranks, nonpowers = set(), set()
for row in rows.values():
    location = directory / 'candidates' / row['search_key']
    assert hashlib.sha256((location / 'taskflow.mlir').read_bytes()).hexdigest() == row['search_key']
    if row['status'] != 'passed' or not row['parent']:
        continue
    mapping = json.loads((location / 'mapping-result.json').read_text())['best_plan']
    choices = {item['task']: item['sizes'] for item in mapping['task_tile_sizes']}
    parent_location = directory / 'candidates' / row['parent']
    parent_mapping = json.loads((parent_location / 'mapping-result.json').read_text())['best_plan']
    previous = {item['task']: item['sizes']
                for item in parent_mapping.get('task_tile_sizes', [])}
    selected = int(row['action'].split('_')[3])
    # Accumulated actions may leave entries for both tasks. Only the selected
    # entry changes; inherited choices must survive byte-for-byte as values.
    for task in set(choices) | set(previous):
        if task != selected:
            assert choices.get(task) == previous.get(task), (row['action'], previous, choices)
    choice = choices[selected]
    ranks.add(len(choice))
    nonpowers.update(set(choice) & {3, 5, 6, 9})
assert ranks == {2, 3}, ranks
assert nonpowers == {3, 5, 6, 9}, nonpowers
proposals = json.loads((directory / 'automatic-proposals.json').read_text())
task_rows = [row for page in proposals['parents'].values() for row in page
             if row.get('kind') == 'task-tiling']
assert task_rows and all(row['enumeration_complete'] is False for row in task_rows)
assert {row['round'] for row in task_rows} >= {2, 6, 10}
before = (directory / 'search.json').read_bytes()
run('resume', command + ['--resume'])
assert json.loads(before)['ranking'] == json.loads((directory / 'search.json').read_text())['ranking']
# Changing the domain cannot resume an old checkpoint under widened semantics.
changed = copy.deepcopy(config)
changed['native_auto_candidates']['tile_scope'] = 'module'
path.write_text(json.dumps(changed))
run('changed-domain', command + ['--resume'], False)
print('native task-local search paging, ranks, source choices and replay passed')
