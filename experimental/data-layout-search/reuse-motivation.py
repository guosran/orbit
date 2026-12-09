#!/usr/bin/env python3
"""Run the real whole-task optimizer and plot its synthetic SRAM tradeoff.

No device submissions or measured hardware latency are involved. The source is
the same executable fixture used by the C++ numerical/data-graph contracts.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tool', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.tool, args.fixture = args.tool.resolve(), args.fixture.resolve()
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('reuse_contract', root / 'test/TaskflowGeneric/data_reuse_cli.py')
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / 'source.mlir'
    source.write_bytes(subprocess.check_output([str(args.fixture), '--print-source']))
    config = contract.configuration()

    def run(name, cfg, search=False, valid=True):
        config_path, graph_path, report_path = [args.output / (name + suffix)
                                              for suffix in ('.config.json', '.graph.json', '.search.json')]
        config_path.write_text(json.dumps(cfg, indent=2) + '\n')
        command = [str(args.tool), str(source), '--program-graph',
                   '--target-config=' + str(config_path), '--program-graph-output=' + str(graph_path)]
        if search:
            command += ['--data-reuse-search-output=' + str(report_path)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        (args.output / (name + '.command.json')).write_text(json.dumps(command, indent=2) + '\n')
        (args.output / (name + '.stderr')).write_text(result.stderr)
        if (result.returncode == 0) != valid:
            raise RuntimeError(name + ': ' + result.stderr)
        return json.loads(graph_path.read_text()) if valid else None

    baseline = run('baseline', config)
    selected = run('selected', config, search=True)
    all_config = copy.deepcopy(config)
    all_config['program_graph']['choice']['policy'] = 'retain-across-users'
    run('retain-all-128', all_config, valid=False)
    # Counterfactual with explicitly increased capacity shows WHY all-retain
    # failed; it is never presented as a valid 128-byte solution.
    all_config['program_graph']['architecture']['memories'][1]['capacity_bytes'] = 192
    expanded = run('retain-all-192', all_config)
    rows = []
    for name, graph, capacity in [('Reload each use', baseline, 128),
                                  ('Search: retain Y', selected, 128),
                                  ('Retain all', expanded, 192)]:
        rows.append(dict(name=name, graph_id=graph['id'],
                         transfer_bytes=graph['cost']['planned_transfer_bytes'],
                         peak_sram_bytes=graph['cost']['peak_memory_bytes']['sram'],
                         cost_ms=graph['schedule']['estimated_makespan_ms'],
                         capacity_bytes=capacity, feasible_at_128_bytes=capacity == 128))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (args.tool, args.fixture, source, Path(__file__))}
    summary = dict(hardware_executed=False, cost_kind='synthetic whole-graph serial model',
                   rows=rows, sha256=hashes)
    (args.output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    labels = ['Reload\neach use', 'Search:\nretain Y', 'Retain all\nneeds 192 B']
    for ax, key, title, unit in zip(axes, ['transfer_bytes', 'cost_ms', 'peak_sram_bytes'],
                                   ['DMA traffic', 'Complete serial schedule', 'Peak SRAM'], ['bytes', 'ms (synthetic)', 'bytes']):
        values = [r[key] for r in rows]
        bars = ax.bar(labels, values, color=['#70889c', '#23967f', '#c9ced3'], width=.65)
        bars[2].set_hatch('///')
        bars[2].set_edgecolor('#69727a')
        ax.bar_label(bars, labels=[f'{v:g}' for v in values], padding=4)
        ax.set(title=title, ylabel=unit, ylim=(0, max(values) * 1.25))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
        if key == 'peak_sram_bytes':
            ax.axhline(128, color='#bf4b45', linestyle='--', label='Target capacity: 128 B')
            ax.legend(frameon=False, loc='upper left', fontsize=8)
    fig.suptitle('Data residency search: keep the useful copy that fits', fontsize=14)
    fig.supxlabel('Same six source tasks and arithmetic. Hatched alternative is infeasible on the 128 B target.\nModel evidence only; no new board measurement.', fontsize=10)
    fig.savefig(args.output / 'reuse-tradeoff.png', dpi=180)
    fig.savefig(args.output / 'reuse-tradeoff.pdf')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
