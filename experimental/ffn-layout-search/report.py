"""Plot measured full-FFN search and frozen-winner validation (no invented costs)."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    search = load(a.root/'search/search.json')
    validation = load(a.root/'validation/results.json')
    complete = load(a.root/'validation/complete.json')
    frozen = load(a.root/'validation/frozen.json')
    profiles = ['small-normal','signed-sparse-noncancelling-routing']
    arms = list(frozen['arms'])
    labels = {'baseline':'STREAM baseline','orbit':'Orbit selected', 'access-greedy':'Both weights contiguous'}
    colors = {'baseline':'#7c8997', 'orbit':'#00876c','access-greedy':'#5778a4'}
    rows, groups = [], {}
    for p in profiles:
        groups[p] = {}
        for arm in arms:
            subset = [r for r in validation['records'] if r['profile']==p and r['arm']==arm]
            if len(subset)!=3 or not all(r['result']['pass'] for r in subset):
                raise ValueError('missing or failed three-seed qualification')
            medians = [r['result']['median_ms'] for r in subset]
            pack = [r['result']['packing_copy_ms'] for r in subset]
            groups[p][arm] = dict(median_ms=statistics.median(medians), min_ms=min(medians),max_ms=max(medians),
                                  process_medians_ms=medians, packing_copy_ms=pack)
        base, best = groups[p]['baseline']['median_ms'], groups[p]['orbit']['median_ms']
        rows.append(dict(profile=p, baseline_ms=base,orbit_ms=best,speedup=base/best,reduction_percent=100*(1-best/base)))
    evaluations=[]
    stages={'DMA proof and binding':0.,'AIE verification':0.,'Composition':0.,'Compilation':0.,'Measurement and other callback':0.}
    for row in search['evaluations']:
        folder=a.root/'search'/row['id']; ev=load(folder/'evaluation.json'); receipt=load(folder/'artifact/materialization.json')
        evaluations.append(dict(id=row['id'],assignment=row['choice_indices'],median_ms=ev['median_ms'],packing_ms=ev['packing_copy_ms'],objective_ms=ev['cost_ms']))
        mapping={'verify-aie':'AIE verification','compose':'Composition','compile':'Compilation'}
        stage_seconds=sum(s['elapsed_seconds'] for s in receipt['stages'])
        stages['DMA proof and binding']+=receipt['elapsed_seconds']-stage_seconds
        for s in receipt['stages']: stages[mapping[s['stage']]]+=s['elapsed_seconds']
        stages['Measurement and other callback']+=row['worker_seconds']-receipt['elapsed_seconds']
    stages['Solver'] = search['report']['solve_ms']/1000
    stages['Other search overhead'] = max(0, search['total_wall_seconds']-sum(stages.values()))
    diagnostics=[]
    for r in validation['records']:
        if r['diagnostic']:
            diagnostics.append(dict(profile=r['profile'],seed=r['seed'],arm=r['arm'],passed=r['result']['pass'],
                                    captures=r['result']['captures']))
    result=dict(schema='orbit.automatic-ffn-layout-results.v1',groups=groups,comparisons=rows,
                evaluated_plans=evaluations,selected_assignment=search['best_assignment'],
                search_wall_seconds=search['total_wall_seconds'],search_stage_seconds=stages,
                qualification=complete,diagnostics=diagnostics,
                boundary='full five-op MEDIUM FFN; preuploaded inputs, full reset/configurations in host:sequence start+wait; packing and upload excluded from steady latency',
                optimum_scope='9 measured plans from a 3x3 proposal prefix; neither full 120x120 domain nor noise-free hardware global optimum')
    (a.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1.3,1]})
    width=.23; x=np.arange(len(profiles))
    for j,arm in enumerate(arms):
        vals=[groups[p][arm]['median_ms'] for p in profiles]
        lo=[v-groups[p][arm]['min_ms'] for v,p in zip(vals,profiles)]
        hi=[groups[p][arm]['max_ms']-v for v,p in zip(vals,profiles)]
        xs=x+(j-(len(arms)-1)/2)*width
        axes[0].bar(xs,vals,width,label=labels[arm],color=colors[arm],yerr=[lo,hi],capsize=3)
        for xx,v in zip(xs,vals): axes[0].text(xx,v+.55,f'{v:.2f}',ha='center',fontsize=9)
    axes[0].set_xticks(x,['Small normal','Signed sparse']);axes[0].set_ylabel('Complete FFN latency (ms)')
    axes[0].set_ylim(0,28);axes[0].legend(loc='lower left',fontsize=8)
    axes[0].set_title('Frozen layouts: 3 seeds, 300 calls per process')
    matrix=np.full((3,3),np.nan)
    for e in evaluations: matrix[tuple(e['assignment'])]=e['median_ms']
    image=axes[1].imshow(matrix,cmap='YlGnBu_r',vmin=np.nanmin(matrix),vmax=np.nanmax(matrix))
    for i in range(3):
        for j in range(3): axes[1].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<20 else 'black')
    axes[1].set_xticks(range(3),['Original','Contiguous','Alternative']);axes[1].set_yticks(range(3),['Original','Contiguous','Alternative'])
    axes[1].set_xlabel('Up weight layout');axes[1].set_ylabel('Gate weight layout')
    axes[1].set_title('Search probes: whole-plan measured ms')
    fig.colorbar(image,ax=axes[1],fraction=.045,pad=.03,label='ms')
    fig.suptitle('Orbit discovers executable data layouts from DMA accesses')
    fig.tight_layout();fig.savefig(a.out/'ffn-layout-comparison.png');fig.savefig(a.out/'ffn-layout-comparison.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    names=list(stages);values=list(stages.values());bars=ax.barh(names,values,color='#5778a4')
    for b,v in zip(bars,values): ax.text(v+.3,b.get_y()+b.get_height()/2,f'{v:.3f} s',va='center')
    ax.set_xlim(0,max(values)*1.23);ax.set_xlabel('Wall time summed over 9 plans (s)')
    ax.set_title(f"Search cost: {search['total_wall_seconds']:.2f} s total; solver {search['report']['solve_ms']:.2f} ms")
    ax.invert_yaxis();fig.tight_layout();fig.savefig(a.out/'search-time-breakdown.png');fig.savefig(a.out/'search-time-breakdown.pdf');plt.close(fig)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
