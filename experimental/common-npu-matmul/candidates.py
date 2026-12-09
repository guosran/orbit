"""Source/resource-only finite native Task proposals; no winner/price inputs."""
from itertools import product
from native import validate
from matmul import BASELINE


def candidate_space(shapes, max_candidates=32, source_layout='row-major'):
    if type(max_candidates)!=int or max_candidates<1:raise ValueError('Positive proposal budget required')
    if source_layout not in ['row-major','column-major']:raise ValueError('Source layout must be explicit')
    if not shapes or any(len(s)!=3 or any(type(x)!=int or x<=0 for x in s) for s in shapes):
        raise ValueError('Positive static source (M,N,K) shapes required')
    base={**BASELINE,'right_layout':source_layout};axes={}
    for index,key,minimum in [(0,'l1_m',8),(1,'l1_n',16),(2,'l2_k',8)]:
        extent=max(s[index] for s in shapes);values=[];v=minimum
        while v<=max(minimum,1<<(extent-1).bit_length()):
            try:validate({**base,key:v})
            except ValueError:break
            values.append(v);v*=2
        axes[key]=values
    replicas=[(1,1),*[(4,n) for n in [1,2,4,8]]];result=[];seen=set()
    def add(value):
        try:validate(value)
        except ValueError:return
        key=tuple(value[k] for k in sorted(value))
        if key not in seen and len(result)<max_candidates:seen.add(key);result.append(value)
    add(base)
    # Coordinate extrema and replica controls precede multi-axis level sweeps.
    for key,values in axes.items():add({**base,key:values[-1]})
    for rm,rn in replicas[1:]:add({**base,'replica_m':rm,'replica_n':rn})
    # Joint source-derived scale levels and both replica extrema ensure a
    # small prefix does not contain only isolated coordinate changes.
    for level in range(1,max(map(len,axes.values()))):
        for rm,rn in [replicas[0],replicas[-1]]:
            value={**base,'replica_m':rm,'replica_n':rn}
            value.update({key:values[min(level,len(values)-1)] for key,values in axes.items()});add(value)
    for key,values in axes.items():
        for v in values[1:]:add({**base,key:v})
    for level in range(max(map(len,axes.values()))):
        for rm,rn in replicas:
            value={**base,'replica_m':rm,'replica_n':rn}
            value.update({key:values[min(level,len(values)-1)] for key,values in axes.items()});add(value)
    # Complete bounded grammar is exposed but only the declared prefix is
    # materialized/evaluated. Ordering has no performance/cost interpretation.
    for values in product(*axes.values(),replicas):
        m,n,k,(rm,rn)=values
        add({**base,'l1_m':m,'l1_n':n,'l2_k':k,'replica_m':rm,'replica_n':rn})
        if len(result)>=max_candidates:break
    return dict(schema='orbit.native-high-source-proposals.v1',shapes=[list(s) for s in shapes],
        baseline=base,task_candidates=[dict(id='native-'+str(i),parameters={k:v for k,v in c.items() if k!='right_layout'}) for i,c in enumerate(result)],
        data_candidates=[dict(id=source_layout,right_layout=source_layout),
                         dict(id='column-major' if source_layout=='row-major' else 'row-major',
                              right_layout='column-major' if source_layout=='row-major' else 'row-major')],
        axis_values=axes,replica_pairs=[list(r) for r in replicas],
        kernel_minimum=dict(m=8,n=16,k=8,mac_mkn=[4,8,8],microtile_steps=[2,2]),
        prior_winner_used=False,prior_prices_used=False,unpriced=True,
        feasibility='Necessary local bound only; each actual complete native compile and real oracle must succeed',
        ordering='Raw minimum, coordinate/replica controls, coupled geometric tile levels and remaining source grammar; no local price or prior result',
        exclusions=['other core-row counts','arbitrary placements','fusion','cross-call device weight retention'],
        completeness='Budgeted prefix of power-of-two native tiles and declared output replica grammar; no global optimality claim')
