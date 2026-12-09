"""Next-version packed B layout adapter for actual NativeMatrix compiler IR.

No device/compiler is opened here. Source geometry and addresses come from the
current Task's precision-proof.json and input.mlir, never model shape tables.
Unknown syntax fails closed. This initial ABI supports static single-core HIGH.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('orbit_packed_address_oracle', ROOT/'ffn-layout-search/backend.py')
address = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(address)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def record(path):
    return address._record(path)


def write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n')


def integer(value, name, minimum=0):
    return address._integer(value, name, minimum)


# Deliberately accept only the real static single-core custom printer grammar.
# Location annotations contain parentheses, so runtime args are parsed by line.
_TYPE = r'memref<(?P<shape>(?:\d+x)+)(?P<dtype>bf16|f32)>'
_ARG = re.compile(r'(?P<ssa>%[\w.$-]+)\s*:\s*'+_TYPE)
_DMA = re.compile(r'(?m)^(?P<indent>[ \t]*)aie\.dma_bd\((?P<ssa>%[\w.$-]+)\s*:\s*'+_TYPE+r' offset = (?P<offset>\d+) len = (?P<length>\d+) sizes = \[(?P<sizes>[\d, ]+)\] strides = \[(?P<strides>[\d, ]+)\]\)(?P<loc> loc\([^\n]*\))?[ \t]*$')


def parse(text):
    starts = list(re.finditer(r'(?m)^[ \t]*aie\.runtime_sequence[^\n]*\{[ \t]*$', text))
    if len(starts) != 1:
        raise ValueError('unsupported IR: exactly one one-line runtime sequence required')
    start = starts[0]
    end = address._block_end(text, text.rfind('{',start.start(),start.end()))
    head = start.group(0)
    arguments = [dict(index=i, ssa=m['ssa'], shape=[int(x) for x in m['shape'].split('x')[:-1]], dtype=m['dtype'])
                 for i,m in enumerate(_ARG.finditer(head))]
    if len(arguments) != 3 or [a['dtype'] for a in arguments] != ['bf16','bf16','f32']:
        raise ValueError('unsupported IR: expected three native BF16/BF16/F32 buffers')
    by_ssa = {a['ssa']:a for a in arguments}
    body = text[start.end():end-1]
    matches = list(_DMA.finditer(body))
    if len(matches) != len(re.findall(r'\baie\.dma_bd\s*\(', body)) or not matches:
        raise ValueError('unsupported IR: unresolved/dynamic or unrecognized DMA; no fallback')
    if '"aie.dma_bd"' in body or 'scf.for ' in body or 'scf.while ' in body:
        raise ValueError('unsupported IR: nonstatic runtime DMA/control flow')
    walks=[]
    for i,m in enumerate(matches):
        a=by_ssa.get(m['ssa']);shape=[int(x) for x in m['shape'].split('x')[:-1]]
        if a is None or shape != a['shape'] or m['dtype'] != a['dtype']:
            raise ValueError('DMA operand differs from declared runtime argument')
        w=dict(index=i,argument_index=a['index'],offset=int(m['offset']),length=int(m['length']),
               sizes=address._numbers(m['sizes']),strides=address._numbers(m['strides']),
               _start=start.end()+m.start(),_end=start.end()+m.end())
        if not w['sizes'] or len(w['sizes']) != len(w['strides']) or any(x<=0 for x in w['sizes']):
            raise ValueError('invalid DMA iteration shape')
        if w['length']<=0 or math.prod(w['sizes']) % w['length']:
            raise ValueError('DMA transfer length does not divide full ordered walk')
        bound=w['offset']+sum((n-1)*s for n,s in zip(w['sizes'],w['strides']))
        if bound>=math.prod(shape) or bound>=1<<63:
            raise ValueError('DMA escapes original BO allocation')
        walks.append(w)
    return arguments,walks


def describe(proof_path):
    proof_path=Path(proof_path).resolve(strict=True)
    p=json.loads(proof_path.read_text())
    if p.get('schema')!='orbit.native-high-compiled-matrix.v1' or not p.get('compiled') or p.get('bfp_emulation') is not False:
        raise ValueError('original actual HIGH direct-BF16 compiler proof required')
    c=p['candidate'];g=p['geometry']
    if c['replica_m']!=1 or c['replica_n']!=1:
        raise ValueError('unsupported domain: whole-array SSA/runtime DMA needs separate constant/scoped lowering')
    if c['right_layout'] not in ['row-major','column-major']:
        raise ValueError('unknown original right layout')
    if len(g)!=8 or any(type(x)!=int or x<=0 for x in g):
        raise ValueError('invalid original native geometry')
    m,n,k,mp,np_,kp,bm,bn=g
    if mp<m or np_<n or kp<k or bm!=c['l1_m'] or bn!=c['l1_n'] or mp%bm or np_%bn or kp%c['l2_k']:
        raise ValueError('original geometry violates Task/padding ABI')
    bound=[p['input'],*p['arithmetic_objects'],*p['llvm']]
    if not p['arithmetic_objects'] or not p['llvm'] or not p.get('called_arithmetic_functions'):
        raise ValueError('missing actual arithmetic/LLVM provenance')
    for r in bound:
        if record(r['path'])!=r:
            raise ValueError('bound native input/arithmetic/LLVM changed')
    text=Path(p['input']['path']).read_text();args,walks=parse(text)
    if [math.prod(a['shape']) for a in args] != [mp*kp,kp*np_,mp*np_]:
        raise ValueError('runtime BO sizes differ from padded native geometry')
    bshape=[kp,np_] if c['right_layout']=='row-major' else [np_,kp]
    bw=[{k:v for k,v in w.items() if not k.startswith('_') and k!='argument_index'} for w in walks if w['argument_index']==1]
    if not bw:raise ValueError('B has no actual DMA reads')
    objects={Path(r['path']).name:r for r in p['arithmetic_objects']}
    links=re.findall(r'\blink_with\s*=\s*"([^"\n]+)"',text)
    if not links or any(Path(name).name!=name or name not in objects for name in links):
        raise ValueError('external kernel objects are not fully bound')
    d=dict(schema='orbit.native-packed-layout-description.v1',original_proof=record(proof_path),
           input=p['input'],candidate=c,geometry=g,runtime_arguments=args,
           weights=[dict(role='B',argument_index=1,shape=bshape,dtype='bf16',walks=bw)],
           arithmetic_objects=p['arithmetic_objects'],llvm=p['llvm'],original_entry=p['entry'],
           backend=[record(__file__),record(ROOT/'ffn-layout-search/backend.py')],
           padding=dict(logical=[k,n],padded=[kp,np_],physical_source=bshape),
           semantics='same BF16 bit sequence per original DMA; no kernel, reduction or precision change')
    d['source_identity']=digest(d)
    return d


def propose(proof_path, cli, out, max_choices=8):
    """Regenerate the conditional data domain from this Task's actual B walks."""
    integer(max_choices,'max choices',1)
    if max_choices>256:raise ValueError('max choices exceeds generic CLI bound')
    d=describe(proof_path);out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    write(out/'description.json',d)
    cfg=dict(description=str(out/'description.json'),output=str(out/'proposals'),propose_only=True,
             max_choices_per_weight=max_choices,input_versions=dict(B=digest(d['original_proof'])))
    write(out/'proposal-config.json',cfg)
    subprocess.run([str(Path(cli).resolve(strict=True)),str(out/'proposal-config.json')],check=True,timeout=60)
    domain=json.loads((out/'proposals/domain.json').read_text())
    if domain.get('source_identity')!=d['source_identity'] or len(domain.get('groups',[]))!=1:
        raise ValueError('generic proposal source/weight binding mismatch')
    domain['proposal_tool']=record(cli)
    write(out/'domain.json',domain)
    return domain


def selected_candidate(description, domain, rank):
    integer(rank,'layout rank')
    if domain.get('source_identity')!=description['source_identity']:
        raise ValueError('conditional layout domain belongs to another Task')
    group=domain['groups'][0]
    if rank>=len(group['candidates']):
        raise ValueError('layout rank absent from this Task conditional domain')
    binding=group['candidates'][rank]['binding']
    if binding.get('argument_index')!=1 or binding.get('role')!='B':
        raise ValueError('proposal targets wrong operand')
    walks=[{k:w[k] for k in ['index','offset','sizes','strides']} for w in binding['walks']]
    return dict(source_identity=description['source_identity'],weights=[dict(argument_index=1,layout=binding['layout'],walks=walks)])


def rewrite(text, description, candidate, chunk_elements=1<<16):
    """Full ordered walk proof; all source bytes outside B offsets/strides fixed."""
    integer(chunk_elements,'proof chunk',1)
    if hashlib.sha256(text.encode()).hexdigest()!=description['input']['sha256']:
        raise ValueError('original input source bytes changed')
    if candidate.get('source_identity')!=description['source_identity'] or set(candidate)!={'source_identity','weights'}:
        raise ValueError('candidate source/fields mismatch')
    weights=candidate['weights']
    if len(weights)!=1 or set(weights[0])!={'argument_index','layout','walks'} or weights[0]['argument_index']!=1:
        raise ValueError('candidate must cover B exactly once')
    w=weights[0];shape=description['weights'][0]['shape']
    address._layout_map(w['layout'],shape)
    args,parsed=parse(text)
    if args!=description['runtime_arguments']:raise ValueError('runtime argument binding changed')
    olds={x['index']:x for x in parsed if x['argument_index']==1}
    source_walks=[{k:v for k,v in x.items() if not k.startswith('_') and k!='argument_index'} for x in olds.values()]
    if source_walks!=description['weights'][0]['walks']:raise ValueError('bound B walks changed')
    news={}
    for x in w['walks']:
        if not isinstance(x,dict) or set(x)!={'index','offset','sizes','strides'}:raise ValueError('invalid candidate walk fields')
        i=integer(x['index'],'walk index')
        if i in news:raise ValueError('duplicate candidate walk')
        news[i]=x
    if set(olds)!=set(news):raise ValueError('candidate changed DMA ownership/count')
    changes=[];proof=[];cache={}
    for i,old in olds.items():
        new=news[i];integer(new['offset'],'offset')
        address._integers(new['sizes'],'sizes',1);address._integers(new['strides'],'strides')
        if new['sizes']!=old['sizes'] or len(new['strides'])!=len(old['strides']):raise ValueError('candidate changed DMA loop domain')
        key=digest(dict(layout=w['layout'],shape=shape,old={k:old[k] for k in ['offset','sizes','strides']},new={k:new[k] for k in ['offset','sizes','strides']}))
        if key not in cache:cache[key]=address._prove_walk(shape,w['layout'],old,new,chunk_elements)
        raw=text[old['_start']:old['_end']]
        changed=re.sub(r' offset = \d+', ' offset = '+str(new['offset']),raw,count=1)
        changed=re.sub(r' strides = \[[\d, ]+\]',' strides = ['+', '.join(map(str,new['strides']))+']',changed,count=1)
        def skeleton(value):
            return re.sub(r' strides = \[[\d, ]+\]',' strides = <layout>',re.sub(r' offset = \d+',' offset = <layout>',value,count=1),count=1)
        if skeleton(changed)!=skeleton(raw):raise ValueError('non-layout source bytes changed')
        changes.append((old['_start'],old['_end'],changed));proof.append(dict(index=i,elements=cache[key],identity=key))
    result=text
    for lo,hi,value in reversed(changes):result=result[:lo]+value+result[hi:]
    _,checked=parse(result)
    if len(checked)!=len(parsed):raise ValueError('rewritten DMA count changed')
    for old,new in zip(parsed,checked):
        keep=['argument_index','length','sizes']+([] if old['argument_index']==1 else ['offset','strides'])
        if any(old[k]!=new[k] for k in keep):raise ValueError('untargeted DMA semantics changed')
    return result,dict(walks=proof,unique_walks=len(cache),unique_elements=sum(cache.values()),
                       all_other_source_bytes_identical=True,allocation_elements=math.prod(shape),
                       packing_bijection='complete mixed-radix factors product equals shape; complete axis permutation')


def materialize(proof_path,candidate,out,chunk_elements=1<<16):
    d=describe(proof_path);out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    candidate=address._load(candidate);start=time.perf_counter_ns()
    result,proof=rewrite(Path(d['input']['path']).read_text(),d,candidate,chunk_elements)
    (out/'input.mlir').write_text(result);write(out/'candidate.json',candidate);write(out/'description.json',d)
    if describe(proof_path)['source_identity']!=d['source_identity']:raise ValueError('sources changed during proof')
    receipt=dict(schema='orbit.native-packed-materialization.v1',source_identity=d['source_identity'],
                 candidate_identity=digest(candidate),original_proof=d['original_proof'],input=record(out/'input.mlir'),
                 arithmetic_objects=d['arithmetic_objects'],llvm=d['llvm'],proof=proof,
                 compiled=False,device_executed=False,proof_ns=time.perf_counter_ns()-start)
    write(out/'materialization.json',receipt);return receipt


def pack_bits(source, layout, shape):
    """Real BF16 host packing, entirely bitwise; includes the complete padding."""
    import numpy as np
    source=np.asarray(source)
    if source.dtype!=np.uint16 or source.size!=math.prod(shape):raise ValueError('exact full padded BF16 uint16 BO required')
    factors,*_=address._layout_map(layout,shape)
    # Every source element occurs exactly once; no float cast/rounding occurs.
    return source.reshape(factors).transpose(layout['axis_order']).copy(order='C').reshape(-1)


def unpack_bits(physical,layout,shape):
    import numpy as np
    factors,*_=address._layout_map(layout,shape);order=layout['axis_order']
    physical=np.asarray(physical)
    if physical.dtype!=np.uint16 or physical.size!=math.prod(shape):raise ValueError('complete packed BF16 BO required')
    inverse=np.argsort(order)
    return physical.reshape([factors[i] for i in order]).transpose(inverse).copy(order='C').reshape(shape)


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('describe');p.add_argument('proof',type=Path);p.add_argument('out',type=Path)
    p=sub.add_parser('propose');p.add_argument('proof',type=Path);p.add_argument('cli',type=Path);p.add_argument('out',type=Path);p.add_argument('--choices',type=int,default=8)
    p=sub.add_parser('materialize');p.add_argument('proof',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path)
    a=ap.parse_args()
    if a.command=='describe':write(a.out,describe(a.proof))
    elif a.command=='propose':propose(a.proof,a.cli,a.out,a.choices)
    else:materialize(a.proof,a.candidate,a.out)

if __name__=='__main__':main()
