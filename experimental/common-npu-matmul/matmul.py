"""Shared, source-independent F32 matrix backend for full-model execution.

Caller owns /tmp/npu.lock for the lifetime of this object. Compilation uses the
installed backend's explicit compile_only API and does not open the device.
Every real kernel requires an inspected direct-BF16 lowering before dispatch.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

BASELINE = dict(l1_m=8,l1_n=16,l2_k=8,replica_m=1,replica_n=1,right_layout='row-major')


def record(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def validate(candidate):
    if set(candidate)!=set(BASELINE):raise ValueError('Exact Task/data candidate fields required')
    for k,multiple in [('l1_m',16),('l1_n',16),('l2_k',8)]:
        v=candidate[k]
        if type(v)!=int or v<multiple or v%multiple or v&(v-1):raise ValueError('Invalid native tile '+k)
    for k,cap in [('replica_m',4),('replica_n',8)]:
        v=candidate[k]
        if type(v)!=int or v not in [1,2,4,8] or v>cap:raise ValueError('Invalid core replica '+k)
    if candidate['right_layout'] not in ['row-major','column-major']:raise ValueError('Invalid right operand layout')
    # Necessary live-buffer bound, not a claim that routing always succeeds.
    m,n,k=(candidate[x] for x in ['l1_m','l1_n','l2_k'])
    if 2*(m*k+k*n)+4*m*n>32768:raise ValueError('Necessary local operand/accumulator bound exceeded')
    return dict(candidate)


def split(value):
    if value.dtype!=torch.float32:raise ValueError('Original source F32 required')
    hi=value.to(torch.bfloat16);lo=(value-hi.float()).to(torch.bfloat16)
    return hi,lo


class _CommonMatrix:
    validate=staticmethod(validate)
    def __init__(self,candidate,out,mode='npu'):
        self.candidate=self.validate(candidate);self.out=Path(out).resolve();self.out.mkdir(parents=True,exist_ok=True)
        if mode not in ['npu','cpu-emulation']:raise ValueError('Unknown execution mode')
        self.mode=mode;self.name='npu-f32-four-direct-bf16' if mode=='npu' else 'cpu-four-bf16-emulation'
        self.weights={};self.compiled={};self.modules={};self.events=[];self.qualified=False
        self.stats=dict(native_launches=0,matrix_calls=0,right_preparation_ns=0,left_packing_ns=0,compile_ns=0,host_recombine_ns=0)

    def _context(self,project,compile_only):
        from triton.backends.amd_triton_npu.config import config_context
        return config_context(target='npu2',runtime='xrt',output_format='elf',bf16_emulation=False,
            compile_only=compile_only,transform_tiling_script=str(self.out/'transform.mlir'),air_project_path=str(project))

    def _initialize(self):
        if hasattr(self,'kernel'):return
        os.environ.setdefault('PEANO_INSTALL_DIR',str(Path(sys.prefix)/'lib/python3.12/site-packages/llvm-aie'))
        os.environ.setdefault('MLIR_AIE_INSTALL_DIR',str(Path(sys.prefix)/'lib/python3.12/site-packages/mlir_aie'))
        os.environ.setdefault('XRT_DEV_DIR','/usr')
        from triton.backends.amd_triton_npu.driver import NPUDriver
        import triton
        from kernel import dot
        # N=4 pack selects direct BF16 elementwise MAC, never 8x8x8 BFP16.
        from transform import generate
        text=generate(self.candidate)
        (self.out/'transform.mlir').write_text(text)
        triton.runtime.driver.set_active(NPUDriver('xrt'));self.kernel=dot

    def geometry(self,a,b):
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0]:raise ValueError('Two compatible matrices required')
        m,k=a.shape;n=b.shape[1];c=self.candidate
        bm=c['l1_m']*c['replica_m'];bn=c['l1_n']*c['replica_n']
        return (m,n,k,((m+bm-1)//bm)*bm,((n+bn-1)//bn)*bn,max(c['l2_k'],1<<(k-1).bit_length()),bm,bn)

    def _arguments(self,a,b,c,g):
        m,n,k,mp,np,kp,bm,bn=g
        return dict(M=mp,N=np,K=kp,SAM=a.stride(0),SAK=a.stride(1),
            SBK=b.stride(0),SBN=b.stride(1),SCM=c.stride(0),SCN=c.stride(1),BM=bm,BN=bn,BK=kp)

    def compile_shape(self,g,right_stride):
        """Actual full ELF compilation; no dispatch. Returns a precision proof."""
        self._initialize();m,n,k,mp,np,kp,bm,bn=g
        key=hashlib.sha256(json.dumps([g,right_stride,self.candidate],sort_keys=True).encode()).hexdigest()[:20]
        if key in self.compiled:return self.compiled[key]
        project=self.out/key;project.mkdir(exist_ok=False)
        a=torch.zeros((mp,kp),dtype=torch.bfloat16);b=torch.zeros((kp,np),dtype=torch.bfloat16)
        if self.candidate['right_layout']=='column-major':b=b.T.contiguous().T
        c=torch.zeros((mp,np),dtype=torch.float32);args=self._arguments(a,b,c,g)
        start=time.perf_counter_ns()
        with self._context(project,True):self.kernel[(mp//bm,np//bn)](a,b,c,**args)
        self.stats['compile_ns']+=time.perf_counter_ns()-start
        # Inspect actual per-core lowered LLVM. Source checkout claims alone
        # never qualify installed compiler precision.
        ll=[p for p in project.rglob('*.ll') if 'peano' in p.name]
        if not ll:raise ValueError('No actual per-core LLVM retained; precision is unknown')
        from precision import inspect_llvm
        direct=inspect_llvm(ll)
        artifacts=[record(p) for p in project.rglob('*') if p.is_file() and p.suffix in ['.elf','.o','.ll','.mlir','.json']]
        proof=dict(schema='orbit.direct-bf16-compiled-matrix.v1',candidate=self.candidate,geometry=list(g),
                   direct_bf16_instructions=direct,llvm=[record(p) for p in ll],artifacts=artifacts,
                   transform=record(self.out/'transform.mlir'),device_loaded=False,compiled=True)
        (project/'precision-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
        self.compiled[key]=(project,proof);return self.compiled[key]

    def _raw(self,a,b,g):
        if self.mode=='cpu-emulation':return a.float()@b.float()
        project,proof=self.compile_shape(g,list(b.stride()))
        m,n,k,mp,np,kp,bm,bn=g;c=torch.empty((mp,np),dtype=torch.float32)
        args=self._arguments(a,b,c,g);key=(tuple(g),tuple(b.stride()))
        with self._context(project,False):
            if key in self.modules:
                ordered=[args[p.name] for p in self.kernel.params if p.name in args]
                self.modules[key].launch(mp//bm,np//bn,1,None,None,None,None,a,b,c,*ordered)
            else:
                self.kernel[(mp//bm,np//bn)](a,b,c,**args)
                from triton.backends.amd_triton_npu.driver import _last_dispatched_module
                self.modules[key]=_last_dispatched_module
        self.stats['native_launches']+=1
        return c

    def matmul(self,a,b,name):
        if self.mode=='npu' and not self.qualified and not getattr(self,'_qualifying',False):
            raise ValueError('Actual small-matrix qualification required before model execution')
        if a.dtype!=torch.float32 or b.dtype!=torch.float32:raise ValueError('F32 source contract required')
        shape=tuple(a.shape[:-1])+(b.shape[-1],)
        if b.ndim!=2:raise ValueError('Static 2D right operand required')
        a=a.reshape(-1,a.shape[-1]);g=self.geometry(a,b);m,n,k,mp,np,kp,bm,bn=g
        start=time.perf_counter_ns();ah,al=split(F.pad(a,(0,kp-k,0,mp-m)))
        self.stats['left_packing_ns']+=time.perf_counter_ns()-start
        key=(name,b.data_ptr(),tuple(b.shape),tuple(b.stride()),g[4],g[5])
        if key not in self.weights:
            start=time.perf_counter_ns();bh,bl=split(F.pad(b,(0,np-n,0,kp-k)))
            if self.candidate['right_layout']=='column-major':bh,bl=bh.T.contiguous().T,bl.T.contiguous().T
            else:bh,bl=bh.contiguous(),bl.contiguous()
            self.weights[key]=(b,bh,bl);self.stats['right_preparation_ns']+=time.perf_counter_ns()-start
        _,bh,bl=self.weights[key]
        terms=[self._raw(ah,bh,g),self._raw(ah,bl,g),self._raw(al,bh,g),self._raw(al,bl,g)]
        start=time.perf_counter_ns();y=((terms[0]+terms[1])+terms[2])+terms[3]
        y=y[:m,:n].reshape(shape).contiguous();self.stats['host_recombine_ns']+=time.perf_counter_ns()-start
        self.stats['matrix_calls']+=1
        self.events.append(dict(name=name,source_shape=[m,n,k],padded=list(g[3:6]),native_launches=4 if self.mode=='npu' else 0))
        return y

    def qualify(self):
        """Real device qualification, only while the caller owns its lease.

        Tests exact BF16 products separately from the four-product F32
        approximation. Uses nonaligned extents, broad exponents, signed
        cancellation and several seeds, checking every output element.
        """
        if self.mode!='npu':raise ValueError('Device qualification cannot use CPU emulation')
        if self.qualified:return self.qualification
        import numpy as np
        self._qualifying=True;reports=[]
        try:
            for seed in [17,41,83]:
                generator=torch.Generator().manual_seed(seed)
                a=torch.randn(33,65,generator=generator);b=torch.randn(65,19,generator=generator)
                if seed==41:
                    a=a*torch.pow(2.,torch.arange(65).remainder(17)-8)
                    b=b*torch.pow(2.,8-torch.arange(65).remainder(17))[:,None]
                if seed==83:
                    a[:,1::2]=-a[:,:64:2];b[1::2]=b[:64:2]
                # Raw BF16 multiplication exposes any leading-product BFP
                # approximation which four F32 terms could never repair.
                ah=a.to(torch.bfloat16);bh=b.to(torch.bfloat16)
                g=self.geometry(ah,bh);m,n,k,mp,np_,kp,*_=g
                ap=F.pad(ah,(0,kp-k,0,mp-m));bp=F.pad(bh,(0,np_-n,0,kp-k))
                if self.candidate['right_layout']=='column-major':bp=bp.T.contiguous().T
                raw=self._raw(ap,bp,g)[:m,:n];expected=ah.float()@bh.float()
                torch.testing.assert_close(raw,expected,atol=1e-4,rtol=1e-5)
                fast=self.matmul(ah,bh,'qualification-bf16-'+str(seed))
                torch.testing.assert_close(fast,expected,atol=1e-4,rtol=1e-5)
                actual=self.matmul(a,b,'qualification-'+str(seed));reference=a@b
                torch.testing.assert_close(actual,reference,atol=1e-4,rtol=1e-4)
                np.save(self.out/f'qualification-{seed}-actual.npy',actual.numpy())
                np.save(self.out/f'qualification-{seed}-expected.npy',reference.numpy())
                for label,value in [('A-f32',a),('B-f32',b),('A-bf16-bits',ah.view(torch.uint16)),
                                    ('B-bf16-bits',bh.view(torch.uint16)),('raw-bf16-actual',raw),
                                    ('raw-bf16-expected',expected),('public-bf16-actual',fast)]:
                    np.save(self.out/f'qualification-{seed}-{label}.npy',value.numpy())
                reports.append(dict(seed=seed,shape=[33,19,65],all_elements=actual.numel(),
                    raw_bf16_max_abs=float((raw-expected).abs().max()),
                    public_bf16_max_abs=float((fast-expected).abs().max()),
                    four_term_f32_max_abs=float((actual-reference).abs().max()),
                    passed=True,cancellation=seed==83,dynamic_range=seed==41))
            self.qualified=True
            self.qualification=dict(schema='orbit.direct-bf16-real-qualification.v1',passed=True,device_executed=True,
                candidate_sha256=hashlib.sha256(json.dumps(self.candidate,sort_keys=True).encode()).hexdigest(),
                candidate=self.candidate,tests=reports,native_launches=self.stats['native_launches'],
                compile_proofs=[record(p/'precision-proof.json') for p,_ in self.compiled.values()],
                implementation=[record(p) for p in Path(__file__).parent.glob('*.py')],
                arrays=[record(p) for p in sorted(self.out.glob('qualification-*.npy'))],
                contract='Direct BF16 operands, F32 accumulation; four high/low products approximate original F32 matmul. Full-model independent oracle remains mandatory.')
            (self.out/'qualification.json').write_text(json.dumps(self.qualification,indent=2)+'\n')
            return self.qualification
        finally:self._qualifying=False

    def finish(self):
        (self.out/'matrix-execution.json').write_text(json.dumps(dict(candidate=self.candidate,mode=self.mode,
            stats=self.stats,events=self.events,compiled_shapes=len(self.compiled),qualification=self.qualified,
            caller_owns_device_lease=True,persistent_right_preparation_in_objective=True),indent=2)+'\n')

    def close(self):
        self.finish();self.modules.clear()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def Matrix(candidate,out,mode='npu',cache_root=None):
    """Public source-independent factory; actual native HIGH kernel ABI."""
    from native import NativeMatrix
    return NativeMatrix(candidate,out,mode=mode,cache_root=cache_root)


def candidate_space(shapes,max_candidates=32,source_layout='row-major'):
    from candidates import candidate_space as propose
    return propose(shapes,max_candidates,source_layout)
