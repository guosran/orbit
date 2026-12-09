"""Native HIGH explicit FIFO kernels; source-independent runtime adapter."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from matmul import _CommonMatrix,BASELINE,record


def validate(candidate):
    if set(candidate)!=set(BASELINE):raise ValueError('Exact Task/data candidate fields required')
    for key,multiple in [('l1_m',8),('l1_n',16),('l2_k',8)]:
        v=candidate[key]
        if type(v)!=int or v<multiple or v%multiple:raise ValueError('Invalid native HIGH tile '+key)
    rm,rn=candidate['replica_m'],candidate['replica_n']
    if type(rm)!=int or type(rn)!=int or not ((rm,rn)==(1,1) or rm==4 and rn in [1,2,4,8]):
        raise ValueError('Native ABI supports single core or four rows by1/2/4/8 columns')
    if candidate['right_layout'] not in ['row-major','column-major']:raise ValueError('Unknown data layout')
    m,n,k=(candidate[x] for x in ['l1_m','l1_n','l2_k'])
    if 2*(m*k+k*n)*2+4*m*n*2+3328>65536:raise ValueError('Necessary pingpong operand/accumulator/stack bound exceeded')
    return dict(candidate)


def padded(value,pad):
    return F.pad(value,pad) if any(pad) else value


class NativeMatrix(_CommonMatrix):
    validate=staticmethod(validate)
    def __init__(self,candidate,out,mode='npu',cache_root=None):
        super().__init__(candidate,out,mode)
        self.name='npu-high-direct-bf16' if mode=='npu' else 'cpu-high-bf16-emulation'
        self.cache=Path(cache_root).resolve() if cache_root else self.out/'compiled'
        self.cache.mkdir(parents=True,exist_ok=True);self.contexts={};self.active=None
        self.stats.update(input_upload_ns=0,right_upload_ns=0,output_download_ns=0,device_submit_wait_ns=0,
                          context_setup_ns=0,bf16_single_product_calls=0)

    def geometry(self,a,b):
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0]:raise ValueError('Two compatible matrices required')
        m,k=a.shape;n=b.shape[1];c=self.candidate
        bm=c['l1_m']*c['replica_m'];bn=c['l1_n']*c['replica_n'];bk=c['l2_k']
        return (m,n,k,math.ceil(m/bm)*bm,math.ceil(n/bn)*bn,math.ceil(k/bk)*bk,bm,bn)

    def compile_shape(self,g,right_stride):
        engine=[record(Path(__file__).parent/name) for name in ['matmul.py','native.py','native_compile.py','precision.py']]
        config=dict(candidate=self.candidate,geometry=list(g),implementation=engine)
        key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        if key in self.compiled:return self.compiled[key]
        project=self.cache/key;proof_path=project/'precision-proof.json'
        if proof_path.exists():
            proof=json.loads(proof_path.read_text())
            if proof['candidate']!=self.candidate or proof['geometry']!=list(g):raise ValueError('Native kernel cache mismatch')
            for r in [proof['elf'],proof['input'],*proof['arithmetic_objects'],*proof['llvm'],*proof['implementation']]:
                if record(r['path'])!=r:raise ValueError('Bound native compiler/kernel cache changed')
        else:
            request=self.cache/(key+'.json');request.write_text(json.dumps(config,indent=2)+'\n')
            start=time.perf_counter_ns()
            with (self.cache/(key+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('native_compile.py')),
                    '--config',str(request),'--out',str(project)],check=True,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            self.stats['compile_ns']+=time.perf_counter_ns()-start;proof=json.loads(proof_path.read_text())
        self.compiled[key]=(project,proof);return self.compiled[key]

    def _raw(self,a,b,g):
        if self.mode=='cpu-emulation':return a.float()@b.float()
        if self.active is not None:raise RuntimeError('Previous device work still owns its context; refusing any new native operation')
        project,proof=self.compile_shape(g,list(b.stride()));key=str(project)
        if key not in self.contexts:
            start=time.perf_counter_ns()
            if '/usr/lib/python3/dist-packages' not in sys.path:sys.path.append('/usr/lib/python3/dist-packages')
            import pyxrt as rt
            device=rt.device(0);executable=rt.elf(proof['elf']['path']);context=rt.hw_context(device,executable)
            kernel=rt.ext.kernel(context,proof['entry']);m,n,k,mp,np_,kp,*_=g
            bos=[rt.ext.bo(device,size) for size in [2*mp*kp,2*kp*np_,4*mp*np_]]
            run=rt.run(kernel)
            for i,bo in enumerate(bos):run.set_arg(i,bo)
            self.contexts[key]=(rt,device,executable,context,kernel,bos,run)
            self.stats['context_setup_ns']+=time.perf_counter_ns()-start
        rt,device,executable,context,kernel,bos,run=self.contexts[key]
        for i,value in enumerate([a,b.T if self.candidate['right_layout']=='column-major' else b]):
            start=time.perf_counter_ns();raw=value.contiguous().view(torch.uint16).numpy().reshape(-1)
            np.copyto(np.frombuffer(bos[i].map(),np.uint16,count=raw.size),raw)
            bos[i].sync(rt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            self.stats['input_upload_ns' if i==0 else 'right_upload_ns']+=time.perf_counter_ns()-start
        if self.active is not None:raise RuntimeError('Previous device work still owns its context; refusing new dispatch')
        start=time.perf_counter_ns();self.active=self.contexts[key];run.start();state=run.wait(60000)
        self.stats['device_submit_wait_ns']+=time.perf_counter_ns()-start
        if self._terminal(rt,state):self.active=None
        if state!=rt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:raise RuntimeError('Native matrix did not complete: '+str(state))
        start=time.perf_counter_ns();bos[2].sync(rt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        y=np.frombuffer(bos[2].map(),np.float32,count=g[3]*g[4]).reshape(g[3],g[4]).copy()
        self.stats['output_download_ns']+=time.perf_counter_ns()-start;self.stats['native_launches']+=1
        return torch.from_numpy(y)

    def matmul(self,a,b,name):
        if a.dtype==torch.float32 and b.dtype==torch.float32:return super().matmul(a,b,name)
        if a.dtype!=torch.bfloat16 or b.dtype!=torch.bfloat16:raise ValueError('Matching original BF16 or F32 matrix operands required')
        if self.mode=='npu' and not self.qualified and not getattr(self,'_qualifying',False):
            raise ValueError('Actual direct BF16 qualification required')
        shape=tuple(a.shape[:-1])+(b.shape[-1],);a=a.reshape(-1,a.shape[-1]);g=self.geometry(a,b)
        m,n,k,mp,np_,kp,*_=g;start=time.perf_counter_ns();ap=padded(a,(0,kp-k,0,mp-m))
        self.stats['left_packing_ns']+=time.perf_counter_ns()-start
        key=(name,b.data_ptr(),tuple(b.shape),tuple(b.stride()),np_,kp)
        if key not in self.weights:
            start=time.perf_counter_ns();bp=padded(b,(0,np_-n,0,kp-k))
            if self.candidate['right_layout']=='column-major':bp=bp.T.contiguous().T
            else:bp=bp.contiguous()
            self.weights[key]=(b,bp);self.stats['right_preparation_ns']+=time.perf_counter_ns()-start
        bp=self.weights[key][1];y=self._raw(ap,bp,g)[:m,:n].reshape(shape).contiguous()
        self.stats['matrix_calls']+=1;self.stats['bf16_single_product_calls']+=1
        self.events.append(dict(name=name,source_shape=[m,n,k],padded=list(g[3:6]),
            native_launches=1 if self.mode=='npu' else 0,source_dtype='bf16',accumulator='f32',output_rounding='caller'))
        return y

    def close(self):
        # Never free BO/context owners while a timed-out wait may still have
        # live device work. Caller must retain its lease throughout close().
        # Continue waiting without dispatching anything else; an external
        # process deadline is not converted into a safe device-release claim.
        while self.active is not None:
            rt,*_,run=self.active
            error=None
            try:state=run.wait(60000)
            except BaseException as exception:
                error=repr(exception)
                try:state=run.state()
                except BaseException:state=None
            (self.out/'draining-device.json').write_text(json.dumps(dict(state=str(state),
                error=error,owners_retained=True,new_dispatch_refused=True,caller_must_hold_lease=True))+'\n')
            if self._terminal(rt,state):self.active=None
            elif error:
                try:time.sleep(1)
                except BaseException:pass
        super().close();self.contexts.clear()

    @staticmethod
    def _terminal(rt,state):
        return any(getattr(rt.ert_cmd_state,name,None) is not None and state==getattr(rt.ert_cmd_state,name) for name in
                   ['ERT_CMD_STATE_COMPLETED','ERT_CMD_STATE_ERROR','ERT_CMD_STATE_ABORT'])
