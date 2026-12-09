"""Opt-in NativeMatrix adapter; frozen common runtime and arithmetic untouched.

Caller must retain /tmp/npu.lock through inherited close()/drain. Never activates
on import, never starts model execution, and never substitutes CPU for NPU.
"""
from pathlib import Path
import json
import subprocess
import sys
import time
import numpy as np
import torch
import importlib.util
_backend_spec=importlib.util.spec_from_file_location('orbit_native_packed_backend',Path(__file__).with_name('backend.py'))
backend=importlib.util.module_from_spec(_backend_spec)
_backend_spec.loader.exec_module(backend)

COMMON=Path(__file__).resolve().parents[1]/'common-npu-matmul'
if str(COMMON) not in sys.path:sys.path.insert(0,str(COMMON))
from native import NativeMatrix


class PackedNativeMatrix(NativeMatrix):
    def __init__(self,candidate,out,mode='npu',cache_root=None,*,layout_rank=0,layout_cli=None,max_choices=8):
        self.layout_rank=backend.integer(layout_rank,'layout rank')
        self.layout_cli=Path(layout_cli).resolve() if layout_cli else None
        self.max_choices=max_choices
        if layout_rank and self.layout_cli is None:raise ValueError('packed layout requires generic layout CLI')
        super().__init__(candidate,out,mode=mode,cache_root=cache_root)
        self.layout_compiled={};self.layout_by_task={};self.packed_weights={}
        self.stats.update(packed_right_ns=0,packed_right_copies=0,packed_right_bytes=0,layout_proposal_proof_ns=0)

    def compile_shape(self,g,right_stride):
        original_project,original=super().compile_shape(g,right_stride)
        if self.layout_rank==0:return original_project,original
        task_key=str(original_project)
        if task_key in self.layout_by_task:return self.layout_by_task[task_key]
        key=backend.digest(dict(original=backend.record(original_project/'precision-proof.json'),rank=self.layout_rank,
                                max_choices=self.max_choices,cli=backend.record(self.layout_cli),
                                implementation=[backend.record(Path(__file__)),backend.record(Path(backend.__file__))]))
        if key in self.layout_compiled:return self.layout_compiled[key]
        # This wrapper owns a NEW project tree; shared cache files stay read-only.
        project=self.out/'packed-layout'/key;proof_path=project/'materialized/precision-proof.json'
        if not proof_path.exists():
            started=time.perf_counter_ns();project.mkdir(parents=True,exist_ok=False)
            domain=backend.propose(original_project/'precision-proof.json',self.layout_cli,project/'domain',self.max_choices)
            desc=backend.describe(original_project/'precision-proof.json')
            choice=backend.selected_candidate(desc,domain,self.layout_rank)
            backend.materialize(original_project/'precision-proof.json',choice,project/'materialized')
            self.stats['layout_proposal_proof_ns']+=time.perf_counter_ns()-started
            started=time.perf_counter_ns()
            with (project/'compile.log').open('w') as log:
                subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('compile_driver.py')),
                                str(project/'materialized')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
            self.stats['compile_ns']+=time.perf_counter_ns()-started
        proof=json.loads(proof_path.read_text())
        if proof.get('schema')!='orbit.native-packed-high-compiled-matrix.v1' or proof['candidate']!=self.candidate or proof['geometry']!=list(g):
            raise ValueError('packed native compilation cache binding mismatch')
        if proof['original_proof']!=backend.record(original_project/'precision-proof.json'):
            raise ValueError('original Task proof changed')
        for r in [proof['input'],proof['elf'],proof['materialization'],*proof['arithmetic_objects'],*proof['llvm'],*proof['implementation']]:
            if backend.record(r['path'])!=r:raise ValueError('bound packed compiler/kernel changed')
        self.layout_compiled[key]=(project/'materialized',proof)
        self.layout_by_task[task_key]=self.layout_compiled[key]
        return self.layout_compiled[key]

    def _raw(self,a,b,g):
        if self.layout_rank==0:return super()._raw(a,b,g)
        if self.mode!='npu':
            raise ValueError('packed runtime requires actual NPU; use CPU property tests for address evidence')
        if getattr(self,'active',None) is not None:
            raise RuntimeError('Previous device work still owns its context; packed dispatch refused')
        _,proof=self.compile_shape(g,list(b.stride()))
        key=(b.data_ptr(),b._version,tuple(b.shape),tuple(b.stride()),backend.digest(proof['packing_layout']),tuple(g))
        if key not in self.packed_weights:
            started=time.perf_counter_ns()
            if b.dtype!=torch.bfloat16 or tuple(b.shape)!=(g[5],g[4]):raise ValueError('full padded native BF16 B tensor required')
            source=(b.T if self.candidate['right_layout']=='column-major' else b).contiguous().view(torch.uint16).numpy()
            raw=backend.pack_bits(source,proof['packing_layout'],proof['physical_source_shape'])
            # NativeMatrix uploads row-major B, or B.T for its column-major ABI.
            physical=torch.from_numpy(raw).view(torch.bfloat16)
            packed=(physical.reshape(g[4],g[5]).T if self.candidate['right_layout']=='column-major' else physical.reshape(g[5],g[4]))
            self.packed_weights[key]=(b,packed)
            packing_ns=time.perf_counter_ns()-started
            self.stats['packed_right_ns']+=packing_ns;self.stats['right_preparation_ns']+=packing_ns
            self.stats['packed_right_copies']+=1;self.stats['packed_right_bytes']+=raw.nbytes
        return super()._raw(a,self.packed_weights[key][1],g)

    def finish(self):
        super().finish()
        path=self.out/'matrix-execution.json';report=json.loads(path.read_text())
        report['packed_layout_extension']=dict(layout_rank=self.layout_rank,max_choices=self.max_choices,
            conditional_domain='actual current Task B DMA',supported_abi='static single-core HIGH',
            source_arithmetic_unchanged=True,packing_time_in_right_preparation_ns=True,
            compiled_proofs=[backend.record(p/'precision-proof.json') for p,_ in self.layout_compiled.values()])
        backend.write(path,report)

    def close(self):
        super().close()  # retains owners until terminal device state; lease belongs to caller
        self.packed_weights.clear();self.layout_compiled.clear();self.layout_by_task.clear()
