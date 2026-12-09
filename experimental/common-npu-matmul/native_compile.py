#!/usr/bin/env python3
"""Compile upstream explicit HIGH single/whole-array GEMM without any device.

Read-only upstream generators are bound by content; no prior mapping/template
selected by a performance search is consumed. Every kernel object retains its
actual LLVM bitcode for positive precision inspection.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

UPSTREAM=Path('/home/shiran/project/aie-toy/vendor/mlir-aie/programming_examples/basic/matrix_multiplication')


def main():
    from matmul import record
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();cfg=json.loads(a.config.read_text());c=cfg['candidate'];g=cfg['geometry']
    a.out.mkdir(parents=True,exist_ok=False);start=time.perf_counter_ns()
    os.environ.setdefault('PEANO_INSTALL_DIR',str(Path(sys.prefix)/'lib/python3.12/site-packages/llvm-aie'))
    import numpy as np
    from ml_dtypes import bfloat16
    from aie.iron.device import NPU2
    from aie.utils import set_current_device
    from aie.utils.compile import compile_external_kernels,compile_mlir_module
    from aie.utils.config import objcopy_path
    from precision import inspect_llvm
    set_current_device(NPU2());m,n,k,mp,np_,kp,*_=g
    single=c['replica_m']==1
    source=UPSTREAM/('single_core/single_core.py' if single else 'whole_array/whole_array.py')
    spec=importlib.util.spec_from_file_location('_bound_native_matrix_generator',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    common=dict(M=mp,K=kp,N=np_,m=c['l1_m'],k=c['l2_k'],n=c['l1_n'],
        b_col_maj=int(c['right_layout']=='column-major'),emulate_bf16_mmul_with_bfp16=False,use_chess=False)
    if single:design=module.single_core.specialize(**common,dtype_in_str='bf16',dtype_out_str='f32')
    else:
        bshape=(np_,kp) if c['right_layout']=='column-major' else (kp,np_)
        types={name:np.ndarray[shape,np.dtype[dtype]] for name,shape,dtype in
               [('A',(mp,kp),bfloat16),('B',bshape,bfloat16),('C',(mp,np_),np.float32)]}
        design=module.whole_array.specialize(**common,**types,n_aie_cols=c['replica_n'],c_col_maj=0,scalar=False)
    # Use the library's own generated module and exact ExternalFunction objects.
    # _generated_for is an installed implementation detail and its bytes are
    # explicitly bound in the receipt/campaign, rather than assuming ABI stability.
    generated=design.compilable._generated_for(full_elf=True)
    mlir=a.out/'input.mlir';mlir.write_text(generated.mlir_text)
    compile_external_kernels(generated.external_kernels,str(a.out),'aie2p',embed_bitcode=True)
    peano=Path(os.environ['PEANO_INSTALL_DIR'])/'bin';llvm=[];disassembly=[]
    for obj in sorted(a.out.glob('*.o')):
        bc=obj.with_suffix('.bc');ll=obj.with_suffix('.ll');asm=obj.with_suffix('.disassembly.txt')
        extracted=subprocess.run([objcopy_path(),f'--dump-section=.llvmbc={bc}',str(obj),os.devnull],capture_output=True)
        if extracted.returncode==0 and bc.exists():
            subprocess.run([str(peano/'opt'),'-S',str(bc),'-o',str(ll)],check=True,capture_output=True);llvm.append(ll)
        with asm.open('w') as out:subprocess.run([str(peano/'llvm-objdump'),'-d',str(obj)],check=True,stdout=out,stderr=subprocess.STDOUT)
        disassembly.append(record(asm))
    precision=inspect_llvm(llvm)
    bound_functions=sorted({r['function'] for r in precision['call_instructions']
                            if 'func.call @'+r['function']+'(' in generated.mlir_text})
    if not bound_functions:raise ValueError('Positive direct-BF16 function is not called by generated device IR')
    elf=a.out/'design.elf'
    compile_mlir_module(generated.mlir_text,full_elf_path=elf,work_dir=a.out,
                        options=['--expand-load-pdis','--reconfig-teardown=false'])
    config=json.loads((a.out/'full_elf_config.json').read_text());entries=[]
    for kernel in config['xrt-kernels']:
        if len(kernel['arguments'])!=3:continue
        entries.extend(kernel['name']+':'+instance['id'] for instance in kernel['instance']
                       if instance['id'] not in ['aiecc_empty','reconfig_init'])
    if len(entries)!=1:raise ValueError('Ambiguous native three-buffer full-ELF entry')
    import aie.utils.compile.utils as compiler_utils
    import aie.utils.compile.jit.compilabledesign as design_impl
    binding=[source,Path(__file__),Path(compiler_utils.__file__),Path(design_impl.__file__),
             peano/'clang++',peano/'opt',Path(objcopy_path()),peano/'llvm-objdump']
    aie_root=Path(compiler_utils.__file__).resolve().parents[2]
    wheel=aie_root.parents[1]
    binding+=list(aie_root.rglob('*.py'))
    binding+=list((aie_root/'_mlir_libs').glob('*.so'))
    binding += [wheel/'bin'/name for name in ['aie-opt','aie-translate','aiecc'] if (wheel/'bin'/name).is_file()]
    for dep in a.out.glob('*.o.d'):
        text=dep.read_text().replace('\\\n',' ')
        for value in text.split(':',1)[1].split():
            path=Path(value)
            if path.is_file():binding.append(path)
    for r in cfg['implementation']:
        if record(r['path'])!=r:raise ValueError('Engine changed during compilation')
        binding.append(Path(r['path']))
    proof=dict(schema='orbit.native-high-compiled-matrix.v1',candidate=c,geometry=g,
        source_generator=record(source),input=record(mlir),elf=record(elf),entry=entries[0],
        arithmetic_objects=[record(p) for p in sorted(a.out.glob('*.o'))],
        llvm=[record(p) for p in llvm],direct_bf16_instructions=precision,disassembly=disassembly,
        called_arithmetic_functions=bound_functions,
        implementation=[record(p) for p in sorted(set(binding))],compiled=True,device_loaded=False,
        prior_mapping_used=False,bfp_emulation=False,compile_ns=time.perf_counter_ns()-start)
    (a.out/'precision-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(compiled=True,device_loaded=False,entry=entries[0],elf=proof['elf'],precision_calls=len(precision['call_instructions']))),flush=True)


if __name__=='__main__':main()
