#!/usr/bin/env python3
"""Opt-in actual ELF compile of proved packed IR, retaining original .o bytes.

This driver never opens a device. Run only after the campaign resource owner
hands over compiler/CPU resources. It does not regenerate arithmetic kernels.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import importlib.util
_backend_spec=importlib.util.spec_from_file_location('orbit_native_packed_backend',Path(__file__).with_name('backend.py'))
backend=importlib.util.module_from_spec(_backend_spec)
_backend_spec.loader.exec_module(backend)


def compile_materialization(directory):
    directory=Path(directory).resolve(strict=True)
    receipt=json.loads((directory/'materialization.json').read_text())
    desc=json.loads((directory/'description.json').read_text())
    original_path=receipt['original_proof']['path']
    if backend.describe(original_path)!=desc:
        raise ValueError('original Task input/kernel binding changed')
    if backend.record(directory/'input.mlir')!=receipt['input']:
        raise ValueError('proved packed input changed before compilation')
    candidate=json.loads((directory/'candidate.json').read_text())
    if backend.digest(candidate)!=receipt['candidate_identity']:
        raise ValueError('proved candidate changed before compilation')
    # Independently rerun ordered-address proof before admitting compiler input.
    rewritten,proof=backend.rewrite(Path(desc['input']['path']).read_text(),desc,candidate)
    if rewritten!=(directory/'input.mlir').read_text() or proof!=receipt['proof']:
        raise ValueError('materialization proof receipt mismatch')
    out=directory/'compiled';out.mkdir(exist_ok=False)
    started=time.perf_counter_ns()
    os.environ.setdefault('PEANO_INSTALL_DIR',str(Path(sys.prefix)/'lib/python3.12/site-packages/llvm-aie'))
    from aie.ir import Context, Location, Module
    from aie.dialects import aie, aiex  # register the real source dialects
    from aie.utils import set_current_device
    from aie.iron.device import NPU2
    from aie.utils.compile import compile_mlir_module
    # Verifies both modules without canonicalizing or changing arithmetic IR.
    with Context(),Location.unknown():
        for text in [Path(desc['input']['path']).read_text(),rewritten]:
            if not Module.parse(text).operation.verify():raise ValueError('AIE IR verification failed')
    set_current_device(NPU2())
    for obj in desc['arithmetic_objects']:
        (out/Path(obj['path']).name).symlink_to(obj['path'])
    elf=out/'design.elf'
    compile_mlir_module(rewritten,full_elf_path=elf,work_dir=out,
                        options=['--expand-load-pdis','--reconfig-teardown=false'])
    for obj in desc['arithmetic_objects']:
        if backend.record(obj['path'])!=obj or backend.record(out/Path(obj['path']).name)!=obj:
            raise ValueError('compiled arithmetic object differs from bound original')
    cfg=json.loads((out/'full_elf_config.json').read_text());entries=[]
    for kernel in cfg['xrt-kernels']:
        if len(kernel['arguments'])!=3:continue
        entries.extend(kernel['name']+':'+inst['id'] for inst in kernel['instance'] if inst['id'] not in ['aiecc_empty','reconfig_init'])
    if len(entries)!=1:raise ValueError('ambiguous native three-buffer ELF entry')
    if backend.describe(original_path)!=desc:raise ValueError('source changed during compile')
    original=json.loads(Path(original_path).read_text())
    result=dict(schema='orbit.native-packed-high-compiled-matrix.v1',candidate=desc['candidate'],geometry=desc['geometry'],
                input=receipt['input'],elf=backend.record(elf),entry=entries[0],compiled=True,device_loaded=False,
                bfp_emulation=False,arithmetic_objects=desc['arithmetic_objects'],llvm=desc['llvm'],
                direct_bf16_instructions=original['direct_bf16_instructions'],
                called_arithmetic_functions=original['called_arithmetic_functions'],
                original_proof=receipt['original_proof'],materialization=backend.record(directory/'materialization.json'),
                packing_layout=candidate['weights'][0]['layout'],physical_source_shape=desc['weights'][0]['shape'],
                compile_ns=time.perf_counter_ns()-started,
                implementation=original['implementation']+[backend.record(p) for p in
                    [Path(__file__),Path(backend.__file__),Path(__file__).with_name('runtime.py')]])
    backend.write(directory/'precision-proof.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    result=compile_materialization(a.directory)
    print(json.dumps(dict(compiled=True,device_loaded=False,elf=result['elf'],entry=result['entry'])))
