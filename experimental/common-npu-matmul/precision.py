"""Positive direct-BF16 MAC evidence from actual retained per-core LLVM."""
import re
from pathlib import Path


def inspect_llvm(paths):
    expected='llvm.aie2p.I512.I512.ACC1024.bf.mac.conf'
    calls=[];cores=[]
    for path in paths:
        body=None;local=[]
        for lineno,line in enumerate(Path(path).read_text().splitlines(),1):
            match=re.search(r'^define\b.*?@([^ (]+)\(',line)
            if match:body=match[1]
            if body and re.search(r'\bcall\b',line):
                symbol=re.search(r'@([^ (]+)\(',line)
                if symbol:
                    symbol=symbol[1]
                    if 'bfp' in symbol.lower():raise ValueError('Actual core calls a BFP conversion/MAC')
                    if 'mac.conf' in symbol and symbol!=expected:
                        raise ValueError('Unregistered matrix MAC intrinsic: '+symbol)
                    if symbol==expected:
                        if not re.search(r'\bcall\b[^@]*<32 x float>\s+@',line) or line.count('<32 x bfloat>')!=2:
                            raise ValueError('Direct BF16 intrinsic operand/accumulator types differ')
                        local.append(dict(path=str(Path(path).resolve()),line=lineno,function=body,
                                          intrinsic=symbol,instruction=line.strip()))
            if line=='}':body=None
        if local:cores.append(str(Path(path).resolve()));calls.extend(local)
    if not calls:raise ValueError('No positive direct BF16 matrix MAC call instruction evidence')
    return dict(expected_intrinsic=expected,call_instructions=calls,llvm_with_direct_mac=cores,
                operand_type='2 x vector<32xbf16>',accumulator_type='vector<32xf32>',
                bfp_calls=0,scope='Actual installed compiler LLVM call instructions; not a source-version inference')
