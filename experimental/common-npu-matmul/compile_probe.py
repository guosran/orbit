#!/usr/bin/env python3
"""Compile one actual kernel without device use; inspect its precision IR."""
import argparse
import json
from pathlib import Path
import torch
from matmul import Matrix,BASELINE


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--candidate',type=Path);ap.add_argument('--shape',type=int,nargs=3,default=[32,32,64],metavar=('M','N','K'))
    a=ap.parse_args();candidate=json.loads(a.candidate.read_text()) if a.candidate else BASELINE
    matrix=Matrix(candidate,a.out);m,n,k=a.shape;g=matrix.geometry(torch.empty(m,k),torch.empty(k,n))
    _,proof=matrix.compile_shape(g,[g[4],1]);matrix.finish()
    print(json.dumps(dict(compiled=True,device_loaded=False,geometry=g,proof=proof['schema'],llvm=len(proof['llvm']))),flush=True)


if __name__=='__main__':main()
