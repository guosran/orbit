#!/usr/bin/env python3
"""Real tiny qualification; caller must receive the shared device queue slot."""
import argparse
import json
from pathlib import Path
import time
import filelock
import torch
from matmul import Matrix,BASELINE


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--candidate',type=Path);ap.add_argument('--cache-root',type=Path)
    a=ap.parse_args();torch.set_num_threads(1);started=time.perf_counter_ns()
    candidate=json.loads(a.candidate.read_text()) if a.candidate else BASELINE
    with filelock.FileLock('/tmp/npu.lock',timeout=600):
        matrix=Matrix(candidate,a.out,cache_root=a.cache_root)
        try:
            report=matrix.qualify()
            print(json.dumps(dict(passed=report['passed'],device_executed=True,
                native_launches=matrix.stats['native_launches'],wall_ns=time.perf_counter_ns()-started,tests=report['tests'])),flush=True)
        finally:matrix.close()


if __name__=='__main__':main()
