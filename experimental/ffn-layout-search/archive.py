"""Losslessly archive small campaign evidence and content-deduplicated full Y.

The file index maps original absolute paths to stored paths. Raw inputs are
bound by their existing manifests, not copied into this archive.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil


def sha(data): return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    records=[]
    def add(path, relative):
        payload=path.read_bytes(); digest=sha(payload)
        if path.suffix=='.npy':
            destination=a.out/'arrays'/f'{digest}.npy.gz'
            if not destination.exists():
                destination.parent.mkdir(exist_ok=True,parents=True)
                destination.write_bytes(gzip.compress(payload,compresslevel=6,mtime=0))
            if gzip.decompress(destination.read_bytes())!=payload:raise ValueError('lossless archive mismatch')
            encoding='gzip'
        else:
            destination=a.out/relative;destination.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(path,destination);encoding='identity'
            if destination.read_bytes()!=payload:raise ValueError('archive copy mismatch')
        records.append(dict(original=str(path.resolve()),stored=str(destination.relative_to(a.out)),encoding=encoding,
                            sha256=digest,bytes=len(payload),stored_sha256=sha(destination.read_bytes())))
    for path in sorted(a.root.rglob('*')):
        if path.is_file() and path.suffix in {'.json','.log','.npy','.mlir','.elf','.o'}:
            add(path,Path('campaign')/path.relative_to(a.root))
    description=json.loads((a.root/'description.json').read_text())
    sources=[]
    def find(value):
        if isinstance(value,dict):
            if {'path','sha256','bytes'}<=set(value):sources.append(value)
            for v in value.values():find(v)
        elif isinstance(value,list):
            for v in value:find(v)
    find(description)
    for n,source in enumerate(sources):
        path=Path(source['path']);data=path.read_bytes()
        if sha(data)!=source['sha256'] or len(data)!=source['bytes']:raise ValueError('bound source changed')
        add(path,Path('bound-sources')/str(n)/path.name)
    results=json.loads((a.root/'validation/results.json').read_text())
    seen=set()
    for row in results['records']:
        record=row['result']['sources']['case']['manifest'];path=Path(record['path'])
        if str(path) not in seen:
            if sha(path.read_bytes())!=record['sha256']:raise ValueError('input manifest changed')
            add(path,Path('input-manifests')/path.parent.name/path.name);seen.add(str(path))
    (a.out/'index.json').write_text(json.dumps(dict(schema='orbit.lossless-campaign-archive.v1',files=records,
        input_arrays='not duplicated; bound source manifests retained; complete output arrays retained losslessly'),indent=2)+'\n')
    for r in records:
        data=(a.out/r['stored']).read_bytes()
        if sha(data)!=r['stored_sha256']:raise ValueError('stored artifact hash mismatch')
        if r['encoding']=='gzip':data=gzip.decompress(data)
        if sha(data)!=r['sha256'] or len(data)!=r['bytes']:raise ValueError('decoded artifact mismatch')
    print(json.dumps(dict(files=len(records),complete_output_arrays=len([r for r in records if r['original'].endswith('.npy')]),
         unique_stored_files=len({r['stored'] for r in records}),verified=True)))


if __name__=='__main__':main()
