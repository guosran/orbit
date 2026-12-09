#!/usr/bin/env python3
"""Validate offloaded evidence; --restore recreates original tmpfs hardlinks."""
from pathlib import Path
import argparse,hashlib,json,os,shutil

HERE=Path(__file__).resolve().parent

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--restore',action='store_true');args=parser.parse_args()
    manifest=json.loads((HERE/'manifest.json').read_text());groups=manifest['groups'];root=Path(manifest['root'])
    assert manifest['phase'] in ('all-disk-copies-independently-hash-verified-originals-intact','complete')
    for group in groups:
        assert digest(group['object'])==group['sha256']
        for name in group['paths']:
            path=Path(name);assert path.is_relative_to(root)
            if path.is_symlink():assert os.readlink(path)==group['object']
            else:assert path.is_file() and digest(path)==group['sha256']
    required=sum(group['allocated_bytes'] for group in groups if all(Path(name).is_symlink() for name in group['paths']))
    print(json.dumps(dict(verified_groups=len(groups),restore_additional_tmpfs_bytes=required,restore_requested=args.restore)))
    if not args.restore:return
    assert shutil.disk_usage(root).free>=required+64*1024**2,'insufficient tmpfs headroom for complete restoration'
    for group in groups:
        regular=[Path(name) for name in group['paths'] if not Path(name).is_symlink()]
        if regular:
            first=regular[0];assert all(path.stat().st_ino==first.stat().st_ino for path in regular)
        else:
            first=Path(group['paths'][0]);temporary=Path(str(first)+'.goal-memory-restore-new');assert not temporary.exists()
            with open(group['object'],'rb') as incoming,temporary.open('xb') as outgoing:
                shutil.copyfileobj(incoming,outgoing,1024*1024);outgoing.flush();os.fsync(outgoing.fileno())
            assert digest(temporary)==group['sha256'];os.chmod(temporary,group['mode']);os.utime(temporary,ns=(group['atime_ns'],group['mtime_ns']));os.replace(temporary,first)
        for name in group['paths']:
            path=Path(name)
            if path==first:continue
            if path.is_symlink():
                temporary=Path(str(path)+'.goal-memory-restore-new');assert not temporary.exists();os.link(first,temporary);os.replace(temporary,path)
            else:assert path.stat().st_ino==first.stat().st_ino
        assert first.stat().st_nlink==len(group['paths']) and digest(first)==group['sha256']
        os.utime(first,ns=(group['atime_ns'],group['mtime_ns']))
    receipt=dict(restored=True,groups=len(groups),paths=sum(len(group['paths']) for group in groups),original_receipts_unchanged=True,project_offload_objects_retained=True)
    (HERE/'restoration-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))

if __name__=='__main__':main()
