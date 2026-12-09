#!/usr/bin/env python3
"""Exact authorized numerical-evidence relocation; no model or NPU access."""
from pathlib import Path
import hashlib,json,os,shutil,stat,time

PROJECT=Path('/home/shiran/project/orbit')
ROOT=Path('/dev/shm/orbit-qwen-high-coverage-boundary-diagnostic-v1')
OUT=PROJECT/'artifacts/qwen-goal-memory-offload-v1'
PLAN=PROJECT/'experimental/artifacts/qwen-diagnostic-memory-plan-20261202.json'


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def persist(path,value):
    temporary=Path(str(path)+'.new')
    with temporary.open('x') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def protected_paths():
    protected=set()
    def walk(value):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and value['path'].startswith(str(ROOT)+'/'):protected.add(value['path'])
            for x in value.values():walk(x)
        elif isinstance(value,list):
            for x in value:walk(x)
    for folder in ('artifacts/qwen-goal-v1','artifacts/qwen-joint-chain-v1','artifacts/qwen-weight-storage-k-proj-v1'):
        for path in (PROJECT/folder).rglob('*.json'):
            try:walk(json.loads(path.read_text()))
            except (OSError,ValueError):pass
    return protected


def active_paths():
    matches=[]
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name)==os.getpid():continue
        try:
            for fd in (process/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if target.startswith(str(ROOT)+'/'):matches.append(dict(pid=int(process.name),fd=fd.name,path=target))
                except OSError:pass
            for line in (process/'maps').read_text().splitlines():
                if str(ROOT)+'/' in line:matches.append(dict(pid=int(process.name),mapping=line))
        except OSError:pass
    return matches


def snapshot():
    s=os.statvfs('/dev/shm')
    available={line.split(':',1)[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if len(line.split())>=2 and line.split()[1].isdigit()}
    return dict(shm_free_bytes=s.f_bfree*s.f_frsize,mem_available_bytes=available['MemAvailable'],unix_time_ns=time.time_ns())


def main():
    if (OUT/'manifest.json').exists():raise ValueError('fresh offload destination required; use manifest for recovery')
    plan=json.loads(PLAN.read_text());assert plan['root']==str(ROOT)
    assert not active_paths(),'target evidence tree is active'
    protected=protected_paths();groups=[]
    for old in plan['inodes']:
        if old['classification']!='retained-numerical-NPY' or old['protected']:continue
        assert old['external_links']==0
        assert not set(old['paths']).intersection(protected)
        first=Path(old['paths'][0]);s=first.lstat();assert stat.S_ISREG(s.st_mode)
        assert (s.st_dev,s.st_ino,s.st_size,s.st_nlink)==(old['device'],old['inode'],old['bytes'],old['nlink'])
        for name in old['paths']:
            path=Path(name);assert path.is_relative_to(ROOT) and path.suffix=='.npy'
            t=path.lstat();assert (t.st_dev,t.st_ino,t.st_size)==(s.st_dev,s.st_ino,s.st_size)
        group=dict(old,group=len(groups),mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid,mtime_ns=s.st_mtime_ns,atime_ns=s.st_atime_ns)
        group['object']=str(OUT/'objects'/f'group-{len(groups):05d}-inode-{s.st_ino}.npy')
        groups.append(group)
    assert len(groups)==3219 and sum(x['allocated_bytes'] for x in groups)==2907938816
    assert shutil.disk_usage(OUT).free>sum(x['bytes'] for x in groups)+1024**3
    (OUT/'objects').mkdir()
    before=snapshot();started=time.perf_counter_ns()
    manifest=dict(schema='orbit.qwen-goal-memory-offload.v1',phase='copying-no-source-path-changed',root=str(ROOT),destination=str(OUT),
        inspection_plan=str(PLAN),inspection_plan_sha256=digest(PLAN),protected_paths=sorted(protected),before=before,
        canonical_path_caveat='Original numerical receipts are not rewritten. Old record() helpers resolve symlinks and therefore require restore.py --restore before historical audits using original canonical paths.',
        restore_scope='Restoration recreates original paths and original hardlink groups, content hashes, modes and timestamps. New inode numbers may differ from recorded originals.',groups=groups)
    persist(OUT/'manifest.json',manifest)
    for group in groups:
        source=Path(group['paths'][0]);target=Path(group['object']);h=hashlib.sha256()
        with source.open('rb') as incoming,target.open('xb') as outgoing:
            old_stat=os.fstat(incoming.fileno())
            while True:
                block=incoming.read(1024*1024)
                if not block:break
                h.update(block);outgoing.write(block)
            outgoing.flush();os.fsync(outgoing.fileno());new_stat=os.fstat(incoming.fileno())
        assert (old_stat.st_dev,old_stat.st_ino,old_stat.st_size,old_stat.st_mtime_ns)==(new_stat.st_dev,new_stat.st_ino,new_stat.st_size,new_stat.st_mtime_ns)
        group['sha256']=h.hexdigest();assert target.stat().st_size==group['bytes'] and digest(target)==group['sha256']
    manifest.update(phase='all-disk-copies-independently-hash-verified-originals-intact',copy_wall_seconds=(time.perf_counter_ns()-started)/1e9)
    persist(OUT/'manifest.json',manifest)
    assert not active_paths(),'target evidence tree became active'
    protected=protected_paths();assert not any(set(group['paths']).intersection(protected) for group in groups)
    journal=OUT/'replacement-journal.jsonl';changed=0
    with journal.open('x') as log:
        for group in groups:
            source=Path(group['paths'][0]);assert digest(source)==group['sha256']
            for name in group['paths']:
                path=Path(name);s=path.lstat();assert stat.S_ISREG(s.st_mode) and (s.st_dev,s.st_ino,s.st_size)==(group['device'],group['inode'],group['bytes'])
                temporary=Path(str(path)+'.goal-memory-offload-new');assert not temporary.exists() and not temporary.is_symlink()
                os.symlink(group['object'],temporary);os.replace(temporary,path);changed+=1
            assert all(Path(name).is_symlink() and os.readlink(name)==group['object'] for name in group['paths'])
            log.write(json.dumps(dict(group=group['group'],paths=len(group['paths']),original_inode=group['inode'],content_sha256=group['sha256']))+'\n');log.flush()
        os.fsync(log.fileno())
    after=snapshot();manifest.update(phase='complete',after=after,objects=len(groups),original_paths_preserved_as_symlinks=changed,
        logical_source_bytes=sum(x['bytes'] for x in groups),original_tmpfs_allocated_bytes=sum(x['allocated_bytes'] for x in groups),
        observed_shm_free_increase_bytes=after['shm_free_bytes']-before['shm_free_bytes'],total_wall_seconds=(time.perf_counter_ns()-started)/1e9,
        disk_content_verified_before_any_original_replacement=True,active_target_fds_or_mmaps_before_replacement=[])
    persist(OUT/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('phase','objects','original_paths_preserved_as_symlinks','logical_source_bytes','original_tmpfs_allocated_bytes','observed_shm_free_increase_bytes','copy_wall_seconds','total_wall_seconds')},indent=2))


if __name__=='__main__':main()
