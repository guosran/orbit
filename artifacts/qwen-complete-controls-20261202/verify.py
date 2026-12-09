#!/usr/bin/env python3
"""Verify this finite output archive without extracting or importing model code."""
from pathlib import Path
import hashlib,json,tarfile
root=Path(__file__).resolve().parent
receipt=json.loads((root/'receipt.json').read_text());archive=root/'complete-output.tar.gz'
def sha(stream):
 h=hashlib.sha256();n=0
 for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk);n+=len(chunk)
 return n,h.hexdigest()
with archive.open('rb')as stream:assert sha(stream)==(receipt['archive']['bytes'],receipt['archive']['sha256'])
raw=(root/'manifest.json').read_bytes();manifest=json.loads(raw);expected={e['archive_path']:e for e in manifest['entries']};verified={};manifest_seen=False
with tarfile.open(archive,mode='r|gz')as tar:
 for member in tar:
  if member.name=='archive-manifest.json':
   assert not manifest_seen and tar.extractfile(member).read()==raw;manifest_seen=True;continue
  assert member.name in expected and member.name not in verified
  assert not member.name.startswith('/') and '..'not in Path(member.name).parts
  entry=expected[member.name]
  if member.islnk():assert member.linkname in verified;actual=verified[member.linkname]
  else:
   assert member.isfile();actual=sha(tar.extractfile(member))
  assert actual==(entry['bytes'],entry['verified_sha256']),member.name
  if entry['kind']=='npy':assert actual[1]==entry['original_expected_sha256']
  verified[member.name]=actual
assert manifest_seen and set(verified)==set(expected)
print(f'PASS: {len(verified)} decoded source files, including {manifest["npy_count"]} NPY files; archive SHA and every decoded content SHA match')
