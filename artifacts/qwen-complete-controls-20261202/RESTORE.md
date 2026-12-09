# Complete Qwen control outputs

This archive preserves the complete raw array evidence for the three seven-call
CPU/native-anchor/selected-native retests and the streaming/resident64MiB pair.
It contains exactly the files listed in `manifest.json`: 3,285 NPY paths and 168
JSON records. Duplicate content is represented by ordinary tar hard links.
There is one additional embedded `archive-manifest.json` member.

The arrays were checked against each original gate/complete expected SHA before
archiving. Every decoded regular member and hard link was checked independently;
all original files were then rehashed unchanged. No original output was removed.
The archive excludes external native caches, checkpoint weights and toolchains.
JSON dependency records preserve their identities but those external files are
not included. This is an output-evidence archive, not a standalone model runtime.

Run verification from any working directory:

```sh
python3 /home/shiran/project/orbit/artifacts/qwen-complete-controls-20261202/verify.py
```

To inspect or recover into an isolated destination, first verify, create an empty
restore directory with enough storage, then extract without stripping paths:

```sh
mkdir /tmp/qwen-output-restore
tar -xzf complete-output.tar.gz -C /tmp/qwen-output-restore
```

Members retain their original path relative to `/`, so the restored generated
roots are under `RESTORE/dev/shm/`. Existing original JSON paths can be resolved
against that prefix for offline auditing. To restore the exact old absolute
paths, first ensure both `/dev/shm/orbit-qwen-frozen-selected-seven-call-v1` and
`/dev/shm/orbit-qwen-full-residency-control-64MiB-v1` are absent; only then extract
with `-C /`. Never overwrite active experiment roots. Original live roots remain
present and were not altered by this archival step.

`receipt.json` binds the compressed bytes and verification counts. The tar and
large per-file manifest are intentionally excluded from Git; retain them together
with this verifier and receipt in durable project storage.
