# Reversible offload of historical Qwen numerical evidence

This task-specific offload frees tmpfs RAM for the active full-model performance goal. It moves only the explicitly inventoried, inactive, unbound NPY inode groups from `/dev/shm/orbit-qwen-high-coverage-boundary-diagnostic-v1`. Model weights, sources, metadata, bound `source.json`, and current goal/cache proofs remain in place.

Every complete disk copy is independently SHA256-verified before any original path is replaced. `manifest.json` retains each original path, original inode/link identity, size, mode, timestamps and content hash. All original hardlink pathnames become symlinks to the verified disk object. `replacement-journal.jsonl` records every completed group. Original numerical receipts are never rewritten.

**Canonical-path limitation:** historical `record()` helpers call `Path.resolve()`, so they will observe the new disk canonical path despite identical bytes. Restore the original tmpfs paths before rerunning historical audits that compare canonical file records.

Validate all copies and original-path links without restoring:

```sh
python3 artifacts/qwen-goal-memory-offload-v1/restore.py
```

After stopping jobs that read this evidence tree and ensuring at least3 GiB free tmpfs space, recreate the original paths and hardlink topology:

```sh
python3 artifacts/qwen-goal-memory-offload-v1/restore.py --restore
```

Restoration preserves bytes, file modes, timestamps and hardlink grouping. New kernel inode numbers may differ from the recorded originals. Disk copies remain available after restoration. A partial restore can be resumed with the same command; it verifies existing regular files and completes remaining links.
