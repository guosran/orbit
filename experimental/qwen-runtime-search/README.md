# Qwen runtime search

This directory contains the active external-runtime Qwen registration, calibration,
search and replay tools. The common search implementation is
`program-operator-search.cpp`; Python registers executable source covers and
replays the checked selection. See [the mapping interface and entry points](README-joint-mapping.md)
and [the r19 report](../../docs/taskflow-qwen-joint-mapping-r19.md) for the
experiment's boundaries and evidence.

The active workflow uses `prepare-r19-campaign.py`,
`run-independent-r19-campaign-v2.py`, `audit-qwen-r19-ready.py` and
`fit-r19-catalogue-v2.py`. Source-cover expansion and `launch-observed-search.py`
feed the C++ search; `replay-r19-selection.py`, `run-r19-selected.py` and
`execute-r19-prepared.py` execute its checked graph. Missing prices and unproved
memory capacity cannot certify a feasible implementation. Beam convergence does
not certify global optimality.

Several r18 helpers remain runtime dependencies, including
`../../scripts/qwen-r18-runtime.py`, `qwen-r18-ffn.py`,
`../../scripts/qwen-r18-decode.py`,
`routed-r18-runtime.py` and the r18 selection checks used by r19 replay. The
prepared runner `run-r19-prepared-memory-v2.py` is also active: campaign manifests
name it through their preparation entrypoint. These names describe their origin,
not permission to remove them.

CPU contracts use synthetic fixtures and never provide performance evidence.
Run unittest suites in the Qwen Python environment with NumPy installed. Two
standalone checks are `test-fit-r19-verification.py` and
`test-expand-r19-cover-neighbors.py`. `test-fit-r19-catalogue.py` additionally
requires an existing execution directory and source identity; it audits saved
trace intervals through the current v2 fitter. `test-qwen-r19-regions.py` requires
an actual extracted source, vendor checkout and the vendor Python model
environment; its optional `--compile` path also runs CPU kernel compilation.

## Historical source preservation

Superseded r16/r17 drivers, failed campaign continuations, diagnostics and v1
producer duplicates were removed after preserving the complete original checkout
at commit `e850af2ae623f00c64e18aab772496e7776a2f76`. The snapshot is
`/home/shiran/project/orbit-artifact/.work/source-snapshots/orbit-e850af2ae623-before-review-cleanup.tar.gz`
with SHA256 `d2ae22c18415512c2d02a976dae21dba87e3d30625bebd445aeaea4c11e4f38e`;
the adjacent manifest records every original tracked path and hash.

Old receipts still bind those original paths and bytes. Inspect or replay them
from the preserved checkout and its original artifact environment. The active
checkout does not promise that removed historical entrypoints remain executable.
Raw results, archived producer code, sealed manifests and numerical receipts
were not rewritten. New source extraction and calibration produce new identities;
an old sealed catalogue does not authenticate changed producers.
