# Access-derived executable FFN layout search

This client connects generic `AccessPatternLayout` proposals to the production
`searchProgramDataLayouts` / `ProgramSearch` driver. Each admitted assignment is
proved, compiled and measured as a complete five-op SwiGLU. There are no archived
latency constants or built-in winning layouts in the search or lowering code.

The supported executable contract is deliberately explicit: the bound STREAM
six-buffer, BF16 MEDIUM, two-configuration front/down ABI with static generic
DMA syntax. Existing compute tiling, replicas, FIFO programs and arithmetic are
fixed in this client. The current CLI's byte budget assumes these BF16 weights.
Task/source search and whole-task data-retention search remain separate existing
Orbit clients; this experiment does not jointly search all their dimensions.

## Algorithm

1. Parse actual weight DMA walks; infer mixed-radix factor boundaries from their
   steps/extents, then enumerate bounded axis permutations. Each emitted rewrite
   has a complete symbolic or exhaustive address proof. Unknown proof is skipped.
2. Keep baseline first, plus a bounded prefix sorted by total contiguous address
   runs. This is candidate generation, not a latency surrogate. For the measured
   FFN the factors have five axes: 120 permutations, 3 retained choices per weight.
3. CP-SAT proposes combinations with a choice-coverage objective; evaluated plans
   are excluded. Every callback executes the full plan. With a 3x3 domain and nine
   evaluations this checks every admitted combination. CP-SAT does not predict
   latency or prune using an invented additive objective.
4. Rank by one-time packing copy + N times complete-entry measured p50. Baseline
   makes no extra copy. Capacity is an additional persistent packed-copy budget;
   actual on-device legality is additionally checked by compilation/execution.
5. Freeze the winner, check held-out seeds and compare with baseline and the
   independently most-contiguous weight layouts. Preserve stress-test failures.

A finite-domain optimal report refers only to the admitted prefix and observed
prices. It does not establish a global physical optimum or all-layout coverage.
The full-plan evaluator is synchronous; the solver wall quota is soft around it.
Compilation subprocesses and device waits have separate bounds. Board use takes
`/tmp/npu.lock` for the complete hardware context lifecycle.

## Reproduction on the configured host

Use the AIE Python environment (NumPy and the installed runtime/compiler bindings).
Choose a new output path with enough space, preferably tmpfs for compilation.
The source/input fixtures below are the source-bound native STREAM run already
used for the baseline qualification; the preparation step verifies their hashes.

```sh
cmake --build /tmp/orbit-review-full-build --target orbit-layout-search check-orbit-access-layout -j 2

/home/shiran/project/aie-toy/.venv/bin/python -B experimental/ffn-layout-search/prepare.py \
  --recipe /tmp/orbit-stream-swiglu-native-medium-v1/recipe.json \
  --case /tmp/orbit-stream-swiglu-large-inputs-v1/small-normal-20261130 \
  --out /dev/shm/orbit-ffn-new-campaign

/tmp/orbit-review-full-build/tools/orbit-layout-search/orbit-layout-search \
  /dev/shm/orbit-ffn-new-campaign/search-config.json

/home/shiran/project/aie-toy/.venv/bin/python -B experimental/ffn-layout-search/validate.py \
  --search /dev/shm/orbit-ffn-new-campaign/search \
  --inputs /tmp/orbit-stream-swiglu-large-inputs-v1 \
  --out /dev/shm/orbit-ffn-new-campaign/validation --calls 300

/tmp/orbit-stream-bottlenecks-v2/venv/bin/python -B experimental/ffn-layout-search/report.py \
  --root /dev/shm/orbit-ffn-new-campaign --out /tmp/orbit-ffn-new-report
```

Preparation records raw input versions; `measure.py` validates actual input file
and raw-array hashes before device use. `backend.py` separately binds every IR,
helper and arithmetic object. See [backend contract](README-backend.md).

CPU-only checks (no device initialization):

```sh
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/ffn-layout-search/test_backend.py
/home/shiran/project/aie-toy/.venv/bin/python -B test/TaskflowGeneric/ffn_layout_measure_test.py
cmake --build /tmp/orbit-review-full-build --target check-orbit-access-layout -j 2
```

`archive.py` retains JSON, logs, IR, ELF/objects and lossless full Y captures, with
content-deduplicated gzip arrays and a verified original-path index. Large input
arrays stay in their existing fixture; their manifests and hashes are archived.

[Actual results and scope](../../docs/evidence/orbit-ffn-automatic-layout-search-20261201.md).
