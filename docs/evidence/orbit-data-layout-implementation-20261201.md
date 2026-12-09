# Typed physical layout implementation and integration evidence

**后续实现更新：** 以下是快照`3975daaa`前的整数布局实施记录；其中“不支持F₂ swizzle”是该阶段边界。现已新增真正的位线性映射、XOR、逆/复合/preimage，并接入密集物理布局、注册JSON和host回放，见[本轮表达与搜索实施记录](orbit-expression-search-implementation-20261201.md)与[Linear Layout说明](orbit-linear-layout-20261201.md)。仍没有自动赋予任意后端新布局kernel能力。

2026-12-01. This records the bounded implementation following the
[SDA data implementation proposal](orbit-sda-data-implementation-proposal-20261201.md).
Status is updated as implementation proceeds. The integrated
`check-taskflow-data-layout` target now passes: local planner 26 checks,
production ProgramSearch adapter 13 checks, source/operator suite 192 checks,
JSON registration 25 checks, Python host/CLI 12 tests and existing bridge 7 tests.
Physical layout tests include 720 permutations, exact FFN addresses, byte
transforms and bounded contiguous-run analysis; standalone GCC and Clang
ASan/UBSan runs passed. The existing native physical-mapping regression passed.
No new device execution or performance result is claimed here.

## Live implementation record

| Component | Current evidence | Remaining boundary |
| --- | --- | --- |
| Dense typed layout and exact factor/permutation maps | Implemented; strict standalone and sanitizer tests pass, including actual FFN rank-2 address formula and 512-to-1 run analysis | No masks, swizzles or arbitrary views |
| Registered packed-input graph | Implemented; `taskflow-program-operator-source-test` passes 192 checks | Registered readonly root inputs only; matching executable required |
| Host preparation and replay | Implemented; 12 layout/CLI tests + 7 existing bridge tests pass | Frozen Qwen artifacts are not automatically given new layout support |
| Bounded local layout search | Implemented; 26 integrated checks passed | Explicit serial amortization or complete-plan callback; source key requires caller verification |
| Production ProgramSearch adapter | 13 integrated checks passed with OR-Tools; full source-bound graph evaluator also exercised in operator suite | Consumer/source validation remains mandatory; arbitrary kernels are not synthesized |
| JSON registration schema tests | 25 checks passed in configured integrated build | Backend still must register matching compiled artifact |
| General read-complete, replication and BD reuse | Research proposal/motivation only | Not implemented in this change |


## Semantics and implemented scope

`PhysicalLayout` is a dense bijection from a logical coordinate to a physical
element offset. Each logical dimension is factored exactly into positive axes;
canonical axis IDs concatenate factors in logical dimension order. A complete
permutation orders those axes from slowest to fastest in physical storage.
Unit axes remain explicit. Ordinary row-major is included.

The original two-way split API uses `(outer, inner)` axes for each dimension.
The general factored API is necessary for the measured FFN case without changing
the source tensor's logical rank:

```json
{
  "kind": "split-permutation",
  "axis_factors": [[4096], [56, 4, 64]],
  "axis_order": [2, 1, 0, 3]
}
```

For logical `W[k,N]` of shape `[4096,14336]`, this gives physical shape
`[4,56,4096,64]` and offset
`(((N/64)%4 * 56 + N/256) * 4096 + k) * 64 + N%64`, with integer division.
The Python test checks this against the independently written formula at block
boundaries. A smaller analogous layout is materialized and compared byte for
byte with an independent nested-loop oracle.

The JSON descriptor permits exactly one factor form:

- `inner_factors`: one exact divisor per logical dimension; canonical axes are
  its outer and inner pair.
- `axis_factors`: a nonempty list of exact positive factors per dimension.

Serialization normalizes to `axis_factors`. Replay normalizes the two forms
before comparing the full descriptor. This normalization does not discard an
axis permutation, reshape a source value, or infer compatibility from equal
element counts.

Padding, masks, arbitrary strides, aliasing views, replication, F₂ swizzles,
segmented layouts and nonbijective mappings are outside this layout algebra.
Legacy registered padded rectangles remain a separate existing representation.
The host byte transforms preserve element bit patterns, including NaN payloads;
they do not numerically convert values. Contiguous-run analysis describes
physical addresses encountered in logical iteration order. A truncated analysis
is not a complete descriptor-count estimate or an infeasibility proof.

## Implemented integration and production boundaries

The ordinary native `ProgramGraph` checker requires `MappingCopy.layout` to be
`row_major` (`lib/Taskflow/ProgramGraph.cpp`, copy coverage check). That restriction
must remain until native consumer addressing, transfers, code generation and
independent backend checks support a new representation. Adding an accepted
layout string would bypass those obligations. The AIE scalar-pool verifier also
requires a static identity MemRef layout at its buffer roots.

The narrower existing integration path is registered external operator packing:

1. `ProgramOperatorPackedFragment` binds an actual readonly root source input
   to its physical allocation, logical source rectangle and backend artifact.
   Every source consumer must belong to the registered cover. Source rectangles
   must be disjoint, in bounds and cover the entire input.
2. An optional `physical_layout` descriptor maps that fragment's
   `source_extents`. Typed physical shape must match its expanded layout shape,
   physical offsets must be zero, physical strides must be row-major for the
   expanded rank, and allocation bytes must exactly match dtype and volume.
3. Materialization continues to use the existing region/version/copy/data-edge
   tables. The packed graph checker independently rebuilds the immutable source
   ABI and registered transformation before comparing complete graph identity.
   It does not relax the ordinary graph checker.
4. The replay bridge checks the selected descriptor and allocation metadata
   against the actual preparation registration. A missing descriptor on either
   side, changed map, malformed typed allocation or unknown descriptor key is
   rejected. Normalized equivalent inner/factored syntax is accepted.

The Python executable helper is
`experimental/qwen-runtime-search/physical_layout.py`:
`pack_fragment_bytes(row_major_fragment_bytes, registered_fragment)` validates
the typed physical contract and returns packed bytes. It assumes the caller has
already extracted that source rectangle in logical row-major order. It is a
reference host implementation, with element-wise Python work; large production
weights should use the C++ byte transform or a separately checked vectorized
implementation.

The same module provides a runnable host materialization tool. Save a config
such as the following in `layout.json` (the small shape makes this example quick):

```json
{
  "logical_shape": [3, 24],
  "element_bytes": 2,
  "physical_layout": {
    "kind": "split-permutation",
    "axis_factors": [[3], [2, 3, 4]],
    "axis_order": [2, 1, 0, 3]
  }
}
```

```sh
python3 experimental/qwen-runtime-search/physical_layout.py inspect --config layout.json
python3 experimental/qwen-runtime-search/physical_layout.py pack \
  --config layout.json --input weights.raw --output packed.raw
python3 experimental/qwen-runtime-search/physical_layout.py unpack \
  --config layout.json --input packed.raw --output restored.raw
```

`inspect` prints normalized factors, physical shape, element count and bytes.
Pack/unpack require exact input byte length and limit payloads to 256 MiB unless
`--max-bytes` explicitly changes that bound. They refuse existing outputs unless
`--force` is given. Materialization completes before an atomic output commit;
errors preserve an existing output. With `--force`, input and output may be the
same path because all input is read before replacement. The CLI only transforms
raw host bytes; descriptor inspection does not certify a backend kernel.

`experimental/qwen-runtime-search/replay-r18-selection.py::verify_packing`
consumes the descriptor in an existing replay path. Its existing readonly source
and actual-artifact obligations remain. The frozen Qwen r18 preparation in
`qwen-r18-ffn.py::add_layer` and its rank-two kernels have not acquired a new
packing mode. **No existing Qwen or AIR artifact is thereby certified to consume
the FFN split/permutation layout.** A backend must register a matching compiled
artifact, bit-preserving preparation and numerical gate before selecting it.

## Candidate selection and full-program evaluation

`DataLayoutSearch` is a bounded local finite-domain planner. Each choice names a
layout, additional persistent bytes, consumer contract, immutable source/version
key and known or unknown timing. Baseline index zero is visited first. Cached
alternatives require an immutable source declaration; a runtime wrapper must
actually verify the source/version identity. A string key alone proves no such
identity.

An explicit serial timing mode can model
`sum(setup) + invocations * sum(per-call)`. This is useful for conditional packing
amortization. It is not concurrent makespan. A full-assignment evaluator is the
integration point for resource interactions, shared copies, actual scheduling
and complete output delivery. Unknown feasibility/cost and incomplete enumeration
must prevent unsupported optimality or infeasibility claims. Optimality, when
proved, concerns only the supplied finite domain and declared objective.

The implemented `ProgramDataLayoutSearch` adapter exposes typed layout groups
as ordinary `ProgramSearch` dimensions and calls the existing branch-and-check
driver. It shares validation/eligibility/capacity guards with the local planner,
preserves baseline index zero, retains ranked and feasible-unpriced evidence
separately, and preserves full evaluator payload and source MLIR. It does not
run a nested enumeration or impose an additive latency surrogate. With the
optional solver unavailable, the existing baseline-only/Unavailable behavior
is retained (11 standalone stub checks passed).

The production test evaluates a coupled two-group cost where choosing both
locally attractive alternatives is worse than selecting only one (200 versus
20 time units). A separate operator-suite test resolves two layouts to fixtures,
materializes real source-bound ProgramGraphs, runs the complete operator graph
evaluator and independent graph check for each candidate. These are executable
host/compiler contract tests, not device performance measurements.

Backend users still must implement the following callback responsibilities:

1. Resolve each layout choice to a real backend registration and source version.
2. Materialize the complete source-bound operator/physical graph.
3. Run common source, coverage, copy, allocation, lifetime and backend checks.
4. Evaluate complete scenario cost, including host packing, retained copies,
   invocation horizon and any shared-resource effects.
5. Fully materialize and replay the selected candidate against the registered
   source/artifact/preparation contract.

The local planner itself does not insert pack events into the native graph,
model asynchronous read-complete release, prove FIFO progress or model BD/lock
recycling. It does not automatically generate a consumer kernel, infer a DMA
conversion, or import a persistent packed weight across a source update.

## Checks and reproducible commands

Executed successfully in this workspace:

```sh
python3 experimental/qwen-runtime-search/test-physical-layout.py
# 12 tests passed
python3 experimental/qwen-runtime-search/test-r19-selected-bridge.py
# 7 existing bridge tests passed
```

These cover the original-rank FFN offset formula, independent host packing
oracle, raw-bit preservation, inverse round trip, all permutations of a small
factored tensor, invalid domains and buffers, C++ schema normalization, replay
descriptor tampering, malformed registered allocation metadata and the existing
legacy padded rectangle contract. CLI checks cover normalized inspection,
pack/unpack file round trips, explicit in-place replacement, overwrite refusal,
byte-limit failures and preservation of existing output on malformed input.

Run all new integrated contracts with:

```sh
cmake --build /tmp/orbit-review-full-build --target check-taskflow-data-layout -j 3
```

The current configured integrated build is `/tmp/orbit-review-full-build`;
its CMake cache points at this checkout and enables AIR, Neura and OR-Tools.
The source checkout's `build-core` symlink points to an archived November 4
build and is not evidence for this implementation. Existing integration checks
available in the current build are:

```sh
cmake --build /tmp/orbit-review-full-build --target \
  taskflow-program-search-test check-taskflow-program-physical-mapping
/tmp/orbit-review-full-build/tools/taskflow-opt/taskflow-program-search-test
```

Integration check receipt:

| Check | Result / evidence |
| --- | --- |
| Physical layout C++ test | PASS: exact factor validation, 720 permutations, bijection/inverse, byte transforms, run-budget boundary |
| Data layout search C++ test | PASS 26: scenario-dependent choice, capacity, unknown costs, version/consumer guards, budget status |
| Registered operator integration | PASS 25 JSON checks and 192 operator checks: factor forms, typed shape/bytes, rebuilt graph, real graph evaluator through layout search |
| Existing native graph contracts | PASS: physical mapping regression; native `row_major` restriction retained |
| Actual backend execution | Matching registered compiled artifact, source-bit preparation proof, full numerical output gate; currently outside this change |

Fresh Core configuration, if needed, follows the repository build contract:

```sh
LLVM_BUILD=/home/shiran/project/llvm-project/build \
  bash scripts/build-core.sh /tmp/orbit-layout-core-build
```

This creates an independent Core build and runs its compiler suite. It does not
exercise a device, certify a new device layout or reproduce the archived timing
results discussed in the research proposal.

## Actual planner motivation run

The new C++ local search was run on 256 scenarios using archived FFN timing
parameters. Independent Python checking confirms the two-choice optimum in each
scenario. Packing is chosen from invocation 8 with copy-only setup, or 28 when
including the maximum archived validation-hash setup. With no room for the
additional 224 MiB payload, it is never selected. This is a conditional serial
model experiment, not a new device execution or a full compiler timing result.
[Results, plot, timing boundary and reproducible commands](orbit-data-layout-search-20261201/README.md).

## Final verification receipt

Final aggregate rerun and existing native physical-mapping checks passed; the
unchanged production ProgramSearch suite passed 29 checks. Exact commands,
return codes and captured output are saved in
[checks.json](orbit-data-layout-search-20261201/checks.json). Current relevant
implementation/test file hashes are saved in
[implementation-sha256.json](orbit-data-layout-search-20261201/implementation-sha256.json).
These hashes identify this dirty-worktree snapshot, not a Git commit or a
hardware artifact certification.

Public entry points are [PhysicalLayout.h](../../include/Taskflow/PhysicalLayout.h),
[DataLayoutSearch.h](../../include/Taskflow/DataLayoutSearch.h), and
[ProgramDataLayoutSearch.h](../../include/Taskflow/ProgramDataLayoutSearch.h).
The registered graph path is
[ProgramOperatorMapping.h](../../include/Taskflow/ProgramOperatorMapping.h).
