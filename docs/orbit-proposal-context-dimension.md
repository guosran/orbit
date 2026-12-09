# Measured context centers for ProgramSearch

`ProgramSearchOptions::proposalContextDimension` optionally chooses one finite
coordinate whose choices identify exploration families. The CLI spelling is
`proposal_context_dimension`. Index zero is valid. For example:

```json
{
  "mode": "finite-task-data",
  "proposal_policy": "multiscale-neighborhood",
  "proposal_context_dimension": 0
}
```

The remaining required CLI fields still specify the actual domain, provider,
source identity and budgets. The CLI accepts a nonnegative JSON integer within
the finite domain; booleans, floating values, null, strings, negative and
out-of-range indices fail before the first provider callback. The option
requires a neighborhood policy. The CLI rejects it for `source-data`, where
rewrites can change the meaning and size of the data coordinates. Typed callers
are responsible for binding their chosen coordinate to their domain.

## Why retain more than the global incumbent?

A measured CPU baseline can remain cheaper than every measured native plan.
Centering every local proposal on that baseline then gives little attention to
improvements within the native family. This option retains the best measured
plan within each context as an additional exploration center. The global winner
still depends exclusively on the original evaluator result and price. This
does not assert that any native plan is faster, and does not replace actual
measurement with a predicted or additive cost.

Only known-feasible evaluations with a finite, nonnegative price can create or
improve a family center. This happens after the existing cost sanitization.
Unknown feasibility, infeasibility, missing/invalid prices, predictions and
pending proposals cannot establish centers. A center retains a trace index,
price and cursors; its assignment is reconstructed from the existing evaluation
trace. Large evaluator result objects are not copied for each family.

## Proposal ordering and conservative singleton proof

The zero baseline remains first. The existing coverage cadence, legal domain,
assignment exclusions, budgets, candidate ranking and global-winner rule stay
in place. In local slots, round-robin selection visits measured families with
no singleton proof. Each family independently alternates scope-block and
coordinate preferences. Each family's scope cursor independently cycles every
scope group. A pair of families therefore cannot become locked to different
modes or to disjoint scope subsets merely through alternating global cursors.

For a fixed context choice, a compatibility table containing that coordinate
can prove another coordinate fixed: its nonempty projection must contain only
the measured center's value. A dimension with one declared choice is also
fixed. Only when every other coordinate is fixed this way is the family
skipped. This proof is intentionally incomplete: it does not combine tables by
constraint propagation or reason through activation clauses. Empty projections
and a single observed sample do not prove singleton status. Family zero is not
special. The already bounded table payload is scanned lazily once per priced
family, with periodic cancellation/deadline checks; aborted analysis retains
the family rather than claiming a proof. Analysis time is reported separately.

If no eligible measured family center exists yet, a local slot uses the actual
global incumbent as its Hamming center, without releasing a scope block. This
bootstrap preference can cross a singleton boundary to a nearby legal plan
even when an earlier global coverage candidate has unknown feasibility or
price. It does not import an old price, name a preferred native choice or force
a family. Bootstrap does not consume any family's mode or scope cursor. Once
an eligible measured family exists, singleton families are skipped normally.
Neighborhood coefficients and solver hints use the same selected center.
The preferences are soft: even a coordinate in another
context can be proposed if compatibility, coverage or the remaining unchecked
domain makes that preferable. Scope-block moves may themselves free the
context coordinate. There is no temporary family restriction, so an
infeasibility result still refers to the entire remaining legal domain.
The option does not guarantee discovery of arbitrary nonadditive joint wins
within a finite evaluation budget.

## Evidence in the report

`proposal_context_centers` records each measured family center's context,
`center_evaluation_call`, price and `singleton_proved`. The report also records
the configured coordinate, singleton-proof rule and analysis milliseconds.

With the option enabled, each solver trace includes:

- `preferred_context`: the selected measured family, or null for coverage or
  global-incumbent bootstrap.
- `center_evaluation_call` and `evaluations_completed`: the actual earlier
  measurement that supplies the center, and the measurement count before solve.
- `actual_context`: the solver's returned context, or null without an assignment.
- `center_kind`: `measured-context`, `global-incumbent-bootstrap`, or `none`.
- `context_fallback_reason`: `no-measured-non-singleton-context` for bootstrap,
  otherwise null. Bootstrap's center call refers to the real global evaluation,
  and is not represented as a non-singleton family center.
- `neighborhood_preference_active`: whether the local Hamming objective was
  active, including bootstrap.
- `context_preference_active`: whether a measured-family objective was active.
- `center_hint_active`: whether that local center supplied the solver hint.

The existing `purpose` and `preferred_scope` identify coordinate/block/coverage
proposals. A bounded satisfiability retry retains the center hint but reports
both objective-active flags false; it is not described as satisfying the
preferred context. With the option absent, the existing global center and
global mode/scope counters remain the proposal path.

The same source change corrects budget reporting when evaluation quota stops
search with pending or otherwise unchecked legal assignments:
`evaluation_quota_exhausted=true`, and `budget_exhausted` is the union of that
flag and `wall_budget_exhausted`. Reaching the numeric evaluation cap alone
does not set it: a solver proof of exact domain exhaustion still takes the
existing optimality path. Old frozen campaign reports are retained unchanged.

## Validation and build boundary

Added CPU tests cover a 65-assignment domain with one singleton CPU family and
two nontrivial families, both families' independent mode/scope rotations,
actual-versus-preferred trace accounting, a cheaper global CPU winner,
higher-arity singleton proofs, conservative handling of activation-only
singletons, and invalid/unknown prices in a ranked candidate pool. CLI tests
exercise index zero, context-local measured improvement with an unchanged
global winner, and malformed/unsupported controls before provider execution.
An additional bootstrap regression makes the first far coverage candidate
unknown, requires the next local proposal to select the unique nearest legal
anchor, and then checks improvement from that newly measured family center.
Its shared scope ensures bootstrap cannot accidentally waive all Hamming
penalties. Trace assertions distinguish the global bootstrap center from the
subsequent measured family center, and unknown prices remain null.
These are synthetic cost tests; they make no hardware performance claim.

Validation passed in the authorized exclusive CPU window: the ProgramSearch
test reported 59 checks, proposal-policy regression passed, the independent
multiscale/context test reported 357 checks, and the production CLI process
integration reported 30 checks. `git diff --check`, Python syntax checking and
a lightweight synthetic provider-fixture check also passed. The 65-assignment
test has a 60-second wall budget to avoid coupling correctness to a short
machine-load-dependent deadline. No hardware execution was involved.

The active Qwen v2 campaign binds its immutable v4 optimizer binary, not these
source files. This change does not replace that binary or revise any v2
evaluation. A later campaign must bind a separately built optimizer, its source
snapshots, new configuration and provider dependencies. Numerical policy,
full-workload gates, prices and device ownership are unaffected by this change.

The independently built optimizer is
`/dev/shm/orbit-program-context-v2/bin/orbit-graph-search` (196,907,272 bytes),
SHA256 `cd25084308a84e97c2bb21624788408e3cfb416e8913573a5e3249dd3f921552`.
The source identity for its ProgramSearch API/core, CLI and four regression
sources is `bb6ee3a283443da388212a3e767157f0b09396da46ac483d1fea6278e26166c1`.
That scope is explicit; it is not a complete compiler/toolchain source closure.
The binary hash binds the linked executable. Actual runtime-library hashes,
source records, test-log hashes and the unchanged frozen v4 hash are retained
in [the validation receipt](evidence/orbit-program-context-bootstrap-validation-20261202.json).
The complete tmpfs build manifest identity is
`71c30e066925f63f7d08c3e532d5df5b77929f4b5706050391121b0699d07811`.

The validated incremental build used:

```sh
mkdir -p /dev/shm/orbit-program-context-v2/bin \
  /dev/shm/orbit-program-context-v2/lib /dev/shm/orbit-program-context-v2/tmp
TMPDIR=/dev/shm/orbit-program-context-v2/tmp cmake -S . \
  -B /tmp/orbit-review-full-build \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/dev/shm/orbit-program-context-v2/bin \
  -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=/dev/shm/orbit-program-context-v2/lib
TMPDIR=/dev/shm/orbit-program-context-v2/tmp \
  cmake --build /tmp/orbit-review-full-build --parallel 1 --target \
  orbit-graph-search taskflow-program-search-test \
  orbit-program-proposal-policy-test orbit-program-proposal-policy-review-test
```

Runtime and archive outputs use an independent tmpfs tree: the existing
structured-task archive is about 383 MB, so redirecting only the executable is
insufficient when root filesystem space is low. The build reused unchanged
dependencies and objects while rebuilding translation units affected by the
changed options header; linking stale options layouts is invalid. The frozen
v4 executable remained untouched. After the three C++ tests, CLI validation ran:

```sh
python3 test/TaskflowGeneric/graph_search_cli_test.py \
  --tool /dev/shm/orbit-program-context-v2/bin/orbit-graph-search \
  --output /dev/shm/orbit-program-context-v2/cli-test
```

Build and test logs remain under `/dev/shm/orbit-program-context-v2/`. The
exclusive CPU window was released after validation; a new hardware campaign
must independently bind this binary and its actual provider/policy/source.

The initial context-v1 optimizer and its [validation receipt](evidence/orbit-program-context-validation-20261202.json) remain intact. Its associated prepared context-v1 hardware campaign was not launched; this bootstrap revision requires a new context-v2 freeze. No old actual campaign record is relabeled or rewritten. After the v2 build, exact SHA-identical unchanged archives were atomically deduplicated against v1, releasing 400,933,048 tmpfs bytes. The changed constraint archive remains independent; future changed archive outputs must unlink before writing shared paths. The deduplication receipt is `/dev/shm/orbit-program-context-v2/archive-dedup.json`.
