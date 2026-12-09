# Source graph search scope and implementation (2026-12-01)

Baseline snapshot: `3975daaa`. This change extends the existing public
`source_auto_candidates` / `searchTaskflowSource` path; it does not add an
isolated solver or claim a new search algorithm.

## Implemented scope

The default `SourceActionOptions` task transformations are replica and dimension
tiling. Historical DFG fusion/fission materializers and replay records remain
usable; their enumeration now requires explicit `fusion: true` or `fission:
true`. Layer reuse continues through source-bound `native-mapping` data policies
rather than an additional DFG fusion action. Target-specific task tile and
placement proposals remain target-owned choices checked by the full evaluator.

The existing search already authenticated ordered action replay, normalized the
actual source, checked physical capability, evaluated complete modules, cached
deterministic unsupported states, retried runtime unknowns by round, and declined
global optimality claims. It previously admitted only standalone priced action
states into its beam, which could prevent reaching a task/data combination whose
standalone task rewrite is unsupported or expensive.

For every task/placement change the search now regenerates `native-mapping`
choices on the changed source before standalone capability/cost pruning. It
materializes a bounded prefix and evaluates each complete task-plus-data module
through the same replay, normalization, capability, and full-graph evaluator.
Replay retains both ordered action boundaries: legacy shape edits happen after
their own primitives, so flattening task and data into one action could reorder a
shape edit relative to its source-bound data policy.
Semantic identity task/shape candidates do not spawn another paired data menu:
that menu already exists on the unchanged predecessor, and injecting it again
would consume a small evaluation quota before the atomic family/task rotation
reaches its remaining scopes. Candidate identity uses the same source-and-shape
key as ordinary deduplication.

The immutable original graph remains a proposal root once per round even after
the scored beam fills with cheaper transformed graphs. This preserves access to
new factor prefixes from the baseline. An unsupported or unpriced original is
never promoted to a scored survivor or best result.

## Bounds and reporting

`max_candidate_expansions` defaults to 1024 and counts search-controlled atomic,
seed, and compound candidate materialization attempts. It also terminates a
campaign with no evaluator calls because all candidates fail capability checks.
`max_data_choices_per_task_action` defaults to 4 and can be zero to disable the
paired stage. Existing round, evaluation, wall, and beam budgets remain active.
Callbacks are synchronous and cannot be preempted by the wall quota. Proposal
enumeration's own legality trials are outside the candidate expansion counter.
Cancellation, wall time, and evaluator-call quotas are checked again after
candidate-key construction, replay, capability, and normalization, and directly
before evaluator invocation. A stop raised while regenerating data choices
prevents subsequent pricing. An already expired initial deadline also prevents
baseline evaluation. A candidate using the final expansion slot remains eligible
for evaluation while time and evaluator-call quotas permit it.

Reports identify the task scope, complete-source-graph-and-data-policy evaluation
scope, pinned-baseline expansion count, paired candidate/evaluation counts, and
explicit termination reason. Unknown capability, normalization, or runtime
observations never prove infeasibility. Finite budgets and beam pruning leave
`complete_domain` and `global_optimality_claim` false. Data-policy ordering is a
bounded heuristic prefix; it is not an exhaustive cross-product.

## Validation

The focused `source-search-compound.cpp` contract uses a real source tiling
rewrite and a synthetic data policy bound to the rewritten graph's actual task
count. It checks an unsupported standalone rewrite whose paired data policy
produces a feasible priced complete graph, exact ordered replay, width-one
baseline preservation across three rounds, baseline-only evaluation quota, and
termination of a capability-only unsupported campaign under the expansion
quota. Synthetic costs establish search behavior only and are not a measured
hardware speedup.
Additional deterministic checks raise a stop inside capability and staged data
enumeration callbacks and assert that no subsequent evaluator starts; an expired
wall deadline also starts no evaluator.

Existing `source-search.cpp` and `source_pipeline_v33.py` remain integration
checks; the latter now checks the replica/tiling default and absence of DFG
fusion/fission observations. Build/run outcomes are recorded below as completed.

- Changed source-search and driver translation units compile in the full build.
- The compound contract passes the integrated executable test, including
  cancellation/deadline and pinned-baseline cases. Existing source-search and
  source-mapping-action regressions pass. The identity shape action is excluded
  from compound regeneration so it cannot consume fairness probes; the original
  four family/task probes remain required under their original five-evaluation
  budget.
- Both CPU planning and AIR source-pipeline CLI integration checks pass; no
  device submissions occurred.
- `git diff --check` passes.
- The initial shared-library build reached the executable link while other
  changes were still landing; it required the coordinated integration rebuild
  for the new data-retention and linear-layout definitions. Runtime outcomes
  belong to that final coordinated build, not this initial compile check.
