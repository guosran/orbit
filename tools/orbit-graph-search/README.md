# Complete-plan Task/data search

`orbit-graph-search CONFIG.json` evaluates the all-zero assignment first, then
searches compatible combinations under one evaluation and elapsed-time quota.
Only a feasible, completely checked plan with a finite nonnegative cost can
improve the priced incumbent. An unknown compiler/checker result is never a zero
cost or a proof of infeasibility. The output directory must not already exist.

Two adapters share this contract:

- `source-data` rewrites actual Taskflow source, normalizes it, builds a fresh
  data domain bound to that exact source, and compares the full resulting plans.
  The winner includes source transformation replay and exact data bindings.
- `finite-task-data` accepts unpriced local choices from a target adapter. Each
  callback materializes and checks the complete combination. Local choices must
  not be a disguised table of prepriced complete plans.

The caller supplies the source. Baseline-first is not automatic deoptimization:
an inherited optimized source is still an inherited optimized source. The native
FFN adapter separately establishes its original-ONNX minimum-legalization start.

## Proposal ordering and budgets

Relevant configuration fields:

```json
{
  "max_evaluations": 128,
  "wall_seconds": 600,
  "callback_timeout_seconds": 180,
  "proposal_policy": "adaptive-neighborhood",
  "global_coverage_period": 3,
  "proposal_solve_seconds": 1.0
}
```

`coverage` is the default proposal policy. It prefers choices with fewer previous
exposures. `adaptive-neighborhood` alternates unrestricted coverage with nearest
unchecked assignments around the priced incumbent. Hamming distance is a
proposal preference, never a hard one-coordinate restriction, latency predictor,
or reason to prune a joint improvement. All policies preserve the same domain.

`multiscale-neighborhood` also alternates the local proposals between coordinate
distance and a round-robin scope block: changes within the preferred scope have
only a coverage penalty, while changes outside it retain the distance penalty.
Outside changes remain legal, including changes required by coupled constraints.
Empty scopes form separate per-dimension blocks. Reports record scope groups and
the preferred scope of each block proposal. This allows broad Task or data
changes to be tested alongside local refinement without assigning local prices.

Each CP-SAT call has the lesser of the remaining shared wall quota and
`proposal_solve_seconds` (finite and positive, default 1 second). A FEASIBLE
proposal is sufficient; proving optimal proposal ordering has no execution-cost
meaning. When an optimization call finds no solution before its cap, one bounded
satisfiability fallback clears that objective. If neither call finds a solution,
the search retains its checked incumbent and reports unknown. Solver traces
record every actual call, time cap, status and fallback. Hints are refreshed from
the incumbent and do not override constraints.

Callbacks are synchronous and can overrun the shared soft wall limit; the
separate process timeout bounds an external provider. A finite-domain optimality
claim requires an actual exhaustion proof, known feasibility for every checked
assignment, and known costs for all feasible assignments. Reaching either budget
does not establish optimality. Cancellation is checked between operations.

## External provider

`provider_command` is an argv array. The tool appends `domain|evaluate`, the
request path, and response path. Every response must include `request_sha256`,
the SHA256 of the **exact request file bytes**. An evaluation returns
`feasibility_known`, `feasible`, and, when known, `cost_ms`, plus target-specific
proofs and results. `dependencies` binds additional source, configuration,
compiler and model files; mutation or a mismatching response digest fails closed.
Source-data mode additionally seals actual source/normalized MLIR around calls.

See the runnable CPU provider contracts in
[`graph_search_cli_test.py`](../../test/TaskflowGeneric/graph_search_cli_test.py),
the executable target adapter in
[`experimental/ffn-joint-search`](../../experimental/ffn-joint-search/README.md),
and the explicitly analytical whole-model adapter in
[`experimental/full-workload-search`](../../experimental/full-workload-search/README.md).
