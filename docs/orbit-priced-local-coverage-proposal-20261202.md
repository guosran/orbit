# Optional priced local coverage proposal

Date: 2026-12-02. Status: **implemented and validated with CPU-only synthetic
regressions; default off**. The implementation was applied after the three-arm
frozen-plan retest completed its source-after checks. No Qwen campaign has run
with this new policy, and no Qwen performance improvement is claimed. The earlier
search/retest results are not evidence of this policy's performance.

## Problem and scope

`lib/Taskflow/ProgramSearch.cpp` currently increments choice exposure before every
evaluation, including evaluations whose feasibility or price remains unknown.
The same exposure table orders global and local proposals. Local objectives also
sum exposure for unchanged center coordinates. This can reward dropping a
frequently selected center value, and global unknown proposals can make a useful
local choice appear covered. Source declaration order is not an explicit final
objective term.

The proposed optional policy changes proposal ordering only. It does not infer
execution time, prove feasibility, prune the domain, or change the measured best
plan. It does not promise that a choice observed in a priced joint plan has been
measured in isolation.

## Option and compatibility

Implemented JSON option: `local_coverage_policy = "attempt" | "priced-source"`, default
`"attempt"`. The new value requires a neighborhood proposal policy. The default
branch must retain the existing objective and callback order. Global coverage
continues using exposure from every actual evaluation attempt. Context-center
selection, bootstrap, scope rotation, proposal pools, exact-plan exclusions,
feasibility handling, measured incumbent selection, and exhaustion rules remain
unchanged. Context and neighborhood preferences remain soft.

## Effective coverage within the selected family

For each local proposal, reconstruct a temporary table `V[i][c]` from sanitized
evaluation trace rows. A row contributes only when all of these hold:

- It came from an actual evaluator callback.
- Feasibility is known and feasible.
- Its sanitized measured cost is present, finite, and nonnegative.
- If a context dimension is configured, its actual context choice equals the
  actual context choice of this proposal's selected measured center.

Without a context dimension, all qualifying rows contribute. During bootstrap,
the selected center's actual context still defines the filter. A priced result
in family A must not increase family B's table. Predictions, pending proposals,
unknown feasibility, missing/invalid prices, and infeasible results contribute
nothing. This statistic is called **priced-plan choice exposure**, not independent
scope coverage. Zero is a valid measured cost.

## Local objective

Let `D` be the dimension count, `i` a zero-based source dimension index, `c` a
zero-based source choice index, and `center[i]` the selected center coordinate.
For each selector define:

```text
changed(i,c) = (c != center[i])
H(i,c) = changed(i,c) AND
         (coordinate mode OR scope[i] != active block)
E(i,c) = changed(i,c) * V[i][c]
R(i,c) = changed(i,c) * ((D + 1) * c + i + 1)
```

Minimize the strict lexicographic tuple `(sum H, sum E, sum R)`. Unchanged center
fields contribute zero to both E and R. Every changed field has positive R,
including a change to choice zero. R is a source-order preference and carries no
performance units. Source dimension order is an intentional final tie-break
bias. Different assignments can still have equal R sums; solver tie results are
not promised to be stable.

No context or scope is fixed by this objective. Compatibility constraints can
still require changes to several coordinates. The solver's existing soft time
cap may return a feasible proposal without proving this objective optimal; the
new option must not claim otherwise.

## Integer and resource bounds

Let P be the count of qualifying rows in the selected family. Safe bounds and
an exact scalar encoding are:

```text
Emax = P * D
Rmax = sum_i max_c R(i,c)
WE = Rmax + 1
WH = (Emax + 1) * WE
coefficient(i,c) = H(i,c) * WH + E(i,c) * WE + R(i,c)
```

These weights make one H unit dominate all possible E/R changes, and one E unit
dominate all possible R changes. Compute every count, product, sum, and bound
using checked unsigned 128-bit intermediates before casting to int64. Preserve
the existing total Boolean coefficient magnitude limit `INT64_MAX / 4` and
return `ModelLimit` on overflow or excess. Never silently weaken the hierarchy.

Allocate one temporary int64 table with `S = sum_i choice_count[i]` cells:
approximately `8*S + O(D)` bytes. Do not allocate `context_count*S` cells. The
proposed new table independently obeys the existing `maxTupleCells` cap; document
that additional use of the cap, applying it only in the new mode. Check cell and
byte arithmetic before allocating. Default mode makes no new allocation.
Reconstruction takes `O(evaluations*D)` work per local proposal.

During trace scanning, bound construction, and coefficient construction, check
deadline/cancellation at least every 256 processed cells. Count this work in
`buildMs`. Return `Unknown` without another evaluator call on deadline or
cancellation. Resource excess returns `ModelLimit`; it does not trigger an
unrecorded alternative ordering policy.

## Regression contracts

1. An unknown global proposal touches Task1; both Task1 and Task2 remain unpriced.
   An otherwise tied local objective prefers Task1 by source order. A legacy
   control prefers the still-unexposed choice. Test the objective on a small
   domain where the intended minimum is unique, separately from soft solver
   limits.
2. A successful priced Task1 in context A does not cover Task1 in context B.
   With B's other terms tied, B still prefers Task1 over Task2.
3. After many priced center/data0 plans, a legal isolated Task1 and a legal
   Task1+data1 move have equal zero E. Positive R prefers the isolated change.
   A second case requires the coupled move by a real compatibility table and
   confirms it remains reachable.
4. Unknown, NaN, negative, infeasible, predicted, and pending results add no V.
   Valid measured zero adds V. All actual attempts still add global exposure,
   and exact evaluated plans remain excluded.
5. Tiny domains with hand-computable H/E/R verify strict priority. Shared
   production arithmetic helpers cover exact coefficient limits, overflow
   rejection, and unchanged cumulative magnitude after rejection. Extra-table
   limits are checked before any evaluator callback. Mid-construction cancellation
   is exercised without sleeps. The same deadline checkpoints also read the real
   remaining budget; local wall-clock expiration is statically reviewed, rather
   than dynamically clock-injected or claimed as a deterministic tested case.
6. With the option disabled, preserve existing default callback sequences and
   full-domain exhaustion results. With it enabled, a cheaper measured CPU plan
   remains global best despite native family centers and source preferences.

## Residual limits

This change cannot guarantee an isolated gate/up Task1 evaluation: a different
valid priced joint plan containing Task1 already increases its V, and source
order has only the lowest priority. Unknown low-rank choices may recur in
different joint assignments because they earn no effective coverage; exact
plans cannot recur. Global attempt-based cadence remains the exploration path.
If a later experiment demonstrates excessive repeated unknowns, design a
separate, explicitly reported unknown-streak fallback rather than quietly
inserting attempt counts ahead of source rank or pretending unknown results
have been priced.


## Implementation and validation

The C++ API field is `ProgramSearchOptions::localCoveragePolicy`. Only the
`priced-source` local branch allocates the extra table. The CLI accepts this
option only for `finite-task-data`, with a strict string type and neighborhood
requirement for `priced-source`. Global attempts and the old `attempt` objective
branch remain unchanged. A typical explicit opt-in is:

```json
{
  "proposal_policy": "multiscale-neighborhood",
  "local_coverage_policy": "priced-source",
  "proposal_context_dimension": 0
}
```

On 2026-12-02 the real executables passed:

- `taskflow-program-search-test`: 59 original search checks.
- `orbit-program-proposal-policy-test`: original baseline, legality, exhaustion,
  and budget regressions.
- `orbit-program-proposal-policy-review-test`: 806 total checks, including
  independent enumeration of tiny domains to reconstruct H/E/R minima,
  same-context sanitized price counts, six invalid-price/feasibility cases,
  measured zero, predicted/pending exclusion, legacy ordering, coupled moves,
  production guard arithmetic at `INT64_MAX/4`, and cancellation inside actual
  evaluation scanning and coefficient construction using only five legal plans.
- `graph_search_cli_test.py`: 40 production CLI CPU integration checks, including
  omitted versus explicit `attempt`, the unknown-far-candidate ordering contrast,
  actual external-provider requests, context count reconstruction, and malformed
  option rejection.

Builds used one compiler job and new binaries/static archives under
`/dev/shm/orbit-program-priced-local-v1`; old v4 and context-v2 optimizer binaries
were preserved and verified by SHA. The configured compiler replaced 28 object
output symlinks before writing; these exact unbound new outputs were subsequently
SHA-verified and moved back to tmpfs, restoring the build-path symlinks. This is
recorded as storage/build provenance, not a performance claim.

The persistent validation receipt is
[`orbit-priced-local-validation-20261202.json`](evidence/orbit-priced-local-validation-20261202.json).
Synthetic prices prove ordering and control-flow behavior only. These tests do
not establish improved search quality, hardware feasibility, or measured Qwen
latency. Unknown-choice recurrence and soft solver limits remain as described
above.
