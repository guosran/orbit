# Graph optimization after Taskflow unification

Evidence status (2026-11-30): STREAM's tested AIE backend has been compiled and
run on Strix hardware. Its existing fusion and spatial mappings invalidate the
initial weak-baseline state-retention argument. Neither the stronger resident
group controls nor the bounded longer recurrence establishes a robust
full-model performance counterexample. Do not provisionally adopt the earlier
SoMa/TPU-model result as a STREAM/AIE motivation. See the
[latest frozen evidence](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v16/README.md)
and the final sections below, including the validation-I/O timing correction.
The official S1024 attention experiment also does not establish a DDR bottleneck:
whole K/V caching reduces programmed payload by one third but increases measured
call p50. Native constraints already express this reuse choice.
The earlier S2048 matched controls showed no useful benefit: existing finer query
tiling is approximately 1% slower, and suppressing causal-future intermediate
traffic changes p50 by less than 1%. A complete official QKV-projected MHA now
executes using existing native attention fusion, but passes only 12/30 declared
mathematical cases and is not complete Transformer inference. Existing high-GEMM
precision improves that mathematical result to 18/30, without a timing claim.
A later S2048 common-query-wave causal-prefix schedule reduces matched p50 by
5.6–6.0%, with all 30 outputs bitexact to baseline and the same 18/30 mathematical
passes. This is a local single-head attention result. S4096 process ranges overlap;
a bounded paired-protocol deployment failed before capture, leaving drift
unresolved. Full-inference benefit and isolated DDR attribution remain unproved.
The larger S2048/H8 causal attention block including QKV and Wo now executes
under a different standard MLIR-AIE configuration-reset policy. Both arms pass
24/30 final numerical gates, retaining all six sharp-logit failures, and all 30
matched Q/K/V/context/Y captures are bitexact. Complete-block median process p50
falls 5.14%–5.82% on the two preselected admitted profiles, with separated process
ranges. This establishes a removable transfer/loop cost on a complete attention
subnetwork; full-model generality, pure DDR causation and an Orbit advantage
remain unproven. The previous composition failure is preserved and is not
attributed to STREAM's own host runtime.
A wider S2048/d2048/H32 control uses the stronger QKV selected by STREAM's
public native tile search in both arms. Complete-block p50 falls 4.14% and 4.01%,
again with separated process ranges, unchanged 24/30 mathematical classifications
and all 30 five-array pairs bitexact. This confirms the local scheduling benefit
survives heavier projections in this checked workload. It does not establish a
full-inference bottleneck or a general width-scaling law. Two additional native
rows-held mappings fail strict allocation and provide no executable counterexample.
The complete SwiGLU control further strengthens STREAM's baseline: its existing
default-precision search reduces module p50 from about 61.5 ms to 23.5 ms on both
admitted profiles. This is STREAM's own approximately 2.6x benefit, with identical
arithmetic kernels and paired outputs. It does not establish a remaining
full-inference dataflow bottleneck; failed cancellation-stress cases remain
preserved and excluded from timing.
The subsequent seven-column placement control is 55.9%–56.9% slower despite
using more front cores. A separate two-dimensional reuse mapping passes native
allocation but is rejected by output-join lowering. A manually extended backend
now executes the complete block with bitwise-identical outputs and reduces
controlled latency by 5.82–6.06% against the strongest native baseline. This is a
measured local limitation, not yet a full-inference dataflow motivation. Partial
front-core traces do not support an invocation-wide utilization estimate.

Implementation status (2026-11-29): the opt-in region selector, analytical replica ranking,
bounded typed e-graph, exact incidence coarsening and prepared selected-set
evaluator described below are implemented. The first full-Qwen heldout campaign
and ATAX/Pointwise expansion are complete. The latest user priority is a
bottleneck-first audit of SET, SoMa and Stream on their existing workloads,
followed by a broader workload study; Qwen is one target, not the acceptance
criterion for the whole framework. The bounded CPU investigation, Orbit
capability checks and expanded v3 workload campaign are recorded below. The
expanded campaign includes complete native-model counterfactuals, negative
controls and explicit cost-fidelity boundaries. Device-utilization
and transfer profiling remain subsequent work. This is not a replacement for every beam/source-search
path, nor unrestricted algebraic equality saturation. This note audits the current
representation rather than certifying every source pattern or backend
implementation.

## Literature and implications for ORBIT

The right comparison is between exploration, equivalence and physical selection,
which solve different parts of this problem. The ORBIT implications in the last
column are design judgments, not claims made by the papers.

| Work | Relevant mechanism | Implication for ORBIT |
| --- | --- | --- |
| [Cascades, Graefe 1995](https://15721.courses.cs.cmu.edu/spring2018/papers/15-optimizer1/graefe-ieee1995.pdf) | Memoized alternatives and optimization under required physical properties | Share alternatives, but preserve boundary and runtime requirements when comparing implementations |
| [TASO, SOSP 2019](https://theory.stanford.edu/~aiken/publications/papers/sosp19.pdf) | Automatically generated substitutions verified against operator specifications, followed by cost-driven search | A new rewrite needs a semantic specification and checked implementation; matching source coverage is insufficient |
| [egg, POPL 2021](https://arxiv.org/abs/2004.03082) | Congruence rebuilding and e-class analyses | Use a bounded equality layer to share compositions; resource placement and numerical contracts still need explicit treatment |
| [TENSAT, MLSys 2021](https://arxiv.org/abs/2101.01332) | Equality saturation for tensor graph optimization, separating exploration from extraction | Retain several extracted covers for full scheduling; a single additive expression cost cannot represent shared lifetimes and concurrent resources |
| [Unity, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/unger) | A unified computation/parallelization/communication graph and hierarchical joint search | Optimize partitioning, placement and communication together, with bounded neighborhoods for large graphs |
| [Ansor, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/zheng) | Hierarchical tensor-program search, learned cost ranking and measurement | Cheap analytical ranking can reduce expensive evaluations; physical execution and numerical admission remain separate evidence |

For ORBIT this leads to bounded local e-graphs plus shared exact-cover search,
prepared global evaluation, and a final independent physical graph check. It
does not imply whole-Qwen saturation or global optimality. Analytical replica
division applies only to the parallel work term, with serial work, contention,
traffic and launch overhead accounted for separately.

## What the current abstraction covers

The representation consists of Taskflow source IR and the existing public
`ProgramGraph` in `ProgramMapping.h`. They have distinct roles: source IR
defines computation and dependence semantics; the graph records an execution
implementation, including data movement and invocation boundaries.

| Dimension | Existing representation | Current boundary |
| --- | --- | --- |
| Fusion/fission | Actual task DFGs, cut-value storage, whole recurrence SCCs, atomic structured conditionals and memory-version dependencies | Canonical same-coordinate in-place RMW and proved alias cases compose; arbitrary control/effects still require proof |
| Tiling/replica | Actual counter intervals, serial recurrence carry, nested source ownership and recursively checked completion joins | AIR realizes supported independent instances on real chip/column/tile domains and checked invocation waves; unsupported target topology rejects |
| Size/shape/placement | Canonical per-task N-D `orbit.placement`, source instance domains and concrete target coordinates | Legacy shape serde is a checked mirror; the normal AIR source path has compiled and executed 2x2 choices, without exhaustive physical-domain coverage |
| Spatial/temporal dataflow | Instances, data/order edges, resources, groups and schedule witnesses | These encode concrete static choices; arbitrary mappings are not all generated or physically proved |
| Residence | Versioned location copies, allocations, access requirements and lifetimes | No separate residence boolean; tile-local cut buffers and some cross-transform lifetimes remain incomplete |
| Multiple outputs | Public transforms preserve every write state and prove a separate actual-store/yield/root completion join | AIR transfer isolation currently allows at most one host-output event per configuration; multiple live local outputs may have no safe cut and must independently prove lowering or reject |
| CPU/NPU boundaries and launch | Execution regions, submit/complete/visibility events and explicit transfers | The boundary and its price are separate; unsupported or uncalibrated cost stays unknown |
| Dynamic control, recurrence and persistent state | Actual-depth counter bounds, SCF carry/last-result state, guarded actual-argument specialization, owned invocation sequences and one host state root | Three chained calls across three real inputs pass on NPU; generic attention/KV-cache lowering and arbitrary decode control remain unestablished; the separately registered full Qwen runtime is measured below |

The current physical checkpoint is concrete: the normal 2x2 pointwise path
compiled to four waves and passed 12 NPU submissions over three inputs. The
same-BO state path passed three chained calls per input across three inputs:
nine calls and 36 submissions, all with `max_abs=0`. The initial state transfers
once for the call chain. These are correctness receipts, not a speedup result;
search-performance work was paused at that earlier checkpoint. Neura's source-domain replay regression
also passes, independently of the AIR/AIE adapter. A cross-core same-BO path
passes six submissions over three inputs without staging intermediate waves
through the host. The native-policy bridge separately passes 22 source/physical
projection checks and actual AIR emission contracts; its compiler evidence is
separate from those earlier device receipts. The policy 2x2 path subsequently
passes 24 real NPU submissions (eight waves over three inputs), with the same
BO and no intermediate uploads. All eight current board cases total 147 correct
submissions, excluding obsolete three-row receipts. The final current 41-wave
AIE recheck passes all waves with immutable source/target/final-AIE identities;
the approved fixed two-round/24-candidate correctness regression now passes in
full and Neura-disabled builds after owned-JSON and normalized-fallback fixes.
The final full/Neura-disabled aggregates and rebuilt-tool 41-wave AIE recheck
all pass;
these device receipts do not certify arbitrary source patterns.

Thus the common vocabulary covers the requested static execution decisions,
but there is no proof that every desired combination has a canonical encoding,
legal materializer and backend realization. The next step must not promote an
unsupported implementation to a valid alternative merely because a field can
record it.

## Proposed replacement

Use cost-driven graph rewriting with shared alternatives and constrained
selection. Replace the beam frontier over whole-program action histories;
reuse public legality, materialization, checking and cost interfaces.

1. **Bind alternatives to stable source regions.** A region boundary identifies
   original operations, iteration domains, typed value/storage ports and
   dependence versions. Derivation and backend identity remain explicit.
   Ordinals and mutation-generated task names alone are not stable identities.
2. **Represent implementation choices once.** Share unchanged subgraphs and
   memoize alternative implementations of the same semantic region. Fusion,
   fission, domain partition, replica, placement and transfer choices each
   retain a proof/realization obligation. A fused operator graph need not imply
   one launch; a launch group need not imply an operator fusion.
3. **Generate legal graph rewrites.** Adapt existing checked public primitives
   first. Legality depends on the actual domain and memory effects. Shape and
   resource choices become properties of the selected region implementation,
   which projects to the existing public graph rather than a second ledger.
4. **Select with boundary state.** For a bounded region, retain alternatives
   conditional on interface layouts, copy locations, resource use, invocation
   grouping and relevant live-out lifetimes. Remove a dominated alternative
   only when its external obligations and future compatibility agree. Regions
   can merge or split; an initial partition is not a permanent fusion limit.
5. **Evaluate global consequences.** Rebuild/check the affected execution
   regions and schedule, including capacity, shared resources, RAW/WAR/WAW,
   transfers and launch counts. Invalidate all summaries affected by changed
   lifetimes or scheduling; a local edit may affect the whole program.
6. **Materialize a selected graph.** Replay its checked derivation to actual
   source, normalize, build/check the common execution graph and invoke the
   target compiler. Unknown implementation or cost remains explicit.

Boundary summaries are an engineering proposal, not a proved complete state
for arbitrary programs. If they cannot preserve a dependency or cost coupling,
expand the optimization region or retain the explicit coupling. Do not claim
global optimality for bounded regions or a pruned alternative set.

## Why a greedy rewrite pass is insufficient

Fusion may remove a launch but exceed SRAM; fission may add loads/stores while
making mapping feasible; a larger tile may change replica count and placement.
These decisions can require a temporarily worse intermediate graph. Greedily
accepting only local improvements cannot express that selection policy.

For pure, proven-equivalent compute regions, bounded e-graphs are an option for
sharing alternatives without choosing a rewrite order immediately. They are
not required for the first graph optimizer. Memory/state effects, floating-point
contracts and recurrence must remain part of equivalence proofs. Ordinary
expression extraction also does not solve shared-buffer lifetime, placement,
launch grouping or makespan constraints.

This separation follows the exploration/extraction distinction in
[TENSAT](https://proceedings.mlsys.org/paper_files/paper/2021/file/cc427d934a7f6c0663e5923f49eba531-Paper.pdf).
MLIR's [greedy pattern driver](https://mlir.llvm.org/docs/PatternRewriter/)
provides rewrite infrastructure, but its local pattern benefit is not ORBIT's
whole-program latency objective. Neither method guarantees that alternative
growth or constrained extraction will be inexpensive.

## Implementation order and acceptance

1. Add a representation coverage contract using one source with fanout,
   mutable-state ordering, a tiled/fissioned region, replicas, two resource
   placements, explicit copies and CPU/device launch boundaries. Test the
   supported parts and name any missing representation or backend proof. A
   rejected physical realization is not a representation-coverage pass.
2. Implement stable region interfaces and a shared alternative memo. Use
   existing checked transforms; test that different derivations deduplicate
   without merging different iteration domains or storage versions.
3. Implement boundary-conditioned selection and common-graph validation. On
   small finite cases compare with exhaustive enumeration as a correctness
   oracle; do not introduce a whole-Qwen global solver.
4. Add an opt-in graph-optimization driver; retain beam only for regression
   comparison until the replacement passes. Test a shared producer, a launch
   merge that exceeds capacity, a mapping enabled by fission, and distinct
   external lifetimes that must not be incorrectly dominated.
5. Only after correctness, compare graph construction/selection/compile time,
   peak memory, evaluated alternatives and final device performance on the
   same programs and numerical contracts. The user resumed this performance
   stage on 2026-11-29.

Source/hardware domains define legality. Node, region and work budgets control
exploration only; they must not become a new list of permitted tile/replica
factors. Report truncation, unknown observations and unsupported combinations.

## Implemented opt-in selector

`ProgramRegionSearch` stores each alternative's immutable identity and source
coverage once, indexes alternatives by source atom, and lazily enumerates
exact covers within overlapping windows. Windows retain complete incumbent
regions and can cross the initial partition using overlapping alternatives,
source dependence edges and resource adjacency hints. A joint replacement
need not improve through each intermediate single-region change. The last
round uses the configured maximum window width; earlier rounds expand from
one atom. A fused incumbent larger than the width is skipped and reported.

The selection memo shares catalogue alternatives and checked selection
identities. A separate opt-in typed e-graph now implements e-classes,
hash-consing, union-find and congruence rebuilding. Neither mechanism
deduplicates arbitrary MLIR rewrite derivations or establishes arithmetic
equivalence merely from equal coverage.
Different versions, numerical contracts, interfaces, effects, implementation
ABIs and placements remain distinct. The external adapter retains the complete
source, typed value/version/alias tables and registered implementations for an
invocation. A prepared external evaluator reuses validated immutable invocation
and storage summaries, and evaluates each selected cover against the complete
resource and memory calendar. The winning cover then goes through the existing
whole-program materializer and independent checker, with agreement required
between the prepared and materialized prices. The native adapter uses the
existing public-choice evaluator and its source-transform checks. Thus no
additive regional cost, incomplete boundary summary or unsafe delta cache can
accept a candidate. Incremental scheduling and general reusable boundary certificates
remain follow-up work.

There are two entry points:

* Native `taskflow-opt --search`: set
  `native_auto_candidates.algorithm` to `"orbit-region-memo"`. Existing
  `program_search` dimensions, compatibility constraints, source/target domain
  discovery and evidence files remain in use. Optional
  `program_search.region` sets the controls below. `--max-rounds` supplies its
  default round count. Nested wall/evaluation limits and outer program limits
  are combined by taking the smaller value; domain discovery consumes the
  outer wall budget. This adapter still materializes complete native candidates.
* External `taskflow-graph-opt SOURCE.json CATALOGUE.json NEW_RESULT.json [SEARCH_CONFIG.json]`:
  consumes the existing operator source and implementation-registration
  schemas directly, without requiring or enumerating `choice_groups`. Source
  binding file hashes are verified. The catalogue must contain an explicit
  `architecture` and the following additional object. Alternatively, the fourth
  input contains the `graph_search` object itself, so a sealed historical
  catalogue need not be edited to run a new search:

```json
{
  "graph_search": {
    "baseline": ["implementation-A", "implementation-B"],
    "priorities": ["source-order", "reverse-source-order"],
    "host_memory": "runtime-abi",
    "options": {
      "max_rounds": 4,
      "max_window_atoms": 16,
      "max_evaluations": 2048,
      "max_expanded_states": 200000,
      "max_states_per_window": 4096,
      "cache_bytes": 16777216,
      "wall_seconds": 60
    }
  }
}
```

The baseline must cover every original operator exactly once. Priority is one
additional decision atom; the supported templates are `source-order`,
`reverse-source-order`, `cpu-first`, `npu-first` and `longest-first`. Templates
do not override semantic/alias dependencies or registered runtime ordering.
Arbitrary priority permutations are not generated by this adapter. An optional
`baseline_priority` permutation preserves an existing checked ready order;
replacement regions inherit the earliest covered source priority. Semantic
dependencies always take precedence. Catalogue order does not change the
source-order baseline.

Limits bound search effort, not legality. Width is 1–64 atoms, round count may
be zero for baseline-only evaluation, and zero cache bytes disables caching.
The LRU only deduplicates exact checked selections within one immutable
invocation; it is never reused across sources, targets or cost registrations.
Unknown feasibility or price is retried, and the best checked evidence stays
pinned outside the LRU. Cache accounting covers selection keys and an entry
allowance, not process RSS, immutable catalogue storage, evaluator memory or
the native adapter's existing evidence metadata cache. Local truncation,
unknowns, rejection diagnostics and deadline overruns are reported. Callbacks
are synchronous; a wall limit cannot interrupt an active compiler/evaluator.
Parsing/import and the external incumbent's independent final validation are
outside the search budget. The latter is reported as an extra evaluation.

The external result includes the checked selection, mapping, final graph,
evaluation and search report. Its cost covers the selected program and
registered invocation-control model; fixed application overhead is excluded
and the objective is labelled accordingly. Backend arithmetic equivalence
and actual hardware performance remain external obligations. Bounded local
enumeration never claims global optimality or complete domain exhaustion.

## Analytical replica estimates and e-graphs

Replica speedup can guide exploration cheaply when work is independently
partitionable. `AnalyticalGraphCost` estimates

```text
workers = min(replicas, available_resources, work_items)
effective_parallelism = work_items / ceil(work_items / workers)
parallel = parallel_compute_ms / effective_parallelism
if shared traffic and bandwidth are supplied:
    parallel = max(parallel, shared_bytes / bandwidth_bytes_per_ms)
estimate = serial_ms + parallel + split_merge_ms
           + communication_ms + synchronization_ms
```

The compute/memory maximum assumes overlap. Traffic denotes total shared
bottleneck traffic, and explicit communication is additional. Missing
bandwidth is recorded rather than inferred. Independent partitioning is an
input assumption, not a proof; recurrent/overlapping work cannot acquire a
legal replica implementation merely by setting it. `parallel_compute_ms`
must exclude the separately supplied overheads and describe the same work at
one worker; dividing inclusive invocation time would double-count speedup.

The external CLI accepts `graph_search.replica_estimates` keyed by registered
implementation ID, with `independent_partition`, `replicas`,
`available_resources`, `work_items`, `serial_ms`, `parallel_compute_ms`,
optional `split_merge_ms`, `communication_ms`, `synchronization_ms`, and paired
`shared_bytes`/`bandwidth_bytes_per_ms`. Replica count must match registration;
the model never creates a missing physical replica implementation. Estimated
cost only orders candidates. Alternate rounds use rotating catalogue order,
but finite budgets may still leave candidates unexplored. Neither rejection,
acceptance nor incumbent score uses this estimate. A faster local replica can
still lose globally because it is off the critical path or contends for
resources. No analytical hints are inferred for native choices yet.

`graph_search.compound_covers` optionally supplies ordered arrays of registered
implementation IDs as advisory replacement proposals. Empty rows, unknown IDs,
repeated IDs and duplicate covers reject. Source ownership, coupling, resource
capacity and the final physical graph still require their normal checks. These
proposals follow extracted e-graph covers and precede coupled-group seeds;
they are not equivalence proofs or additional constraints.

Set `graph_search.egraph` to `true` or a budget object to explore registered
region implementations and their legal compositions. Source-region sorts bind
the source identity, numerical contract, typed ports, source values, aliases
and dependencies. Regions must be dependency-convex. Registered implementations
of a region join its e-class; disjoint registered subregions may compose into
an existing parent region. Extraction walks canonical e-classes and retains
multiple exact covers, which become compound replacement proposals. Node,
dependency traversal, composition, rebuilding and extraction budgets are
explicit, and truncation is reported. Oversized implementations remain in the
selection domain even when omitted from e-graph exploration.

This equality layer trusts the existing implementation registration for its
arithmetic contract. It adds no unproved floating-point reassociation or new
physical replica implementation. The global evaluator still checks runtime
context coupling, storage and resource scheduling for every candidate.
[egg](https://arxiv.org/abs/2004.03082) supplies equality saturation and e-class
analysis, while [TENSAT](https://github.com/uwplse/tensat) demonstrates tensor
rewrites with separate greedy/ILP extraction. Those mechanisms do not by
themselves solve Orbit's makespan, shared storage or implementation-realization
constraints. No global e-graph saturation or ILP extraction is added here.

For large external graphs, source atoms with identical implementation-incidence
sets are coarsened exactly: every available implementation includes all or none
of each class. The complete original source remains available to legality and
scheduling. Existing catalogue choice groups constrain runtime coupling without
enumerating their Cartesian product. A few additive-ranked complete group
choices provide compound seeds; these hints cannot accept a candidate or prove
that omitted seeds are dominated.

Run compiler-only acceptance with:

```sh
cmake --build /path/to/core-build --target check-taskflow-region-search \
  check-taskflow-egraph check-taskflow-region-scalability check-taskflow-public-search
```

The tests compare a small nonadditive cover domain with independent exhaustive
enumeration, cross a multi-change local trap, exercise cache eviction,
unknown/retry/invalid-cost handling and search quotas, and use a 600-atom
implicit domain without pre-enumerating its `3^600` covers. External fixtures
exercise shared inputs, fused multi-output boundaries, scratch-capacity
rejection, catalogue permutation, source hash validation and deliberately
misleading analytical hints. A native CLI fixture verifies the public route
and persisted graph/source evidence. These are correctness contracts, not a
large-workload speedup measurement. The scalability contracts additionally
compare prepared selected-set evaluation with independently materialized full
graphs across all small exact covers and ready policies, including alias,
capacity, unknown timing and padded allocation cases.


## Full Qwen campaign and framework profiling (2026-11-29)

Campaign artifacts live at
`/home/shiran/project/orbit-artifact/results/taskflow/graph-optimization-20261129`;
owned integration tools live at
`/home/shiran/project/orbit-artifact/taskflow/scripts/graph-optimization-20261129`.
Historical producer scripts and existing numerical gates remain unchanged.
The initial frozen optimizer is `frozen-tools/taskflow-graph-opt-41d36005504e`, SHA-256
`41d36005504eaae4d9d88928b2f387d682bee73334956f6825fd27c1ec371106`.
Each current CLI result records the actual executable bytes and input hashes.

The source is full Qwen2.5-3B Q4_0/Q4NX: 36 layers, a five-token prompt,
128 output tokens, 127 recurrent decode steps, 25 vocabulary waves and capacity
for 2048 KV positions. It contains 138,759 source operators. Exact implementation
incidence reduces search ownership to 1,091 atoms without reducing the original
source checked by the scheduler. The runtime-rounds catalogue registers 9,608
implementations and retains the 508-phase decoder context as one coupled choice.

Profiling drove three concrete framework changes: cache immutable invocation
and storage summaries, release parsed JSON after typed import, and eliminate
redundant canonicalization/checking before the independent final graph check.
The prepared evaluator still runs the complete global resource/memory calendar.
On the same previously selected Qwen graph, final validation fell from 62.55 s
to 35.74 s. A 20,000-evaluation warm-start run took 14.36 s in search and 91.94 s
end to end, retaining the exact prior graph and modeled cost. The older search
had taken 2,559.71 s for 4,982,513 evaluations; different seeds and budgets mean
these figures are not a controlled optimizer speedup comparison.

`qwen-runtime-rounds-search-r2.json` starts from the ordinary 1,091-region
baseline, not the old optimized incumbent. It evaluates 40,000 candidates in
22.29 s, finishes in 98.75 s including import and physical checking, and peaks
at 12,961,108 KiB RSS. It selects 839 regions, including all 508 phases of the
new decoder context, with modeled selected-program latency 6,363.74 ms.
It terminates at the evaluation budget and does not establish global optimality.
The e-graph has 11,159 nodes and extracts 6,242 split covers; 635 large
implementations remain in the catalogue outside its bounded exploration.
No analytical replica hint is supplied for this Qwen measurement.

The new physical decoder uses the existing runtime attention-rounds path:
core and shim work both follow `ceil(actual_length / 16)` while retaining the
2048-position buffer capacity and full computation. Three actual compilations
at adjacent lengths and a different runtime block establish 388 length fields,
72 disjoint block fields and identical executable core/CDO records. The owned
validator additionally compares the vendor-generated instruction streams and
all legal affine ranges. Only the measured `prefetch=false` context is newly
registered. Its training run is separate from the subsequent selected-graph
heldout replay; heldout prices are never fed back into this catalogue.

Runtime reproducibility required handling a generated CPU Python header whose
AOT counter changes between processes. The owned shim permits only that exact
first-line decimal counter difference, requires every remaining byte plus the
Python AST and embedded C++ to match, and checks the region/template/
specialization/PyTorch/producer identities. Both original and regenerated raw
hashes remain in the receipt. An absent historical producer may be resolved
only to an archival file with the exact recorded SHA; a changed live file still
fails. These are narrow identity adapters, not numeric or code-check bypasses.

Expansion uses the same public optimizer on registered native whole-program
alternatives. On official LARGE ATAX (1900 x 2100), it selects the existing
112 x 10 tiling instead of the 512 x 10 baseline. Three fresh processes per
plan, each with one warm and three measured calls, give medians of process
medians 534.487 ms versus 548.826 ms. All three paired ratios favor the selected
plan (1.0250–1.0314). Pointwise N=512 selects the CPU implementation, equal to
its primary baseline: three processes with three warm and fifteen measured
calls give 0.001860 ms. The NPU reference takes 0.211015 ms and is an ancillary
comparison, not a claimed improvement over the CPU baseline. Complete output
arrays pass the original FP32/FP64 checks. `expansion-final-summary-v2.json` binds
these executions to unchanged selections rerun with the final frozen optimizer.
These measurements neither synthesize new ATAX arithmetic nor establish
statistical significance from only three process medians.


The optional `compact_exact_cover_catalogue.py` removes a group only after
proving that its listed rows are exactly all covers of its source scope.
It checks every row for exact, unique ownership; counts distinct implementation
ID sets using a first-uncovered-operator DP (including same-coverage variant
multiplicity); and retains any scope crossed by any registered implementation.
An incomplete, large or count-capped scope stays constrained. A separate verifier
rechecks the original parent rows, producer and file hashes, retained groups,
and unchanged non-compaction payload. Runtime replay can use the full parent
catalogue, which independently checks the actual selected graph against all
original groups.

For Qwen this removes 260 redundant groups and 553,863 rows, while preserving
all five decoder context choices. File size falls from 296,416,354 to
94,569,260 bytes (68.10%). Production takes 10.07 s and independent verification
12.28 s; these are one-time catalogue costs and are separate from search timing.
`catalogue-runtime-rounds-v3-compact-v1.profile.json` and its verification receipt
record this evidence.

The same frozen compiler, ordinary baseline, configuration and 40,000-evaluation
budget with the compact catalogue takes 93.40 s and peaks at 10,311,620 KiB RSS,
versus 98.75 s and 12,961,108 KiB with the parent: a 20.44% measured peak-memory
reduction. Import falls from 16.75 s to 13.03 s. These are single-run
observations, with compaction/verification time reported separately. Removing
redundant groups also removes their advisory compound seeds, so bounded cold
search returns a different 844-region graph at 6,366.62 ms modeled cost,
2.88 ms above the better 839-region incumbent. The final board campaign keeps
that better incumbent; no claim of identical search trajectories follows from
legal-domain equivalence. The public baseline/priority mechanism can retain a
previously checked incumbent for later searches. `framework-profile-summary.json`
records the measured tradeoff and exact supporting profiles.


A follow-up preserves the removed groups' advisory information separately from
their redundant legality tables. `export_compact_search_seeds.py` independently
verifies the compaction and exports 907 ranked covers in their original order;
the retained decoder contributes four more seeds, matching the parent run's
911. It checks that removed groups form a prefix before claiming exact order
preservation, and rejects unsupported analytical ranking configurations.
The new frozen CLI is `frozen-tools/taskflow-graph-opt-97c468389198`, SHA-256
`97c46838919860521b76f4421cd3362289556dc8fcf1385b336ca70e798f3a5e`.
The older executable and all its receipts remain immutable.

With the same ordinary baseline and 40,000-evaluation budget, the new compact
run takes 91.57 s total (22.13 s search), peaks at 10,312,364 KiB, and reproduces
the exact 839-region implementation selection, mapping and physical graph.
The serialized graph SHA is
`27c82887c3a2cff3c76f07085d16cb076a537d2f1445ee53dca4c9abde8c085e`
for both the parent and final compact result. This recovers the better modeled
cost without restoring the 553,863 rows. Relative to the matched parent run,
peak memory is 20.44% lower and observed wall time is 7.27% lower. Verified seed
export takes 17.84 s once, including another parent-proof verification; it is
separate from search timing. `framework-profile-summary-v2.json` records the
full iteration, including the intermediate unseeded result.

The final binary also reproduces the exact already-replayed ATAX and Pointwise
physical graphs. `expansion-final-summary-v2.json` binds those unchanged board
results to the final compiler. Repeating the optimizer on this machine uses:

```sh
ORBIT_CAM=/home/shiran/project/orbit-artifact/results/taskflow/graph-optimization-20261129
"$ORBIT_CAM/frozen-tools/taskflow-graph-opt-97c468389198" \
  /home/shiran/project/orbit-artifact/results/taskflow/qwen-whole-operator-source-r17/source-p5-outputs128-v4.json \
  "$ORBIT_CAM/catalogue-runtime-rounds-v3-compact-v1.json" \
  "$ORBIT_CAM/NEW-search-result.json" \
  "$ORBIT_CAM/qwen-runtime-rounds-search-config-compact-seeds-v1.json"
```

The output must be new. Board replay uses the separately sealed command receipt
and existing full parent catalogue, so the selected plan must still satisfy
all original runtime coupling checks. The first full-closure selected replay
passes the unchanged numerical and owner gates: all 128 greedy output tokens
match the prior quantized baseline; same-context logits differ by at most 0.125
with the selected CPU prefill implementations. This is not bitwise logit
identity or full-128-token FP32/HF equivalence. The original HF32 gate remains
the acceptance contract, including the baseline's autoregressive divergence.

Cold preparation is distinct from the hot generation metric. The first fully
sealed selected process spends about 68.02 s on pre-execution receipt checks,
171.99 s in the child (preparation, model loading, one warm and three timed
full generations), and 62.41 s on post-execution checking. Each receipt
verification reads approximately 18.27 GiB of explicitly inherited dependencies.
Only 0.008% are duplicate canonical-file bytes, so another hash deduplication
change is not justified by this profile. These cold costs are excluded from
both the hot generation latency and the standalone graph-search timing.

To repeat the selected board plan in a fresh process, first finish graph search
and release its memory. The measured host has approximately 23 GiB RAM, so the
large optimizer and loaded Qwen model are run sequentially. The following
commands create new preparation/output directories, retain the sealed model,
code, mapping and numerical contract, execute one warm and three hot requests,
then run the original independent auditor and phase profiler:

```sh
ORBIT_CAM=/home/shiran/project/orbit-artifact/results/taskflow/graph-optimization-20261129
ORBIT_SCRIPTS=/home/shiran/project/orbit-artifact/taskflow/scripts/graph-optimization-20261129
python3 "$ORBIT_SCRIPTS/fresh_qwen_process.py" \
  --parent "$ORBIT_CAM/runtime-rounds-selected-fullclosure-r2/command-receipt.json" \
  --parent-sha256 20a72dfd29f9fab82a5b8f738c485ee0fb6015331b95fd059a7e40d0db6b8687 \
  --output "$ORBIT_CAM/NEW-qwen-replay"
ORBIT_RECEIPT_SHA=$(sha256sum "$ORBIT_CAM/NEW-qwen-replay/command-receipt.json" | cut -d' ' -f1)
python3 "$ORBIT_SCRIPTS/run_final_qwen_campaign.py" \
  --job "$ORBIT_CAM/NEW-qwen-replay/command-receipt.json" "$ORBIT_RECEIPT_SHA" \
  --status "$ORBIT_CAM/NEW-qwen-campaign-status.json"
```

All `NEW-*` paths must be unused. Run with exclusive accelerator ownership.
The original command receipt and results are never overwritten. These replay
commands reproduce the fixed five-token/128-output case; they are not a claim
that arbitrary prompts, context lengths or model variants have been measured.

## Final heldout Qwen measurements

The primary comparison has three fresh processes per plan, each with one warm
request and three measured complete 128-token generations. All six processes
pass the original numerical, persistent-owner and unchanged-file checks. The
aggregate is the median of the three process medians; the catalogue prices
remain frozen from separate training. Cold loading, compilation/preparation
and receipt verification are excluded from this hot-generation metric.

| Metric | Prior baseline | Selected plan | Observed change |
| --- | ---: | ---: | ---: |
| Full 128-token generation | 6,805.814 ms | 6,402.921 ms | 5.92% lower; 1.063x |
| Decoder submit + wait service | 6,184.986 ms | 5,739.009 ms | 7.21% lower |
| Time to first token | 454.304 ms | 490.407 ms | 7.95% higher |
| Timed prefill | 446.177 ms | 482.225 ms | 8.08% higher |

The three baseline generation medians are 6,909.143, 6,727.226 and 6,805.814 ms;
the selected medians are 6,412.375, 6,402.921 and 6,384.458 ms. Individual hot
requests span 6,679.477–7,002.265 ms for the baseline and
6,295.284–6,802.057 ms for the selected plan. The ranges overlap. These are
observed improvements in process medians, not a statistical significance or
every-request guarantee.

The first-token regression is a real tradeoff in this measured aggregate.
The runner records TTFT immediately after prefill, before KV handoff or decoder
dispatch. The 36.10 ms TTFT increase closely tracks the 36.05 ms timed-prefill
increase. Phase medians are not additive causal decompositions; selected
CPU-region callbacks and residual original work need their actual nesting
respected. This optimization objective minimizes full selected-program latency,
and the final result does not establish an improvement in first-token latency.

`final-qwen-prefill-exact-cover-audit.json` checks all 18 measured request
traces against the source mapping. The selected prefill executes 581 source
operators exactly once through 329 callbacks: 143 CPU regions own 392 operators,
one fused L35 FFN owns four, and 185 original callbacks own the remainder.
There is no overlap between replacement and original ownership. Matched
source-subset observations identify a concrete limitation: the four original
L35 operators take approximately 8 ms, while the chosen fused implementation
takes approximately 24 ms in this heldout workload. Other prefill portions
also show substantial process variation. These observations are retained as
diagnostics, without retroactively fitting the frozen prices to heldout data.
`final-qwen-ttft-attribution.json` records the timing definitions and attribution.

All 128 greedy output tokens match the prior quantized baseline. The selected
CPU prefill changes same-context logits by at most 0.125, within the original
acceptance gate; logits are not bitwise identical. The HF reference still has
32 outputs and does not certify full-128-token HF equivalence. The first
baseline's complete operational/model binding is independently checked by
`prior1-fullclosure-equivalence-audit.json`, without modifying that earlier
receipt. Failed or incomplete diagnostic runs are retained and excluded from
these final six-process statistics.

`final-qwen-three-process-summary-v2.json` binds the final frozen optimizer's
byte-identical graph to all actual replay results, including the first
baseline's closure audit. A seventh fresh process runs the same selected
prefill with the old static decoder: its three-request median is 6,551.711 ms,
versus 6,402.921 ms for the three-process runtime-rounds aggregate. This
contextual comparison has weaker replication and also changes prefetch from
true to false; its 2.27% observed latency difference is not attributable solely
to attention loop bounds. A direct cross-decoder check finds all 128 output
tokens and all 128 logit rows bitwise identical, recorded in
`new-optimizer-selected-r1/independent-audit-crossdecoder.json`.

## Device utilization and communication follow-up

The current measurements do not establish an arithmetic-utilization percentage.
`final-qwen-host-transfer-audit.json` checks all nine selected hot requests:
each has exactly 127 kernel submissions and waits, one per decode token, with
all 36 layers and 25 vocabulary waves inside that invocation. The 5,739.01 ms
decoder service includes device computation, device-side memory traffic and
firmware/queue overhead. Treating it as pure compute time would be incorrect.
The three-process median submit time is only about 12.74 ms; host-before and
host-after dispatch intervals are about 110.73 and 21.86 ms across the entire
127-step decode. The prefill-to-decode handoff is about 18.27 ms.

The 1,966,080,000-byte packed weight BO is uploaded once when constructing the
decoder, and the 72 MiB KV BO is initialized once per request and subsequently
updated in place. Both use the host-only/shared-DRAM ABI. The device still
streams projection and vocabulary weight slabs from DDR into AIE resources
each token. The approximately 1.966 GB/token weight traffic is a logical volume
derived from the full slab coverage, not a measured bus-bandwidth counter.
For this prompt and generation length, runtime attention rounds reduce the
logical KV read volume from about 75.50 MB to 2.819 MB/token while leaving the
weight scan unchanged. This is a plausible explanation for modest end-to-end
gain, not proof that memory bandwidth is the measured limiting resource.

There are also per-token instruction, RoPE and input synchronization calls and
a padded-logit synchronization back to the host: their requested ranges total
754,692 bytes/token. These are not measured PCIe transfer bytes on this shared
memory machine. The older `shared_bo_transfer_bytes=0` field denotes absence of
an inter-region shared-BO boundary; it is not a complete transfer counter.

The decoder programs 23 compute cores: 16 projection cores, four attention
cores and three auxiliary cores. It uses cascade pairs, ping-pong input buffers
and parallel weight channels; stages reuse these resources, and attention,
RoPE and GLU are disabled during vocabulary waves. Programmed core count is
not active-cycle or useful-vector utilization. Prefill's actual CPU/NPU overlap
is only 0.985–2.397 ms per hot request, below 0.6% of its wall interval; neither
CPU/CPU nor NPU/NPU callback overlap was observed. The ready scheduler exposes
one CPU caller and one NPU owner, so its graph-level concurrency is limited.

The installed XRT 2.21.75 `xrt-smi` read-only report exposes platform and
partition information but no arithmetic-utilization measurement; the saved
report is `xrt-readonly-final-device-report.json`. Local MLIR-AIR/AIE tooling
supports a separate trace-enabled build. Measuring vector activity, memory,
stream and lock stalls together with weight-channel DMA activity requires that
distinct instrumented artifact and its own correctness checks. Trace overhead
must remain separate from the frozen uninstrumented performance comparison.

## SET, SoMa and Stream: evidence and research direction

This is the first-pass review. The subsequent bottleneck investigation below
adds native CPU experiments, corrects capability assumptions, and supersedes
the Qwen-first ordering of the proposed follow-up work in this section.

Three agents reviewed these primary sources on 2026-11-29. Their detailed
records, code locations, access limitations and SHA-256 manifest are archived
under `results/taskflow/graph-optimization-20261129/literature-review-v1` in
the artifact tree. The following comparison separates published mechanisms,
current implementation capabilities and our untested proposals. No competing
framework benchmark or new device experiment was performed for this review.

| Work | Existing contribution relevant here | Mechanism to adopt in Orbit |
| --- | --- | --- |
| [SET, ISCA 2023](https://github.com/SET-Scheduling-Project/SET-ISCA2023), *Inter-layer Scheduling Space Definition and Exploration for Tiled Accelerators* | Resource-allocation trees with temporal and spatial cuts, inter-layer pipelining, analytical compute/NoC/DRAM costs and incremental subtree evaluation | Represent spatial resource splits and temporal reuse explicitly; separate lightweight search state from fully evaluated schedules |
| [SoMa, HPCA 2025](https://arxiv.org/html/2501.12634v1), *Identifying, Exploring, and Understanding the DRAM Communication Scheduling Space for DNN Accelerators* | Tensor-centric joint fusion, tiling, communication-order and lifetime search, with buffer allocation and two-stage simulated annealing | Make tensor residency, prefetch and delayed writeback compete for actual buffer capacity; search their timing jointly with computation |
| [Stream, IEEE TC 74(1), 2025](https://arxiv.org/html/2212.10612v2), *Design Space Exploration of Layer-Fused DNNs on Heterogeneous Dataflow Accelerators* | Computation-tile dependencies, heterogeneous allocation and communication/lifetime evaluation; representative steady-state search | Expose tile-level dependencies and explicit transfers, account for shared resources, and retain startup/drain behavior around repeated work |

Current Stream goes considerably beyond the TC paper. Its official
[pipeline documentation](https://kuleuven-micas.github.io/stream/stages/)
describes explicit tensor placement and routes, reuse and buffering choices,
DMA channels, memory ports, FIFO/buffer-descriptor constraints and AIE code
generation. The inspected source revision is
`51e444e307a4a3c1b2e49dae9c3088741894edd8`. A fair comparison must include
these capabilities, rather than treating Stream as a simulation-only mapper.
The reviewed arXiv version is v2, revised in October 2025; it must not be
presented as the original 2022 preprint. The paper also addresses dependency
construction at million-computation-tile scale, so graph size alone is not an
Orbit novelty claim.

SET's inspected revision is `a7bd73912f58d9fea10fadab693eebd4e6e3054d`.
Incremental reuse is present in its original 2023 artifact as well as current
code. Its authors' [tile-allocation proof](https://github.com/SET-ISCA2023/Tile-Alloc-Algorithm/blob/master/Optimal_HW-tile_Allocation_Algorithm.pdf)
minimizes `max_i(T_i / f_i)` under an integer tile budget, assuming that ideal
scaling law. It does not establish global schedule optimality or linear speedup
under shared bandwidth. This supports using analytical division for cheap
ranking, with an explicit assumption boundary. Current SET includes one-cell
GPT2 prefill/decode models. ACM full-paper endpoints returned HTTP 403 during
this review; official code, the original artifact and author appendices were
accessible. A [Tsinghua account](https://iiis.tsinghua.edu.cn/__local/9/B2/41/136DAA1EE78AB38AE896B64137A_5A096DBC_3F6FA7.pdf)
reports test-chip deployment, but the scope of the main paper's hardware
measurements has not been independently verified here.

SoMa's inspected revision is `6e808366f0005b0280cbab12a8a1d58cbbec827a`.
Its published GPT2 decode gain is 1.14x against Cocco, with weight/KV loading
identified as a limit; the overall average is not a prediction for Qwen.
The [released scheduler](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025/blob/6e808366f0005b0280cbab12a8a1d58cbbec827a/src/graph.cpp#L1880)
uses aggregate compute and DRAM clocks at the top level, with spatial mapping
inside a local mapper. Its [compiler artifact](https://zenodo.org/records/14599935)
does support per-core work ordering and forwarding. These are useful starting
points, but do not supply a calibrated model of this decoder's AIE banks,
channels, locks and backpressure.

### Proposed architecture and novelty boundary

Adopt the physical scheduling mechanisms above as established techniques.
Fusion, TLP, residency, analytical bandwidth costs, hierarchical search,
memoization, AIE code generation and using an e-graph are not sufficient
individual contributions. Unity and TENSAT also prevent claiming that merely
combining graph rewrites with scheduling is new. The following are research
hypotheses requiring additional related-work checks and experiments.

1. **Composable equivalence with executable state and resource contracts.**
   Keep semantic equality separate from physical implementation choices.
   A region's boundary summary should record live value versions, alias and
   ownership requirements, layouts/locations, persistent-state effects,
   initialization frequency, numerical/ABI requirements and runtime-context
   coupling. Physical alternatives additionally expose resource-use phases.
   Extraction can then choose fusion, residency and spatial/temporal schedules
   while preserving the complete executable contract. Shared summaries must
   have a checked compatibility rule under global memory and resource changes;
   an unchanged local subtree does not imply an unchanged completion time.
   The candidate contribution is a sound, useful composition rule and better
   search quality per budget, beyond SET's existing structural reuse.

2. **Exact structural reduction for large, stateful selection problems.**
   Extend the current incidence quotient and independently checked expansion
   across repeated and irregular regions without changing the legal choice
   domain. Repeated layer shapes with different weight bindings are not equal
   expressions: they may share parameterized templates, not automatically an
   e-class. Likewise, token iterations with growing KV accesses require their
   own state/cost parameters. The current Qwen reduction from 138,759 source
   operators to 1,091 selection atoms and byte-identical selected graph is one
   useful case, not evidence of general superiority to Stream's steady-state
   compression or dependency construction.

3. **Cost refinement that respects both measurement boundaries and objectives.**
   Retain measured inclusive callback costs as one mode. For newly lowered
   alternatives, expose compute, transfers, synchronization and control with
   explicit overlap and shared-bandwidth constraints. Do not add transfer costs
   again to measurements that already include them. Distinguish measured,
   analytical and unknown/fallback costs; use a fixed profiling budget to
   resolve choices that could change the winner. Optimize total latency under
   an explicit TTFT limit, or report the Pareto set. Robust/active autotuning
   is established work; novelty would require a specific improvement tied to
   compositional contracts and independently validated ranking quality.

The implementation path is hierarchical: an outer semantic/region search
selects compatible implementations; an inner physical search generates legal
tile, transfer and lifetime schedules that a real lowerer can compile. The
current registered decoder is an opaque coupled implementation to the outer
optimizer. Moving its host node or selecting another e-class cannot create
new internal TLP. At least one internal phase must first expose a lowerable
family of physical alternatives with checked boundaries.

### Experiments required to establish the hypotheses

| Comparison | Controlled conditions | Evidence needed |
| --- | --- | --- |
| Full evaluation vs SET-style unchanged-subtree reuse vs contract-aware reuse | Same admitted implementations, time/RAM budgets and cost data | Every reuse decision checked against full validation; search time, peak RSS and final measured regret; shared-resource and alias counterexamples |
| Flat selection vs exact quotient vs representative steady-state reduction | Same feasible choice domain; repeated, nonrepeating, branching and cross-coupled graphs | Checked expansion, preserved constraints and search quality at equal wall budget; separate import and search costs |
| Fixed-graph best physical mapping vs joint semantic/physical search | Common executable kernel subset, same hardware constraints and compilation budget | Whether semantic changes enable better real schedules; compare current Stream on its supported common subset, with additional Orbit ablations |
| Inclusive point prices vs explicit analytical model vs calibrated hybrid | Frozen training and fresh heldout prompts, shapes and processes; same profiling budget | Ranking regret, prediction error, invalid-plan rate, total latency and TTFT constraint satisfaction |
| Spatial splits/replicas at several context lengths and independent-request batches | Fixed weights, output contract, hardware resources and valid lowerings | Useful vector cycles, DMA activity and stalls, uninstrumented latency/throughput; test where `T/n` ceases to rank correctly |

Full Qwen, ATAX and Pointwise remain concrete starting workloads; branching
and reduction graphs should stress the composition rules. Prefill, first-token
startup, recurrent decode and final materialization require separate accounting.
The original 128-output numerical contract and full capture are retained for
Qwen comparisons; existing heldout observations must not be repriced and reused
as fresh validation. Unavailable competing-framework features must be reported
as such rather than assigned hypothetical timings.

### Immediate Qwen priorities informed by this review

First collect a separately compiled device event trace for representative
projection, attention and vocabulary phases, including useful vector activity,
weight-channel starvation and memory/stream/lock stalls. Then compare actual
lowerable weight-feed, tiling and buffer-lifetime variants where the trace
shows headroom. Each decode token already has one host launch and still scans
approximately 1.966 GB of logical weight data. Prefetch can hide idle intervals;
it cannot remove required bytes or exceed shared physical bandwidth. Spatial
replicas may increase contention, and autoregressive dependencies preclude
arbitrary parallel execution of successive tokens.

In parallel, isolate the L35 prefill replacement in the same runtime context.
Its fused callback's frozen price is about 23.97 ms, consistent with the
approximately 24 ms observation; the four original callbacks take about 8 ms.
Thus this is not evidence of an omitted copy charge for the fused callback.
Inspect the original alternative's prices, global constraints and search
decisions, then validate any change with fresh training and heldout cohorts.
The fused implementation reloads about 132 MiB of weights per call and uses
only five rows of a 128-row tile in this prompt. Smaller tiles and actual
residency are relevant physical alternatives, subject to valid lowering.

These priorities are proposed follow-up work. This literature review does not
establish a device-utilization percentage, a new speedup, or a proven research
novelty claim.

## Bottleneck-first investigation on existing workloads (2026-11-29)

The immediate research question is which choices the existing frameworks
exclude, misprice, or cannot execute on their own supported workloads. A
broader Orbit abstraction is useful only if it enables a legal, useful choice
and the implementation can preserve that choice through lowering. We must
distinguish resource saturation, search-domain loss, cost-model approximation,
and unsupported program semantics.

Three agents inspected pinned source and papers and ran bounded native CPU
experiments. A separate audit tested Orbit's current executable. The evidence
archive contains 191 files, approximately 2 MB, with original commands, inputs,
logs, schedules, version information and verified SHA-256 digests:

- [Archive index](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/index.json).
- [SET report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/set/report.md), revision `a7bd73912f58d9fea10fadab693eebd4e6e3054d`, also checked against the [original 2023 artifact](https://zenodo.org/records/7751328).
- [SoMa report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/soma/report.md), revision `6e808366f0005b0280cbab12a8a1d58cbbec827a`.
- [Stream report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/stream/report.md), revision `51e444e307a4a3c1b2e49dae9c3088741894edd8` (2.5.0).
- [Orbit scope audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/orbit/scope-audit.json) and [validated probes](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v2/orbit/validated/summary.json).

These are CPU executions of native analytical models and source-level probes.
No new hardware timing, device utilization, Stream MILP solve, or complete
program improvement over a competing framework is claimed. Excluded checkout
trees and environments can be recreated from the pinned versions; the archive
preserves original absolute commands rather than pretending to be a relocatable
installer. Superseded probes remain explicitly identified in the index.

The official SET ACM endpoint still returned 403. A publicly readable paper
mirror was inspected, excluding uploader annotations; the detailed findings
below rest on official source and executable probes. SoMa and Stream papers
were read from their primary arXiv versions. Paper mechanisms, current software
extensions and our experimental observations are kept separate.

### Strong findings and their limits

| Framework and existing workload | Observed mechanism | Reproduced evidence | What it establishes |
| --- | --- | --- | --- |
| SET, four GoogLeNet inception_3a entry branches | Allocate cores once from NPT before evaluating actual mappings | Exhaustive 455 positive allocations of 16 cores: at DRAM256 bytes/cycle, chosen `(3,5,1,7)` costs 4,800 cycles; `(3,4,2,7)` costs 3,868 | Fixed-tree local search loss under a high-bandwidth sensitivity setting; no whole-network speedup |
| SET, same native shapes | Per-link load is added after one local mapping wins | Charging link bandwidth during candidate ranking changes 163/544 mappings | Candidate ranking can discard a better mapping before detailed communication cost is known; the original four-branch NPT segment remains 4,800 cycles |
| SoMa, Inception-ResNet 1x7 convolution | Tile count determines a nearly balanced H/W shape without kernel orientation | All 35 ordinary tile-number shapes: best latency 13,936 cycles; excluded 5x17 shape: 13,628 cycles | A valid local shape outside the ordinary search domain improves native-model latency about 2.21% |
| SoMa, complete batch1 ResNet50 and Inception-ResNet | Weight traffic dominates after successful scheduling | Weights are 98.64% and 98.10% of DRAM time; same-byte reorder headroom only 0.5051% and 0.4225% | A resource/model bound, not evidence of search failure |
| Stream, existing ResNet18 final ReLU | Default mapping filters to specialized cores before costing | Native ZigZag: excluded generic core0 is 197 cycles; selected SIMD core5 is 392 cycles | Local latency/energy tradeoff excluded early; complete-program regret is unmeasured |

#### SET: retain alternatives until allocation and communication costs are known

The [SCut construction](https://github.com/SET-Scheduling-Project/SET-ISCA2023/blob/a7bd73912f58d9fea10fadab693eebd4e6e3054d/src/schnode.cpp#L530)
uses a single [NPT allocation](https://github.com/SET-Scheduling-Project/SET-ISCA2023/blob/a7bd73912f58d9fea10fadab693eebd4e6e3054d/src/cluster.cpp#L65).
The ideal `T_i / f_i` allocation theorem does not account for nonlinear mapping,
partitioning and shared traffic. The probe preserves the original GoogLeNet
branch shapes, native mapper and aggregate DRAM/NoC accounting. It checks the
reconstructed NPT result against actual unmodified SCut output.

At the default DRAM16 bytes/cycle, both the chosen and best enumerated
allocations take 57,776 cycles: bandwidth masks any latency improvement. The
chosen allocation's EDP is 2.241% above the best enumerated EDP. At DRAM256,
4,800 versus 3,868 cycles corresponds to 24.095% excess relative to the best,
or a 19.417% reduction relative to the baseline. These percentages are not
interchangeable. Tree restructuring by SA might recover some loss, and the
probe is not the complete Inception block or network.

The [local layer engine](https://github.com/SET-Scheduling-Project/SET-ISCA2023/blob/a7bd73912f58d9fea10fadab693eebd4e6e3054d/src/layerengine.cpp#L66)
ranks candidates with `NoC(false)`, then recomputes the winner with full link
traffic. An isolated one-line ablation changes this to `NoC(true)`. For the
native 1x1 branch on nine cores, the selected mapping changes from 4,953 to
1,292 model cycles with unchanged DRAM bytes and lower link volume. SET does
account for final NoC traffic; the issue is when it commits to one candidate.
No segment improvement follows automatically, and per-candidate link analysis
has a search-time cost that an equal-budget comparison must charge.

Two additional mechanisms deserve controlled follow-up:

- [Shortcut classification](https://github.com/SET-Scheduling-Project/SET-ISCA2023/blob/a7bd73912f58d9fea10fadab693eebd4e6e3054d/src/ltreenode.cpp#L121)
  forces nonadjacent dependencies through DRAM for a fixed tree. Original and
  current code reproduce this on ResNet, GoogLeNet, DenseNet and LSTM. For
  example, canonical flat T/S trees mark 535 of DenseNet's 660 edges as
  shortcuts. These are policy-trigger counts, not final optimized spill counts;
  the diagnostic trees are not asserted to be legal complete mappings.
  Capacity-aware retention might help, but needs complete consumer liveness,
  valid buffers and routing. RA Trees already represent branches and permit
  alternative buffer policies.
- [Scalar pipeline-stage composition](https://github.com/SET-Scheduling-Project/SET-ISCA2023/blob/a7bd73912f58d9fea10fadab693eebd4e6e3054d/src/schnode.cpp#L635)
  can pad unequal stages. A real GoogLeNet two-layer probe gives child times
  4,704 and 10,584 cycles, composed as 21,168 cycles; their dependency sum is
  15,288. The 5,880-cycle difference is diagnostic padding, not a proved
  feasible execution or measured simulator error. Event-level data readiness,
  streaming and contention must be checked before changing this cost.

#### SoMa: distinguish a good bandwidth-bound result from a restricted tile domain

Unmodified complete searches used batch1, 8 MiB GBUF, 16 TOPS, 16 GB/s DRAM,
256 GB/s L2 and one OpenMP thread. ResNet50 took 1,624,151 model cycles with
1,615,947 summed DRAM cycles; Inception-ResNet took 1,658,415 with 1,651,408
summed DRAM cycles. A second ResNet seed reached the same final result.
The evaluator's [aggregate lower bound](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025/blob/6e808366f0005b0280cbab12a8a1d58cbbec827a/src/graph.cpp#L1720-L1727)
therefore leaves little room for merely reordering the same tensor multiset.
Fusion, changed tiling, compression or batching can change that multiset;
the bound must not be extended to those choices or physical hardware.

The [ordinary tile-number path](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025/blob/6e808366f0005b0280cbab12a8a1d58cbbec827a/src/graph.cpp#L784-L827)
does miss a useful shape for the native `B1_Conv_2b_1x7` layer. Output is 17x17,
with C=K=128. Enumerating tile numbers 1 through 289 produces 35 distinct
shapes. The best ordinary latency is 13,936 cycles; the best ordinary EDP is
3.24777e11, at a different shape. The excluded 5x17 shape costs 13,628 cycles
and 3.19587e11 EDP, improving those respective optima by about 2.21% and 1.60%.
It passes the same native mapper, DRAM evaluator and buffer checks. SoMa's
arbitrary-size initialization API already expresses it: this is a search
parameterization restriction, not a fundamental IR impossibility. Whole-model
fusion can change the result.

Two other measured boundaries are useful:

- The [cross-tile IFM construction](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025/blob/6e808366f0005b0280cbab12a8a1d58cbbec827a/src/graph.cpp#L1241-L1279)
  creates separate tensors and leaves overlap caching as TODO. Four 28x28
  tiles of native ResNet50 `conv_2_0_b` request 215,296 input bytes, while their
  coordinate union is 200,704 bytes. The 14,592 repeated halo bytes are 6.78%
  of these input requests, not 6.78% of whole-model traffic or latency.
  Any cache alternative must pay capacity and control costs; fusion may already
  eliminate the cut.
- Reducing only GBUF from 8 MiB to 1 MiB makes native ResNet50 initialization
  fail: `conv_5_0_b` requires 2,304 KiB of full-layer weights before minimal
  input/output storage. Spatial tiling cannot reduce the single allocated
  weight tensor. Channel/reduction streaming could extend the feasible domain.
  This is an architecture-portability boundary outside the default evaluation,
  not a failure of the paper's 8 MiB setup.

Low valid-proposal rates were recorded but are not used to claim poor search
quality: the tested searches were short and both ResNet seeds agreed.

#### Stream: examine decisions made before the detailed solver

The current code parses its existing two-convolution, attention and ResNet18
fixtures. The default ResNet18 mapping has 48 compute nodes in 11 fusion
groups. For the last ReLU, shape `[1,512,7,7]`, the default specialized-core
filter removes generic cores before costing. Under identical native ZigZag
QUICK options with LPF limit 4, core0 costs 197 cycles and 79,133.824 pJ;
SIMD core5 costs 392 cycles and 55,428.8 pJ. The excluded option is faster but
uses more energy. These are raw-node costs, not the final tiled/group schedule;
contention and communication may favor the SIMD placement. Exact source
anchors and outputs are in the archived Stream report and summary.

The code audit also found:

- The native residual tile-growth search stops exploring a dimension after
  its first nonimprovement. Original control flow skips the third candidate
  with synthetic costs `[100,110,70]`. This proves a heuristic exclusion, not
  a 30% loss on native ResNet costs. Three independent native solves are needed
  to test that question.
- Greedy capacity/weight-fitting cuts precede sequential per-group solving.
  The downstream search does not reconsider those cuts or jointly overlap
  groups. Persistent-input placements do carry forward, and current fill/drain
  and epilogue modeling exist. A legal better adjacent-cut mapping has not yet
  been demonstrated.
- Some direct full-shape SIMD cost queries reach an ideal-cycle fallback that
  downstream selection reads as an ordinary price. The real default first-ReLU
  tiling instead returns detailed ZigZag costs. No complete default mapping in
  this audit is proved to consume the fallback or suffer a numerical cost error.
- Valid Gather `axis=1` input is parsed as axis0, and a second ONNX output is
  omitted from the external-output contract. Both have small validated input
  reproducers. These are frontend bugs, not a scheduling research thesis.

The [TC paper](https://arxiv.org/html/2212.10612v2) restricts WACO to
representative steady-state work, but COALA evaluates the complete allocated
workload. Current Stream is substantially richer than that paper. It has
direct affine-IR Scan, Mamba/SSM and KV examples with state carry, although
built-in ONNX control-flow parsing and exact data-dependent accesses remain
bounded. Neither lack of recurrence nor absence of AIE code generation is a
valid differentiator for Orbit.

### Apply the same capability standard to Orbit

Six valid source modules were tested using the existing executable identified
by SHA-256 in the archive. All pass `--verify-only`. The working tree is dirty;
audited source hashes are stored separately. This was not a fresh rebuild or
an assertion that every current source edit matches the tested executable.

| Probe | Source verification | Generic analysis / mapping | Remaining evidence |
| --- | --- | --- | --- |
| Regular affine loop | Pass | Pass / pass | No new AIR or device run in this audit |
| Scalar recurrence / scan | Pass | Pass / pass | Carry-aware mapping is not a new numerical or hardware result |
| Two tasks updating persistent state in place | Pass | Pass / pass | General aliasing/stateful execution is not certified |
| Triangular affine loop | Pass | Rejected / not attempted | Analyzer requires static rectangular loops |
| Data-dependent `scf.if` | Pass | Rejected / not attempted | Generic analyzer does not support this body operation |
| Indirect gather | Pass | Rejected / not attempted | Access index is non-affine/unbounded |

These are boundaries of the generic native analysis path. Existing source
transformations separately handle some triangular normalization and structured
conditionals; recurrence composition tests check carry preservation. Neither
those tests nor IR verification establish complete lowering and execution of
arbitrary triangular solves, sparse indexing or data-dependent control.
Guarded specialization can make selected sizes concrete; it does not by itself
implement dynamic control on an NPU.

### Broader workload matrix and falsifiable research directions

| Workload family | Initial cases | Question to test | Current evidence boundary |
| --- | --- | --- | --- |
| Existing DNNs | ResNet18/50, GoogLeNet/Inception, then FSRCNN and MobileBERT/attention | Do retained allocation, shape and residency alternatives improve complete schedules? | Native local counterexamples and SoMa full-search bandwidth observations already exist |
| Regular scientific computation | ATAX, BiCG, Jacobi/heat stencil | Can the same resource/lifetime search handle reductions and temporal reuse? | ATAX is an existing Orbit device case; other cases require implementation and validation; tensor expressibility alone is not new |
| Recurrence and mutable state | Scan, recurrent filters, fixed-iteration solvers | Can transformations preserve carry/version semantics while changing tiling and residency? | Orbit generic scan/state analysis passes; SET LSTM and Stream Scan/Mamba are relevant baselines |
| Nonrectangular computation | Triangular solve, LU, wavefront-style iteration | Can precise domains/dependencies avoid unsafe or excessively conservative mappings? | Orbit source representation is broader than its current generic analyzer; executable support remains work |
| Indirect accesses and conditional work | SpMV, gather/scatter, selected GNN or routing cases | Can access and effect summaries preserve correctness without forcing all memory live? | Proposed extension targets; current indirect/conditional Orbit probes fail generic analysis |
| Autoregressive models | Qwen and other attention/state workloads | How do weight traffic, state growth and invocation boundaries affect choices? | One member of the suite; existing Qwen results do not establish generality |

The strongest common hypothesis is that fixing a shape, core set, allocation
or residency policy too early removes alternatives that a later detailed
optimizer cannot recover. The first experiments should retain a small frontier
and compare complete schedules at equal search budgets. The second hypothesis
is that explicit subregion liveness and value versions can reduce forced
spill/reload across branches, halos and stateful iterations. Stream already
has substantial placement/lifetime machinery, so any claimed improvement must
be demonstrated against it rather than inferred from a different IR name.

The ordered validation gates are:

1. Close the local-to-complete-schedule gap: admit anisotropic SoMa shapes in
   full Inception-ResNet; retain SET allocation/link-aware candidates in legal
   complete trees; solve the actual Stream residual candidates independently.
   Include both bandwidth-bound cases with no expected latency gain and cases
   with predicted headroom. Track search time/RAM as well as final cost.
2. Test capacity-aware residency on actual optimized residual/dense schedules,
   charging all live ranges, traffic, channels and synchronization. Distinguish
   fewer requested bytes from lower end-to-end time.
3. Choose a common executable subset for Orbit and current Stream/other
   baselines. Compare on identical hardware assumptions and numerical contracts.
   Only real lowerable variants can support device measurements.
4. Add scientific and stateful workloads, then close the explicitly measured
   nonrectangular/indirect/control-flow gaps before claiming broader support.
   Record representation, legal transformation, mapping, lowering, correctness
   and performance as separate milestones for each workload.

An e-graph may preserve semantic alternatives, but it does not automatically
generate excluded physical mappings, prove stateful transformations, or repair
a bandwidth-bound workload. Physical alternatives need complete boundary and
resource contracts plus a scheduler that can compare them. MLIR-AIR is the
lowering route for admitted executable choices; using it is not the research
contribution. The evidence above narrows the research questions without yet
establishing a novel algorithm or an end-to-end advantage over these systems.

## Expanded workload evidence: complete schedules and counterevidence (v3)

**Correction from the subsequent v4 audit:** the raw 514,122-cycle SoMa
candidate below fails original tensor-lifetime checks (45 expired uses across
11 tensors). Its separately repaired and re-evaluated result is 513,233 cycles.
The complete original search has since finished at 1,016,351 cycles; 1,277,084
is only its Stage1 checkpoint. The v3 archive and figure are historical evidence,
not the current validated comparison. See the v4 section below.

The next investigation followed the user's request to run more existing cases
before choosing a research story. It contains **64 native pipeline attempts**,
including repeated seeds, budgets, resource settings and two ineffective
interventions; this is not 64 distinct workloads. Independent SoMa Graph-API
candidates and replay checks are additional evidence, separately identified.
All workload cycles, energy, traffic and utilization below are **native
analytical model outputs**. Optimizer wall times and RSS are actual CPU
measurements. No DNN numerical inference or device execution was performed.

The immutable evidence entry point is
[v3 index](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/index.json),
with a file-level SHA-256 manifest, raw logs, configurations, selected schedules,
replay scripts, source attestations and failed/corrected trials. The three
frameworks use their own hardware and objectives; their absolute cycles or
host runtimes must not be ranked against one another. Campaigns shared a host.

| Framework / pinned revision | Scope | Completion and measurement boundary |
| --- | --- | --- |
| SET `a7bd73912f58d9fea10fadab693eebd4e6e3054d` | 22 runs, 13 network/batch/buffer/bandwidth conditions; ResNet50, GoogLeNet, DenseNet, LSTM, Transformer-cell, full Transformer and PNAS | 22 complete runs, 66 LP/LS/SET results. Mostly 5 rounds/layer, seed/budget controls, one original 100-round anchor; large graphs use 1 round/layer. Original objective E²D |
| SoMa `6e808366f0005b0280cbab12a8a1d58cbbec827a` | 18 original CLI attempts across ResNet50, DenseNet, UNet, GPT2-prefill and native VGG, plus complete-graph candidates | 7 complete searches, 10 budget timeouts, 1 capacity rejection. Guards 60/90/180 s; objective E×D. GPT2 is the native one-block case; VGG omits FC layers |
| Stream `51e444e307a4a3c1b2e49dae9c3088741894edd8` | 24 trials: residual/CNN blocks, attention sequence 32–2048, Scan 8/128, small Mamba; shape, capacity, cache and placement controls | 23 successful pipelines, 1 capacity-screen rejection; successful allocation groups report OPTIMAL conditional on selected groups/mappings. GSCIP, 20 s/solve, 1 solver thread; no measured solver timeout |

![Expanded model evidence: attention traffic and complete DenseNet candidates](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/figures/expanded-bottlenecks.png)

### SoMa: full DenseNet exposes interaction between cuts and lifetimes

The default DenseNet batch1/8 MiB run completes its first Stage1 but not its
first Stage2 within 60 s. Its 126-layer, 660-edge graph produces 61 layer groups
(LG), 75 fused layer groups (FLG) and 1,117 DRAM objects. This induces a
1,117,000-round Stage2 budget, compared with 58,000 for ResNet batch1. The
32 MiB DenseNet run produces 1,310 objects and also times out at 90 s. These
are specific search observations, not proof that arbitrary large graphs fail.

We replayed the completed Stage1 encoding exactly, then constructed alternatives
covering all 126 original layers and the same 7,894,208 B of static weights,
using the existing upstream Graph API, cost model and 8 MiB capacity checks.
The useful alternative keeps fine FLG boundaries that release weights while
reducing LG cuts that materialize intermediate features. Its 125 FLGs include
one final two-layer FLG; FLG counts are not physical tile counts.

| Complete DenseNet batch1 / 8 MiB candidate | Model cycles | Peak modeled buffer | Interpretation |
| --- | ---: | ---: | --- |
| Original completed Stage1, 61 LG / 75 FLG | 1,277,084 | 1,288,448 B | Historical checkpoint; v4 obtains the complete final result |
| Coarse fusion, 2 LG / 9 FLG | 2,326,159 | 5,153,024 B | Simply increasing fusion is substantially worse |
| Fine lifetime boundaries, 2 LG / 125 FLG | 768,699 | 1,273,856 B | 39.81% lower cycles and 62.34% lower E×D than the Stage1 checkpoint |
| Same fine-boundary candidate + 5,000 Stage2 rounds | 514,122 | 5,685,248 B | Raw result subsequently rejected by strict lifetime checks; see v4 |

The structural explanation is measurable: internal cut reads fall from
7,240,032 B to 50,176 B, and producer writes from 898,792 B to 51,176 B;
static weights are unchanged. Consumer reads and unique producer writes are
counted separately. High fanout does not imply a separate write per edge.

There is also a stronger bound than a checkpoint percentage: the original
Stage1 tensor multiset has a native DRAM lower bound of **1,012,249 cycles**.
Stage2 changes order and timing for that fixed transfer set. It cannot reach
514,122 cycles without changing the earlier grouping/materialization decision.
The alternative's own DRAM floor is 509,131 cycles. Later outer Stage1 searches
can change the transfer set, so this does **not** establish a win over the
unknown eventual result of the original complete DenseNet search.

The existing source disables one direct LG-merge move that preserves FLGs;
active fusion also coarsens FLGs. This suggests an unfavorable search path,
but other moves exist and no unreachability or operator-ablation result has
been established. General tensor-order prechecking is commented out upstream;
the evaluator's enabled dependency and buffer checks are not an independent
semantic or numerical proof.

Batch8 versions of this candidate with tile counts 1/4/8 all overflow 8 MiB;
they fit 32 MiB at 9,703,424 B peak. The candidate does not transfer unchanged
across resource regimes. SoMa's capacity sweep also changes buffer unit energy,
so capacity-only causal claims would be invalid. A separate fixed-price replay
controls that confound. See the [SoMa report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/soma/report.md)
and [fixed-LFA evidence](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/soma/fixed-LFA-inference.json).

### Stream: attention crosses a capacity boundary and the default stops early

The official attention-head structure was scaled in sequence length while
keeping the hardware, BF16 input contract and cold external boundary fixed.
The 32/128/512 cases remain one group and generate exactly mandatory cold I/O:
there is no unnecessary external intermediate traffic in those cases. At 2048,
the default uses three groups and the transfer behavior changes sharply.

| Sequence | Mandatory cold I/O | Default modeled off-chip traffic | Default model cycles |
| --- | ---: | ---: | ---: |
| 32 | 233,472 B | 233,472 B | 30,553 |
| 128 | 344,064 B | 344,064 B | 53,176 |
| 512 | 786,432 B | 786,432 B | 168,208 |
| 2048 | 2,555,904 B | 40,566,784 B | 5,133,711 |

At 2048, the excess is 34,078,720 B of intermediate traffic plus 3,932,160 B
of repeated external-input reads. A forced whole-group/query-tile8 candidate
fails a SIMD capacity screen (768.2 KiB required versus 128 KiB); that single
failure does not prove all improved fusion or partitioning impossible.

An existing upstream option, `attention_parts=8`, completes on the **same
input, hardware, solver budget and cold boundary**. It predicts **3,453,202
cycles (−32.73%)**, 23,076,864 B of off-chip traffic (−43.11%) and 22.34% lower
energy. Both runs have three groups, all solved to conditional optimality;
all 9 baseline and 14 alternative core-cost queries use detailed ZigZag
estimates. Source inspection explains the default: automatic partitioning
returns one part when `fits_grouped` succeeds. Individually fitting groups
are treated as sufficient, even when their combined materialization cost is
high. The rewrite itself is already available in Stream.

This is a complete-model default-policy counterexample, not a new attention
algorithm or device speedup. The rewrite changes floating-point evaluation
order; upstream reference tests were inspected, but this exact 2048 BF16 case
has not been numerically or physically validated. Per-group OPTIMAL also says
nothing about global optimality across alternative partitions.

CPU compilation gets slower, 13.49 → 17.39 s. In the default, partition/group
planning takes about 9.84 s while MILP optimization totals only 0.089 s. The
immediate cost here is repeated planning and detailed costing, not solver
explosion. Separate cold/warm cost-cache controls reduce a two-convolution
pipeline from 11.617 to 0.380 s with identical 15,163-cycle predictions and
zero repeated core-cost queries. Existing cache reuse demonstrably works.
These are compiler cache effects, unrelated to warm device weights.

See the [Stream report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/stream/report.md)
and [traffic audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/stream/attention-traffic-audit.json).
The source snapshot was checked against the pinned official Git tree after
the experiments; per-run initial hardware hashes were not collected. Case24
has transcript-derived exit status and runner timing; full process wall time
is unavailable. These provenance limits are retained in the archive.

### Stateful computation: a complete Mamba run consumes an ideal cost

The existing small Mamba fixture (`seq=4`, `d_inner=4`, `d_state=2`) completes
the Stream pipeline and reports 46 cycles. Seven nodes obtain detailed ZigZag
costs, but SelectiveScan's detailed adapter fails and uses an **ideal-cycle
estimate of 1** in ordinary scheduling cost. The raw metadata exposes this
fallback. The high-level fallback flag is documented for MAC operations only
and is not a general fidelity certificate for Scan.

This extends the v2 finding from a standalone cost query to an actual complete
stateful workload. It establishes a cost-coverage gap, not a quantified error:
there is no independent execution reference here. Stream can express and
schedule recurrence; that capability cannot be claimed as Orbit novelty.
For broader computation, representation, valid transformations, detailed cost,
lowering, numerical correctness and hardware performance need separate checks.

### SET: traffic composition and search budget matter differently by workload

All 66 selected LP/LS/SET mappings replay with identical cycles, energy and
root DRAM totals; per-layer and whole-tree byte conservation and energy sums
pass. This validates the accounting against the same model, not model accuracy.

- DenseNet batch1 retains 6.346/6.664 MB of internal shortcut reads across two
  seeds, 35.0%/36.5% of total DRAM. Batch8 at 256 KiB/core reaches 68.465 MB,
  74.4% of total DRAM. These are opportunities to test residency, not proof all
  traffic is avoidable with legal distributed lifetimes.
- Original-budget ResNet batch1 is instead 93.34% static-weight traffic;
  internal shortcut reads are 1.10%. LSTM is 99.85% static-weight traffic.
  Their modeled DRAM bounds are 99.1%/100% of total latency. Shortcut retention
  alone cannot give a general improvement in these configurations.
- DenseNet batch1 at 20 rather than 5 rounds slightly increases latency but
  improves E²D by 13.9%; this is a valid objective tradeoff. Batch8's independent
  15-round run worsens E²D by 9.49% versus 5 rounds. Annealing temperature
  depends on total budget, so these are separate trajectories, not a longer
  continuation that discarded its own incumbent.
- Some bounded runs return a SET solution worse than the same run's LS result:
  GoogLeNet batch8/high bandwidth by 17.12% in E²D for one seed, and PNAS by
  9.84% at one round/layer. The other seed or higher budget can reverse this.
  Preserving a best-known incumbent is an engineering remedy, not novelty.
- Full Transformer (471 layers/661 edges) and PNAS (603/788) finish low-budget
  searches in 8.31/35.71 s, with RSS below 96 MB. This rejects a universal
  graph-size-explosion claim, while saying little about high-budget quality.

See the [SET report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v3/set/report.md).
The native LSTM consists of stacked blocks with external state inputs, not a
test of cross-time carry scheduling. A separate 16-graph topology/liveness
diagnostic finds DenseNet's serial no-spill activation peak below ResNet's,
despite more edges. That statistic excludes weights, inputs, workspace, tiling
and distributed placement; it is neither a memory lower bound nor a schedule.

### What this changes in the research hypothesis

The earlier synthetic residual-pruning example is now tested against actual
Stream costs: all three independently solved native tile candidates produce
**91,268 cycles**. It does not establish native regret. Existing Stream
fusion, preloading, cost caching and Scan scaling also pass their controls.
SoMa ResNet batch8 finishes in 86.30 s under an extended guard after timing
out at 60 s; a timeout must not be relabeled infeasibility. These negatives
are part of the result, not cases to exclude from a narrative.

The supported candidate question is narrower and more useful: **when graph
structure or scale makes intermediate materialization expensive, can a bounded
search jointly choose partitioning, data residence and lifetime boundaries
using trustworthy complete-program costs?** DenseNet supplies a high-fanout
case; attention supplies a size-dependent capacity transition; Mamba supplies
a separate cost-fidelity boundary for stateful computation. Weight-dominated
ResNet/LSTM and small attention are essential controls. SET's byte accounting
suggests further cases, but does not yet provide a causal policy replacement.

Both favorable alternatives already fit their original frameworks' APIs. The
evidence therefore does not establish that Orbit's representation is uniquely
necessary, or that an e-graph is the solution. The next decisive evidence would
be an automatic, equal-budget, multi-seed policy comparison across these
regimes, preserving original objectives and exact numerical contracts. A
common executable subset and physical calibration must precede hardware
claims. Only after that comparison should a specific Orbit algorithm and
broader scientific/stateful workload contribution be selected.

## Evidence gates before Orbit: completed baselines, semantics and negatives (v4)

The user asked to establish the bottleneck before fitting it to Orbit. This
campaign therefore changes no Orbit optimizer or representation. Its immutable
entry point is the [v4 index](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/index.json).
The archive preserves launch provenance, failed attempts, native schedules,
numerical contracts, independent reviews and a file-level SHA-256 manifest.
Performance numbers in this section are analytical model predictions; none is
an accelerator speedup measurement.

![Validated model comparisons and counterexamples](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/figures/validated-comparisons.png)

### Full DenseNet: the original search completes, and traffic explains the gap

At the same native DenseNet 126-node/660-edge input, batch 1, 8 MiB buffer and
16 B/cycle DRAM, the full original SoMa workflow completes in 715.10 seconds.
Its selected result is 1,016,351 cycles. Changing only the active LG-merge move
to preserve the adjacent FLG boundary and tile counts produces 514,899 cycles.
This is an automatic search comparison, distinct from the earlier manually
constructed candidate. The move already fits SoMa's representation; a related
operation even exists with zero selection probability. It is evidence about
its active search neighborhood, not proof of a new IR or a novel operation.

Both raw final results contain early lifetime ends. Applying the same explicit
end-only repair, then rerunning the native cost evaluator, preserves both
costs and passes the independent schedule checker. The original requires one
end extension; the control requires 14. The raw illegal results remain in the
archive. The manually seeded 514,122-cycle result requires 11 end extensions,
and its recosted legal result is 513,233, not 514,122.

| Complete-search mapping, after explicit common repair | Cycles | Fixed-transfer DMA service lower bound | Internal cut reads | Static weight bytes |
| --- | ---: | ---: | ---: | ---: |
| Original final | 1,016,351 | 1,012,249 | 7,240,032 | 7,894,208 |
| Preserve-FLG merge final | 514,899 | 510,797 | 50,176 | 7,894,208 |

The 501,452-cycle latency reduction exactly equals the reduction in serialized
DMA service time. Both schedules add 4,102 cycles above their respective DMA
lower bounds. Consequently, reordering or prefetching the original fixed set
of transfers cannot reach the control's latency in this model. The transfer
set must change. The control's summed compute service actually increases,
from 434,141 to 496,481 cycles, while total latency decreases by 49.34%.
This is stronger causal evidence than a timeout or a locally excluded option.

The comparison preserves the original objective and **budget formula**, not an
equal count of evaluations. Stage2 work depends on the number of transfers:
3,049,000 total rounds originally versus 992,000 in the control. Outer buffer
fractions also depend on the first candidate's peak. Both use the same physical
capacity and energy pricing. Native annealing optimizes E×D, while the original
outer selector chooses strictly lower latency; both behaviors are preserved.
Host runs overlap, so their elapsed-time difference is not an isolated compiler
speed benchmark. This v4 result has one seed. Fresh searches with a common
lifetime constraint fix and additional seeds are separate follow-up evidence.

The checker verifies original ordinal lifetimes before reconstructing cycle
residence, exact layer/tile/input/weight coverage, dependencies, DMA serialization,
write-before-read and conservative capacity. It trusts native geometry and
service durations; it does not validate physical banks, numerical DNN output or
hardware time. Nine malformed/illegal mutations are rejected. See the
[SoMa report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/soma/report.md)
and [independent review](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/soma/independent-review.json).

### Attention: repeatable at one shape, reversed in other regimes

Three cold-cache sequence-2048 single-head runs reproduce 5,133,711 default
cycles and 3,453,202 cycles with eight partitions, a 32.73% reduction. Allocation
files and traffic totals match across repeats. But eight partitions are slower
at single-head sequence 512 (+12.67%) and 1024 (+37.93%). For eight heads they
are also slower: +82.77% at 512 and +8.72% at 2048. An observed default multihead
2048 rerun already chooses two partitions; its input/source/hardware hashes and
empty-cache condition match the explicit-eight run. These are genuine negative
controls against a universal partitioning benefit.

At single-head sequence 4096, two default attempts fail the pinned SIMD capacity
screen; eight partitions complete with 19,361,999 modeled cycles. The default
policy tries a narrow fully-fused feasibility predicate, whereas the successful
explicit rewrite is later split into five allocation groups. This establishes
a mismatch between the policy's acceptance space and the broader rewrite-plus-cut
pipeline, not that eight partitions satisfy the original fully-fused predicate.
No 4096 numerical equivalence claim follows. See the
[Stream report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/stream/report.md).

### Numerical and whole-model coverage are separate gates

For the actual unscaled, unmasked single-head 2048 fixture, 15 input cases
(three seeds × five distributions) compare the official expanded/re-written IR
under predeclared contracts. FP64 and FP32 results pass; BF16-store results from
the two graphs agree within the declared pairwise tolerance, but **both fail the
FP64-reference accuracy criterion in six cases**. This is not bitwise equivalence
or hardware validation. The vectorized IR evaluator is cross-checked against the
unaltered official small-shape evaluator; 30 official numerical test bodies are
also called directly, not reported as a complete pytest run. For the 15 full-shape
cases, all three arithmetic paths use the same BF16-quantized inputs. Switching
intermediates to FP32 does not permit reuse
of BF16 modeled performance without recosting and execution validation. See the
[numerical report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/attention-numerics/report.md).

The complete supplied ResNet18 ONNX parses and schedules into 11 groups, all with
detailed ZigZag costs, totaling 1,964,925 cycles. However, its live `fc.bias` is
dropped by `GemmParser`. Thus exact parsed compute-node coverage does not establish
full inference semantics. External weights are absent, and the initial failed
metadata load was a harness error corrected to match the upstream shape-only
loader. The FSRCNN-named fixture completes at 3,022,049 cycles but contains only
eight convolutions, without activations or upscaling. The eight-head fixture
omits output projection, residuals, FFN and mask. None is presented as a complete
numerically validated LLM inference. See the
[complete-input audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v4/full-models/report.md).

The narrower candidate is now **reducing unnecessary intermediate transfers
without forcing all internal data to share the same fusion/lifetime boundary**.
It requires reproducible full-search wins, common legality constraints and
weight-dominated counterexamples. Generic finer granularity, another e-graph,
or merely supporting large/irregular graphs is not established as a contribution.

## Kernel orchestration literature and the existing device evidence

The [primary-source archive](../../orbit-artifact/results/taskflow/graph-optimization-20261129/orchestration-literature-v1/index.json)
separates paper versions, current code and our actual board revision. Broad
claims that existing systems lack fine-grained tasks, communication, recurrence,
whole models or dynamic serving do not survive this audit.

| Relevant prior work | Already implemented or demonstrated | Remaining boundary to test, not a measured defect here |
| --- | --- | --- |
| MPK / Mirage | Persistent SM tasks, event dependencies, full LLMs/MoE, measured costs, joint grid/start-time/SM CP scheduling, prefetch effects and KV pooling in current code | Schedule-dependent interference could misrank alternatives, but requires actual GPU evidence; the current cost model already handles several context effects |
| Syncopate (formerly AutoOverlap), TileLink, FLUX | Fine-grained compute/communication overlap, partition/chunk choices, dependency signals and multiple backends | Complete dynamic-shape or serving scope varies by system; old hardware-only limitations cannot be attributed to expanded current repositories |
| Tawa; ThunderMLA | Automatic warp specialization and buffering; instruction-driven persistent execution for variable-length attention | These mechanisms do not themselves constitute a new whole-program optimization algorithm |
| Dato / Allo | Streams/layouts, bundle/chain temporal mapping, token-based DMA scheduling and NPU/FPGA lowering | Inspected initial tile lifetimes use coarse function spans; no whole-program performance regret is measured |
| ST-Flow, PACT 2026 | Automatic hardware sharing, global loop permutation/tiling and cross-kernel streaming for affine programs | Converter footprint and FIFO policies are not a general event-level buffer-pool allocator; a physical resource/timing benefit must be demonstrated |
| MLIR-AIR and XDNA FlashAttention case study | Dataflow lowering, complete model paths, fused attention with shorter-lived internal workspace and cascade reductions | The attention mappings are expert-supplied; arbitrary-graph automatic policy discovery is a separate question |
| Agent.xpu / LLM.xpu | Heterogeneous recurrent inference, shared-memory contention handling, request priority/preemption and continuous batching | Paper assumes moderate memory occupancy; capacity/arrival-pattern extensions require a supported, fair serving comparison |

The current MPK solver and cumulative solver were actually executed on a tiny
CPU control instance. Both jointly choose a split producer and dependent schedule
at the 4-microsecond optimum in the supplied synthetic costs. This is positive
counterevidence to a claim that joint partition/schedule optimization is missing.
An isolated two-variable-producer cost-context branch raises `NotImplementedError`,
but no complete real workload failure or performance loss was established. See
[GPU orchestration audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/orchestration-literature-v1/gpu/report.md).

Current Allo `cd452269` initializes global tile intervals to [0,9], then shifts
them with function-level bundle/chain operations. That confirms a coarse initial
abstraction in that path, not absence of all downstream liveness optimizations.
Current ST-Flow's evaluated PACT26 tag and main agree on its inspected memory
proxy: full shape element counts are summed on access-map-incompatible edges.
Its FIFO depth is sometimes the full ratio and sometimes capped at 64. Neither
smaller ideal liveness nor a missing general allocator establishes wasted physical
SRAM or execution time. The latest AIR attention source already recycles score
workspace inside a fused KV-chunk loop while keeping online state live. Thus
“fusion with short internal lifetimes” is direct prior art. See the
[NPU audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/orchestration-literature-v1/npu/report.md)
and [2026 near-neighbor audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/orchestration-literature-v1/npu-2026/report.md).

The previous physical Qwen cohort also rules out an easy launch-count story.
Nine hot samples each use 127 NPU invocations for 127 decode steps, with all
36 layers and 25 vocabulary waves inside each invocation. Submit time is about
0.20% of hot generation; the per-sample sum of already measured host phases is
about 2.56%. Weights are uploaded once at construction, but are subsequently
streamed through the device hierarchy. A long host wait cannot distinguish core
compute, memory stalls, synchronization or firmware, and is not NPU utilization.
No per-core stall/active or DMA/DDR timeline was captured in that cohort.
The [device-evidence audit](../../orbit-artifact/results/taskflow/graph-optimization-20261129/orchestration-literature-v1/qwen-audit/report.md)
recomputes these budgets from original samples and binds the board's AIR
`66a24f98` separately from current upstream `98fffde9`.

The present research candidate must therefore be stated as an **automatic policy
selection problem with validated costs and lifetimes**, not a new execution
vocabulary. SoMa supplies an existing complete workload and a transfer-volume
witness; its active-move patch is a diagnostic, not a paper contribution. A
broader result would need multiple workload regimes, a principled bounded search
or cost correction, and physical validation against strong existing mappings.
Orbit's ability to express the winning choices is deliberately a later check.

## Completed evidence follow-up: repeatability, legal search and local mechanism (v5/v6)

**目前有证据支撑的点是：完整 DenseNet 的自动搜索会选择搬运大量中间数据的分组；让搜索能够减少这些搬运、同时保留内部的小分组和切块方式，预测延迟明显下降。收益不来自少算，也不依赖非法释放内存。但 ResNet50 没有收益，注意力的其他形状还可能变慢。因此，这是一个值得继续研究的自动决策问题，尚不是 Orbit 优于现有系统的结论。**

The [follow-up archive](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v5/index.json)
contains complete native searches, all failed/superseded constraint fixes, strict
checks, independent reviews, source and executable hashes, and the exhaustive
same-state neighborhood probe. The fixed-search experiment is stored under
`constraint-fixed` and keeps its original v6 identity; it must not be pooled with
the separate v4/v5 postsearch-repair campaign. Nothing here modifies Orbit.

![Complete-search evidence and the zero-gain control](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v5/figures/soma-full-search-evidence.png)

### Additional predeclared seeds and a weight-dominated control

The two additional DenseNet seeds were specified before launch. Every native
search below completed its original outer workflow; no timeout checkpoint is
used as a final result. The same explicit end-only repair and native recosting
are applied to both variants. All checked results pass the frozen independent
schedule checker, without unproven checks.

| Native full model | Seed | Original checked cycles | Preserve-FLG checked cycles | Cycle reduction |
| --- | ---: | ---: | ---: | ---: |
| DenseNet, v4 | 849779186 | 1,016,351 | 514,899 | 49.34% |
| DenseNet, v5 | 849779187 | 1,245,155 | 521,661 | 58.10% |
| DenseNet, v5 | 849779188 | 957,355 | 528,423 | 44.80% |
| ResNet50, v5 | 849779186 | 1,624,151 | 1,624,151 | 0.00% |

Every DenseNet result in this table is exactly 4,102 cycles above its own
serialized DMA service bound. The latency differences therefore equal the
transfer-service differences across all three seeds, not just the first one.
ResNet50 has different selected mappings but identical total cycles, ED and
traffic. Both ResNet outputs are already strictly legal and require no end
changes. Their DMA service bound is 1,615,947 cycles, only 8,204 below latency;
25,502,912 static-weight bytes dominate. These three DenseNet seeds provide
repeatability on one configuration, not a cross-workload statistical guarantee.

One execution-management failure is explicitly preserved: the seed188 original
Python coordinator session terminated with exit143, consistent with SIGTERM;
the cause was not established. Its independent native child continued and
completed naturally. Acceptance of this result uses the
original GNUtime exit0/resource record, complete final native JSON and six
complete Stage2 candidates with the original minimum-latency selection, rather
than trusting a recovered receipt. The recovery script and raw evidence remain
in the archive. See the
[repeatability report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v5/repeatability/report.md).

### Common lifetime constraints during search preserve the gain

Postsearch repair alone leaves open whether illegal intermediate schedules
biased search. A separate pair therefore applies the same minimal lifetime
constraint correction to both original and preserve-FLG binaries, then runs
both complete searches afresh with seed849779186. All successful Stage2 entry
Stage1 mappings are independently checked: three original phases and six control
phases. Both raw final schedules pass directly, with zero expired uses, no
unproven checks and zero changes from the optional end-repair diagnostic.

| Complete common-fixed search | Raw cycles | Raw ED | DMA service bound | Internal cut reads | Conservative peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original moves | 1,016,351 | 1.8984974989e15 | 1,012,249 | 7,240,032 | 5,710,336 |
| Preserve-FLG merge | 525,581 | 6.5790843625e14 | 521,479 | 50,176 | 4,542,464 |

This is **48.29% fewer modeled cycles and 65.35% lower ED**, with both peaks below
8,388,608 bytes. Static weights remain 7,894,208 bytes in both. Compute service
increases from 434,141 to 472,859 cycles; DMA service falls by 490,770 cycles,
exactly the total-latency difference. Both schedules still have a 4,102-cycle
residual above their respective transfer bounds. The common-fixed control is
slower than v4's repaired 514,899-cycle control; that better older number must
not be substituted into this experiment.

The correction requires both all-local-consumer lifetime coverage and signed
lower-bound comparison. A first cache-only patch failed the 5,000-round native
fixture: the original `CMAX` compared signed -1 with an unsigned cached ordinal,
so the bound was ignored. The failed patch and the initially incorrect source
review are preserved and marked superseded. The corrected two-part patch passes
that fixture, native Stage3, and the complete-search final/entry checks. Its
scope is the original int-ordinal domain and search from legal initial states;
this does not claim general serialized-Graph API validation. See the
[common-fixed search report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v5/constraint-fixed/report.md).

Both campaigns preserve native hardware, objective, outer policy and per-phase
**budget formulas**, not identical evaluation counts. Stage2 effort depends on
transfer count, and outer fractions depend on the initial mapping peak. Runs
also overlap on the CPU; no compiler wall-time speedup is claimed. The checker
still trusts native tensor geometry and modeled durations. These are complete
native model-graph searches, not numerically or physically validated inference.

### Same-state enumeration explains a local search difference, with limits

To remove annealing trajectories and changed random-number consumption from a
local comparison, the exact same original final Stage1 encoding is replayed
without Stage2, then all 60 LG boundaries are tested with three deterministic
choices each. The baseline is 1,277,084 Stage1 cycles, distinct from the final
1,016,351-cycle Stage2 result. All 180 neighbors are native-feasible and strictly
legal; no lifetime repair is used.

Preserving the internal FLG boundary and both tile counts improves ED and cycles
at all 60 cuts. The original merge also fuses FLGs and deletes one tile-count
entry: deleting the left entry improves 7/60 cuts, deleting the right improves
9/60. At the same cut, preserve is better in ED than both original branches at
52 cuts, ties the better original at three, and is worse at five. With the exact
native branch weights, **conditioned on choosing an LG merge**, the probability
of an improving neighbor is 13.33% originally and 100% for preserve on this state.
This is neither a full annealing acceptance rate nor a search-success probability.

Crucially, the original branches contain a slightly better best-ED one-step
neighbor (2.3420947929e15 versus preserve's 2.3429244036e15). The preserving
move is therefore not universally superior, and its local gains do not alone
explain the complete-search magnitude. This probe establishes a different
density of improving local choices, not that original search cannot reach the
winning region. A related preserving operation already exists in inactive
operator2, and both alternatives use the same original representation. See the
[neighborhood report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/literature-bottlenecks-v5/neighborhood/report.md).

The research point now has complete-workload outcomes, repeated seeds, a
common-constraint control, a transfer-volume witness and a negative workload.
It supports investigating how bounded automatic search chooses intermediate
materialization and internal fusion/lifetime boundaries together. The diagnostic
move is not itself a novel algorithm. Current orchestration literature already
contains many of the underlying execution mechanisms. Orbit expressibility,
algorithm design, additional workload families and physical speedups remain
separate subsequent checks; none is claimed by these artifacts.


## 2026-11-30: STREAM AIE evidence correction and strong native controls

**The SoMa results above do not establish the same bottleneck in STREAM on AIE.**
The earlier STREAM v3/v4 runs used `tpu_like_quad_core.yaml`, ZigZag costs and a
four-core TPU-like model. They were not AIE allocation or board measurements.
The new audit uses official STREAM revision
`51e444e307a4a3c1b2e49dae9c3088741894edd8` and its Strix AIE model. The completed
receipts, original failures, commands, source hashes, generated programs, inputs,
outputs and traces are preserved in
[stream-aie-evidence-v1](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v1/README.md).
The compressed raw archive is independently checked against a per-file SHA256
manifest. Ongoing investigations are excluded from that frozen evidence bundle.

STREAM has an executable AIE/aiex lowering path through mlir-aie/IRON and
[author-reported Strix hardware measurements](https://github.com/KULeuven-MICAS/stream/commit/bc94a5481dbe8053d2bc5024c82ea3af32890c6a).
It already supports within-group streaming, GEMM post-ops, neighbor-memory
handoff, alternative operand holding, and modeled group reconfiguration cost.
That November implementation must not be diagnosed using the older August
calibration trace. Recomputing the committed five-design measurements with
current dispatch terms gives about -0.31% and +0.69% error at the two recorded
shapes; the smaller point is calibration data, not an independent validation.
Neither number establishes a bad mapping choice.

### Independently deployed complete block and stronger existing configuration

Both programs below execute the complete five-operation SwiGLU with sequence256,
embedding512 and hidden2048, including the down projection, in one group. The
first uses the provided separated-core mapping; the second declares STREAM's
existing `post_ops` and uses its native tile/placement search. No upstream kernel
or compiler implementation was changed. Both generated programs compile with the
local mlir-aie1.4.5.dev83 toolchain and run on HX370 Strix Point/XDNA2, eight columns.
This toolchain differs from the author's optional1.4.6 pin; the actual provenance
is recorded. Local execution clocks were not captured, so predicted cycles are
not divided by1.8GHz to claim local model calibration.

| Same complete workload | Native modeled cycles, including dispatch | Board submit/wait | Upload + run + download |
|---|---:|---:|---:|
| Provided separated-core mapping | 2,417,827 | 1.145462ms | 1.806373ms |
| Existing post-op mapping, with down in the same group | 933,341 | 0.646092ms | 1.391925ms |

Board entries are medians of four fresh-process hot medians in alternating
A-B-B-A-A-B-B-A order. Submit/wait decreases43.60%; the complete measured I/O
boundary decreases22.94%. Each process checks three seeds and two input profiles,
twice each:96/96calls check all131,072 output elements successfully. The gate is
finite output, per-element `atol=0.05, rtol=0.05`, and relativeL2<=3% against
staged BF16/FP32 arithmetic on exactly the same BF16 inputs. Native BFP16medium
GEMM and LUT SiLU are approximate; this is not bit-exact or whole-model accuracy.
A prior near-cancellation test failed the relativeL2 gate and remains failed in
the archive; the successful noncancelling profile did not relax the thresholds.
See the [matched board report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v1/physical-postop-report.md).

The split post-op/front-plus-down control also prices and generates both groups:
582,727+310,556 group cycles plus1,006,652 dispatch cycles gives1,899,935. Bare
compute sums would incorrectly prefer that control over the single group. A
second single-group shape, sequence512/embedding512/hidden2048, also generates;
sequence1024/embedding1024/hidden4096 has no feasible candidate in this declared
search. These are CPU model/codegen results, not additional board comparisons or
a claim that all other mappings of the larger shape fail.

**The measured improvement belongs to STREAM's existing feature. It is not an
Orbit result or evidence that STREAM lacks fusion.** A useful new counterexample
must beat an appropriately selected strong configuration, not this weaker demo.

### Hypotheses tested without finding an actionable performance counterexample

- Buffer accounting is conservative: the accepted complete block charges Mul
  49,152bytes where objectFIFO lowering allocates24,576. SiLU charges32,768 versus
  24,576, and down59,392 versus51,200. Larger tiles rejected at80KiB versus63KiB
  usable compute memory were explored with validation-only relaxed capacities.
  Their lower prices are not valid wins: all tested larger alternatives fail
  unchanged FIFO lowering. No faster physically legal mapping excluded solely
  by this accounting has been demonstrated.
- The native candidate search was compared with complete enumeration of its
  own factory in four configurations and three GEMM shapes, totaling48candidate
  evaluations. Every native choice equals the best enumerated cost. All eight
  skipped candidates are model-infeasible when evaluated separately. This is a
  bounded negative control, not a proof of global optimality or heuristic safety.
  See the [pruning report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v1/native-pruning-report.md).
- Current three-core tracing of the stronger SwiGLU observes substantial lock
  waiting, especially on the sampled down core. It does not identify DDR as the
  cause. ACTIVE and LOCK intervals have censored tails, only selected DMA ports
  are observed, and tracing materially changes execution time. No whole-NPU
  utilization percentage, critical-path attribution or traced performance win
  follows. See the [trace report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v1/native-trace-report.md).

The remaining concrete backend boundaries are cross-group persistent placement
(the AIE runtime currently requires group edges to cross off chip) and multiple
computation nodes on one core (the loop lowerer rejects this, except for supported
post-op folding before lowering). The generic analytical representation has
broader capabilities than this backend. These boundaries motivate further
experiments; they do not yet establish avoidable end-to-end cost in a large
workload. **Do not provisionally adopt the earlier SoMa motivation for STREAM/AIE
on the basis of these results.** Orbit expressibility remains a subsequent task.

### 2026-11-30: stronger native recurrence control rejects the initial benefit

A second frozen [evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v2/README.md)
records the completed temporal-sharing, recurrence and down-projection probes.
Its 3,450 raw files were independently read back and SHA256-checked after
archiving. The archive hash is
`6508d9b244643e1bf07fd405e08803f97863aa502f114d5f18b19833e6f2a799`.

The synthetic recurrence is `X[t+1] = SiLU(BF16(GEMM(X[t], W)))`, with BF16
state and tied W, on 32x32 matrices. A manually lowered one-core program
retaining state and weights initially improved the median for long chains over
repeated native one-step calls. That baseline was insufficient. Existing STREAM
APIs generate a legal eight-step group on eight distinct cores, keeping all
seven internal state edges on chip. Eight formal W arguments alias the same
physical buffer, preserving the workload and one host upload; native weight
reads are still counted. This also avoids using a shared-tensor DMA lowering
failure as proof that resident fusion is impossible.

Both variants execute through full ELF with one host invocation and one
configuration. The native group executes four or eight times device-side; only
group boundaries carry intermediate state through DDR. Three fresh processes
per variant and length use A-B-B-A-A-B ordering. All 72 candidate captures are
bitexact to native across all 1,024 output elements, on identical BF16 inputs.
The unchanged mathematical diagnostic passes the near-neutral profile; the
vanishing negative control fails it in both long-chain programs and remains
failed in the archive.

| Steps | Native eight-step group, submit/wait median [range] | Retained one-core program, median [range] |
|---:|---:|---:|
| 32 | 156.836 us [137.757, 180.635] | 149.566 us [143.246, 165.675] |
| 64 | 177.485 us [176.335, 180.825] | 185.375 us [180.015, 467.477] |

The small 32-step difference has overlapping ranges; native is faster at 64
steps. **The initial one-core comparison does not establish a robust advantage
over this stronger existing STREAM configuration.** Neither this synthetic
mechanism test nor the backend's temporal-sharing restriction constitutes a
complete-model performance counterexample. The native and scratch programs use
eight and one cores respectively; possible resource-efficiency benefits were
not measured. See the [matched report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v2/recurrence-strong-native-report.md).

The separate full-SwiGLU investigation found a coupling between completed BF16
output retention and producer FP32 accumulator lifetime. Its proposed memtile
staging program passes structural lowering but has a 16-fold FIFO consumption
mismatch: 32 produced hidden tiles versus 512 consumed by each reader, with
only two buffered tiles and no replay. Independent review confirms it is
invalid; it was never launched. Adding the required retention constraint makes
the native model reject it. No faster legal implementation follows. See the
[diagnostic report](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v2/down-investigation-report.md).

Larger matrices, spatially parallel native mappings and parallel retained-state
programs are separate ongoing experiments and are excluded from this frozen
bundle. The working conclusion remains: do not adopt this as a STREAM/AIE
motivation until a valid larger-workload comparison demonstrates avoidable cost.

### 2026-11-30: spatial, longer-chain and shared-weight controls

The [third frozen bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v3/README.md)
contains 7,191 files, including all new physical captures and the CPU provenance.
Physical manifests were independently checked before archival; every tar member
was read back and checked. Archive SHA256 is
`3c1adc9213847cecbbab55c4e4b815202bf29c4c5dee225d685491a2232c4208`.

For the 64x64 recurrence, both implementations now preserve row parallelism.
The retained program uses four workers with 16 rows each; strong native controls
fuse four/eight layers with the same four workers per layer, occupying 16/32
cores. GEMM, zero, cast and SiLU object files are byte-identical. All corresponding
full outputs are bitexact on the tested inputs. The native eight-layer control
keeps state resident inside each group and binds all formal W arguments to the
same physical W buffer. Both paths configure once per host invocation, without
per-step host launches or per-group reconfiguration.

| Steps | Native eight-layer group: submit/wait median [process range] | Four-core retention: median [range] |
|---:|---:|---:|
| 32 | 172.785 us [143.626, 206.745] | 181.085 us [161.136, 183.525] |
| 64 | 187.825 us [179.506, 223.854] | 176.705 us [166.726, 232.974] |
| 256 | 523.936 us [511.997, 734.450] | 451.248 us [340.241, 696.572] |

Each configuration uses three fresh processes and fixed input profiles. The
retained median is worse at 32 steps; its approximately 5.9% and 13.9% lower
medians at 64/256 steps have overlapping process ranges. This does not establish
a robust ranking, nor prove the true effect is zero. The stable profile remains
nonzero and passes the unchanged mathematical gate. At 256 steps the vanishing
control becomes exactly zero in both paths and the reference; its nominal pass
is not useful positive accuracy evidence. See the
[row-parallel comparison](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v3/row-split-physical-report.md)
and [longer control](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v3/row-amortization-report.md).

The shared-W DMA failure was localized to runtime lowering: a reader's renamed
kernel axes were used to look up the original input stride table, producing
repeated scalar reads. A bounded scratch diagnostic translates equal physical
axes for the tested whole 32x32 layout. It leaves kernels, constraints and
resource guards unchanged; it is not a general layout fix or unchanged upstream.
The resulting shared-W 32-layer group compiles and passes full board numerical
checks. At 64 steps its submit/wait median is 178.996 us versus 173.936 us for
one-core retention, again with overlapping ranges. The 32-step retained campaign
has large outliers; these are preserved rather than used to claim a universal
native speedup. See the [patched physical control](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v3/sharedw-physical-report.md).

**Retrospective timing clarification:** recurrence v1/v2/v3/v4 validation
upload/run/download times include NaN-sentinel uploads to intermediate H buffers
that production execution does not need. Do not interpret those full-boundary
differences as unavoidable native transfer overhead. Primary submit/wait
measurements exclude these uploads, but still include configuration/control and
do not isolate compute, DMA or utilization. Cached MP/H clock metadata does not
measure execution frequency. The earlier complete-SwiGLU single-group comparison
does not use this intermediate-H recurrence protocol.

A strict N128 probe fails before capacity solving because the generated input
transfer candidates contain incompatible inter-core tilings. This is a current
implementation-domain guard, not a capacity lower bound or measured speed loss.
The source review also distinguishes generic full-model catalog support from
actual AIE lowering. These experiments remain finite synthetic mechanism tests,
not full-model inference or Orbit-generated results. No new STREAM/AIE motivation
has been established; the next evidence must address a larger executable workload.

### 2026-11-30: four complete SwiGLU blocks and a steady native baseline

The [fourth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v4/README.md)
extends the actual AIE experiment to four complete SwiGLU blocks, with sequence
256, embedding 512 and hidden 2048. It contains 20 original operations and 12
distinct weight tensors totaling 24 MiB. This is a synthetic stacked network,
not a Transformer or a complete language-model inference workload.

All four native post-op modules are byte-identical. A manually composed runtime
therefore initializes the same image once and calls its unchanged DMA sequence
four times with different weight pointers. Both comparison paths retain the
same intermediate DDR buffers; neither copies intermediate activations through
the CPU. This composition is a strong baseline using existing STREAM-generated
compute, not a claim that its default deployment automatically emits the chain.

The new steady protocol uploads inputs and weights before timing, pins the
runner to an allowed CPU, performs 20 warmup calls, then measures three batches
of 200 back-to-back calls. Reference calculations, file writes, clock queries
and host buffer transfers are outside the timed loop. Each arm has three fresh
processes in alternating order and full output checks at batch boundaries.

| Four-block native execution | Per-process call p50, ms | Median of process p50, ms |
|---|---|---:|
| One host entry, four device-side sequences | 1.357 / 1.371 / 1.375 | 1.371 |
| Four host entries, same initialized image | 1.522 / 1.540 / 1.525 | 1.525 |

The one-entry protocol is approximately 10.1% faster on this measured boundary.
Because both arms perform the same intermediate DDR transfers, this is not
evidence of a benefit from eliminating those transfers. The stronger one-entry
baseline must be used in subsequent dataflow comparisons. A separate single-block
configured-versus-bare comparison gives approximately 0.37 ms for both paths.
The presence of a load-PDI operation in generated code does not establish that
physical configuration repeats every call; same-image caching remains possible.

**Numerical limit:** the twelve chain-versus-cascade captures are bitexact, and
all 24 sampled steady output captures match the native reference. The 3,600 timed
calls are not individually downloaded and checked. Both four-block execution
paths fail the unchanged 3% mathematical relative-error gate: observed relative
L2 spans approximately 6.2–10.3%. Bitexactness to the native implementation is
not mathematical accuracy. No threshold was relaxed, and these results do not
establish acceptable full-model quality.

Removing just the three cross-block boundaries saves at most 1.5 MiB out of
26 MiB of logical traffic for this shape, or 5.77%. This is neither a measured
memory-controller count nor a latency bound. The generic native chooser actually
splits the graph by capacity into four groups; no default whole-graph enumeration
hang was observed. Particular two-block fusion proposals fail, but this does not
prove global mapping infeasibility. Independent emitted-IR and measurement audits
are included in the bundle.

No new STREAM/AIE research motivation follows yet. The next source-supported
case is its official complete causal attention fixture (QK, softmax and PV).
The bundled attention scope review distinguishes available codegen and kernel
bindings from an actual board numerical validation; the latter is not claimed
by this four-block experiment.

### 2026-11-30: official attention and a negative whole-cache experiment

The [fifth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v5/README.md)
contains actual compiled and executed STREAM causal attention at sequence lengths
256 and 1024, head dimension 64. The complete QK–online-softmax–PV core already
keeps score/probability tiles and online state on chip. It does not include QKV
projections, residuals, normalization, GQA or full Transformer inference. Native
causal work-share modeling is also already present.

At S1024, the strongest tested native layout uses eight columns and 24 compute
cores. Its native tile-search winner is byte-identical to the default program.
The original four-column halves alternative is slower and uses fewer resources;
it is not the appropriate baseline for claiming a new data-reuse optimization.

A strict native reuse probe retains every original constraint family and admits
a full K/V cache. Its predicted work cost is 125261 versus 109389 cycles, with
different memory-tile placement. Thus cache representation is already available;
neither those predictions nor their modeled link utilization are physical timing
or utilization measurements.

The physical counterfactual instead preserves the default eight-column placement,
all 24 linked compute ELFs byte-for-byte, all arithmetic and query/key ordering.
It changes K/V transfers to fill one 128 KiB cache each and replay each complete
16-tile sweep twice. Actual lowering passes buffer, DMA descriptor and lock
ownership checks. Each invocation refills both caches; no cross-invocation
preloading is assumed. Programmed DDR payload falls from 768 to 512 KiB, with
Q/output unchanged. This accounting is not a physical bus measurement.

| Matched S1024 profile | Native median process p50 [range], us | Cached median process p50 [range], us |
|---|---:|---:|
| Normal | 259.799 [256.814, 262.529] | 271.174 [263.959, 271.499] |
| Low-logit | 254.594 [254.124, 255.484] | 262.869 [261.964, 263.603] |

Each arm/profile uses three fresh processes, 20 warmups, and three 200-call
batches, with preuploaded inputs and validation outside timing. The cache p50 is
4.38% and 3.25% higher. Throughput is noisy and has a different ordering because
of tails; the raw data does not justify saying every performance metric worsens.
The 48 full batch-boundary captures match; not all 7200 timed calls are downloaded.

Fresh-input validation changes Q, K and V between every adjacent invocation.
All 30 full outputs are bitexact between baseline and cache. Both pass 22/30
unchanged mathematical gates and fail the same eight stress cases. Only profiles
passing both required references across all seeds enter timing. Native output
equivalence must not be described as universal mathematical accuracy.

This whole-cache implementation provides no p50 benefit despite one-third fewer
DDR bytes. Waiting for the whole cache before first consumption is a plausible
loss of overlap, but no measured timeline isolates that cause. This does not
prove all finer-grained caching strategies are useless, or that larger workloads
cannot be DDR-bound. It does reject using this experiment to claim a demonstrated
STREAM/AIE DDR bottleneck or missing reuse abstraction. A larger full-inference
counterexample remains unestablished, and the motivation search remains open.

### 2026-11-30: larger attention and complete QKV-projected MHA

The [sixth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v6/README.md)
preserves the complete raw programs, compilation, failed runs and numerical/timing
captures. Independent review checks 1613 declared file records and recomputes
21600 timing samples and 144 steady captures; separate root integrity checks
cover the subsequent projection/deployment records.

At S2048/D64, the complete native causal attention core executes on eight columns
and 24 compute cores. The baseline, an existing-provider m32 query-tile mapping,
and a diagnostic suppressing wholly future score/probability stream objects all
produce bitexact paired outputs on 30 fresh invocations. Each passes 18/30
unchanged mathematical gates; sharp-logit and common-key-bias failures remain.
Only profiles passing both required references across all seeds enter timing.

| Matched S2048 comparison | Normal median process p50, us | Low-logit median process p50, us |
|---|---:|---:|
| m64 baseline for m32 | 651.7835 | 647.679 |
| Existing-provider m32 | 658.318 | 653.9585 |
| m64 baseline for S/P suppression | 651.864 | 645.984 |
| Causal-future S/P suppression | 650.2135 | 641.9695 |

Each matched campaign has three fresh processes per arm/profile in alternating
ABBAAB order, 20 warmups and three 200-call batches per process. Inputs are
preuploaded; validation is outside timing. Each campaign has 7200 timed calls
and 48 complete sampled captures, all bitexact. Independent recomputation from
raw durations and captured outputs agrees with these summaries.

Finer m32 query tiling doubles K/V broadcasts and is approximately 1% slower.
S/P suppression reduces programmed payload across four selected on-chip links
from 32 to 16.5 MiB while leaving DDR at 2.5 MiB. Its p50 changes are below 1%,
with overlapping process ranges and inconsistent throughput ordering. This is
not a pure communication intervention: it also skips dead zero-fill/early-return
entry calls and changes live QK acquisition order from S-before-K to K-before-S.
A separate compute-only control was compiled and audited, but not board-tested
after the primary result showed no clear benefit. Existing arithmetic providers
already skip wholly future GEMM/softmax work; entry counts are not FLOP counts.

The official S128/d_model512/eight-head MHA includes three QKV projections,
transposed K access, score, full-row softmax and final context. Its original graph
is unscaled and noncausal, and excludes output projection, residual and norm.
Existing native mapping fuses score/softmax/PV, retaining their intermediates on
chip and reducing generated full-network logical shim payload from 4.375 to
2.75 MiB. This is existing STREAM capability, not an Orbit contribution or a
measured bus counter.

The fused complete MHA physically executes through one native host entry: one
QKV image serves three different-weight calls, followed by a fused attention
image. Native configuration/reset and complete device DMA remain inside timing;
there are no intermediate CPU copies. All 30 final outputs and QKV intermediates
were captured. Only low-logit and structured-identity pass, totaling 12/30
mathematical gates. Normal, sharp and biased-input failures remain. The accepted
profiles give median process p50 623.5145 and 623.715 us with eight-core projection
placement, 3600 timed calls and 24 complete sampled captures. This establishes
an executable baseline, not general model accuracy or optimal placement.

Two wider existing 32-core projection placements also actually compile and pass
static ABI/FIFO/compute/address/allocation audits, but both complete-MHA variants
fail on the first physical invocation before capturing an output. They do not
enter mathematical gates or timing; no eight-versus-32-core performance ranking
is available. The six-group MHA decomposition likewise retains bounded execution
failures. Their causes remain unestablished, and neither compiler success nor a
specific execution failure should be generalized to all STREAM/AIE mappings.
The row-major 32-core projection does execute in isolation and as three QKV
calls sharing one configured image, with finite complete outputs and staged
relative L2 approximately 0.96–0.97%. This narrows that failure to the tested
combined multi-image deployment/transition, without identifying its exact cause.
The separately compiled QKV prefix is bitexact to the eight-core captures; its
success does not establish that it completed within the failed combined entry.

Official ResNet18/FSRCNN attempts encounter current unsupported datatype/kernel
paths. Those are executable coverage boundaries, not measured performance
bottlenecks on running models. Complete Transformer inference, useful-core
utilization and an isolated DDR stall fraction remain unestablished. No new
STREAM/AIE research motivation follows from the completed comparisons.

### 2026-11-30: precision correction and causal transfer prefixes

An explicit correction supersedes the frozen v6 complete-MHA summary's
`accurate exp2` label: the full-row softmax provider calls the installed factory
with its default `accurate_exp2=False`. The causal online partial-softmax provider
is a different path and explicitly enables accurate exp2. Source, binding flags
and actual linked softmax-object identity agree with this correction. Original
outputs, mathematical classifications and timing measurements remain unchanged.

The complete original MHA also executes with STREAM's existing high-precision
GEMM option, using the public library entry already exercised by its unit tests.
Native generation changes micro-tile stream layouts from 8x8x8 to 4x8x8 together
with the kernels; external tensor ABI, graph and placement remain unchanged.
The frozen high-precision physical report's phrase `layouts unchanged` is limited
to external storage and must not be read as unchanged micro-tile layouts. The
full-row softmax object remains identical. The original mathematical gate improves
from 12/30 to 18/30 passing cases, but all normal and sharp-logit cases still fail
the elementwise criterion. A relative-L2 pass alone does not override that failure.
No high-precision timing was performed, and its inherited model cost rate is not
calibrated for this precision. This is baseline preparation, not a dataflow win.

A separate causal-attention schedule now shows a bounded physical benefit. For
S2048/D64, each of the four query waves reads only the key prefix required by
any query in that wave: 8, 16, 24 and 32 tiles instead of 32 every time. The
effective sequence length stays 2048; online state and final normalization are
preserved. All 24 core loops, FIFO demands, current scale ownership, native
finite DMA chains and actual compiler resource limits were checked before launch.
All five arithmetic objects are identical to the baseline.

| Matched S2048 profile | Baseline median process p50, us | Prefix median process p50, us | Change |
|---|---:|---:|---:|
| Normal | 648.630 | 612.061 | -5.638% |
| Low-logit | 652.380 | 613.2805 | -5.993% |

Each arm/profile uses three fresh processes in ABBAAB order, 20 warmups and
three 200-call batches. The 7200 raw timed calls and 48 sampled output captures
were independently recomputed/checked; process-p50 ranges separate in both
profiles. Throughput improves 0.883% and 5.996%, respectively, so benefits are
not uniform across metrics. All 30 fresh complete outputs are bitexact to the
baseline, with the same 18 mathematical passes and 12 stress failures.

Programmed logical DDR payload falls from 2.5 to 1.75 MiB; per-core key-loop
iterations fall from 128 to 80 while useful causal QK calls remain 528. This
simultaneously removes future loop, zero-fill, early-return and FIFO/lock work;
the timing improvement cannot be assigned solely to DDR. The checked default
native tile-search winners at S2048 and S4096 are byte-identical to the baselines,
but their limited search domain does not prove global optimality.

This candidate uses legal lower-level native SCF/DMA primitives. Source review
did not find automatic common-query-wave transfer-prefix generation in the
checked path, while existing causal compute pruning, static cache prefixes and
partitioned attention remain genuine STREAM capabilities. The measured result
is a complete single-head attention core, not QKV-projected MHA or full inference.
It is a candidate mechanism to investigate further, not yet a complete-workload
research motivation or evidence of a missing general-purpose IR abstraction.

At S4096/D64 the same prefix schedule reduces logical payload from 9 to 5.5 MiB.
All 30 complete outputs are bitexact to the baseline; both arms pass 24/30
original mathematical gates, retaining all six sharp-logit failures. Shape changes
input RNG offsets, so the different pass count is not an accuracy trend.
Normal process-median p50 changes 2495.7165 to 2315.715 us; low-logit changes
2414.5685 to 2268.606 us. However, both process ranges overlap and show substantial
drift. The 7200 raw samples and 48 captured outputs agree with the report; these
median differences alone do not establish a stable larger-shape improvement.

A bounded same-process alternating-block measurement control compiled but failed
on its first baseline invocation after initialization, before any prefix switch
or output capture. It therefore supplies no paired timing and does not resolve
the drift. The failure does not diagnose a general switching defect or invalidate
the successful standalone executions. The stronger full-workload motivation
remains unestablished.

The [seventh evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v7/README.md)
preserves 3276 source files, raw numerical/timing captures and bounded failures.
All archive members were read back and hash-verified; all 32 bundle files and
3276 source records were rechecked. Archive SHA256:
`28321659def106f6d739ac824933c88d8598349d9ddbead432a475d70f6b6e89`.

### 2026-11-30: full eight-head attention scope and execution diagnosis

The official affine attention builder includes QKV projections, attention and
output projection Wo. Its original graph is noncausal and unscaled. The new
explicitly derived causal variant uses S2048, model width512, eight heads of64,
and actual externally quantized scaled-Q weights. It is a complete attention
block, not a Transformer: residual, normalization and MLP are absent. Static
projection weight packing is an exact setup-only bit permutation; there is no
CPU activation transpose, attention computation or head sum in the complete
execution boundary. Native Wo reduces across both head and feature in FP32
before casting once to BF16. All GEMMs use the existing HIGH provider.

Native generation and actual compilation succeed for QKV, all-head attention,
the prefix variant and Wo. The strict original projection-layout rejection,
120-second censored generation and successful 300-second generation are retained.
No resource guard was relaxed. The native four-BD head iteration supports the
prefix without descriptor expansion. Programmed logical payload falls46→40MiB
for the complete block (attention20→14MiB), but these are address counts, not
measured bus traffic or performance. Arithmetic, loop and FIFO work also change.

The complete baseline's first host invocation fails at XRT wait with no captures.
It has five calls across three image configurations. Prefix and timing were not
launched. There is no complete-block numerical or performance admission.
A bounded diagnostic preserves the exact ten-buffer ABI, native HIGH kernels,
full sequence length and all eight heads:

| Diagnostic | Outcome |
|---|---|
| QKV, one configured image | Two calls complete; full Q/K/V pass both references |
| QKV followed by all-head attention | First call completes and passes; second wait fails |
| Standalone all-head attention, actual captured QKV as setup | Two calls complete and pass |
| Standalone Wo, declared CPU staged context as setup | Two calls complete and pass |

Successful two-call programs are bitexact across repeats. Root independently
checks all available full captures and28output/reference combinations. These
partial and standalone inputs are explicit diagnosis boundaries; they neither
replace complete execution nor provide timing. The evidence does not identify
which stage failed in the original complete call or establish a general inability
to switch images. A repeating composed invocation remains unresolved.

STREAM already supports AIE, causal compute pruning, online state and forms of
static cache-prefix/replay reuse. The earlier single-head candidate tightens
query-wave-specific transfer and loop bounds in the inspected generated path;
it uses existing lower-level primitives. Thus the local improvement establishes
an optimization opportunity, not missing general expressivity or a full-model
bottleneck. The requested stronger STREAM/AIE motivation remains unestablished.

The eighth evidence bundle preserves the source inventory, full-shape references,
actual compilations, full failure, all bounded diagnostic outcomes and root review.
Historical scratch reclamation removed only files reverified against preserved
archives; old original-path checks require restoration or archive verification.

The [eighth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v8/README.md)
contains4441raw source records; all archive members were read back and verified,
and all28bundle files and4441source records independently rechecked. Archive SHA256:
`2589288a8ad9e1a3c9f8e54f39cce485c615ce0502aa10e31892af88c102bbf5`.


### 2026-11-30: complete attention-block execution and measured comparison

The v8 failed deployment was our composition of STREAM-generated groups using
MLIR-AIE. A standard configuration-policy control fixes the tested execution:
retain `--expand-load-pdis`, explicitly set `--reconfig-teardown=false`, and change
nothing in the mathematical graph, inputs or native arithmetic. The baseline's
88 production core ELFs and eight arithmetic objects are byte-identical to the
previous baseline. The prefix retains its corresponding prior worker binaries.
The emitted host commands now contain four alternating loadPDI operations,
instead of the prior single loadPDI/teardown policy. This observation does not
identify a firmware-internal root cause.

The complete S2048/d512/H8/D64 block now runs QKV, all eight causal heads and Wo
in one host invocation with five device calls and three configured images.
There is no host intermediate arithmetic or activation-layout repair. Both arms
complete all 30 numerical cases, passing 24 and retaining six sharp-logit failures.
Every Q/K/V/context/Y array is bitexact between arms in all 30 matched cases.
Root independently recomputes all 62 captured final-Y gates, including the initial
two-call baseline admission, and verifies every paired array and capture hash.

| Complete-block profile | Baseline median process p50, ms | Prefix, ms | Change | Aggregate batch-wall throughput change |
|---|---:|---:|---:|---:|
| Normal | 8.289960 | 7.8634525 | -5.144868% | +5.870216% |
| Low-logit | 8.294981 | 7.812043 | -5.822051% | +5.251593% |

The timing campaign uses six fresh processes per profile in ABBAAB order, three
per arm. Each process performs 20 warmups and three batches of 200 complete calls.
Root verifies all 7200 raw samples and 48 sampled complete Y captures. Each sample
matches the admitted mathematical output exactly. Normal process-p50 ranges are
8.245925–8.316440 ms versus 7.788639–7.9160825 ms; low-logit ranges are
8.008181–8.329957 ms versus 7.793687–7.830101 ms. The ranges separate in both
profiles despite process variation. There are 7502 complete invocations including
62 numerical calls and 240 warmups; captures do not add invocations.

Throughput above divides all 1800 timed calls by all nine batch-wall times for
an arm/profile. The producer's original report uses median-of-three process
throughputs; its additional receipt explicitly reconciles these different
statistics. Mean, p50, p90, p99 and raw tails are preserved rather than collapsed
into one speedup. No passing seed or favorable process was selected afterward.

Inputs and weights are preuploaded; the timed host submit/wait includes all five
device calls, three configuration/reset sequences and device DMA. Input upload,
output download, initialization and mathematical checks are outside timing.
Therefore the boundary is complete preuploaded attention-block invocation,
not whole-application startup, full Transformer inference or pure device compute.
The reduction in programmed logical payload from 46 to 40 MiB excludes
configuration traffic and is not a measured bus counter. Prefix pruning also
removes loop, zero-fill and FIFO work, preventing pure DDR attribution.

This confirms a specific scheduling/transfer opportunity with an overall effect
on a larger complete attention block. It still does not establish a broad
full-model research story or an Orbit-specific abstraction advantage: STREAM's
existing primitives can express the candidate. Wider-model projections can dilute
an attention-local benefit; that is an important next control, not an assumed win.

The parallel source inventories find no new qualified official non-attention or
complete query1 decode counterexample. Existing fusion/replay, GQA, partitioned
attention, stable combine and static-prefix capabilities are acknowledged.
Missing checked AIE provider integrations are coverage limits, not performance
measurements. Installed MLIR-AIE GEMV/decode kernels also prevent attributing those
limits to hardware inability. The broader motivation remains under investigation.

The [ninth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v9/README.md)
contains 1597 raw source records. Every tar member was read back and hash-verified;
all 19 bundle files and 1597 current source records were independently rechecked.
V8 retains the unchanged source/input/reference prerequisites and original failure.
V9 archive SHA256:
`59cba4929494f2c9975288dd9019fe9abcc87ade53cb10901d01c1693768845c`.


### 2026-11-30: wider complete attention block with stronger native search

The full causal attention block is widened from d512/H8 to d2048/H32 while
retaining S2048 and D64, actual QKV, all heads and affine Wo. Public native tile
search evaluates 18 candidates and selects a different QKV mapping with an existing
k512 held level. Both physical arms use this stronger QKV. Attention and Wo are
byte-identical to the initial width-control mapping. All guards remain enforced;
the modeled cost improvement is uncalibrated and is not a measured speedup.

| Complete H32 block | Native median process p50, ms | Prefix, ms | Change | Aggregate batch-wall throughput change |
|---|---:|---:|---:|---:|
| Normal | 48.937936 | 46.9112815 | -4.141275% | +4.242118% |
| Low-logit | 48.864252 | 46.902728 | -4.014231% | +4.127534% |

All 7502 complete invocations finish: 62 numerical calls, 240 warmups and 7200
timed calls. Both arms pass 24/30 original final-Y gates and retain six sharp-logit
failures. All 30 matched Q/K/V/context/Y captures are bitexact. Root independently
decodes every numerical capture, recomputes full final-Y gates, checks all matched
arrays, recomputes all raw timing samples and verifies 48 sampled full-Y outputs.
The timed outputs are sampled after warmup and each batch, not on every call.

Each arm/profile uses three fresh processes in ABBAAB order, 20 warmups and three
200-call batches. Normal process-p50 ranges are 48.9135095–48.948043 ms versus
46.901528–46.937221 ms; low-logit ranges are 48.838222–48.984145 ms versus
46.8861415–46.992867 ms. Both ranges separate. Throughput divides all 1800 calls
by all nine batch-wall times. The measurement includes one host entry, all five
device calls, three configurations/resets and device DMA, with inputs/weights
preuploaded and checking outside timing. Our other solver/compiler/audit work is
suspended during timing. This is not whole-application or pure-device latency.

Programmed logical DMA is 880→856 MiB: the four projection groups contribute
800 MiB, while attention falls 80→56 MiB. The projection schedule reloads each
unique input eight times and each weight sixteen times. Neither count is a bus
counter or bandwidth-bound diagnosis. Prefix pruning also removes future loop,
zero-fill, entry and FIFO work, so the measured improvement cannot be assigned
solely to DDR. Useful-core utilization and synchronized hardware clocks remain
unmeasured.

Relative gains are smaller than the d512/H8 block's 5.14%–5.82%, but survive
heavier projections. Width, actual random inputs/weights, projection mapping,
traffic and measurement time all differ. This is an observed comparison across
two checked workloads, not a universal scaling law or single-variable attribution.

A separate source probe finds that native rows-held candidate generation examines
only the final tiling entry, which is a unit batch dimension in these mappings.
The backend already supports held output accumulators and replay. Two bounded
manual existing-native rows2/rows4 mappings nevertheless return strict first-QKV
allocation INFEASIBLE before code generation. Their complete original models and
logs are retained. No IIS identifies the cause, and no executable better mapping
exists from these trials; candidate omission alone is not demonstrated regret,
capacity failure or missing IR expressivity.

All 15 datasets preserve five input arrays, three complete Y references and four
full staged references. Lossless CAS stores original FP32/FP64 bits and exact
BF16-expanded diagnostics; every real hardware invocation still downloads all
five complete arrays before hashing, byte comparison and any deduplication.
A relocation test verifies relative object resolution with deliberately invalid
absolute acquisition paths. Frozen CAS stores are atomically promoted into the
evidence bundle, with compatibility links retained at their original locations.

The [tenth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v10/README.md)
contains 3198 raw metadata/source records plus 185 complete CAS files. Every tar
member is read back and hash-verified; all 30 top-level bundle files, 185 durable
CAS files and 3198 current source records are independently rechecked. Archive
SHA256: `9c488495618b532079746b8f75d6bfd77c0e5bdb88e91849d21159f308d536fd`.
The metadata tar and both CAS directories together constitute the full evidence.

This establishes a specific automatic causal-transfer/loop scheduling opportunity
on actual STREAM-generated AIE programs at two attention-block widths. Existing
lower-level STREAM primitives can express the candidate. A broader complete-model
dataflow bottleneck and an Orbit-specific abstraction advantage remain open.


### 2026-11-30: complete large SwiGLU controls and native-fusion correction

The official T256/D4096/F14336 five-operation SwiGLU, including its full down
projection, was evaluated with HIGH GEMMs and unchanged native providers. The
original full search priced candidates that subsequently failed FIFO lowering;
its split search was censored before completing the front group. Exact full and
split-front replays reproduced concrete lowering failures, without an executable
final or actual compilation.

Independent review found an important baseline omission: the official mapping
generator does not enable `fused_groups[].post_ops`. The original large trials
retained separate SiLU and Mul compute nodes. Preserving their providers did not
activate the existing optimization. Their failure therefore cannot exclude a
strong native post-op baseline; the frozen originals are retained with an explicit
correction rather than silently relabeled.

The corrected experiment enables native `post_ops: [Silu, Elt_Mul]`. Both preflight
and the actual original folding pass retain all five mathematical operations in
three compute nodes: left GEMM+SiLU, right GEMM+Mul, and full down GEMM. Root checks
all dependencies, full weight shapes and HIGH metadata. Automatic placement's
full search evaluates 16 candidates: eight strict INFEASIBLE allocations and eight
extent rejections. Its split-front seed is also INFEASIBLE. A separate control
retains the original fixed allocations/inter-core tiling and tests full seed/order
and split-front seed/order; all four return strict INFEASIBLE in 10.70 seconds
combined. These are bounded controls, not a globally exhaustive mapping result.

No minimal conflicting constraint set identifies a memory, routing or hardware
cause. No final executable, board measurement or runtime improvement was obtained.
The next feasibility investigation should identify the specific constraint conflict
before further mapping trials. These compilation results do not strengthen the
proposed full-inference dataflow motivation.

The numerical investigation also corrects an earlier generalization: single-block
SwiGLU had passed prior mathematical gates; the all-failed retained captures were
from the four-block chain. HIGH GEMM retains the SiLU LUT. A nine-case full-output
contract is predeclared but unexecuted, including a newly labeled cancellation
stress rather than an alleged replay of the older profile. No large input arrays
were generated in the absence of a deployable native baseline.

The [eleventh evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v11/README.md)
retains 367 files from eight experiment/review directories. Every archive member
was read back and hash-verified, every source rechecked, and 12 top-level bundle
files verified. Root independently rechecked 345 frozen source records and 16
current upstream files against the retained official-pin audit. Archive SHA256:
`db17ce8cf78fee723d9ca56023e12d9d831c1d94be2ac3d6343508a49fc53292`.
The measured attention-prefix evidence remains unchanged; broader full-model
bottlenecks and an Orbit-specific advantage remain unproven.


### 2026-11-30: large SwiGLU native fallback runs on AIE

The previous feasibility result is superseded by an executable native baseline.
Exact original-constraint proofs localize the fixed mapping's receive-DMA conflict
(at least three channels needed where two are available) and the first automatic
placement's occupied DDR input ports. Existing STREAM placement code already
provides a half-column fallback for this situation. Selecting that existing option,
with HIGH GEMMs and explicit native post-ops, generates and actually compiles the
complete original T256/D4096/F14336 five-operation SwiGLU. No upstream constraint
or arithmetic was changed. The two configurations share one row-major BF16
intermediate buffer without host computation or transpose.

Independent static review verifies all 45,097,156,608 MACs, complete reductions,
DDR address coverage, FIFO balance and allocated buffers. The seed mapping has
1353 MiB programmed logical DMA; this is not a measured bus counter or bandwidth
bottleneck diagnosis. Independent numerical review verifies the original actual
input/reference/capture bits and source closure, and independently recomputes all
five operations for the first complete case.

All 20 actual board invocations complete: two initial smoke calls pass, followed
by a separate nine-case, two-repeat campaign. The six normal and six signed-sparse
campaign calls pass both unchanged full-output gates. All six cancellation-stress
calls fail and remain preserved. Repeated I and Y captures are bitwise identical.
Stress has canonical RMS about 3.31e-9 and actual RMS about 1.50e-4, but also differs
from the nonzero staged reference by 33.32%–33.38% relative L2. It cannot be dismissed
solely as a zero-denominator artifact or reclassified as passing. No failed profile
is admitted for timing. This tests a complete FFN module, not trained-model or
complete Transformer inference; diagnostic durations are not a benchmark.

The [twelfth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v12/README.md)
preserves all nine datasets and all actual captures. Its 872 small source files
are archived with complete member readback; 218 large-root files (3,775,169,322 B)
are moved atomically into durable payload storage with complete before/after SHA
verification and compatibility links. Metadata archive SHA256:
`2519f914287729461255f7f6c7b65e2e7b13017808405b0160b4888150ff11bf`.

A separate, later unforced native search completes the front group's public
placement/tile candidates and selects staged K512 plus two held M rows (native
choice 1,8). Its uncalibrated model estimate is 30,856,729 cycles versus the seed's
77,993,272. The 240-second whole-search budget expires in the down group, so it
is not a completed whole-graph search. This SwiGLU does enumerate rows-held
variants; the attention unit-batch omission does not apply. Candidate compilation,
full numerical comparison, remaining down search and measured performance remain
separate outstanding evidence. The search is outside the v12 frozen bundle.

These results strengthen the STREAM baseline and reject treating the earlier
placement failures or seed weight rereads as proof of missing AIE capability.
The broad full-inference dataflow motivation and Orbit advantage remain unproven.


### 2026-11-30: complete native search reduces SwiGLU transfers and passes paired validation

The down search was subsequently completed separately with the selected front
replayed. STREAM's unchanged native search selects front(1,8) and down(0,8), using
K512 staging and two M32 output accumulators. Both candidate domains finish under
the original pruning rules and bounded 20-second objectives; this is not a global
optimality claim. The intermediate front-tuned/down-seed executable is retained
as a static-only control and was not used for the final numerical campaign.

The final single-entry/two-configuration ELF is actually compiled and independently
checked. The full original graph,45,097,156,608 MACs, FP32 reductions, BF16 boundaries,
FIFO/address coverage and buffer bounds remain correct. Its programmed logical
DMA is793MiB versus1353MiB for the first feasible seed, a560MiB reduction. Front
weights are read twice instead of four times; down weights once instead of twice.
Input X is still read56times and intermediate I16times. These are exact generated
address counts, not measured bus counters, unavoidable-traffic proofs or speedups.

All18 final-candidate board calls finish. The same12 normal/routing calls pass and
six cancellation-stress calls fail the unchanged full-output gates. Independent
comparison verifies all36 paired complete I/Y arrays are bitwise identical to the
seed, including failed stress. Together with the initial two smoke calls, evidence
now covers38 actual board invocations:26 pass and12 fail. No failed case is removed.

The [thirteenth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v13/README.md)
retains1069 files from10roots:991 metadata files and78 candidate-payload files.
Every archive member and payload is read back and hash-verified, with the170MB
payload atomically moved and the original path linked to durable storage. It binds
the unchanged v12 inputs, original campaign and ELF without duplicating them.
Archive SHA256: `04f2efb91b6c3a1a483d82f37732baacc81b281c700e8a587a097c06dcc56c67`.
Final manifest SHA256: `da34dc1a102b3deefa747668bb3a2665678becebb130bd493a8100608d62fb7d`.

This is existing STREAM optimization, not an Orbit result. Its uncalibrated HIGH
model predicts a large improvement, but numerical-run durations are diagnostics
and must not be used as a controlled benchmark or to blame the upstream model.
A separate steady comparison is prepared, not yet executed. The original official
MEDIUM default also needs a successful-mapping numerical control before treating
HIGH as the strongest accuracy-admissible STREAM baseline; the previous MEDIUM
trial only tested an infeasible fixed placement. Large-model dataflow dominance,
hardware utilization and a broader research motivation remain unproven.

### 2026-11-30: default-precision native STREAM comparison strengthens the baseline

The successful mappings now have a separate official-default MEDIUM control.
The default library uses BFP16-emulated multiplication with FP32 accumulation;
this is distinct from the earlier HIGH BF16 multiplication. Both MEDIUM arms
use identical arithmetic kernel bindings and the complete original five-operation
T256/D4096/F14336 SwiGLU. Only existing native staging/reuse choices differ.
Independent structural reviews verify all 45,097,156,608 MACs, complete reductions,
FIFO/address coverage, shared intermediate layout and compiled buffer bounds.
The first feasible seed programs 1353 MiB of logical DMA; the selected mapping
programs 793 MiB. These are generated transfer counts, not bus measurements.

A fresh, unforced MEDIUM native search completes both candidate domains in
280.50 seconds and selects front(1,8)/down(0,8). Its final MLIR and kernel bindings
are byte-identical to the qualified selected executable. Thus the selected arm
is a result of STREAM's existing search, not a manually supplied Orbit schedule.
The search retains its original pruning and bounded objectives; completion does
not establish global optimality.

Each MEDIUM arm completes nine fixed numerical cases with two repeats:
12 normal/routing calls pass both original full-output gates and six cancellation
stress calls fail. All 18 paired final Y arrays are bitwise identical between the
arms. Actual intermediate I is not downloaded in these campaigns. The failures
remain preserved and excluded from performance eligibility; there is no claim
of trained-model accuracy or complete Transformer inference.

The two admitted profiles then receive a fixed ABBAAB comparison, with three
fresh processes per arm/profile, 20 warmups and 3x200 timed complete calls per process.
All 12 processes complete: 7200 timed calls and 240 warmups. Independent review
recomputes every raw duration statistic and validates all 48 sampled full outputs
against both unchanged references and the admitted bitwise output. These are
48 numerical samples, not numerical checks of every timed call.

| Profile | Seed median process p50 | Native-selected median process p50 | Reduction |
| --- | ---: | ---: | ---: |
| Small normal | 61.5186365 ms | 23.5345995 ms | 61.7440% |
| Signed sparse routing | 61.4519755 ms | 23.4668755 ms | 61.8127% |

Inputs and weights are uploaded before timing. Each timed call includes the
complete host entry, both native device configurations/executions and resets;
there is no CPU intermediate computation. Setup, reference computation and
output download are excluded. Aggregate throughput, computed from 1800 calls and
all nine batch walls per arm/profile, changes 16.257753 to 42.399953 calls/s and
16.252527 to 42.513709 calls/s, respectively. Process p50 ranges are separated in
this experiment; synchronized clock/thermal observations are unavailable.

This approximately 2.6x improvement belongs to existing STREAM capability. It
rejects using the first feasible seed's weight rereads as evidence of a missing
STREAM/AIE optimization. The optimized mapping still has repeated transfers,
but neither those counts nor this timing comparison establishes that they are
avoidable, dominant or the cause of a remaining full-inference bottleneck.
Pure DDR attribution, hardware utilization and an Orbit advantage remain open.
The independent timing report is preserved at
`/tmp/orbit-stream-swiglu-medium-steady-independent-v1/report.md`, manifest SHA256
`5a0f2822d8092fefad8348ffb12c41939e88e517c800fbf9c85eca348c9269d2`.

The [fourteenth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v14/README.md)
preserves all 15 completed source roots, including both default-precision
qualifications, unforced native search, controlled timing and independent
reviews. All 1053 archived files are read back; 245 payload files are atomically
moved and rehashed, retaining compatibility links. Original v12 inputs and v13
evidence are bound without duplicating arrays. The earlier unexecuted HIGH
timing preparation is retained as provenance. New trace instrumentation work
is separate and has no hardware profiling result in this bundle.
Archive SHA256: `c8588083769ba808e3b292b94833dc0512d1394d335376bc790a0dfdbad69dcb`.
Final manifest SHA256: `b1307c7bb1a37d311b09849f67e74f352d6d99941dcd78cc242e58886ece4963`.

Subsequent profiling preparation, outside v14, preserves the original computation
and adds official event tracing for one front core and one down core. The sole
physical compile fails: down's business flows plus the trace packet require
33 channels across the row-2/row-1 boundary, which provides 32. This is trace
instrumentation contention, not a runtime bottleneck measurement. There is no
traced executable or board call. Trace-only IR lowering identifies a dedicated
trailing host argument of 2 MiB with one 1 MiB slice per configuration; finite
buffer overflow and the lack of a verified full-call event bracket prevent a
utilization claim. The frozen preparation is
`/tmp/orbit-stream-swiglu-medium-trace-prep-v1`, manifest SHA256
`328e8b715f0bd1cb5951692761ce6406f089377ddf712e6000b088e65e3adc1a`.
A front-only diagnostic retaining the full unchanged down computation is a
possible follow-up, but has not been compiled or run and would not profile down.

### 2026-11-30: seven-column control is slower; a separate grid-reuse lowering limit is confirmed

The front-only trace follow-up now compiles using the official API. All eight
arithmetic objects match the uninstrumented executable byte for byte; the complete
down computation remains unchanged. The actual routed ABI adds one dedicated
1 MiB buffer at host argument 6. Two complete board calls on the fixed normal
input pass both original output gates and match the uninstrumented Y exactly.
Both trace buffers are full. Independent decoding also observes one initial
decreasing Start timestamp per capture, while the installed event exporter ignores
Start timestamps. Conservative segment-local decoding supplies no closed ACTIVE
interval. Neither a complete invocation window nor a utilization percentage is
established; the raw traces, decoder sources, compressed events and caveats remain
preserved. A lower-rate event selection is an untested follow-up.

A public fixed seven-column front mapping is then tested against the strongest
native MEDIUM schedule. Its staged/held point is strictly infeasible under the
original constraints; its seed tiling succeeds in allocation, code generation and
full ELF compilation. The candidate uses 28 front cores instead of 16, with the
same 32-core down design and identical arithmetic kernel bindings. Actual staging
uses all eight memory columns, including the column without front compute cores:
two X slices and fourteen weight FIFOs exactly use two read channels per column.
Full MAC/reduction, FIFO, address and physical buffer checks pass.

This candidate programs 1193 MiB of logical DMA versus the strongest schedule's
793 MiB. Its nine-case numerical campaign preserves 12 passing normal/routing
calls and six failing cancellation-stress calls; all 18 paired Y arrays match the
strongest schedule bit for bit. The same fixed two-profile ABBAAB timing protocol
then completes 7200 timed calls, 240 warmups and 48 full-output samples. Independent
review recomputes all raw timing statistics and checks all sampled outputs.

| Profile | Strongest native median process p50 | Seven-column median process p50 | Candidate slowdown |
| --- | ---: | ---: | ---: |
| Small normal | 23.511853 ms | 36.885798 ms | 56.8817% |
| Signed sparse routing | 23.5214245 ms | 36.666671 ms | 55.8863% |

The timing boundary remains the complete two-configuration host entry with
preuploaded inputs and weights. Only the storage reserve changes: all remaining
full captures plus 128 MiB for metadata/runtime cache and 16 MiB temporary space,
declared before timing and checked for every process. No capture or numerical
gate is dropped. Three process p50 ranges per arm are separated in this run.
This is a negative control: an omitted feasible placement and more compute cores
do not establish a useful optimization. Placement, staging and reuse change
together, so the slowdown does not isolate DDR or utilization as its cause.

A separate remaining-reuse investigation identifies a two-row by two-column
held-output grid for down. The proposed schedule retains the same full graph,
cores and arithmetic while reducing logical I reads from 16 to 8, saving 56 MiB
and targeting 737 MiB total. Actual bank-address analysis distinguishes live
buffer occupancy from the highest allocated address: four accumulators can fit
in existing core holes, and paired B staging fits the examined memory-tile slots.
These are feasibility and symbolic-order results, not an executable speedup.

The exact BF16 public-grid mapping passes all six native allocation objectives,
then actually fails code generation at the output-join restriction
`assert len(local_shape) <= 1` in `aie_convert_ofs.py`. An earlier accidental
FLOAT-interface probe is preserved separately and excluded from this conclusion.
Thus this is a demonstrated lowering restriction, not merely an absent search
candidate. Implementing a counterfactual requires a justified multidimensional
lowering with correct packet order, DMA walks and accumulator emission; deleting
the assertion alone is not justified. For generic index `2*m+n`, preserving the
original FIFO order requires emission `[0,2,1,3]`. That implementation and its
hardware validation remain separate work. No full-inference dataflow bottleneck
or Orbit advantage is established by these results.

The [fifteenth evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v15/README.md)
preserves 12 completed roots: 1033 archived files and 196 payload files, with full
archive-member readback, payload hashes and three compatibility links verified.
It includes both failed two-core and successful front-only trace preparations,
actual trace captures/analysis, the seven-column qualification and controlled
negative result, and the exact public grid-reuse rejection. Ongoing manual
pair-lowering implementation is excluded. Archive SHA256:
`322c46ca26957114d955d59f33209420c77cf5bc62faee380f3764b20118beb5`.
Final manifest SHA256: `50d90732a72fdcef72a4625a138988a92168d75aa8e77a5c62eb38f82d80fca9`.


### 2026-11-30: manual STREAM AIE grid-pair lowering executes with identical outputs

The bounded generated-IR counterfactual now compiles as a complete six-BO,
two-configuration executable. The original front and all eight arithmetic
objects are byte-identical to strongest native MEDIUM. Independent full-module
review binds the actual final ELF, source, recipe, physical buffers and DMA
resources; its manifest is `2c0ad3d834f4d119c19b907b7f6050e86e56ca1eecf90be123ca22a03c73c4e0`
at `/tmp/orbit-stream-swiglu-down-grid-pair-full-independent-v1`.

Actual controller session 82408 completes nine cases and eighteen board calls:
twelve normal/routing calls pass both original full-output gates; six cancellation
stress calls retain the baseline failures. All eighteen complete actual Y arrays
are bitwise identical to strongest native MEDIUM in independent comparison.
Lossless gzip captures retain every uint16 output value; no old evidence is
removed. Physical results are in
`/tmp/orbit-stream-swiglu-down-grid-pair-physical-v1`; independent numerical review
is in `/tmp/orbit-stream-swiglu-down-grid-pair-numeric-independent-v1`.
The exact full ELF SHA256 is
`ef8821d50b1cd55cfde11120d142ec06727b3de01d653428cb810e5eb6b8a5ec`.

This supports a concrete, implementable restriction in STREAM's existing AIE
lowering, not a claim that STREAM lacks AIE support. The proposed logical DMA
reduction remains 793 to 737 MiB; eight added input joins and changed task counts
are scheduling confounds. No controlled timing of this candidate is established
here. The workload is a complete large SwiGLU block, not complete model inference.
The broader dataflow motivation and any Orbit advantage remain unproven.

The independent numerical review is now frozen with manifest SHA256
`b8979235899482f497a5c7806a275c46434c7f1d6e9f32c4308be0678357267e`.
Its auditors independently decode all eighteen gzip arrays and recompute both
original full-Y gates; compression does not change numerical admission.


### 2026-11-30: STREAM AIE grid-pair restriction has a measured local cost

The manual grid-pair counterfactual completes the fixed two-profile ABBAAB
comparison against strongest native default MEDIUM. Controller session 5295
exits 0 after twelve fresh processes, 7200 timed complete calls, 240 warmups and
48 full-Y samples. Independent audit rechecks all raw durations, all full output
paths, both original numerical gates, admitted bit patterns and source bindings.

| Profile | Strongest native median process p50 | Manual pair median process p50 | Latency reduction |
| --- | ---: | ---: | ---: |
| Small normal | 23.5498525 ms | 22.1789875 ms | 5.8211193% |
| Signed sparse routing | 23.5246300 ms | 22.0996445 ms | 6.0574194% |

The arithmetic kernels and complete front remain identical. Timing includes both
configurations and device calls in the full-reset host entry; input/weight upload
is excluded. Eight extra input joins and changed task/output scheduling remain
confounds, so the result supports the combined backend extension rather than an
isolated measured DDR effect. The 793-to-737 MiB count is logical programmed DMA.
No utilization or clock/thermal attribution is established.

All 48 actual full output paths are preserved in lossless gzip with process-local
identical-content hardlinks. Independent fault injection proves that the first
mismatching array is saved completely before execution stops; the storage bound
therefore covers thirteen worst-case gzip blobs plus the unchanged 144 MiB of
fixed reserves. No sample, mathematical gate or prior evidence is removed.

This establishes a measurable local limitation in STREAM's working AIE backend.
It does not establish the proposed whole-inference dataflow bottleneck or an Orbit
advantage. The complete large SwiGLU block and synthetic admitted inputs remain
the scope. Raw measurements are in
`/tmp/orbit-stream-swiglu-down-grid-pair-steady-physical-v1`; independent review is
in `/tmp/orbit-stream-swiglu-down-grid-pair-steady-independent-v1`.

The final independent timing-review manifest is
`88576aa852c72f40ef7d3a49924a37ae13b80899fd9527f0a2dd4afe337dbb23`;
both warmup and timed-loop ASTs match the original MEDIUM protocol.


The [sixteenth frozen evidence bundle](../../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v16/README.md)
preserves eleven roots and 959 files, with all archive/payload hashes read back.
Two physical roots are atomically moved with compatibility links; all 48 timing
capture paths and their twelve process-local inodes remain intact. Older evidence
is only hash-bound and is not removed. Archive SHA256:
`81b880898ade7fc8fba23d558e9f7f3c7249a45e1a0c951d79972f57daf626f0`.
Final manifest SHA256:
`a47d9cd58205f17cc35ca8758538185b03128e5651aea2922caf348427a06bc8`.
The current conclusion is a measured 5.8–6.1% local STREAM AIE backend opportunity;
the broader full-inference motivation remains open.


### 2026-11-30: real-checkpoint qualification replaces incompatible module composition

A fresh read-only official remote check still reports commit
`51e444e307a4a3c1b2e49dae9c3088741894edd8` for HEAD and main, matching the tested
STREAM source. Existing S2048/D2048/H32/HIGH attention and T256/D4096/F14336/MEDIUM
FFN evidence cannot be concatenated into a coherent model. The available complete
Q4 Qwen runtime also returns FP32 projections, whereas the tested STREAM provider
exports BF16; a direct substitution would change numerical boundaries.

The original local BF16 Qwen2.5-3B-Instruct checkpoint is instead used to obtain
three real first-layer FFN inputs. Natural text prompts are frozen before execution;
each supplies its first 256 actual tokens without padding. The unchanged original
HF forward executes embedding, normalization, biased QKV, RoPE, GQA16/2 with
head dimension128, output projection, residual and post-attention normalization.
An MLP prehook captures X and continues; its output hook captures Y in the same
forward before a controlled stop. Thus the exact FFN is T256/D2048/F11008, with
original checkpoint weights and no shape padding or amplitude adjustment.

Independent audit re-tokenizes all prompts, reads original safetensors byte ranges,
verifies all 71 producer files, and independently reproduces all canonical-FP32 and
integer-RNE staged-BF16 references bit for bit. Original HF outputs pass both old
full-array gates on all three prompts, with canonical relativeL2 0.00308–0.00317.
HF and staged outputs differ in 4416–5234 of524288 BF16 elements; this difference
is retained, not silently collapsed. The input/reference root is
`/tmp/orbit-stream-qwen-real-layer0-inputs-v1`, manifest
`61cf3746a93b7d55393fd3d9de07af1c0deeea05d4a118c71ee5c69d3f9422fe`.
Independent review is `/tmp/orbit-stream-qwen-real-layer0-independent-v1`, manifest
`66989af7a6bc3db83b5b457f826041ac4a70702310611a8b60bf7a417e19fbda`.

This is actual CPU reference execution on real model data, not NPU admission or
complete36-layer inference. New exact-shape native MEDIUM/HIGH mapping searches
and a separately audited numerical runner are subsequent qualification work.
The native staged helper can select K2752 for11008; legal K256 alternatives must
also be checked before treating a seed mapping as a strong performance baseline.
The broader global-dataflow motivation remains open: local backend fixes alone do
not establish context-dependent cross-operator choices or whole-inference benefit.


### 2026-11-30: exact Qwen mapping and complete original-model reference

The exact T256/D2048/F11008 MEDIUM and HIGH unforced STREAM searches both
reached their predeclared 420-second limits before completing the front mapping
domain. Their child exits are 124, retained as censored searches. These runs do
not establish a strongest native mapping. Each precision subsequently attempted
all six public down mappings (stage K256, held M32/M64/M128, original/swapped
order): four generated code, and both M128 mappings failed the original spatial
extent guard. A replay of the best observed front choice (placement 0, tile 8)
also generated code within each shared 120-second supplement budget. The selected
M64/original down and replayed front compiled into complete six-BO, two-call
full-reset ELF programs for both precisions. Actual provider arguments and
compiled objects distinguish MEDIUM BFP16 from HIGH BF16; equal model cycle
estimates are not a precision or measured-performance equivalence claim.

The unchanged original local BF16 Qwen2.5-3B-Instruct has now also completed all
36 decoder layers for each of the same three frozen 256-token prompts. Actual
hooks record 108 MLP input/output pairs, three final normalizations, three output
heads, and three complete model returns. All full [1,256,151936] logits were
computed and finite; the complete final-token logits are retained losslessly.
Layer0 inputs/outputs match the earlier reference bit for bit. The shared CPU
controller completed with exit 0 in 16.52 seconds; this includes loading and hook
observation and is not a benchmark. Later layers contain much larger activation
outliers than layer0, so layer0 numerical qualification alone cannot admit all
36 layers. Root independently checked all 20 manifest members, the three full
36-layer receipts, complete final-token arrays, and the actual unchanged model
call path.

Reference evidence: `/tmp/orbit-stream-qwen-full-hf-reference-v1`, manifest
`21374e547b7bac45d61070947a6816f1c25b4ef0d718ed8f4110ea27908e9034`.
Native mapping evidence: `/tmp/orbit-stream-qwen3b-ffn-native-v1`.
Compiled programs: `/tmp/orbit-stream-qwen3b-ffn-compile-v1`.
The exact-Qwen NPU numerical qualification and full hybrid execution are still
pending; none of these CPU or compilation results establishes an end-to-end
STREAM bottleneck or an Orbit advantage.


### 2026-11-30: exact real-Qwen FFN passes physical layer0 qualification

The fixed MEDIUM-then-HIGH campaign completed successfully: three original
layer0 inputs per precision, two complete six-BO calls per input, twelve actual
NPU outputs total. All outputs pass both unchanged full canonical-FP32 and exact
staged-BF16 mathematical gates; all six repeated pairs are bitexact. There were
no runtime failures or retries. MEDIUM canonical relative L2 is
0.011936–0.012114, HIGH 0.006116–0.006459, with zero failing elements under the
original all-element tolerance. No submit/wait diagnostic is used as a benchmark.

All twelve complete captures were independently decoded and checked with a
separately authored float64 gate calculation. Root adapted only a producer field
name and completed the actual controller/lease/log/receipt audit after the
original verifier agent could not be resumed due to the agent thread limit.
The original verifier draft is retained. The qualification runner, references,
ELFs, original gates and captured output bytes were not changed.

Physical root `/tmp/orbit-stream-qwen-real-layer0-physical-v1`, manifest
`a5b50f298e36bea5ee33d6cbecaaeac06391e0b873f0fbf140f0177c7daf3ace`.
Independent numerical closure `/tmp/orbit-stream-qwen-real-numeric-independent-v1`,
manifest `466a4834c0d7905bc376ab5af9de2cfb38f91284abfed78b4aaf3dc990e33a62`.
Independent compiled static closure manifest
`b956a1085766228af50854b0cc9b6991394cf1d5f955b12e5759435c6d419255`.
The exact compiled ELFs are admitted for investigating all 36 layers in the
original HF model. This is not an all-layer or complete-model accuracy result,
a strongest-native performance baseline, or a full-inference motivation.


### 2026-11-30: all36-FFN hybrid executes, but numerical qualification fails

Both predeclared precision arms completed all three full original-model forwards
with only the 36 MLP implementations replaced by the admitted STREAM-generated
six-BO FFNs. Attention, normalization, residuals and head remained original HF
CPU operations. All 216 actual NPU calls completed; all 216 full MLP outputs and
six final-token logit arrays were saved losslessly before their mathematical
checks. Both child controllers exited 2 with complete mathematical results,
without infrastructure failures or retries. This is actual complete hybrid
execution, not a fully native STREAM model or a benchmark.

MEDIUM fails the local dual gates at layers1–35 for each input. HIGH fails
16/18/18 local layers. Full-logit relative L2 for urban_water,
historical_navigation, community_garden is respectively
0.102341/0.134571/0.092862 (MEDIUM) and
0.073418/0.135371/0.083727 (HIGH); all six complete 38,895,616-element logit
checks fail the original gate. The final-token argmax is unchanged in all six
cases, which alone cannot establish task-level quality equivalence. In
urban_water layer1, canonical relative L2 is approximately0.1797/0.1736 for
MEDIUM/HIGH, so simply attributing the problem to BFP16 is unsupported.
Independent CPU replay and activation-path attribution have completed; the
results are recorded below. These failures do not establish a data-transfer
performance bottleneck.

Physical MEDIUM manifest:
`95ea8485fbd7ff3c1b6390569040605a165e0b7169de84e1ef16d56208166cf7`;
HIGH manifest:
`9572adc754ca3e3327e18feddd222ed3df2a7073aa969c7e2dd0032e6f32486e`.
The roots are `/tmp/orbit-stream-qwen-hybrid-{medium,high}-physical-v1`, symlinks
to new `/dev/shm` storage. Together the complete physical evidence is about
182MB. It is now preserved in the persistent v17 archive along with the source
programs, references, controllers and independent audits. All older evidence
contents remain intact.


### 2026-11-30: independent full replay identifies a local LUT fidelity issue

The independent CPU-only replay reproduced all 216 actual NPU output hashes,
all propagated MLP input hashes, all original per-layer gates, all six complete
logit gates and all six final-token arrays. All 680 physical-root members were
verified. The original results remain 59 local passes, 157 local failures and
six full-model failures. No failed case was selectively retried or admitted to
performance measurement. Replay manifest:
`145c8883c32c34a1f8badd2675bc0ada00de7acfe0505c1270b2103cf57d9927`.

For HIGH layer1, across the three frozen prompts, actual output relative L2
against true-SiLU staged references is 0.173723/0.178778/0.177890. An explanatory
reference using the exact installed provider's SiLU LUT reduces this to
0.004393/0.004419/0.004307 with zero elementwise violations. Approximately 97.98%
of gate elements are at or below -8, where this LUT zeros the negative tail.
This accounts well for the HIGH layer1 discrepancy, but does not establish the
cause of every later-layer failure. MEDIUM retains 0.04168–0.04384 relative L2
against the LUT reference, with 408–491 elementwise violations. The LUT control
does not replace the original true-function acceptance reference.

Supplemental full-vocabulary distribution diagnostics show differences beyond
per-token constant logit shifts. Next-token NLL changes have both signs across
these three prompts; neither universal language-quality degradation nor task
equivalence follows from these measurements. The original numerical gate stays
unchanged. The complete diagnostic table is in the independently frozen replay
report, included in the v17 archive.

The central attribution boundary is explicit: CPU attention, normalization,
residuals and head, plus per-layer host uploads/downloads, are properties of our
HF hybrid integration. They are not evidence that STREAM requires such host
round trips in a native whole-model schedule. Actual generated AIE FFN and
attention subgraphs establish working AIE support, while this campaign does
not establish native STREAM compilation/execution of the complete 36-layer
model. Existing fusion, reuse and multiple calls in a single image must remain
in the baseline. Therefore the proposed whole-inference dataflow motivation
is still unconfirmed; this numerical result cannot substitute for it.

Persistent evidence: `../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v17`.
All 2,402 archive members (246,921,034 source bytes) were read back and checked
against source SHA256 hashes. Archive SHA256:
`46fa0cfdcb579058132dbc444e954879d675b334f0e78af288acb74b826c69f5`;
manifest SHA256:
`3208a8200cbb68bee3537783a7f8f5603b142b9dc6b67c8a7a654281d7141bc8`.

### 2026-11-30: native AIE external-weight layout counterfactual

The complete five-operation SwiGLU at T=256, D=4096, F=14336 now provides
a concrete data-movement counterexample on physical AIE hardware. The baseline
is the completed native MEDIUM search result (front grid `(1,8)`, down `(0,8)`),
with the previously documented compatibility repairs and full-reset composition.
Both native groups execute on the device; the intermediate stays in their shared
device-accessible buffer. This comparison does not use the HF CPU/NPU hybrid.
The search completed its offered domain; this is not a global-optimality claim.

The intervention only repacks the two static front weights and changes their
16 shim DMA walks. For each original W[4096,14336], the new physical ordering is
`P[c,j,k,n] = W[k,256*j+64*c+n]` for c<4, j<56, k<4096, n<64.
This joins each K512-by-N64 stage into a contiguous 64 KiB span instead of
reading 128-byte row fragments separated by a 28,672-byte row stride. The
arithmetic objects, core/FIFO programs, allocated buffers, logical transfer
volume and entire down transaction remain unchanged. Independent exhaustive
address checks verify the 58,720,256-element permutation. All 18 qualification
outputs across the original nine cases are bitexact to the baseline: all twelve
positive calls still pass and all six cancellation-stress calls still fail the
unchanged mathematical gates.

Lower-rate trace captures avoid the earlier truncation. On front core (0,3),
the window from the first current-iteration matmul marker to the final current
multiply marker has 36.88%/36.66% LOCK_STALL in the baseline, versus 6.36%/1.73%
after packing. Approximately 97.4% of baseline lock cycles occur before the
matmuls whose source acquires both W and X, with large gaps at weight-stage
boundaries. This is sampled-core, source-site attribution, not an exact lock-ID
diagnosis, DDR bandwidth counter, or whole-NPU utilization measurement. Initial
zeroing precedes capture and the final two zero markers belong to the next
service iteration; neither is included in this computation window.

The untraced steady campaign completed 12 fresh processes in baseline/packed/
packed/baseline/baseline/packed order for each of two frozen input profiles.
Each process has ten warmups and three batches of 100 timed complete FFN calls:
3,600 timed calls, 120 warmups and 48 full-output captures in total. Timing
includes the same full-reset entry and both native calls/configurations; input
upload, output download and one-time static packing are outside it. No samples
were removed and no process was retried. Initial summary aggregation gives:

| Input profile | Baseline median of process p50s | Packed median of process p50s | Latency reduction |
| --- | ---: | ---: | ---: |
| small-normal | 23.6184 ms | 18.4750 ms | 21.78% |
| signed-sparse-noncancelling-routing | 23.5081 ms | 18.4855 ms | 21.37% |

All three baseline process p50s are 23.5326–23.6892 ms / 23.4770–23.5406 ms;
packed values are 18.4628–18.4954 ms / 18.4774–18.4984 ms respectively.
Packing copy costs are 35.86–117.07 ms across six fresh processes, with five
between 35.86 and 38.17 ms. Packing plus audit hashing costs 129.20–210.25 ms.
These setup costs are explicitly excluded: the result concerns repeated use of
static weights, not an end-to-end cold invocation speedup. Independent raw
duration and full-capture verification is recorded separately below.

The source boundary is narrower than “STREAM cannot express layouts.” At pinned
upstream revision `51e444e307a4a3c1b2e49dae9c3088741894edd8`, runtime-argument
layout syntax and on-chip layout conversion exist. The inspected AIE input
lowering constructs constant tensors from their original shape, and absent an
explicit layout cast, conversion supplies row-major endpoint strides
(`aie_code_generation.py`, input handling; `convert_stream_to_aie.py`,
`gather_layout` fallback). The actual generated native program does not select
this static external-weight packing. This counterfactual extends that boundary
layout choice; it does not demonstrate that every existing layout facility is
incapable of representing it.

This is evidence for a specific missed external-weight layout optimization in
a large complete FFN. It is not yet evidence of a whole-model speedup, broad
failure across workloads, or an optimization automatically discovered by Orbit.
Real trained weights and additional workload families remain necessary before
using it as the broader whole-inference motivation.

Independent steady audit: PASS. All 3,600 raw durations, batch/process
statistics and throughput values were recomputed; all 48 sampled full outputs
were independently decoded, hashed and checked against both mathematical
references and the admitted baseline bits. This does not check every timed
call's output. All 190 producer files and source bindings were verified. The
three-process ranges above are descriptive, not a broad statistical-significance
claim. The independent report is preserved in the v18 evidence archive.

Persistent evidence: `../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v18`.
All 1,552 members (144,487,906 source bytes) were read back and SHA256 checked.
The archive is 90,993,643 bytes, SHA256
`f6e45e397ee2114ff8b4834b9019a1986780b8e89e36a9df2a470bb397a84eb1`;
manifest SHA256
`4e7b889bd8c20b6dd7bab7b5fc744f6b8bb180fdd060446802d3013fabb8a1b2`.
Independent steady audit manifest SHA256:
`ab64ecb2a4f4e214053639d68b80c941aa69ed4cc3cd6a704f7096d59879eca1`.

### 2026-11-30: real Qwen HIGH is a negative layout-transfer result

The same external-weight permutation was transferred to the original trained
Qwen2.5-3B layer0 FFN at T256/D2048/F11008, using all three previously frozen
natural prompts and HIGH arithmetic. Exactly 16 front shim BDs changed; an
exhaustive 22,544,384-position check, reverse enumeration, unchanged allocated
buffers/down transaction, and eight identical arithmetic objects establish the
static control. All six actual qualification outputs pass the original full
canonical/staged gates and are bitexact to their original HIGH counterparts.
This retains the previous limitation: the exact-Qwen native searches were
censored, so this is the best observed mapping, not a completed-domain optimum.

Independent admission preceded the fixed three-input ABBAAB campaign: 18 fresh
processes, 5,400 timed complete FFN calls, 180 warmups and 72 sampled full-output
captures. Raw durations, all sampled full-output gates and exact baseline bits
were independently rechecked. Nothing was selectively rerun or excluded.

| Real prompt | Original HIGH median process p50 | Packed HIGH median process p50 | Latency reduction |
| --- | ---: | ---: | ---: |
| urban_water | 22.508536 ms | 22.492921 ms | 0.0694% |
| historical_navigation | 22.489941 ms | 22.489517 ms | 0.0019% |
| community_garden | 22.513420 ms | 22.492930 ms | 0.0910% |

All three process ranges overlap. Aggregate batch throughput changes are
+0.3218%, -0.0833% and +0.0309%. This does **not** establish a meaningful speedup.
One-time packing copy costs (69.70–116.69 ms) are retained and excluded from
these steady measurements. The HIGH negative result must accompany the
earlier large synthetic MEDIUM FFN's 21–22% positive result. In particular,
more contiguous static weights are not automatically the dominant opportunity
in every large workload. Compute masking the transfer improvement remains a
hypothesis rather than an independently profiled explanation for this case.

A same-Qwen-shape MEDIUM control was explicitly planned after the preliminary
HIGH qualification timings showed little change, to separate arithmetic from
shape as possible causes of the different result. Both precisions retain the
same original inputs and original reference gates; HIGH is not discarded.
A second candidate changes only Wo storage in the existing stronger-prefix
complete S2048/H32/Dh64 attention block. Its independent static audit checks
all 4,194,304 addresses and all 2,920 resolved Wo transaction calls: only the
64 weight-BD payloads and 63 nonzero arg1 byte-offset patches differ. These
controls require numerical qualification and formal timing before any benefit
claim. They still do not constitute a whole-Transformer dataflow experiment.

HIGH independent timing audit:
`/tmp/orbit-stream-qwen-real-packed-steady-independent-v1`, manifest SHA256
`79c8e1a1ff1b421e7060df905201c8b931f075e77e4e763dd58a4101a0e3b7fb`.

The matched-shape real Qwen **MEDIUM** control subsequently completed the same
three prompts, original six-call qualification and 18-process ABBAAB timing
protocol. All six qualification outputs and 72 sampled timing outputs pass the
original dual gates and remain bitexact to the original MEDIUM implementation.
The independent audit recomputed all 5,400 raw durations and retained every
sample, including the lower baseline and packed process values.

| Real prompt | Original MEDIUM median process p50 | Packed MEDIUM median process p50 | Latency reduction |
| --- | ---: | ---: | ---: |
| urban_water | 9.235100 ms | 7.690708 ms | 16.7231% |
| historical_navigation | 9.164182 ms | 7.738652 ms | 15.5554% |
| community_garden | 9.062309 ms | 7.667584 ms | 15.3904% |

Each profile's three-process baseline and packed ranges are disjoint. Aggregate
batch throughput improvements are 19.9947%, 17.5010% and 17.7538%. The result
supports a real-trained-weight transfer of the layout opportunity in the
default MEDIUM path, while HIGH remains a negative control. It does not prove
that computation alone explains the precision sensitivity; a corresponding
direct trace attribution has not been performed for these Qwen controls.

All nine MEDIUM packing copies (68.29–102.21 ms) and upload times are separately
retained. Packing time is not automatically net added initialization overhead:
the original checkpoint weights are transpose views, and moving their physical
reordering before upload changes the host copy cost as well. Neither setup
diagnostics nor steady timings establish whole-process cold-start performance.
No whole-model MEDIUM accuracy or end-to-end inference benefit is admitted.

MEDIUM independent timing manifest:
`d14b782fde322cab87ee06152a7e30f55d2bf89731742b6da6d3521b1b271295`.
Both 636-file producer inventories were independently verified after freeze;
supplemental review manifest:
`fb38d9927ec638e31fce1509987fc9353044246f6779fb3f697d9e9353e76e5c`.

The complete attention Wo-layout candidate subsequently completed all 30
original qualification calls. An independent audit decoded all 150 captured
Q/K/V/context/Y arrays and checked them against the original stronger-prefix
implementation: every array is bitexact. The original full-output mathematical
gates remain 24 PASS and six sharp-logit FAIL; bitexactness does not repair those
six failures. All 119 frozen numerical-producer files were independently
verified. Numerical audit manifest SHA256:
`82b686795296b8009d57a9e427ddcf168999c598c52ffa74e4dfbcbe30e4e1c6`.

The admitted attention timing protocol uses the two originally passing profiles
(`normal`, `low-logit`), each with the fixed order prefix/packed/packed/prefix/
prefix/packed. The 12 fresh processes retain all 3,600 timed complete calls,
120 warmups and 48 sampled full outputs. Each timed call includes the original
five device calls and three configurations; weight packing, upload and output
capture are outside the timed region and recorded separately. Admission
manifest SHA256:
`ee0f1b6227598eca3417d8d248d57ff615b403ec5f78cba9d022bc9fbcb8d55d`.

All 12 attention timing processes completed without retries or sample removal.
The producer is frozen (143 files, 13,686,447 bytes), manifest SHA256
`0ec69f05848b78c2c1b3efacfdda66ed3ad248524a5354c43b2f62159757290d`.
The independent audit recomputed all 3,600 raw durations, verified all 48 full
sampled outputs against both original reference gates and baseline bits, and
checked the complete frozen producer/source closure:

| Attention input | Original prefix median process p50 | Wo-packed median process p50 | Latency reduction |
| --- | ---: | ---: | ---: |
| normal | 46.874473 ms | 45.515756 ms | 2.8986% |
| low-logit | 46.812119 ms | 45.400700 ms | 3.0151% |

Normal baseline process p50 values are 46.9662845, 46.731287 and 46.8744725 ms;
packed values are 45.460749, 45.515756 and 45.7185025 ms. Low-logit baseline
values are 46.948135, 46.788969 and 46.8121185 ms; packed values are 45.403960,
45.3977735 and 45.400700 ms. These are three-process descriptive ranges.
Aggregate batch throughput increases are 2.7705% and 2.9555%, respectively.
The six one-time Wo packing copies cost 1.570411–1.794625 ms and are excluded
from steady latency; packing plus validation/hash costs 6.509–6.854 ms, with
upload recorded separately. Independent timing audit manifest SHA256:
`cd5a2258d89aaff9e2975eaba720c6f48448d6bb6afc478b93d54fa60c2bc480`.
This is a small whole-attention improvement, not evidence
that Wo layout dominates the block. Synthetic attention weights, HIGH arithmetic
and the existing numerical failures remain explicit limitations.

**Provisional motivation and remaining gap.** STREAM's actual AIE implementation
has a measurable external-weight layout opportunity: the same arithmetic and
logical transfers can run faster when physical storage and DMA addressing are
changed together. Evidence includes a complete large synthetic FFN, a real
trained Qwen layer0 FFN and a complete synthetic attention block, with the
near-zero Qwen HIGH result retained. STREAM already supports AIE, on-chip
layouts and some input packing; the claim is not that these facilities are
absent. These experiments do not establish a generic CPU/NPU round-trip defect,
whole-chip utilization, a universal memory bottleneck, or Orbit's unique ability
to express or discover the improvement. The broader whole-inference motivation
still needs a numerically qualified native full-model baseline and evidence
about data movement across attention, FFN, residual and other graph boundaries.

Persistent incremental evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v19`.
All 2,446 source members (571,224,989 bytes) were verified: 2,380 archive members
and 66 newly captured CAS objects whose bytes exactly match the existing
immutable v10 store. The manifest records those external dependencies; this is
not a standalone archive. Internal duplicates use verified tar hardlinks.
Every archive member was read back and hashed, and all external objects were
rechecked. Archive size 7,705,969 bytes, SHA256
`796200941c904c1b642347d946071aa9d4fccb6b0abd571f9aba8638226a8f37`;
manifest SHA256
`4cfbd4b2f9ed054d25f48e66399d8974bcfc724a16e8ac3e0a9f278245de505a`.
Readable independent reports are `qwen-high-independent-report.md`,
`qwen-medium-independent-report.md` and `attention-independent-report.md`.

### 2026-11-30: joint dynamic intermediate layout experiment

The next experiment addresses the data exchanged by two compute groups, rather
than another static weight permutation. The stronger real-Qwen MEDIUM baseline
already packs gate/up weights. Its front group produces H[256,11008] in DDR and
its down group consumes H without any host computation. Both groups can instead
use the shared physical contract P[a,j,r,n] = H[128a+r,256j+n], with physical
shape [2,43,128,256]. No extra packing pass, CPU conversion or buffer is needed.

The source change affects four producer and 32 consumer H DMA descriptors.
Producer strides change from [1409024,256,11008,1] to
[1409024,32768,256,1]. Consumer strides change from [256,1409024,11008,1] to
[32768,1409024,256,1], and row-block offsets from 352256q to 8192q.
Lengths, iteration counts, operation order and arithmetic remain unchanged.
An independent exhaustive source-walk proof covers all 2,818,048 H positions
and every actual consumer descriptor. The candidate compiles successfully;
ELF SHA256 `3608bc03e7538c4022396a3601d07d17f85ed5c608de584a95d78c57f0fb412e`.

Before device execution, compiled-field/resource and runner review are required.
Qualification will run both arms on the same three frozen real prompts twice,
save the full physical H and Y after completion, and compare candidate H under
the inverse permutation with baseline H. The original full-Y mathematical gates
and bitexact MEDIUM reference remain unchanged. If qualified, the fixed existing
18-process/5,400-call ABBAAB timing protocol will compare packed weights alone
against packed weights plus joint H layout. This does not reduce logical DDR
bytes and has no presumed performance benefit. It remains a complete FFN
experiment, not a numerically qualified full-model inference result.

Both qualification controllers subsequently completed successfully: six calls
on the strong packed-weight baseline and six on the joint-H candidate. Every
full Y passes the original two mathematical gates and is bitexact to the
original MEDIUM output. Root comparison also confirms all six full H pairs are
bitexact after undoing the candidate's physical permutation. The actual compiled
audit checks all eight identical arithmetic objects, unchanged physical buffer
tables and the complete host transaction stream: only four producer H BDs,
32 consumer H BDs and 24 nonzero H offset patches change. Independent numerical
audit and formal timing remain pending at this point. Qualification additionally
captures H after the entire device sequence; an inherited “only Y downloaded”
protocol sentence is corrected by a separately retained provenance clarification.

Independent numerical review confirms all 12 full Y captures against both
original gates and MEDIUM bits, plus all six actual H pairs by independent
128x256 logical-slice comparison. Review manifest SHA256:
`37abdc5fbf623b83762174242ccf26c26deafb6cb5d4e4eb95fe77e7de566054`.
All 18 formally admitted timing processes then completed with no retries or
excluded samples. The producer was frozen with 687 files / 133,939,557 bytes,
manifest SHA256
`b6db167fa636dddcc9f97a9e3e3a2438ee1ca6ed0ee35edd87e98337554e1c95`.

| Real prompt | Packed weights baseline median p50 | Packed weights + joint H median p50 | Median latency reduction |
| --- | ---: | ---: | ---: |
| urban_water | 7.786725 ms | 7.715437 ms | 0.9155% |
| historical_navigation | 7.866933 ms | 7.609919 ms | 3.2670% |
| community_garden | 7.817739 ms | 7.573550 ms | 3.1235% |

The complete baseline/candidate process-p50 sets are respectively:
urban [7.7216365,7.804834,7.786725] / [7.637398,7.857223,7.715437] ms;
historical [7.866933,7.712217,7.880252] / [7.484662,7.609919,7.7224405] ms;
garden [7.9346165,7.817739,7.751356] / [7.246933,7.573550,7.655418] ms.
The first two ranges overlap, and only the garden ranges are disjoint.
Independent audit recomputed all 5,400 raw durations and checked all 72 full
sampled outputs against the original dual gates and MEDIUM bits. All 687 frozen
producer files were read back and verified. Aggregate throughput changes are
+0.9553%, +1.9696% and +3.2738%, respectively. Both arms' 18 static weight
packing copies (69.400794–123.018436 ms) and pack/proof/hash times
(196.061089–283.943095 ms) are retained outside steady timing. Independent audit
manifest SHA256:
`f6f32e4fa7f9d542c6856e07aa0b1b7964e7e2c375a075a45db421ae5abbc832`.

This is a valid device-to-device dynamic layout transformation, but the observed
effect is small and does not establish a robust, large cross-group performance
bottleneck. It does not justify transferring the static-weight layout's 15–17%
gain to intermediate activation layout. No new CPU conversion/setup step was
introduced for H; both arms retain the same pre-run static weight packing.
The broader complete-inference dataflow hypothesis remains unconfirmed.

Persistent evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v20`.
All 772 members (134,428,556 source bytes) are in the archive, using verified
hardlinks for duplicate contents and no external capture objects. Each member
was read back and SHA256 checked. The 30,818,144-byte archive has SHA256
`caa26cc4622426ffe365c0bc37871125081abc76e4f4686f4648a5ca9b9ef43e`;
manifest SHA256
`9a006af6cea280cebda7fb486a9c3548a3722cf92c08484d461df3e544d64d4a`.
The readable audit is `joint-H-independent-report.md`. Unchanged checkpoint,
input, compiler and stronger-baseline dependencies remain bound to earlier
evidence; the dossier is not a standalone model distribution.

### 2026-11-30: SiLU negative-tail fidelity qualification

The next step repairs a numerical prerequisite, not a performance motivation.
The existing HIGH full-Qwen hybrid failed its original mathematical gates;
earlier independent replay attributed most of the layer1 discrepancy to the
installed SiLU LUT's truncated negative tail. The candidate preserves the
original central LUT and adds a 451-entry / 902-byte BF16 table for inputs
from -8 through -97, with signed zero beyond the last nonzero rounded result.
Independent 100-decimal-digit checks verify all table values and all 65,536
input branch domains on the CPU. This is not an exhaustive device test or a
claim that the remaining central LUT is exact.

The candidate compiles through the actual AIE toolchain. Its seven other
arithmetic objects and front/down runtime DMA code match the original HIGH
baseline. The new table causes the official allocator to move some front
buffers; the independently checked allocation fits without overlap. Each of
the eight SiLU cores contains the exact 902-byte table, with 192-byte measured
stack and code below the 16 KiB limit. A first object-registration collision
is retained; the successful candidate uses a distinct object filename with
the original function symbol. The initial generation script alone is not the
final derivation: `object-rename.json` and `final-source-provenance.json` record
the required final source/recipe changes.

The original layer0 controller then completed all three real prompts twice.
All six full outputs pass both unchanged true-SiLU reference gates, with zero
element violations and relative L2 errors between 0.006116 and 0.006686.
Independent re-evaluation also passes. No gate was relaxed and no old-output
bitexact requirement was substituted for mathematical correctness.

Candidate ELF SHA256:
`281b95e9db3c31d8f64545756c01101cb636058b27353fcff6b067bdf4f8e465`.
Static admission SHA256:
`bddd30fce4306d3a6956d67c697bdb4d32eec3300dba555e6309fe8ad25082d8`.
Producer: `/tmp/orbit-stream-qwen-silu-tail-v1`.
The full 36-layer hybrid qualification remains pending. Even if it passes,
its CPU attention/norm/residual/head and host transfers cannot establish a
native STREAM full-inference dataflow bottleneck.

The unchanged full-hybrid controller subsequently completed all three prompts
and all 108 actual NPU FFN calls, retaining every full Y. It exited with a
complete mathematical failure, not an infrastructure error or timeout. The
original local and full-logit gates remain unchanged:

| Prompt | Local failed layers / 36 | Full-logit relative L2 | Full-logit element violations |
| --- | ---: | ---: | ---: |
| urban_water | 9 | 0.02046452794 | 2,765,606 |
| historical_navigation | 15 | 0.02287059249 | 3,539,892 |
| community_garden | 13 | 0.02234241710 | 3,136,117 |

The full-logit gate covers all 256 positions and all 151,936 vocabulary
entries. The previous unmodified HIGH L2 errors were approximately
0.073418 / 0.135371 / 0.083727, so the tail correction materially reduces error,
but all three full-model cases still fail the elementwise condition. Layer1
also retains roughly 0.032 relative local error; the remaining error has not
yet been attributed to the central LUT, matrix arithmetic or another source.
No performance qualification follows from this run.

The producer freezes 417 files / 12,991,427 bytes with manifest SHA256
`07635347486cc59c5faf426313d7db4145d8d0d131f7d83040ab3834504d769f`.
The full-model physical evidence freezes 342 files / 91,255,122 bytes at
`/tmp/orbit-stream-qwen-hybrid-tail-physical-v1`, including copies of the exact
outer controller log/receipt and unchanged runner/controller. Its manifest
SHA256 is `02012b51169d6938b9621898f42adc5959369f7fb422b3afdb4e85c0fdad33e3`.
Independent CPU replay subsequently verifies all 108 full Y captures, all
propagated-input hashes, the original HF baseline's 36-layer hashes, and all
three complete-logit gates. Every recorded failure is reproduced. This audit
passes as evidence verification; the model still fails numerical admission.

On each case's actual layer1 input, the independent staged model of the
tail-patched LUT differs from true SiLU by relative L2
0.031864 / 0.032523 / 0.032837, while actual AIE output differs from that
tail-patched model by 0.004177 / 0.004394 / 0.004134. The latter still has one
element violation in every case. Original HF MLP on those same inputs passes
the true staged gate with zero element violations and relative L2 below
0.000096. Thus the remaining central LUT approximation explains much of the
layer1 discrepancy, but neither all hardware residual error nor all other
layers have been explained. A more accurate central implementation is the
next numerical prerequisite; it is not evidence of a dataflow bottleneck.

Independent replay manifest SHA256:
`af9e7887b5c7ae0fee4a5b6053c9dcff52335fe436e8b78b2cecc37179557e08`.
Persistent evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v21`.
All 820 members / 104,788,431 source bytes are retained in the archive, using
verified hardlinks for exact duplicates and no external capture objects.
Every frozen source inventory was checked, every archive member read back,
and the persistent copies hashed against the verified RAM staging files.
The archive is 91,773,229 bytes with SHA256
`96f4cb29513f89c1a0fa9d1895ad7aac371a1f67fa3c79bea8608d88f6cea768`;
manifest SHA256
`ce12485e620a4962339b78d5c26b412d143297a534f69439768bfe1be2f72f26`.
`full-model-independent-report.md` is the readable audit. Earlier model,
compiler and baseline dependencies remain referenced; this incremental
dossier is not a standalone checkpoint distribution.

### 2026-11-30: full SiLU correction and multiplication rounding hypothesis

A subsequent fidelity control replaces the remaining finite-input SiLU
approximation with a 3,267-entry / 6,534-byte table plus exact integer handling
of small values, half-subnormal ties, positive identity and the negative tail.
The original LUT body remains before the corrective postpass; this is not a
performance-optimized SiLU implementation. NaNs retain the original handling,
positive infinity is preserved, and negative infinity uses limiting signed
zero. Independent 100-digit rounding-interval checks cover every table entry;
the CPU domain review covers all 65,280 finite BF16 encodings. These are CPU
and source checks, not an exhaustive device-domain test.

The actual ELF compiles and passes independent resource review: all eight
SiLU cores contain the exact table, stack is 192 bytes, maximum front code is
5,072 bytes, and all 64 tile allocations fit without overlap. The seven other
arithmetic objects and both runtime DMA programs match original HIGH.
The original layer0 qualification passes all six outputs, with zero element
violations and relative L2 between 0.003749 and 0.003884. Candidate ELF SHA256:
`df1b89f744514bc36bbdf8a810588cd812b52f56232bb70430778f93f7676f16`.

The unchanged full-hybrid controller then completes all 108 NPU calls. All
three final outputs still fail the original complete-logit gate. Local results
improve to 100 PASS / eight FAIL, with every failure retained:

| Prompt | Local failed layers (zero-based) | Full-logit relative L2 | Full-logit element violations |
| --- | --- | ---: | ---: |
| urban_water | 33, 35 | 0.01661305515 | 1,741,695 |
| historical_navigation | 32, 33, 34, 35 | 0.01789763240 | 2,070,619 |
| community_garden | 33, 35 | 0.01747084294 | 2,011,784 |

Independent CPU replay verifies all 108 captured outputs and propagated inputs,
all weight and original HF baseline hashes, and the three full-logit gates.
The new SiLU provider's staged CPU output equals true-SiLU staged output on
each inspected layer1 input. There is therefore a concrete next hypothesis:
the installed multiplication provider declares `setup=conv_even`, while its
kernel converts accumulator products to BF16 without setting rounding, and
the generated STREAM front graph contains no rounding setup. Matrix and cast
kernels explicitly restore their incoming rounding mode. Contradictory default
rounding descriptions in installed source comments are not treated as proof.

For each same-current-input layer1 diagnostic, actual output differs from a
nearest-even product model by relative L2 0.002834 / 0.002849 / 0.002742;
from a toward-zero model by 0.003991 / 0.004052 / 0.004078; and from a
toward-negative-infinity model by only 0.0002529 / 0.0001533 / 0.0001447,
with zero element violations for that last model. This supports a controlled
test that explicitly sets and restores nearest-even rounding in multiplication.
It does not directly measure the hardware rounding register or explain every
remaining layer. The original mathematical gates remain unchanged.

Producer manifest (403 files / 15,726,800 bytes):
`5cdc83c9afd42611f6e6bccfbc3f8d20c12b76eff2cd51f0f52ca67fda33fc65`.
Full physical manifest (342 files / 91,253,900 bytes):
`798799886431249cce43636a7bcf53c117bd59f1a4edea6ee105906d72d53529`.
Independent replay manifest:
`b9843e7ea96d6f5892e07620027c2d262b46ac366594aeb5d2062d90d19c3da4`.
This remains a numerical prerequisite investigation. The hybrid is not native
full-model STREAM, and none of these changes establishes a dataflow bottleneck.

Persistent evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v22`.
All 808 members / 107,535,917 source bytes are retained with verified duplicate
hardlinks and no external capture objects. Frozen inventories, every archive
member, and persistent copies were hash-verified. Archive size 92,316,525 bytes;
SHA256 `3ef0ee45fc4b13b3ae0c1d8a3a973002572bcbddbd15d8290deb3381ec935629`.
Manifest SHA256:
`0d5cb6c462cba2faa0dde511d2afdc4ba718f85f7331c5a5967b859b39defae8`.
The readable audit is `full-model-independent-report.md`; baseline/model/compiler
dependencies remain bound to prior evidence. An inactive task-owned temporary
audit was moved to RAM, preserving its original path as a symlink after all
11,816 file/directory/link records were verified; no persistent evidence was
removed. The candidate's `storage-relocation.json` retains that verification.

### 2026-11-30: explicit multiplication rounding and same-input HF control

The next candidate retains the full finite-input SiLU correction and changes
only the runtime-sized multiplication kernel to save the incoming rounding
mode, set `conv_even`, and restore the saved mode. The generated object shows
`crrnd = 0xc` before BF16 conversions and restoration after them. Seven other
objects match the immediate full-SiLU baseline; both runtime DMA programs are
unchanged. This is a numerical fidelity control, not a dataflow optimization.
The independent resource audit passes, and all six original layer0 numerical
tests pass both original gates. Candidate ELF SHA256:
`3373f8694338eee06284d36143243aec854b7c4a690bdb03b5ff291f25b70b82`.

All 108 actual NPU calls subsequently complete under the unchanged hybrid
controller. Independent CPU replay reproduces all captured outputs, propagated
inputs, original HF baseline hashes, and final-logit gates. The original dual
local gate reports 104 PASS / four FAIL; all 108 pass the true staged BF16 gate.
All three full-logit gates still fail:

| Prompt | Local failed layers (zero-based) | Full-logit relative L2 | Full-logit element violations |
| --- | --- | ---: | ---: |
| urban_water | 33 | 0.01456329992 | 1,456,856 |
| historical_navigation | 33, 35 | 0.01549586249 | 1,842,987 |
| community_garden | 35 | 0.01502259622 | 1,622,298 |

A same-current-input control changes the interpretation of those four local
failures. Original HF BF16 MLP also fails the canonical FP32 elementwise gate
at every one of these locations, while passing the staged BF16 gate. NPU/HF
canonical violation counts are respectively 1/1, 2/1, 1/1, and 2/2. Actual NPU
output passes comparison against same-input HF at all four locations, with
zero element violations and relative L2 between 0.000112 and 0.000253. Thus
these failures alone cannot diagnose a remaining AIE-specific kernel defect.
They reveal a conflict between the canonical local criterion and the original
BF16 implementation on these inputs. No gate is changed or result promoted
to numerical admission. A CPU-only full-model staged-reference control is the
next discriminating check before further arithmetic changes.

Producer manifest (400 files / 13,165,950 bytes):
`1f791634136e062b9eadd97e128eed9f99af75a273d8f05f91acebf1f639b165`.
Physical manifest (342 files / 91,255,349 bytes):
`b3946572e62044059bde3b84efeb9e8e2cd1c8bff65097d3e3a2aa1376ff53c7`.
The hybrid still retains CPU attention/norm/residual/head. Its host transfers,
these arithmetic corrections, and its mathematical failures are not evidence
of a native STREAM whole-inference dataflow bottleneck.

Independent replay manifest (19 files / 234,282 bytes):
`b66ad46bc52979b3ac83701f0bd895ff50829568f83fb4a1e1b6235ca17c1405`.
Persistent evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v23`.
All 801 members / 104,985,866 source bytes are retained with verified duplicate
hardlinks and no external capture objects. Frozen source inventories, every
archive member, and the persistent copies were hash-verified. Archive size
91,902,989 bytes; SHA256
`01a6d7ff89014b5b020a24c65b7a6b4c98c43b45d2836f819d1ce30a059525be`.
Manifest SHA256:
`80ec29f9555f6ec7386427294fd4e7c3fd963ad00e418ea8212fa9691cd27d56`.
`full-model-independent-report.md` is the readable audit; earlier model,
compiler, and baseline dependencies remain required.

### 2026-11-30: CPU staged-reference control closes the current fidelity branch

A CPU-only control replaces all 36 original HF FFNs with the exact frozen
`reference.evaluate(dtype=np.float32, round_ops=True)` function while keeping
original embedding, attention, normalization, residuals, and head. All three
fixed prompts and 108 FFNs complete. Before each control, original HF reproduces
all 36 frozen input/output hashes and final-token logits; all 108 checkpoint
weight hashes match, and each control's layer0 full output is bitexact to the
frozen staged reference. Actual NumPy BLAS threads are one and Torch threads
four. The single numerical pass takes 128.34 seconds, peaks at 7.377 GB RSS,
and does not access the NPU. An earlier missing-`threadpoolctl` infrastructure
failure occurred before model construction; its source and receipts remain
under `attempt1`. No numerical case was selectively retried.

| Prompt | CPU staged local canonical failures | Original full-logit relative L2 | Full-logit element violations |
| --- | --- | ---: | ---: |
| urban_water | 35 | 0.01517151600 | 1,606,172 |
| historical_navigation | none | 0.01487794155 | 1,638,606 |
| community_garden | 30, 33, 35 | 0.01660147144 | 1,923,820 |

All three original full gates fail, even when every FFN returns the exact
staged reference. This does not prove that every possible numerical contract
must fail. It does establish that satisfying this local staged contract alone
is insufficient for the present whole-HF criterion. Together with the same-X
HF controls above, it closes the current branch of changing NPU arithmetic
merely to chase that contract. No gate is relaxed, no old failure is relabeled,
and no whole-model performance admission is issued. This numerical criterion
conflict is not a STREAM dataflow bottleneck.

### 2026-11-30: native joint-QKV reuse hypothesis and rejected first mapping

The next performance hypothesis targets the existing complete causal attention
block (S2048, D2048, H32), with the strongest searched HIGH QKV, causal-prefix
attention, and packed Wo baseline. The original implementation already uses
one host submission and three configurations. Q, K, and V use three calls of
the same configured projection image. Independent enumeration of its actual
BD operations gives, per projection, X 64 MiB, weights 128 MiB, and output
8 MiB of programmed logical DMA payload. Across three projections this is
600 MiB; the complete block is 856 MiB. These are not bus traffic counters.
Existing native broadcasts already share X across eight workers and weights
across four, so there is no missing-multicast claim.

A new single MatMul adds an independent projection axis p=3, with separate
FP32 accumulators and unchanged HIGH32-cubed kernels. If existing native held
output/replay mechanisms can reuse each X tile across all three projections
without increasing weight reloads, X payload could fall from 192 to 64 MiB
and complete-block payload from 856 to 728 MiB. Merely concatenating weights
can leave X payload unchanged; reducing device calls from five to three does
not reduce host submissions or configuration count. Both a concat-only and a
held-X complete-block control would be needed before attributing a speedup.

The first explicit p-held mapping returns strict INFEASIBLE during native
allocation (2.538 seconds). No final IR, FIFO lowering, vendor compilation,
or board execution follows. All guards stay enabled. The backend reports no
single recorded core/memory budget violation, but this does not identify a
routing cause or prove physical impossibility. The full MPS and original logs
are retained for conflict diagnosis. A pre-solver import typo and its original
source are also retained. No performance or motivation claim follows.

The proposed combined output has three contiguous 8 MiB slices, but that shape
alone does not prove Runtime.call can pass subviews. Direct attention input
would require verified native subviews or explicit K/V DMA base offsets plus
a matching 24 MiB BO ABI. Neither is yet implemented or validated. The proposed
comparison remains a complete attention-block experiment, not a whole LLM.
Probe manifest (18 files / 21,365,149 bytes):
`eb8d9f184d3a2673b62d8b048f77145180704907e0ad804999bc11484271660d`.

An independent conflict analysis subsequently loads the unchanged MPS into the
installed SCIP 10 library through its exported C API. Under a 60-second outer
limit it finishes in 32.97 seconds and reports an irreducible infeasible
subsystem of 31 constraints and 132 binary variables. The conflict involves
memory-tile FIFO depth, core descriptor depth, object-length restrictions and
mandatory staging. It is not a simple total-byte-capacity diagnosis. The
preserved subsystem excludes W staging stops L2/L3/L4/L6 via FIFO coefficients
192/192/192/1536 against depth 48, and L5/L7 via object-length constraints.
The remaining W stop L1 consumes all 48 FIFO slots, excluding output stops
L1 through L6; output L7 requires descriptor depth 384 against a limit of 12.
Mandatory output staging then has no feasible stop. This explains rejection
of this exact mapping under the current model. It does not prove that another
mapping, a different lowering, or a wider kernel cannot implement joint QKV.
No performance bottleneck is established by this conflict analysis.

A separate pure-Python binary-bound propagation over the exported 31-row
subsystem also derives the contradiction `staging_block_qkv_2: 0 >= 1` in
four iterations / 108 bound updates. This cross-check does not depend on the
original solver's textual failure explanation. IIS evidence manifest
(12 files / 136,202 bytes):
`b61e3e1300b4598382c235489a526a77ddd26ea3f1457d9ada875147876e431f`.
CPU control manifest (29 files / 892,980 bytes):
`b8a98448c4a7aad67f066804a9ed5165927c7c308595ac99cc534d0a23213057`.
The original CPU control plan is separately frozen and archived (manifest
`affdd81d281f179312c49644736aa63fc7fdaa22671902c3daba227f71a8dfbf`).

Persistent evidence:
`../orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v24`.
All 64 members / 22,406,036 source bytes are retained with verified duplicate
hardlinks and no external capture objects. Frozen inventories, every archive
member, and all persistent copies are hash-verified. Archive size 1,556,693
bytes; SHA256
`3dc7217db18a46762f168bdba8b5b3e6d1ca3953fa8d68c1256a15c9f4bc682c`.
Manifest SHA256:
`837964d6f68726869d406c10bf6f4269b2da01158877169c4296d2facaa00cbe`.
Readable reports are `cpu-staged-full-report.md`, `qkv-native-probe-report.md`,
and `qkv-native-conflict-report.md`. Original checkpoint/compiler and previous
baseline artifacts remain required. The whole-inference dataflow motivation
is still unproven; these controls narrow the next experiment rather than
promote a failed mapping or a numerical criterion mismatch into a bottleneck.

### 2026-11-30: native wide-QKV and concat-only complete-attention executables

A targeted alternative folds the projection axis into the output-channel axis:
W[32,2048,192] and C[1,32,2048,192], with Q/K/V occupying channel slices
0:64 / 64:128 / 128:192 for each head and query. HIGH32x32x96 replaces the
three HIGH32-cubed projection calls. This retains independent FP32 reduction
for each output and one BF16 cast, but changes kernel shape and is not assumed
bitexact. The wider object avoids the particular p3 FIFO-count factor found
in the prior IIS; all original native guards remain enabled. One bounded
allocation/codegen run succeeds in 6.771 seconds. A separate concat-only
control uses the same joint layout with the original HIGH32-cubed kernel;
its single allocation/codegen run also succeeds in 7.546 seconds.

| Projection implementation | X / W / output logical MiB | BD source operations |
| --- | --- | ---: |
| Strong original three separate calls | 192 / 384 / 24 | 384 |
| Joint concat-only, n32 | 192 / 384 / 24 | 320 |
| Joint wider kernel, n96 | 64 / 384 / 24 | 128 |

These numbers come from complete generated address enumeration, including
all repeats, rather than proposed mappings. Every element is covered with
no out-of-bounds access: n96 X is read eight times and each weight sixteen
times, and each combined output is written once. Full IR interpretation checks
all 32 cores, FIFO acquire/release balance, and independent output reductions:
n96 has 4,096 output tiles; concat n32 has 12,288. Each tile executes one zero,
64 k32 accumulation calls, and one BF16 cast. Both perform 25,769,803,776 useful
MACs. The concat control has 320 rather than the initially expected 384 BD
operations because native lowering combines output fragments into descriptor
repeats. The mistaken audit assertion and its log are retained; generated
programs were not modified to satisfy that assertion.

An independently reviewed attention adapter changes its external ABI from
(Q,K,V,context) to (C,context), updating eight Q and four each K/V input BDs.
It preserves the complete non-runtime IR, core kernels, FIFOs, K transpose,
and causal prefix. Complete ordered address comparison checks 25,165,824
element addresses against the old head/query/channel coordinates, with 24 MiB bounds,
alignment, and dimension/stride field limits. The K/V streams use a legal 4D
factorization rather than an oversized dimension field. This is direct device
reading of strided shared storage, with no CPU activation split or copy.

Both variants compose complete H32 causal attention with unchanged packed Wo,
using six BOs, three device calls and three full-reset configurations under
one host entry. Actual vendor compilation succeeds: n96 in 15.278 seconds,
concat n32 in 15.078 seconds. ELF SHA256 values respectively:
`92894e82018c4adc93d5db6b0216d7690b246ceacc8e9e4744e7e41ddfca9ae4` and
`d829ff2686de1961a6faa50202702284c8769a93cabaae54a869d11a5c27c637`.
The complete-block logical payload is 728 MiB for n96 versus 856 MiB for both
strong original and concat-only control. These remain programmed payloads,
not measured DRAM transactions or performance results.

Independent compiled review checks real host ABI, patched address/stride
fields, 112 tile configurations, and 88 core ELF instances across the three
configurations. Core text is at most 11,072 bytes against 16 KiB, actual
linker stack reservations fit, and buffer placements do not overlap. These
88 ELF instances reuse the physical array across configurations and are not
88 simultaneously active cores. The original eight objects and Wo runtime
remain unchanged; n96 adds three objects for its wider GEMM/zero/cast, while
concat uses the original objects. Physical numerical and performance tests
remain prerequisites. This is a complete attention block, not a complete LLM,
and common-input QKV fusion alone is not claimed as an Orbit-specific novelty.


The compiled QKV transactions were subsequently independently decoded in
both arms: all 128 n96 and 320 concat32 buffer descriptors, argument patches
and queue repeats agree with their native source schedules. This confirms the
programmed X/W/C payloads above at the compiled transaction level. It still
does not measure physical DRAM traffic or establish memory-bound execution.
The wider kernel also changes register reuse and instruction scheduling;
even a future gain over concat32 cannot be attributed solely to DDR bytes.

Static evidence is persisted in `stream-aie-evidence-v25` under the same
artifact base. All 1,490 members (31,709,758 source bytes) were inventoried,
archived with exact duplicate hardlinks, read back, and checked again after
copying to persistent storage. Archive SHA256:
`f92085c67f85d9bfe1064bb3f9e8e8c14cf4c84dfcc15ffd11463559ddcf52a1`;
manifest SHA256:
`a32063299d655fdb4987378e8dd25f7d1069f149ba775d31e77365029b687893`.
The bundle contains no numerical or speedup claim.


Attribution correction: `prepare_width.py` explicitly constructs separate
`group_proj_q`, `group_proj_k`, and `group_proj_v` entries and requests HIGH
32-cubed kernels. `search_width.py` enables the public tile search on that
fixed mapping. Thus the original three projections are real native AIE
programs, but their separation is supplied by this experiment. A favorable
joint-QKV measurement alone would not prove that STREAM's automatic graph
search selected an inferior grouping. The generic fusion/search path and
its official examples require separate inspection before attributing this
choice to STREAM itself. No backend inability is established: the native
joint-QKV programs already compile and run.


### 2026-11-30: both native joint-QKV candidates physically preserve full outputs

Both frozen complete-attention ELFs were executed on the board with the
original 15 fixed cases repeated twice, without preliminary smoke tests or
retries. The n96 controller completed in 90.892 s and concat32 in 90.926 s;
these are numerical-campaign wall times, not performance measurements.
All five actual downloaded arrays (Q/K/V/context/Y) match the stronger
Wo-packed baseline bit for bit in all 30 calls per arm. Each 24 MiB physical
QKV output was fully downloaded and reconstructed exactly from the stored
Q/K/V slices, with whole-buffer byte and SHA checks. No CPU intermediate
activation conversion occurs inside the device sequence.

Independent audits decoded all 150 complete arrays per arm, recomputed both
original full-Y gates, checked C reconstruction and actual weight packing,
and verified the frozen producer/runner/controller/capture identities. Both
retain the original 24 passing and six sharp-logit failing calls. This is
paired equivalence with an imperfect baseline, not universal numerical
correctness. Neither changing the tile nor joining QKV improved those six
failures, and their thresholds remain unchanged.

Numerical evidence is persisted in `stream-aie-evidence-v26`: 319 source
members / 791,043,586 bytes. The archive contains 191 members, while 128
actual captured objects reference previously persisted v10 objects only
after complete file-byte equality was verified. Archive SHA256:
`af016c967561d07fec851dd4c5927a8b885672903b7ddba5f0130ed60fc6f2ee`;
manifest SHA256:
`aeffa49611f457ab27643dda2a8db2512b2b7207250133dff9cebfe2ff2b9dc7`.
Readable independent reports and the complete paired audit accompany the
archive. No speedup or automatic STREAM grouping claim follows from these
numerical results.


### 2026-11-30: three-arm complete-attention timing finds only a small gain

The predeclared physical campaign completed all 18 fresh processes, 360
warmups and 10,800 timed complete invocations with no retry or sample
filtering. Each profile uses balanced ABC/BCA/CAB process order, 20 warmups
and three batches of 200 calls per process. All timing is one host sequence
start/wait including device configurations, resets, computation and device
DDR movement. Setup-only input packing/upload and subsequent output
validation are outside the timed interval. Other experimental CPU and NPU
work was paused throughout the campaign. Physical clocks/thermal/power were
not measured or controlled.

| Input profile | Original fixed-map Wo-packed median | Joint n32 median | Joint n96 median | n96 latency reduction vs original |
| --- | ---: | ---: | ---: | ---: |
| normal | 45.426215 ms | 48.815125 ms | 44.4219505 ms | 2.210760% |
| low-logit | 45.411408 ms | 48.886337 ms | 44.3549715 ms | 2.326368% |

Each median pools all 1,800 calls for that arm/profile. The n32 concat-only
control increases latency by 7.460252% / 7.652106%, while n96 improves over
that control by 8.999617% / 9.269186%. The comparison of greatest relevance
is n96 versus the strongest original baseline: only about 2.2--2.3%.
The source-level full-block logical payload reduction is 856 to 728 MiB
(14.95%), but that is not a measured DRAM bandwidth result. The n96 kernel
also changes register reuse and instruction scheduling; traffic alone does
not explain the observed timing. Fewer calls alone is demonstrably
insufficient for this mapping. There are no layer-level traces establishing
where the remaining execution time is spent.

The runner retained all 72 observations of actual full context and Y after
warmup/batches and reports unchanged paired outputs and original gates for
both measured profiles. The original six sharp failures remain in the
separate qualification campaign; sharp inputs were excluded from timing
before outcomes. Independent raw-sample and output-capture replay is recorded
separately after the physical campaign, whose frozen manifest is
`828d032b9c3c934e46c92fc21d126e685011e22826d45dedf9213ce7fd78991c`.

Decision: retain as a small native mapping optimization and an unsuccessful
candidate for a compelling whole-inference bottleneck story. The original
QKV groups were hand-specified, so these timings establish neither a bad
automatic STREAM choice nor an inability of its AIE backend to express the
better mapping. Both native candidates execute successfully. Investigation
must next observe the actual generic mapping/fusion path before attributing
an optimization omission to STREAM. No Orbit-specific representation or
full-model performance advantage is established.


Independent timing replay passed: all 10,800 raw durations and all 144
full captured arrays were checked; original dual gates were recomputed in
float64 for every observation. Both own-admitted and strongest-baseline
outputs are bitexact. All process median ranges are retained; the pooled
numbers above agree with independent computation. Audit manifest:
`11d7f2160accad06faf0bbb9a862604121e40403593b593e3f4a7efc762466e6`.

The original-group attribution audit found the upstream AIE fixture begins
at Q/K/V and includes only scores/softmax/context; it does not prescribe our
full-block projection mapping. With equivalent registered pre-stages, the
native fusion proposer admits all seven operations in a single legal region.
The generic capacity mapper actually splits this graph into seven singleton
groups because its fit heuristic rejects larger regions; observed weight
spill and affine barrier cuts were zero. This CPU-only observation does not
establish executable mappings, selected HIGH kernels, or a performance loss.
It rebuts the stronger claim that STREAM lacks fusion representation. Origin
audit manifest: `72233366493ad4b8fb449fadfcbaa3df53869289703f8988845e8bc20a6479ec`.

Both audits, the complete physical timing, script versions and real
admission are persisted in `stream-aie-evidence-v27` (431 source members,
28,303,571 bytes; four captured objects reference verified exact v10 bytes).
Archive SHA256:
`ec64b7d4bdbaafae396c1613eca97bb09df9ee0058b674cdf0943598dcd85196`;
manifest SHA256:
`4fbf90c67e881810e3dfaa613a9d56d2097c0d4be0bf0f46b3d14ff7c6c07dd7`.
All archive members and persistent copies were verified. This closes the
joint-QKV small-gain investigation; no further small layout/kernel tuning is
justified for the current motivation search. Next evidence must come from
an actually executable automatic mapping, or a different supported workload.


### 2026-11-30: bounded triage after closing the QKV candidate

The public GitHub main revision was rechecked and is still
51e444e307a4a3c1b2e49dae9c3088741894edd8 (2026-11-14, v2.5.0), matching the
inspected local tree. A single real seven-op attention `mapping=None`
`generate_code` attempt generated seven groups but failed in 13.668 seconds:
the generic mapper supplies no kernels, and AIE codegen requires one.
Providing the public HIGH kernel library does not make the generic mapper
select a kernel. No executable or board performance exists for that attempt;
this is a functional gap, not evidence of runtime slowdown. No repair/retry.

A separate 8.05-second complete enumeration on the unchanged official residual
fixture tested whether the first group's chosen shared-input placement harms
the entire two-group graph. It does not: automatic x split on axis1 gives
525,664 modeled cycles, equal to the best explicit choice; replication gives
526,432 and each of four pooled choices 527,456. The illegal axis0 split is
refused. This candidate is rejected for this case, with no hardware changes.

Existing complete parsed-ResNet18 results were reused without rerunning the
155.575-second default analysis: 11 groups, 1,964,925 modeled cycles. The saved
port-accounted off-chip traffic is 14,513,224 bytes, including 11,698,112 bytes
of weights/bias and 2,619,904 bytes of intermediate traffic. The earlier
missing fc.bias and absent external weight values still prevent a faithful
numerical-inference claim. Static memory occupancy is not a live-peak trace.
The next bounded candidate is the existing public on-chip placement of actual
cut tensors, compared against the complete automatic default on the same
hardware; feasibility and benefit are not yet established. This is a DSE
investigation, not a Ryzen AIE measured speedup.

These three small result directories are persisted under
`stream-bottleneck-triage-20261130` in the artifact base. No more QKV layout
variants or audit layers were introduced.


### 2026-11-30: complete large applications, beyond attention fragments

Two complete image-classification applications now exercise the pinned STREAM
51e444e307a4a3c1b2e49dae9c3088741894edd8 frontend and analytical mapping pipeline.
These use the unchanged official TPU-like quad-core hardware, not AIE execution.
FP32 tensor widths are retained; the hardware's abstract MAC throughput must not
be interpreted as measured physical FP32 throughput. Each source model ends in
all 1000 classifier logits. No layer, bias, residual or normalization is removed.

ResNet-50 uses the official pretrained resnet50-11ad3fa6 checkpoint. BatchNorm
is folded into all 53 convolutions with their biases retained, and the classifier
uses MatMul+Add to retain its bias. All 123 ONNX nodes (122 STREAM compute nodes
after Flatten folding) are included. Torch versus ONNX Runtime checks pass for
224, 512 and 1024 inputs, with maximum absolute logit error below 3e-6.

| Complete ResNet-50 input | Mapping | Groups | Modeled cycles | Off-chip port bytes |
| --- | --- | ---: | ---: | ---: |
| 224 x 224 | Native default | 31 | 23,075,274 | 169,907,616 |
| 512 x 512 | Native default | 36 | 81,011,165 | 625,791,296 |
| 1024 x 1024 | Native default | 51 generated | Infeasible at MaxPool | No whole-model result |
| 1024 x 1024 | Same mapping, one MaxPool loop reordered | 51 | 457,570,181 | 3,629,596,992 |

All three successful runs cover all 122 compute nodes, every group solves
OPTIMAL, and no node uses an ideal-cost fallback. At 512, intermediate tensors
account for 520,486,912 bytes (83.17%), versus 67,179,616 bytes (39.54%) at 224;
weights plus biases remain 102,121,888 port bytes. The unchanged hardware has one
64-bit/cycle shared read/write DRAM port. Its traffic-only lower bound accounts
for 92.04%, 96.56% and 99.15% of total modeled cycles in the three successful
runs. This establishes a memory-traffic bottleneck *within this hardware model*;
it does not establish how much traffic is avoidable or any CPU/NPU transfer time.

The 1024 default failure is specifically group 2, a single MaxPool on core 4.
The input is [1,64,512,512], output [1,64,256,256], and SRAM capacity is 131,072
bytes. Its default inner-to-outer tile-loop order is fx, k, oy, ox, with tile
sizes 1,8,8,8. Native allocation requires 18,496 bytes of input buffers plus
135,872 bytes of retained halo and 4,096 bytes of output buffers: 158,464 bytes.
Moving only k outermost (fx,oy,ox,k), with identical tile sizes, reduces the halo
to 16,032 bytes and total minimum footprint to 38,624 bytes. This public mapping
change allows the entire 1024 application to finish. Independent comparison
confirms all 122 layer mappings and other 50 group tilings are unchanged; group
names alone are made unique to combine the generated mappings into one file.
The control skips automatic grouping, so compiler wall time is not a comparable
speedup. Default has no full cost, so no full-application inference speedup can
be calculated against it. STREAM already represents loop order and halo reuse;
this is a concrete automatic-mapping failure, not a missing representation.

A subsequent consistency check narrows that conclusion further. CapacityTiler
estimates 24,288 bytes for the original pooling mapping, whereas allocation
requires 158,464 bytes. The tiler uses an input window [1,8,17,15] with an fx
tile of 1; native lowering retains MaxPool.window_extents=(3,3), yielding
[1,8,17,17] and the additional ox halo. The pooling cost also counts 113,246,208
operations versus 37,748,736 for the original whole pooling operation, a factor
of three matching the split fx dimension. This is an unresolved internal tiling
and window-consistency defect. The reordered full run is a terminal native
analytical result, not a numerically validated STREAM implementation; its
absolute cycles cannot be presented as validated target execution cost. It
therefore cannot establish a research performance advantage over STREAM.
At 1024, the native traffic breakdown is 3,514,826,752 intermediate bytes
(96.84%), 102,121,888 weight/bias bytes, 12,644,352 input bytes and 4,000 output
bytes; that breakdown inherits the same model-validity qualification.

A separate 512 control applying only the earlier _fits(False) -> _fits(True)
fallback generates 31 groups but fails in its first fused Conv+Relu+MaxPool
group: pooling needs at least 192.5 KiB versus 128 KiB available. Thus that small
attention fix does not by itself yield a valid stronger ResNet baseline. No
speedup is claimed from this unsuccessful control.

The second complete application is MLP-Mixer-B/16: all 12 blocks, patch embedding,
normalizations, GELUs, residuals, token pooling and classifier. At 512 resolution
it has 1024 tokens, 67,521,256 deterministic random parameters, 65.83 GMAC and
373 STREAM compute nodes. This is a resolution extension of the architecture,
not pretrained-accuracy evaluation. Explicit LayerNorm arithmetic preserves
centering, variance normalization and epsilon. Independent Torch/ORT checks of
all 1000 logits pass at both 224 and 512; the 512 maximum absolute error is
7.15e-7. Native mapping times out at 300 seconds before producing groups.
A separate 30-second grouping profile identifies global affine unit-response
construction as a CPU hotspot. An experiment-only sparse-unit-response helper
passes 174 exact equivalence checks, including real workload maps, but the
complete application still times out at 300 seconds after applying that helper.
A second profile shows dense NumPy-to-SymPy conversion as a subsequent hotspot.
Neither run supplies inference cycles or traffic. This compilation diagnostic
is closed for now rather than becoming an open-ended backend-repair effort.

A complete four-layer BERT classifier support probe is also closed: its original
ONNX passes checking and its CPU reference executes, but native parsing rejects
INT64 token IDs, with further embedding-Gather and operator coverage gaps.
Unsupported full models are not runtime bottleneck evidence.

The pinned AIE backend is real, but its shipped paths cover GEMM, SwiGLU FFN and
attention cores supplied with Q/K/V. Its kernel registry and integration tests
do not provide the Conv, pooling, residual Add, LayerNorm and GELU coverage
needed for these complete classifiers. Thus none of the new whole-model results
is an AIE measurement or evidence that Orbit outperforms STREAM on a board.
The broader research motivation remains open; the next comparison must establish
avoidable traffic against a feasible baseline before attributing an advantage
to Orbit's representation or search.

Raw scripts, logs, mappings, allocations, traffic, correctness checks and affine
validation are archived in the existing triage artifact directory as
large-complete-applications-v1.tar.gz. Large weights/ONNX files stay in the
RAM-backed experiment directories; the archive includes generation scripts,
checkpoint URL and model checksums, not the large model payloads.


### 2026-11-30: a pooling-consistent complete baseline and Wo reuse control

The next complete ResNet-50/1024 control avoids the known MaxPool reduction
splitting defect using only public mapping. Relative to the previous 51-group
channel-outer mapping, group 2 retains the complete fx=3 window instead of
splitting fx into three iterations. Channel/spatial tiles and the other 50
groups are unchanged. CapacityTiler and allocation now agree on the input
window [1,8,17,17] and 38,432-byte footprint. Native pooling work is exactly
8192 iterations * 4608 operations = 37,748,736, matching the original operator.
Independent normal and all-negative NumPy checks cover 280 complete-window
outputs against sliding-window reference values. The full ONNX's 54 Conv/MatMul
nodes account for 85,414,854,656 MACs, matching the new aggregate native count.

The single complete run finishes in 107.18 seconds: all 51 groups OPTIMAL,
122 distinct compute nodes, no ideal-cost fallback. Native estimates are
440,776,392 cycles and 3,495,379,264 off-chip port bytes, including
3,380,609,024 intermediate bytes, 102,121,888 weight/bias bytes, 12,644,352 input
bytes and 4,000 output bytes. The other 50 groups' cycles equal the prior
control exactly. This is an analytical baseline avoiding the identified defect,
not a measured optimization over the previous invalid pooling cost, and still
not an AIE implementation. Evidence is in
/tmp/orbit-resnet50-1024-unsplit-pool-v1.

A separate AIE experiment closes a genuine gap in earlier tests. The previous
held-query rows2/rows4 runs failed at QKV group 0; they never tested the output
projection Wo independently. Wo-only heldM2 now passes unchanged native strict
allocation and code generation in 30.76 seconds, with the original HIGH kernel
bindings. It retains two query-row output tiles across the complete head/e
reduction. Native Wo estimate falls from 26,705,211 to 20,142,651 cycles. Actual
logical Wo DMA falls from 200 to 136 MiB (weights 128 to 64 MiB; context and Y
unchanged). This is supported by actual emitted descriptors, not only a tensor
size calculation.

The candidate is composed with the strongest previously measured joint-wide96
QKV and causal-prefix attention, preserving existing packed Wo storage. Its
native ABI changes to [Wo,context,y], explicitly rebound in the complete six-BO,
three-configuration host entry. Vendor compilation succeeds; all eleven actual
arithmetic objects equal the strong baseline byte for byte. Normal and structured
causal-boundary inputs each execute twice. All full Q/K/V/context/Y arrays are
bitwise identical to the baseline and every original full-Y mathematical gate
passes. No reduction ordering or precision change is admitted.

Despite reducing the full block's programmed DMA from 728 to 664 MiB, heldM2
is slower. The normal-profile ABBAAB campaign completes six fresh processes,
20 warmups plus three 200-call batches per process, with no retries or removed
samples. Baseline process p50s are 44.396647, 44.4389805 and 44.397073 ms;
heldM2 values are 45.5044595, 45.4569865 and 45.4803215 ms. Median process p50
therefore rises 44.397073 -> 45.4803215 ms (+2.44%); aggregate throughput falls
2.46%. All 3600 raw durations and 24 full context/Y sampling points are retained
and checked. Timing includes the entire three-configuration host entry with
preuploaded inputs/weights; packing, uploads and validation downloads are outside.

This is a numerically qualified full attention-block negative result, not a full
Transformer/model measurement. Less logical traffic and the native cost estimate
do not establish faster physical execution. The existing native estimates also
predate the explicit external-weight packing intervention, so the observed
ranking reversal alone does not isolate whether reuse, physical layout or their
interaction causes the discrepancy. The separate bounded 2x2 layout/reuse
control now completes all 16 processes in Williams order ABDC / BCAD / CDBA /
DACB. Each process uses 20 warmups and three 40-call batches. These 1920 raw
measurements remain separate from the previous 600-call-per-process protocol.
A/B use logical Wo DDR; C/D preserve packed Wo DDR. A/C hold one query tile;
B/D hold two. Only the two new logical-layout complete ELFs are compiled;
all eleven arithmetic objects remain identical. Their initial complete-array
qualification passes against the strong baseline with unchanged gates.

| Wo layout | One held query tile (ms) | Two held query tiles (ms) | Reuse effect |
| --- | ---: | ---: | ---: |
| Logical | 45.788411 | 45.3621665 | -0.93% latency |
| Packed | 44.4347895 | 45.48456625 | +2.36% latency |

Values are medians of four process p50s per arm. The additive interaction is
1.47602125 ms; the ratio interaction is +3.3244%. All 16 processes exit zero,
with all 64 complete context/Y sampling checkpoints passing the original
checks. There are no retries or removed samples. Reuse modestly helps under
the logical layout but hurts under the packed layout, while the original
packed single-tile arm remains fastest. This demonstrates layout-dependent
reuse benefit in this attention block. It does not identify the physical
stall mechanism, establish full-model benefit, or show an Orbit advantage.
The native prediction is for Wo alone, whereas these timings include the
complete attention block; their percentages cannot be compared as an equal-
scope quantitative prediction error.
Raw evidence: /tmp/orbit-stream-wo-heldm2-native-v1.

The new ResNet control and both Wo timing protocols are persisted in the
existing triage artifact directory as complete-resnet-and-wo-layout-control-v1.tar.gz
(580 files; SHA-256 00816a0f4b5325c7c631824afbc0662f8b500b76ab357336a3a626ca6e409ff2).
Every archived member was read back and matched to its source. The archive
contains scripts, raw timing arrays, results, logs, mappings and MLIR; large
captured-output payloads and compiled binaries remain in the experiment roots.


### 2026-11-30: complete ResNet-50 boundary-traffic control

The next control addresses a complete application, using the pooling-consistent
51-group ResNet-50/1024 baseline above. Only seven singleton residual Add ->
ReLU pairs are fused: three in layer1 and four in layer2. Each pair uses the
original SIMD core and a common C1/H64/W32 public mapping tile; the model,
hardware, weights, math, MaxPool mapping and other 37 groups are unchanged.
No upstream patch, capacity relaxation or cost fallback is used.

The one complete native evaluation finishes in 107.29 seconds, with all 44
groups OPTIMAL and all 122 distinct compute operators covered. Model cycles
fall from 440,776,392 to 356,885,832 (-19.0325%); modeled off-chip traffic falls
from 3,495,379,264 to 2,824,290,624 bytes, exactly 640 MiB less (-19.1993%).
The saving is three 128-MiB and four 64-MiB intermediate write/read pairs.
All 37 untouched groups retain exactly their original cycles. Original and
new MAC totals both equal 85,414,854,656. Solved SIMD occupancy for each fused
pair is 65,536 bytes versus a 131,072-byte limit.

The native evaluation succeeded and complete allocations/traffic were saved;
a subsequent harness integer/string group-key mismatch initially caused shell
exit 1. The raw failure is retained as postprocess-key-error.json. Aggregation
was recovered offline from those saved results, without rerunning the solve.
This distinction is necessary when interpreting the original exit-code.txt.

This establishes avoidable boundary traffic in a whole-model analytical run,
not board latency or an Orbit advantage. STREAM already represents the winning
fusion. The native feasibility probe confirms the same known fallback omission: for
the first layer1 Add/ReLU pair and identical seed, _fits(scale_tiles=False)
returns False/None, whereas _fits(scale_tiles=True) returns True and the native
C64/H64/W1 tile (4096 iterations). Thus this is avoidable traffic caused by the
default fusion heuristic, not missing representation. Raw evidence:
/tmp/orbit-resnet50-1024-add-relu-fused-v1; independent native probe:
/tmp/orbit-resnet50-readonly-flow-v1/fits-pair.json. All 68 non-MAC operator
counts also match the original complete model and the baseline individually.

The complete-attention AIE source audit also puts the pure boundary opportunity
in perspective. The strongest existing 728-MiB programmed-DMA implementation
uses a 24-MiB QKV BO and an 8-MiB context BO. QKV writes/reads are 24/48 MiB;
context writes/reads are 8/64 MiB. Removing every actual intermediate access
would therefore remove at most 144 MiB (19.78%), requiring a still-unproven
feasible schedule. Only 64 MiB (8.79%) is one write plus one read per boundary;
the other 80 MiB is consumer-side rereading. External input/weight rereading is
536 MiB. These byte fractions are not latency predictions. Current 32/24/32-core
stage mappings cannot simply execute concurrently on the same 32-core device,
and code generation rejects on-chip group edges; no executable cross-stage
pipeline was established by this read-only audit. Growing sequence/hidden size
does not by itself strengthen a pure boundary-spill claim.

A second complete control tests the suspicious downsample group (old group 43,
now group 36) without introducing node-specific temporal tiles. It changes only
the public downsample tile from D1=1/D6=32 to D1=1/D2=8/D6=128; all 43 other
groups and all core assignments remain unchanged. The original capacity_screen
accepts it. An initial experiment helper incorrectly counted a same-memory
local copy twice and reported 160 KiB: that helper assertion is retained but
is not a native rejection. The native guard removes the overlapping copy.

The sole complete evaluation exits zero after 107.40 seconds: all 44 groups
OPTIMAL, all 122 nodes covered, identical 85,414,854,656 MACs and all 68 non-MAC
counts, no fallback. Cycles fall 356,885,832 -> 350,596,296 (-1.7623%), with
2,773,958,976 off-chip bytes, another 48 MiB reduction. The changed group costs
11,537,341 -> 5,247,805 cycles; the other 43 group costs match exactly. Compared
with the initial pooling-consistent baseline, the combined changes reduce model
cycles by 20.4594% and traffic by 688 MiB. These remain whole-model analytical
results; no corresponding AIE implementation or physical timing is established.
Raw evidence: /tmp/orbit-resnet50-1024-g43-aspect-control-v1.

The flow audit separates real repeat reads from legal sparse footprints. Under
the original 51 groups, intermediate bytes exceed a per-boundary single-touched-
footprint reference by 96 MiB: 24 MiB in group 41, 60 MiB in group 43, and 6 MiB
each in groups 45 and 48. This is a reference for the existing cuts, not a proved
achievable global hardware lower bound. Four-core multicast is not four separate
source loads: group 43 instead revisits its 4-MiB stride-two touched input over
16 output-channel passes. The aspect control reduces these to four passes.

The direct configuration asking the producer for temporal tile 128 and its
consumer for tile 32 on the same fused axis is rejected by MappingParser.
Existing spatiotemporal machinery does support heterogeneous spatial splits;
that direct rejection does not prove that all graph rewrites or schedules are
inexpressible. More importantly, the demonstrated ordinary aspect change already
improves the suspected bottleneck. Neither this case nor the Add/ReLU heuristic
omission establishes the sought stronger Orbit research motivation.

The complete Add/ReLU control and independent flow/feasibility analysis are
persisted as resnet50-boundary-control-v1.tar.gz in the existing triage artifact
directory (67 members; SHA-256
7be3fc0001d755e4ed27226adb1fafdaff9c8e51fadc568f144ee0714e06c9c6).
A disk-full documentation write was recovered from exact historical mutations,
with historical reads independently checked. The pre-update reconstructed file
and recovery operations are preserved in document-recovery-20261130 beside the
experiment archives. Experimental raw results were unaffected.

The aspect control is independently persisted as resnet50-g43-aspect-control-v1.tar.gz
(54 members; SHA-256 d78d5a4eb8307562761dc81321ddb28915844106ca495e305eb6a3f962bbac0b),
with every member read back and matched to its source.


### Larger complete applications and native attention fusion follow-up (2026-11-30)

The single original-backend attention-to-Wo fusion probe uses real S=2048,
D=2048, H=32, Dh=64 and one group of scores/softmax/context/out_proj. Attention
keeps its 24 cores; Wo uses the eight free row-5 cores, query split eight and
HIGH 64x64x32 kernel. Original allocation/FIFO passes produce intermediate IR,
but FlashKernel.function_call rejects the common loop: it counts ABSENT axes
as reduction axes, and formatting that error raises a LayerDim sorting TypeError.
The run exits 1 in 7.803 seconds. No final MLIR, executable, or board timing was
produced; this is a backend lowering limit, not a demonstrated runtime or
physical-capacity bottleneck. It was not patched or retried. Raw evidence:
/tmp/orbit-stream-attention-wo-fused-native-probe-v1/readout.json.

Following the request for larger complete applications, complete pretrained
DenseNet121 at 224 and 512 passes all 1000-logit Torch/ONNX Runtime comparisons
(maximum errors 5.96e-6 and 5.25e-6). Both complete graphs contain 373 ONNX nodes,
including 120 Conv, 121 Relu, 62 BatchNormalization, 62 Concat and three
AveragePool nodes. The original pinned STREAM parser actually rejects Concat;
AveragePool is also absent from its registry. These are coverage results, with
no DSE cycles or modeled traffic. At 512, the largest concat output is 16 MiB
and an offline liveness reference is 42 MiB. These graph-size references are
not actual traffic or proof that concatenation must materialize in DRAM.
Evidence: /tmp/orbit-stream-densenet-full-v1/preparation.json and
/tmp/orbit-stream-densenet-full-v1/dataflow-reference.json.

A source audit of complete torchvision FCN-ResNet50 finds required final bilinear
upsampling back to the input size. The pinned parser has no Resize/Upsample
support; removing that output stage would change the complete-application scope.
The 512 and 1024 full 21-class FP32 score maps would be 21 and 84 MiB respectively.
No FCN performance result is claimed. Source references and bounded feature
probes are recorded in /tmp/orbit-stream-fcn-full-v1/README.md. Complete pretrained
DnCNN restoration is being evaluated separately because its Conv/Relu/Sub graph
is accepted without dropping application stages; results will be appended only
after the native runs and independent operation-count audit finish.


Complete DnCNN full-resolution restoration now has native baseline results.
The author KAIR dncnn_25 checkpoint is pinned by SHA-256
0451a70de9b672ae037270498fbb1c17a1c1c4403785df586ff65df5b858e5b0;
KAIR source commit fc1732f4a4514e42ce15e5b3a1e18c828af47a1e uses 17 Conv,
16 ReLU and final input-minus-predicted-noise Sub. Its released inference
checkpoint has already merged BN; this experiment does not drop or refold BN.
All pixels at 256/512/1024 match Torch versus ONNX Runtime within the original
1e-4 absolute/relative gate (maximum error 2.38e-7). No denoising-quality result
is inferred from those numerical checks.

On the unchanged TPU-like analytical hardware, the complete default mapping
has 33 groups, not 34: the final Conv/Sub is already fused. All 34 compute nodes
are covered exactly once, all 33 groups OPTIMAL, with no fallback/degeneracy.
512 takes 211.925 seconds to evaluate: 540,514,732 modeled cycles and
4,312,920,584 modeled off-chip port bytes (4.01672 GiB).
1024 takes 233.413 seconds: 2,158,066,226 cycles and 17,251,320,328 bytes
(16.06654 GiB). All groups' roofline reports say off-chip memory bound. These
are not AIE timings or hardware traffic counters.

An independent audit multiplies actual saved per-node tiled-graph calls by
actual steady-state kernel shapes, rather than merely trusting the untiled
aggregate MAC field. It matches all MAC, bias-add, ReLU and Sub counts against
the original full graph: 145,257,136,128 / 581,028,544,512 MACs at 512/1024.
At 1024, intermediate tensors account for 17,236,492,288 bytes (99.914% of all
traffic). Existing cuts require 16 GiB if each boundary is written/read once;
actual intermediate traffic exceeds that reference by only 54 MiB. Thus the
main observed modeled cost is full-feature materialization between groups,
not exceptional rereading within one layer. This reference is conditional on
current cuts and is not a globally achievable lower bound.

A first complete public 17-group Conv/pointwise fusion mapping, with spatial
H split four and H4/W16 per-core tiles, is rejected by the unchanged native
capacity screen: SIMD needs 256 KiB versus 128 KiB. Its failure is retained.
The W8 correction is being evaluated with original guards; no gain is claimed
until full work counts and final allocations pass. A redundant custom
all-group capacity-only preflight was explicitly terminated after exceeding
six minutes without intermediate output; that harness termination is not a
native infeasibility or runtime-performance result.

Baseline sources, official weights, all three full ONNX models, raw allocation/
traffic and independent audits are durably archived as complete-dncnn-baselines-v1.tar.gz
in the existing triage directory: 247 members, 9,318,215 bytes, SHA-256
 dac4a11c80271e2a7b2f6313bada469cd0c8bc118fd256ded14cc1179b318a82.
The preceding attention-fusion and complete DenseNet/FCN coverage evidence is
attention-fusion-and-full-app-coverage-v1.tar.gz: 30 members, 82,788 bytes,
SHA-256 6de59c4710a812d9cc49d4853e616fe7f20f1c1f0c9121f11b40d2c647bce2c8.
Every archive member was read back and matched to its source.


DnCNN fusion control execution status: the W8 run with a periodic faulthandler
stack dump exits 139 exactly while emitting the first 60-second diagnostic dump.
One group had completed. This is not attributed to native solver correctness:
the unchanged mapping replay without that observer completes five groups
without crashing, then exits 124 at its actual 300-second external deadline.
Per-group wall times are approximately 46-53 seconds. No complete latency or
traffic is extrapolated from those five groups.

The same full 17-group mapping is now running with a 1200-second external cap,
the same 20-second/one-thread per-group solver limit and unchanged hardware/
capacity guards. A read-only observer writes each completed native AllocationIR
and memory-access record before yielding the original context. Native cost-cache
files for the identical mapping are reused for the first six groups; allocations
are solved again, so this is not a cold compile-time comparison. Current root:
/tmp/orbit-stream-dncnn-fused-1024-observed-v1, live exec session 62111. The original
crash, terminated preflight, timed-out replay and their exact scripts are retained.
The original full-model AIE bottleneck motivation remains unproven; this new
complete DnCNN evidence is restricted to STREAM's TPU-like analytical backend.


Observer correction: session 62111 exits 1 after native group 0 solves because
our ad-hoc recording wrapper reads group_index under the caller's stage contract.
This is an experiment-harness StageContractError, not a STREAM allocation failure.
The corrected observer is a MemoryAccessesEstimationStage subclass declaring
reads/result_reads, delegates unchanged to super().run(), and passes original
static stage-contract checking. The same full mapping is now running at
/tmp/orbit-stream-dncnn-fused-1024-observed-v2, exec session 40445, with the same
1200-second total/20-second per-group bounds. Earlier roots and the observer
error remain preserved; neither observer incident is used as motivation evidence.


### Complete DnCNN native fusion control: final result (2026-11-30)

Session 40445 has now terminated successfully (exit 0), with the entire 17-group
mapping evaluated in 824.370 seconds. All 34 original compute nodes are present
exactly once, all 17 allocations OPTIMAL, and no fallback or degeneracy occurs.
Per-group checkpoint AllocationIR and traffic are identical to the final native
context. The independent executed-work audit matches all 581,028,544,512 MACs,
1,074,790,400 bias additions and 1,074,790,400 ReLU/Sub element operations against
the original complete model. SIMD occupancy reaches but does not exceed 128 KiB.
All these checks concern the original analytical backend; no AIE executable or
physical inference result is claimed.

The complete default-to-public-mapping comparison is:
- 33 -> 17 groups, original full input 1x1x1024x1024 unchanged;
- 2,158,066,226 -> 1,142,577,531 modeled cycles, a 47.0555% reduction;
- 17,251,320,328 -> 9,133,744,648 modeled off-chip bytes,
  16.06654 -> 8.50646 GiB, a 47.0548% reduction.

The control removes 16 Conv-output boundary write/read pairs, exactly 8 GiB,
but adds 472,358,912 bytes elsewhere because the smaller spatial tiles increase
input traffic. Net savings are 8,117,575,680 bytes. The last Conv/Sub group was
already fused by default; its smaller tile makes it slower (34,825,022 ->
38,773,819 cycles), so the report includes that regression. The intervention
changes fusion and tile dimensions jointly and is not claimed as an isolated
fusion-only speedup or a globally optimal mapping. All 17 groups remain modeled
as off-chip-memory bound.

Interpretation: STREAM's default mapping incurs avoidable full-feature traffic,
but its public mapping already expresses a substantially better schedule.
This is a whole-application default-search result, not evidence that Orbit has
a new representation capability, and not an AIE execution motivation yet.
Primary conceptual cross-check: Stream already targets fine-grained layer fusion
(https://arxiv.org/abs/2212.10612 and
https://kuleuven-micas.github.io/stream/).

The full native timing observer reveals a distinct optimizer-cost issue:
736.5648 seconds (89.35% of wall time) are in SteadyStateLoweringStage/routes,
while MILP optimization totals 0.5689 seconds. The default run's routes phase
was 20.1992 seconds. The refined mapping has 17 groups versus 33 by default;
this is a comparison of these two mapping points, not a general scaling law.
The candidate reused native intra-core cost entries for six identical groups,
so no cold-compilation speed ratio is claimed. A bounded function profile of
one actual routing phase from this complete workload is being captured at
/tmp/orbit-stream-dncnn-route-profile-v1, exec session 80473, with no solver or
board run. It will not be mixed with device latency evidence.

Final control artifacts, all native group records, numerical/operation audits,
and observer failure provenance are durably persisted as
 dncnn-complete-fusion-control-v1.tar.gz in the existing triage directory:
101 members, 621,639 bytes, SHA-256
5c6acfee2408cce0f4f61b6ffbfd45a48fbf8871c96f33802b51ce48c8abf39a.
Every member was read back and matched to its source.


The bounded routing function profile has completed (session 80473, exit 0).
The original route function returns normally; profiled wall time is
129.920 seconds, distinct from uninstrumented wall time.
cProfile records 610,838,954 calls (538,743,413 primitive): ten calls to
get_transfer_demand, 16,392 _target_demand calls, 65,556 _new_part calls and
196,274 _bounds calls. Native source workload.py:1344-1364 enumerates each
firing of the relevant nest before workload.py:2150-2165 groups demands that
are equal up to translation. There are 8,192 firings in this mapping; enumeration
is repeated for the local-copy choices. This identifies a concrete cost in
preparing fine-grained transfer demands, not time spent optimizing the MILP.

Critical scope check: hardware.py:95 sets AIE2Namespace.pairs_by_spatial_index
true; hardware.py:171-174 propagates it for memories belonging to the namespace.
get_transfer_demand bypasses the firing nest when this flag is true. Therefore
this analytical TPU-like profile does NOT establish the same bottleneck in the
AIE path. It is not promoted to the requested AIE motivation. No upstream code
was changed, and no approximate transfer count was substituted.

Profile archive: dncnn-route-profile-v1.tar.gz, 11 members,
58,918 bytes, SHA-256 ca673f51c11e27eaf6f488fec57203222fb96f3a6167a8a9c67cd242d73676b2; all members read back exactly.
The profile's initial file name shadowed Python's standard profile module and
failed before profiling; the original error log is retained. Renaming the
harness file corrected that local experiment error; it is not an upstream bug.


## Larger complete retrieval application: real GloVe inputs, native AIE qualification

A new candidate is the entire **fixed three-update modern Hopfield retrieval algorithm**,
Q[t+1] = softmax(32 Q[t] X^T) X. This is not a full Transformer or an adaptive
converge-until-tolerance solver. Its declared input/output contract includes all three
updates. Reference: https://ml-jku.github.io/hopfield-layers/ (Eq. 21), with the
original author functional implementation pinned to
f56f929c95b77a070ae675ea4f56b6d54d36e730.
Independent FP64 checks against the original author function verify zero padding from
50 to 64 dimensions and folding the power-of-two scale into constant keys; maximum
absolute difference 5.56e-17, gate atol=rtol=1e-12. These small synthetic checks are
separate from the real-data, full-output device qualification below.

Inputs are the first N records of the official Stanford GloVe6B50d release,
normalized in 50 dimensions, zero-padded to 64 and quantized to BF16. Queries use a
fixed random sample without replacement, fixed seed 20261130 and sigma 0.025 noise
on the first 50 dimensions, followed by BF16 input quantization. No outcome filtering.
All input preparation is offline. Original FP32 author updates, with no intermediate
rounding, supply the mathematical reference; query-axis chunks preserve independence.
All output elements for all three states are saved and compared. The device gates were
fixed before execution: finite, relative L2 <= 0.02 AND max absolute error <= 0.02,
for every update. No gate relaxation was needed.

The original frozen STREAM AIE path generated all nine compute nodes for each of
three graph sizes, with 24 cores, unmodified capacity/allocation guards, HIGH score
GEMM and original noncausal online softmax/PV bindings. Each group generates native
final MLIR. The execution wrapper uses native Program.compose with one configuration
loaded once and the identical native step called three times in one host entry; all
intermediate states stay device buffers. No host arithmetic/copy occurs between calls.
The original ELF compiler successfully compiled both larger sizes, without edits to
STREAM kernels or lowering.

| Full retrieval size | Physical qualification | Final relative L2 | Programmed DMA, all 3 updates |
|---|---|---|---|
| 2,048 queries x 65,536 vectors x 64 dimensions | 2 full calls, all 6 checkpoints pass | 0.20275% | 193.5 MiB |
| 8,192 queries x 262,144 vectors x 64 dimensions | 2 full calls, all 6 checkpoints pass | 0.20068% | 3,078 MiB |

Each complete call checks 131,072 or 524,288 elements per update, respectively.
Largest checkpoint absolute errors are 0.009188 and 0.011411. Repeated full captures
are bit-identical within each size; every execution starts output buffers with NaN
sentinels and then downloads actual complete buffers. The two qualification waits
were 82.36/85.67 ms and 1,307.68/1,308.64 ms. These are sanity observations including
host submit/wait/configuration, not a timing campaign, speedup, utilization estimate,
or breakdown into compute and transfer time.

Independent final-MLIR DMA audit multiplies each actual descriptor length by its
repeat count and two BF16 bytes, also verifying descriptor size-product consistency.
All three native groups agree. At the larger size each logical score matrix would be
4 GiB, but native online attention DOES NOT materialize it to external memory. The
vector representations (X and 32X) are each read 16 times per update, broadcast to
eight query workers. Inter-update state write/read is only 4 MiB of 3,078 MiB,
0.12995%. At the middle size it is 1 MiB of 193.5 MiB, 0.51680%. Thus this candidate
is direct evidence AGAINST assuming cross-update state materialization dominates.
It supplies a larger, numerically qualified AIE workload for profiling repeated
vector access, but does not establish those reads as latency bottleneck or avoidable
under physical storage constraints. No Orbit advantage is claimed.

Artifacts: /tmp/orbit-stream-hopfield-full-v1 (RAM-backed). Includes probe.py,
compose.py, compile.py, check_reference.py, prepare_data.py, qualify.py, audit_dma.py;
all native graphs/mappings/final IR, author/data provenance, real inputs, complete
reference and device outputs, compiled ELFs, and scope-qualified summary.json.
The 50d ZIP member alone was fetched by exact byte ranges from the official Stanford
Hugging Face mirror, verified against original ZIP CRC and SHA256
c99ba128d1efdaa3496b7542ba599ecdd1dd6679114d3b5ce19f0ec208b4aa5b.
The initial newer Stanford dataset URL failed TLS before downloading data; no silent
dataset substitution occurred. The actual 6B dataset and all preparation are recorded.

Durable archive: hopfield-complete-large-aie-v1.tar.gz in the existing triage results
directory. It retains replay scripts, exact final IR/ELFs, full actual output captures,
FP32 references, queries, provenance and input hashes. The large public embedding text
and derived X/32X arrays are omitted from this archive (available in RAM and exactly
reconstructible using the pinned download ranges/CRC/hash and preparation script).
Every archived member was read back and hash-verified. All experiment sessions have
terminated; no board job is left running. Next evidence required: actual profiling
or a strong native mapping control, before declaring a memory bottleneck/motivation.


## Complete Hopfield retrieval: larger-query reuse control is negative

The previous complete-application turn made substantive progress (two real-input
sizes numerically qualified on AIE). This continuation tested whether avoiding
repeated reads offers a useful positive motivation on the 2,048-query/65,536-pattern
complete three-update application. The tested route is now closed as negative,
without extrapolating a slowdown to every other possible mapping.

Three original-backend mappings were compiled and physically executed:

| Arm | Query/key block | PV placement | Compute cores | Three-update DMA | Median complete execution |
|---|---|---|---|---|---|
| A, prior native baseline | 64/64 | whole 64-wide value output | 24 | 193.5 MiB | 83.0831 ms |
| B, placement control | 64/32 | two 32-wide value halves | 32 | 193.5 MiB | 212.8004 ms |
| C, reuse candidate | 128/32 | same two value halves as B | 32 | 97.5 MiB | 210.5200 ms |

B versus C keeps the same 32-core placement and key block, halves the number of
complete vector reads (4 to 2 per update), but also changes the templated query
kernel shape. The aggregate median time reduction is only 1.0716%. The six paired
process-block reductions are approximately 0.88-1.22%. C remains about 2.53 times
slower than the stronger A baseline. This does not support a useful performance
claim from the removed traffic, and does not by itself isolate a physical stall
cause. It also shows why more occupied cores is not an efficiency measurement.
A versus B/C changes key tile and value placement jointly, so that comparison
cannot be attributed solely to traffic, query tile, or core count.

Timing uses the six predeclared three-arm permutations ABC/BCA/CAB/ACB/CBA/BAC,
18 independent processes, two warmups and eight measured complete calls each:
48 measured samples per arm. Every one of the 180 executions initializes all output
buffers to NaN, executes the entire three-update host entry, then freshly downloads
all three full states and byte-verifies each against that arm's independently
numerically qualified capture. Timing covers run.start + run.wait, including the
configuration inside the host entry, excluding setup/uploads/downloads/validation.
Process-median ranges: A 82.795-83.284 ms; B 212.598-212.884 ms;
C 210.209-210.839 ms. These are measured device-call latencies, not pure compute
cycles or a complete host input-preparation/application-service time.

Both new mappings pass the unchanged original mathematical gates on two full
qualification calls: all six checkpoints finite, relative L2 <= 0.02 and maxabs
<= 0.02. Final relative L2 is 0.202740% and maxabs 0.009188. B and C full captures
are bit-identical to each other, but not assumed bit-identical to A because the
key blocking changes online accumulation. A retains its original qualification.

Independent audit interprets actual native core loop nests and checks all GEMM/PV
call counts against 51,539,607,552 total MACs per full application, along with
402,653,184 online-softmax elements, and balanced FIFO acquire/release counts.
It enumerates every final-runtime DMA element address, proves full input/output
coverage without out-of-bounds accesses, verifies exact per-element multiplicities,
and confirms all three updates. Traffic totals above are programmed payload counts,
not physical bus-counter samples. The counterfactual does no less mathematical work.

Scope of kernel support: the frozen upstream aie2p.toml accepts only 64-by-64 for
partial_softmax/PV. The first unmodified-library attempt rejects n=32 before solving.
The unchanged mlir-aie template providers accept the tested shapes, with non-square
binding cases already present in upstream tests and a value-halves mapping fixture.
B/C therefore use explicit PUBLIC kernel-library metadata for these exact shapes;
no provider implementation, allocator, capacity check or code-generation guard was
patched. Both were validated by the original vendor ELF compilation and actual
full-output numerical checks. This is a library configuration extension, not a
claim that frozen default search considers these kernels. The initial rejected
probe source was reconstructed and byte-hash verified against its original contract.
The two upstream registry/catalog files were re-fetched from the public pinned
commit and verified byte-identical to the local frozen source.

Analytical estimates favored C, but the HIGH/provider costs were explicitly
uncalibrated from the start; this experiment is NOT promoted into a general
STREAM cost-model-accuracy result. It is also not an Orbit representation result.
Do not repeat this rejected reuse point at the larger input size as if a new
positive hypothesis had emerged. Future motivation requires another concrete
bottleneck or a materially different, evidenced mechanism.

Artifacts: /tmp/orbit-stream-hopfield-reuse-control-v1, especially readout.json,
independent-native-audit.json, timing/plan.json, timing/processes.json,
qualify-m64/results.json, qualify-m128/results.json, public-source-check.json,
and the exact executed native final IR/kernel bindings/ELFs.
Durable archive: hopfield-native-reuse-control-v1.tar.gz in the existing triage
results directory, with replay scripts, scope/provenance, rejected-attempt evidence,
full qualification captures, per-execution timing/capture hashes, independent audits,
and binaries. Its base real data/reference archive is
hopfield-complete-large-aie-v1.tar.gz (SHA256
bf59c1b283f06ba009ec8390d01fa27b94b8e56a13408fcb212253a4ee473664).
All experiment worker handles are terminal; no board workload remains active.
The overall research goal remains unproven and active.


## Complete retrieval: direct core-event profiling locates the active stage

The preceding goal turn made progress by closing a negative native reuse control.
This turn gathered direct device events for the stronger original 64-query/64-key,
24-core baseline on the same real 2,048-query/65,536-vector complete three-update
retrieval. It did not use the slower reuse mapping as the performance baseline.

An observational wrapper traces the first update while still executing all three
updates. To keep later invocations from restarting/overwriting the trace, it imports
three identical native step configurations instead of reusing one configuration three
times. Therefore its wall time is diagnostic only. All original native device and
runtime operations are checked unchanged before adding the trace setup. All six
external arithmetic object files are byte-identical to the qualified baseline.
Every one of six physical diagnostic runs (three trace variants, two runs each)
downloads all three complete output states: all 18 checkpoints pass the original
FP32 mathematical gates and are bit-identical to the uninstrumented baseline.

The successful low-rate three-core trace captures column 0's QK row 2, softmax row 3,
and PV row 4 during the first update. For EACH capture, source/IR call motifs match
exactly: 12,288 event0/event1 pairs on QK, 8,196 on softmax and 4,100 on PV, each
strictly alternating with positive duration, one trace Start per core, no decoder
warnings and unused zero tail in the trace buffer. Distinct event0-to-event1 time is
used for a kernel interval, not the one-cycle event pulse width. Four source query
waves and every intended kernel call are accounted for; no next-invocation prefix is
silently substituted for missing business events.

| Representative core, first update | Inside kernel-call intervals | Closed LOCK_STALL in its kernel-span window |
|---|---|---|
| QK / score | 99.518-99.520% | 0.0420-0.0435% |
| Online softmax | 83.055% | 15.923% |
| PV / context | 86.592% | 12.934% |

The QK core's span is about 49.298 million cycles. Of that, QK multiplication takes
95.015-95.016%, explicit accumulator zeroing 2.177%, and cast to BF16 2.326%.
QK kernel median is 11,435 cycles, softmax approximately 9,980 cycles, PV 10,216
cycles (some early PV blocks are longer). The observed QK core almost never waits
for FIFO readiness; softmax/PV have appreciable intercall waits. This points to QK
kernel service time as the limiting stage in this sampled pipeline, rather than
external/inter-core transfer readiness. No whole-array arithmetic peak utilization
is inferred from a kernel-duration fraction.

A separate 16-MiB trace of the same QK core adds MEMORY_STALL, since time inside a
kernel can itself include local memory effects. Both full traces again have exactly
12,288 source-matched pairs, one Start, no decode warnings and preserved numerical
outputs. Closed MEMORY_STALL is 6.46949-6.46989% of that core's first-to-last-kernel
window. QK median stays 11,435 cycles and aggregate role durations agree with the
lower-rate trace. This is a local core-memory event, NOT DDR bandwidth measurement.
Its overlap with kernel duration must not be added as a disjoint percentage.
The core-window measurement excludes input wait before the first business call and
idle time after the last; core timestamps are not used as a host-clock correlation.
Only column 0 and the first update are claimed, not all columns/updates/workloads.

The initial softmax-only trace independently gives the same 82.8386% softmax work
and 15.9227% lock wait. It was expanded to the neighboring stages precisely because
softmax alone could not identify the limiting stage. The additional memory-event
capture resolves the distinct concern of stalls hidden inside QK's call interval.

Source inspection also identifies a confound in the prior key32 experiment:
installed mha.cc has VECTOR_LENGTH=64 and a specialized partial_softmax_rows path
when B_kv equals that length; key32 takes a different row implementation. This is
source evidence for differing kernel behavior, not a measured attribution of the
entire B/C slowdown. Attempting to trace B itself fails vendor routing: the unchanged
32-core business design plus trace asks for 33 channels across the row2-to-row1 cut,
whose capacity is 32. Uninstrumented B already compiles/runs/passes; the failure is
instrumentation resource overhead, not evidence of an infeasible original design.
No resource limit was relaxed and no business cores/operations were removed.

Two bounded, profile-guided native mapping probes were also retained:
1. Assign QK 16 cores while keeping softmax/PV 8 each and original 64 tiles: original
   native allocation rejects 96 KiB resident on tile_7_4 against 63 KiB usable.
2. Use 32-query score kernels on those 16 cores, keep downstream 64-query kernels:
   native lowering rejects PV expecting 64x64 but receiving a 32x64 operand.
These selected mappings do not produce a board executable. They neither prove all
alternatives impossible nor establish Orbit expressiveness/performance advantage.
They are not substituted for a physically validated counterfactual.

The earlier fused-score-softmax source-only audit was found and reused rather than
repeated as a new discovery: STREAM registers the concept, but the frozen library
names an external object whose fused symbol is absent from the installed provider.
It is not an executable comparison or a general absence-of-fusion claim.

Experiment root: /tmp/orbit-stream-hopfield-core-trace-v1 (RAM-backed).
Primary readouts: verdict.json, decoded-all-summary.json,
decoded-qk-memory-summary.json; actual traces and full captures under
A/capture-v2, A-all/capture-v2 and A-qk-memory/capture-v2. Raw failures for B and
both profile-guided mappings are retained. The capture harness initially expected
eight object files instead of the six unique objects shared by eight bindings;
it failed before device access. The corrected preflight verifies the EXACT full
six-file object-name set and all file bytes, rather than merely lowering a count.
A reused compile wrapper's descriptive note says one configuration; preparation
and compiled IR show the actual three-configuration diagnostic wrapper, and the
capture preflight explicitly records this correction without rewriting raw logs.

Durable archive: hopfield-native-core-trace-v1.tar.gz in the existing triage results
directory, retaining all raw trace words, complete actual captures, exact binaries,
routed IR/trace ABI, kernel bindings, scripts, decoder/source provenance and negative
probe evidence. Every archived member is read back and hash-verified. Large source
data/references remain bound to the preceding complete retrieval archive.

Decision: this full application does not currently support the proposed DDR-read or
inter-core-materialization bottleneck motivation. Profiling strengthens the negative
result instead of converting an uncalibrated cost estimate into a performance claim.
The broader research goal remains active/unproven; no board task remains running.


### Complete retrieval: low-query batch and corpus scaling to all 400,000 vectors

Follow-up to the compute-dominated large-batch result: keep the complete three-update
modern Hopfield algorithm and use 64 queries over 65,536 / 262,144 / 400,000 real
GloVe50 vectors (padded to64, beta32). This tests low-query retrieval, where the same
corpus transfers are amortized over less arithmetic. It is a full fixed-budget
retrieval application, not a full Transformer or an adaptive-convergence claim.

The original STREAM native allocator/codegen and existing provider kernels produce
all three complete update groups. Query tile is8, key tile64, with eight cores each
for QK, softmax and PV (24 total). The frozen default Flash library has fixed M64
metadata: M8 requires explicit public library shape metadata for the unchanged
provider templates. HIGH BF16 GEMM metadata is inherited from the preceding qualified
baseline. No allocator/resource guard or kernel arithmetic is patched. An initial
invocation under the non-AIE Python environment failed on missing aie import;
that raw failure is retained, and the installed AIE environment compiles all sizes.

| Corpus vectors | Complete three-update time, median ms | Programmed DMA MiB | Worst relative L2 over checkpoints | Worst absolute error |
| --- | ---: | ---: | ---: | ---: |
| 65,536 | 3.638002 | 48.046875 | 0.002176579 | 0.002598695 |
| 262,144 | 11.428524 | 192.046875 | 0.002399083 | 0.003937498 |
| 400,000 | 17.350199 | 293.015625 | 0.004369238 | 0.007990375 |

Each size has two independent full qualification executions and six complete
checkpoint comparisons against the original authors' FP32 implementation composed
three times. All pass the unchanged finite/relative-L2<=0.02/maxabs<=0.02 gates.
Timing is one process per size, two warmups and eight measured full invocations;
every warmup/measured execution starts with NaN output buffers and verifies all
three actual full captures bit-for-bit against that size's qualified output.
The timed region is run.start plus wait, including native configuration and all
three updates; CPU data setup, input upload, checkpoint download and validation
are excluded. These are size-scaling measurements, not an optimization speedup
or end-to-end user-response-latency comparison.

Independent final-IR interpretation verifies all nine compute nodes, balanced
FIFO operations, exact GEMM/PV/softmax work, and every programmed DMA address,
multiplicity and bound across all three groups of each size. The six unique
arithmetic object files are byte-identical across all three sizes. Each external
pattern representation is already read exactly once per update. Inter-update
state write/read totals only32,768B, or0.01627% of the262,144-case programmed
traffic and0.010665% of the400,000-case traffic. These are instruction-derived
payload counts, not hardware DDR counters or bounds on elapsed-time savings.

Added observation at both262,144 and400,000 preserves every original native device
and runtime operation and all six arithmetic objects. Only the first update is
traced; the diagnostic wrapper uses three configurations instead of the baseline
one reusable configuration to isolate the trace. Its wall time is not compared.
Two full diagnostic executions per size retain all three actual outputs, each
bit-identical to its qualified uninstrumented baseline. No trace decode warnings,
one Start per observed core, unused zero buffer tail, and exact call motifs:
- 262,144: QK12,288 pairs, softmax8,193, PV4,097.
- 400,000: QK18,750 pairs, softmax12,501, PV6,251.

For column0 rows2/3/4, over each core's own first-to-last kernel interval:
- 262,144: QK kernel93.24-93.27%, LOCK3.57-3.60%; softmax-core
  kernels92.35%, LOCK0.412-0.414%; PV kernels86.75%, LOCK9.95%.
- 400,000: QK kernel93.26-93.30%, LOCK3.43-3.47%; softmax-core
  kernels92.34%, LOCK0.431%; PV kernels86.96%, LOCK9.74%.
Kernel intervals include local memory effects. LOCK is readiness/backpressure,
not a DDR counter; these windows exclude startup before the first kernel and
shutdown after the last kernel. No whole-NPU utilization/peak efficiency or
cross-core timestamp alignment is inferred. The small observed waits do not
prove every memory effect absent, but do not establish the proposed starvation
or materialization bottleneck even at the largest real corpus.

Decision: retain this as negative evidence. Native streaming already reads each
pattern representation once, and scaling the data has not exposed a convincing
avoidable data-movement bottleneck. Do not extend the same size sweep further
without a different hypothesis; move to another full application/dataflow shape.
The broader research goal remains active and unproven. All jobs in this experiment
are terminal; no board job remains running.

Experiment root: /tmp/orbit-stream-hopfield-lowbatch-v1 (RAM-backed).
Primary files: readout.json, independent-native-audit.json, decoded-all-summary.json,
decoded-400000-summary.json. Exact binaries, source IR, traces, actual full outputs,
reference checkpoints and dependency snapshots are retained in the verified durable
archive hopfield-lowbatch-large-corpus-v1.tar.xz in the existing triage directory.
Archive:831,924B;2,115 members read back and hash-compared;
SHA256:19a6e2ad65b69cf0a252916dec5fd2da179dccc237b242a4eefe2d23a39bb343.
Large GloVe text and derivable X/betaX are bound by dataset/input hashes and replay
scripts rather than duplicated in the archive. Disk pressure was handled by
RAM-backed execution and lossless compact archiving. An automatic approval review
rejected migrating/deleting an older experiment directory; that directory was
left intact, and no cleanup approval was needed to complete this experiment.


### 2026-11-30: full Tucker reconstruction qualification and stage isolation

Decision: this fixed native mapping is not an admissible full-application
performance baseline. It supplies correctness/execution evidence, not evidence
of avoidable DDR traffic or an Orbit advantage. Do not count a timeout as latency,
or claim that all STREAM mappings or versions fail. The broader motivation goal
remains active and unproven.

Application: complete three-mode Tucker reconstruction of the entire Pavia
University hyperspectral cube (610x340x103), rank32 in every mode. Zero-padded
factor rows produce640x384x128; no source samples are dropped. Offline HOSVD
compression is excluded. This is complete tensor decompression, not DNN inference
or an end-to-end compression pipeline. The dataset was downloaded from the
HybridSN authors' public repository after the original university URL returned403;
exact MAT SHA25628447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb
binds the input. The URL uses master, not an immutable commit. Compression itself
has relative L2 .259556 against the original cube; it is distinct from device
numerical error. Independent TensorLy0.9.0 reconstruction exactly matches the
FP32 three-contraction reference on quantized BF16 compressed inputs.

An initial ONNX view-normalization path failed fixed-mapping allocation; that
failure is not performance evidence. A subsequent explicit native Workload uses
three GEMMs and two FusionEdge view boundaries, and declares producer runtime
layouts (d0,d1,d2)->(d1,d2,d0). All three native groups generated final AIE IR;
a manual whole-application host sequence compiled to a full ELF. No kernel code
or native guards changed. The runtime ABI flattening preserves byte extents and
all native DMA operations. Native layout declarations were a hypothesis about
physical behavior, not proof that the compiler implemented the permutations.

Whole execution fails with qds_device::wait unexpected command state, followed
by the bounded outer timeout, without any completed checkpoint capture. Separate
single-stage host wrappers then localized two distinct issues:

- Stage0 completes, but the actual output matches unpermuted GEMM (relative
  L2 .00190893), not the requested permuted layout (relative L2 1.39101).
- Stage1 completes on the reference-derived input, likewise unpermuted
  (relative L2 .00167631 versus1.39842 for the declared permutation).
- Stage2 fails independently with unexpected command state and a30s outer
  timeout. The specific dynamic failure mechanism remains unresolved.

The row-major comparisons are diagnostic only. In particular stage0 maxabs
.124889 exceeds the original .02 absolute gate even in row-major order; the
intermediate magnitude differs from final image magnitude. The gate was not
relaxed after observing outputs, and no passing full application is claimed.
Static original-IR inspection enumerates all programmed addresses and full MACs,
with in-bounds DMA and balanced FIFO operations; it does not establish correct
axis permutation or forward progress. Generated stream.mlir and final DMA retain
row-major output axes/strides despite the declared runtime layouts. Inspected
source accepts and stores runtime_args, but the compiler source does not consume
that field. This supports the observed code path, not a version-independent
statement about the compiler's capabilities. The earlier freeze declares revision
51e444e307a4a3c1b2e49dae9c3088741894edd8; the snapshot has no.git, so exact inspected
source files are also preserved and hashed rather than claiming a fresh HEAD check.

A known-good complete Hopfield application was run twice before isolation and
twice after the stage2 failure. Both sanity runs passed all six checkpoints.
No reset or board job is pending. Stop this candidate's performance experiment;
a different mapping or compiler repair would require fresh full-application
qualification before any speed comparison. No additional same-mapping timeout
retry or performance profiling is warranted by these results.

All1540 files were losslessly archived and read back against per-file hashes,
including actual full outputs, all FP32 references, dataset, binaries, generated
IR, scripts, logs and selected inspected source. Archive in the existing triage
directory: tucker-full-native-qualification-v1.tar.gz,154268723B,
SHA256b4cd803320aab5be24374fb1b3529ca3bd407adf86ba4abaaa4679509a58d530.
Adjacent .readout.json and .receipt.json contain the compact interpretation and
verification receipt. Experiment root:/tmp/orbit-stream-tucker-full-v1.

Storage follow-up: the user explicitly authorized migrating the old causal
experiment to RAM with its path preserved as a symlink and a verified durable
compressed backup. The user subsequently authorized deleting unused files.
29 inactive old generated build trees were removed, freeing48.8GiB; source,
current tools and scientific evidence were preserved. Cleanup receipt:
/tmp/orbit-unused-cleanup-20261130.json. This supersedes the earlier note that
that migration was awaiting authorization.


### 2026-11-30: full polynomial kernel-ridge prediction preflight

Decision: this candidate is not physical data-movement evidence. No device
execution or performance timing was launched: two native generation paths fail,
and the CPU BF16 arithmetic preflight independently fails the original gate.
The motivation remains unproven. This completes a new application preflight,
not a comparison that demonstrates Orbit superiority.

The complete prediction equation is Y = ((X @ W) elementwise squared) @ V,
with the similarity GEMM computed once. This is homogeneous degree-2 kernel
ridge prediction, consistent with scikit-learn's polynomial_kernel and
KernelRidge.predict definitions. All 207,400 real Pavia University pixels are
predicted, padded to 207,488 rows; input width 103 is padded to 128; 4,096 labeled
support pixels train nine class scores padded to 32 columns. The logical BF16
similarity matrix is 1,699,741,696 bytes (1.5830078125 GiB). This is a logical
extent, not measured physical materialization or unavoidable traffic.

Before execution, the contract fixes support sampling seed 20261130, global
input scaling, support-mean subtraction, alpha=10, and gates relative L2 <= .02,
maxabs <= .02, label agreement >= .99, with finite full outputs. Training uses
FP64 on BF16-quantized features, then quantizes coefficients to BF16. Entire
prediction references cover all padded rows and output columns. An independent
quadratic-form identity over 32 distributed real queries and every support
agrees within relative L2 4.2921e-6 and maxabs 2.5292e-6. Solve residual is
1.2455e-14. The locally trained diagnostic model has only 53.43% accuracy on
38,680 held-out labeled pixels; it is not an established pretrained benchmark
or evidence of a strong classification recipe.

The unchanged native fused mapping reaches spatial unrolling, then fails the
SquashGatherOps invariant len(op.inputs) == len(op.output.uses): S*S uses the
same gathered tensor twice. The native post-op alternative fails in 0.233s:
Input tensor S for node similarity has no producer. Inspection of fold_post_ops
shows that it retains the producer's old output as an additional input after
replacing that output. No guards or kernels were changed. These findings apply
to the frozen inspected source and recorded paths; no all-mappings claim.

Independently, CPU execution with BF16 rounding after GEMM, square, and final
GEMM differs from the FP32 reference by relative L2 .0965244, maxabs 2.32012,
and label agreement .967377. These are CPU numerical diagnostics, not device
measurements. They already fail the predeclared contract. Do not tune samples,
regularization, gate, or precision after observing this result to declare the
same experiment passing. A later precision/compilation design requires a fresh
qualified experiment. No board profiling is justified for this failed baseline.

All 37 experiment files were archived and read back against per-file hashes,
including both original datasets, model parameters, all full reference outputs,
failed native IR, scripts, logs and inspected source. Durable archive in the
existing triage directory: polynomial-krr-full-preflight-v1.tar.gz,
77,287,321 bytes, SHA256
fed748958fbe992b8bb131749c98e2a21f01026cc0b87b7eb0cf9eaa027c66d6.
Adjacent readout and receipt JSON files retain scope and verification details.
Experiment root: /tmp/orbit-stream-polynomial-krr-v1. All jobs are terminal.


### 2026-11-30: full kernel classifier exposes a stage-granularity candidate

**Superseding comparison:** the follow-up below qualifies a stronger 14/7/7
native mapping after targeted correctness repairs. It takes 191.18 ms against
167.78 ms for the manual schedule in a new direct bracket: a remaining 1.1395x
gap. The earlier 1.93x applies only to the original 8/8/8 baseline and must not
be presented as a comparison against the strongest investigated mapping.

Decision: retain a positive candidate for **on-chip regrouping that enables
unequal pipeline parallelism**. The recorded STREAM AIE baseline takes 325.88 ms;
a manually constructed split/join schedule takes 169.16 ms (1.93x), with exactly
the same external runtime/DMA descriptors and bit-identical complete outputs.
This is not an off-chip-traffic-saving result or an Orbit-generated result.
The broader motivation remains open: additional feasible native mappings and an
independent complete-application replication are still required before claiming
that STREAM generally misses this opportunity.

The complete application predicts nine class scores for all 207,400 Pavia
University pixels using Y = softmax(Q @ K.T) @ V. Q contains normalized
103-band features padded to 128, K contains 4,096 seeded labeled supports scaled
by beta=32, and V contains one-hot labels padded to 32 columns. Query rows pad
to 207,872. This is a locally instantiated exponential-dot-product kernel
classifier, not a published pretrained DNN benchmark. Support selection and
feature normalization are preprocessing; host argmax is evaluation. All three
prediction stages execute in one fused device configuration and one runtime
call with no intermediate host operations. Held-out accuracy is only 61.60%
on 38,680 labeled pixels; do not present this as a model-quality improvement.

All 6,651,904 padded output elements are checked against a full FP32 reference,
with an independent FP64 cross-check on distributed queries. The fixed gates
are finite outputs, relative L2 <= .02, maxabs <= .02, and real-pixel class
agreement >= .99. A/C/D below are bit-identical: relative L2 .0030661, maxabs
.0072626, label agreement .9994889. Each qualified variant also passes two
complete calls from NaN-initialized output buffers. Their raw output SHA256 is
6e9f2988ba6ca99a1484962be69cfcec028169b0a572ba755fd225a95d8246e4.

| Arm | QK / softmax / PV cores | Complete execution | Interpretation |
| --- | --- | --- | --- |
| A: native M32/N64 | 8 / 8 / 8 | 325.88 ms | Explicit native fixture-style baseline; not claimed globally optimal |
| B: native M64/N32 | 8 / 8 / 8 | 446.19 ms | Halves parameter rereads, but becomes slower |
| C: local row split/join | 16 / 8 / 8 | 169.16 ms | Manual MLIR; QK M16, downstream M32 |
| D: two serial M16 calls | 8 / 8 / 8 | 326.55 ms | Original A MLIR; isolates small-kernel alternative |

C timing uses A/C/A brackets, each with two warmups and eight measured calls.
Every call verifies the full output hash. Bracketing A medians differ by only
0.012%. C's host-inclusive median is 175.90 ms; this includes input upload,
output NaN initialization and output download/copy, but excludes preprocessing
and reference/hash verification. D has an independent A/D/A campaign with
325.92 ms bracketing A and 0.017% drift. D replaces only the QK matmul object
with a wrapper calling the exact C M16 object twice serially. A's native and
composed MLIR are byte-identical to D; all five other arithmetic objects remain
byte-identical. D therefore supplies evidence against M16 kernel efficiency
alone explaining the 1.93x improvement. It does not isolate every instruction
or layout overhead introduced by C.

C gives the previously unused fourth core row to QK. Each original M32 query
object splits into two packed M16 row halves. Their score objects concatenate
on the same-column memory tile before the unchanged M32 softmax and PV workers.
Exact address-sequence enumeration proves that both split and join preserve
all original elements and their packed order. The downstream worker text and
three downstream arithmetic objects are unchanged. Whole-work audits retain
108,984,795,136 score MACs, 27,246,198,784 value MACs and 851,443,712 softmax
elements. FIFO balances, every DMA descriptor's bounds, and C's physical buffer
addresses across 40 tiles pass; the complete compiler routes C successfully.

A/C/D program 1,130,823,680 payload bytes, including 812 K/V rereads. B programs
598,671,360 bytes with 406 rereads. These are descriptor-derived programmed
payloads, not DDR-controller measurements. B's poorer performance contradicts
a simple inference that repeated parameter transfer is the dominant bottleneck.

Two full-output-verified A traces observe column-zero QK, softmax and PV cores.
Exact source marker motifs match all calls with no decoder warnings. Within
first-to-last-kernel windows, QK spends 99.48% in kernel intervals and 0.038% in
lock stalls; softmax spends 45.25% in kernels and 53.67% in lock stalls; PV
spends 24.29% in kernels and 75.20% in lock stalls. These are representative
core measurements, not whole-NPU peak utilization. Kernel intervals can include
local memory costs; lock stalls indicate readiness/backpressure, not a DDR
counter. Together with the serial control and C, they support a QK-limited
pipeline whose downstream capacity can be preserved while QK gets more cores.

The native asymmetric control requests QK16 M16, softmax8 M32 and PV8 M32.
It fails the PV operand check because generated tiling supplies M16 to the M32
provider. The native all-M1616/8/8 control generates IR, but initially requests
acquire2 from an output FIFO of depth1. A stronger control repairs only those
eight producer depths. It then reaches compiler routing and fails a seven-MM2S
request on a six-channel memory tile. The diagnostic IR demands 50 distinct
memory-tile drain endpoints versus 48 aggregate channels: two score relays per
column contribute pressure that C's local join avoids. This is demand in one
emitted schedule, not a proof that every possible native mapping is infeasible.
The public held-parameter alternative separately solves placement but is
rejected by runtime generation because that path fetches every input off chip.
It has no residency execution result.

Source qualification was strengthened: all 506 files from official STREAM
revision 51e444e307a4a3c1b2e49dae9c3088741894edd8 match the frozen source, with
zero mismatches and zero extra local Python sources. The official archive is
https://codeload.github.com/KULeuven-MICAS/stream/tar.gz/51e444e307a4a3c1b2e49dae9c3088741894edd8
and its SHA256 is
a8ca2ed9e6336c2d854647d428e65adf959def5ecf5bae0a6758612bf830f124.
This supersedes the earlier unverified declared-pin caveat for that snapshot.
Public kernel metadata selects exact supported templates; upstream source and
arithmetic provider implementations were not patched. The recorded mappings
use explicit core allocations and tile_search=False, so none is evidence of an
exhaustive native optimizer search. Relevant inspected paths include
stream/mapping/blocks.py (group-wide block alternatives), stream/workload/utils.py
(shared fused iteration construction), and stream/compiler/kernels/gemm.py
(check_operands rejects incompatible provider tiles).

All 1,573 archive members were read back and hash-verified, including datasets,
full references/outputs, native and diagnostic IR/ELFs, individual timing
samples, raw traces, failures, serial-control source, official source archive
and replay helper snapshots. Durable archive in the existing triage directory:
kernel-classifier-pipeline-granularity-v1.tar.gz, 115,903,478 bytes, SHA256
1ff29ee7143457e0e6ca0785b0bb6c4b3bf96f3b8951bc13a6277f2f81424831.
Adjacent readout and receipt JSON files contain compact results and limits.
Experiment root: /tmp/orbit-stream-kernel-classifier-v1. The abandoned
counterfactual-serial-m16 MLIR-alias prototype was never compiled or executed;
D is counterfactual-serial-m16-wrapper. The reused compilation wrapper contains
stale retrieval-specific descriptive text; actual input hashes, composition,
ELFs and qualification establish this classifier's scope. All board jobs are
terminal. Next: stronger public native mapping controls, then a second complete
application; only then evaluate Orbit's representation and search model.


### 2026-11-30 follow-up: stronger native mapping narrows the gap

Decision: the original 1.93x comparison is not sufficient as the main motivation.
A stronger native 14-QK/7-softmax/7-PV allocation now qualifies after narrowly
scoped correctness repairs. It takes 191.1825 ms; the manual 16/8/8 local-join
schedule takes 167.7820 ms in a direct C/E/C bracket, a remaining 1.1395x gap.
Unequal stage allocation is already expressible in STREAM. Do not turn this
experiment into a broad representation claim or build the story around bugs.
The goal remains active: investigate a second complete application or a larger
systemic data-organization limitation, using this stronger control henceforth.

All inputs, support IDs, precision, reference and predeclared gates remain
unchanged. The native 14/7/7 all-M16/N64 mapping generates successfully. Its
seven output FIFOs initially have producer depth1 but request acquire2. A
depth-only repair compiles and runs in about191 ms, yet the complete result
fails: relative L2 .4159585, maxabs .9892954 and label agreement .7787223.
Those timings are not qualified performance. Exact row lookup finds no output
row equal to any row of qualified A; this is not a bit-exact output permutation.

Generated code identifies a concrete state-lifetime defect. Each downstream
core alternates two independent query blocks inside the64-key-block loop.
It nevertheless uses one64-float online-softmax state buffer and one512-float
PV accumulator. At key block0, the second query resets/overwrites the first
query's state; later key blocks mix them. The diagnostic repair adds one extra
softmax-state buffer and one extra PV accumulator to each of the seven
softmax/PV pairs, selecting by the existing two-trip query loop. Index buffers
need no extra copy because they are overwritten before every call. This is14
additional buffers, with all loop order, native placement, FIFO topology and
external runtime unchanged. All six arithmetic object files are byte-identical
to the depth-only case. No upstream source or provider was patched.

With only depth and state isolation repaired, two complete qualification calls
produce output bit-identical to A/C/D. Full error metrics return to relative
L2 .0030661, maxabs .0072626 and label agreement .9994889. Buffer address and
capacity checks cover36 tiles, whole-work/FIFO/descriptor audits pass, and the
complete compiler routes the program successfully. The correct strong control
is state-repaired-native-qk14-sm7-pv7-m16-n64; the similarly named depth-only
case remains a failed numerical control. This is a repaired-native comparison,
not an assertion that unchanged upstream executes it correctly.

The direct C/E/C timing campaign uses2 warmups plus8 measured calls per arm;
all30 full outputs match the qualified raw hash. Bracketing C drifts by0.045%.
E's host-inclusive median is197.8878 ms. E uses28 cores and programs
1,282,867,200 payload bytes with928 parameter rereads, versus C's32 cores and
1,130,823,680 bytes with812 rereads. Therefore the remaining14% speed ratio is
not an isolated measurement of regrouping or transfer savings; core count,
query grouping and programmed traffic also differ. It shows a smaller remaining
opportunity once the existing allocation capability gets a stronger baseline.

Two additional native14/7/7 combinations, M32/N32 and M32/N64, fail generated-IR
verification with one spatial result versus seven core allocations. They have
no device execution result. The first M32/N32 attempt also contained a local
harness error that left PV K=64; its corrected attempt uses K=32 and reaches the
native verification failure. Preserve that distinction. Inspection also finds
public tiled_in/tiled_out PartialSoftmaxKernel options, but the shipped
partial_softmax_mode library entry names external mha.o with no binding, and
that object is absent from the frozen source. This does not prove that an
external user could not supply it; no fabricated provider result is claimed.

All628 new/changed evidence files were read back and hash-verified in the
incremental archive kernel-classifier-native-alternatives-v1.tar.gz,
15,000,711 bytes, SHA256
5a90180050294c4c6af7a806ac4ef0fe999a5fbe3078e85aa2afc0f67164d6c4.
It depends on the prior kernel-classifier-pipeline-granularity-v1.tar.gz for
unchanged inputs/references/baselines, whose exact hash is retained in its
manifest and receipt. Adjacent readout/receipt JSONs are in the same durable
triage directory. Native scripts, failure IR, both repaired variants, all raw
qualification outputs, compiled binaries, identity audits and individual timing
samples are retained. All processes launched in this follow-up are terminal.


### Complete all-image NLM: larger data-scale replication (2026-12-01)

**Superseded comparison:** the matched-padding stronger-native follow-up below
reduces the apparent manual advantage to15.2% execute /14.7% full pipeline.
Do not use the earlier1.94× ratio as a claim against strong native STREAM.

This adds an actual complete denoising application, not a full LLM result or a
new graph family: the device computation still has QK / online-softmax / PV
structure. The entire 512×512 public camera image is area-resampled to256×256
(no crop), and all65536 pixels query all65536 candidate pixels. Gaussian-weighted
11×11 patches are formed on CPU. The 121 patch features plus norm correction
are padded toK128; one true output channel is padded to32 for the existing PV
provider. CPU input formation is included in full-pipeline timing. This is an
explicit all-image instance of the weighted NLM equation, not a reproduction
of the paper's local-window settings or IPOL's patch aggregation implementation.

The first h=.1 recipe passed numerical checks but oversmoothed: noisy PSNR
26.0188dB, ideal24.6383dB. It is preserved as v1. Before any device measurement,
v2 fixed h=.0575=1.15×noise_sigma using the Gaussian-weighted scikit-image example's
heuristic, with different patch/search sizes explicitly documented. Independent
FP64 direct patch-distance checks validate the algebraic reference. The device
passes the frozen full-output L2/maxabs and quality gates: relativeL2 .00163814,
maxabs .00639075 versus quantized-input FP32 reference; PSNR29.2173dB versus
ideal29.2114dB. All2097152 output elements, including31 zero padding channels,
are checked. This is numerical qualification, not a claim of best denoising quality.

| Complete filter mapping | Execute median | Full pipeline median |
|---|---:|---:|
| Native A,8 QK /8 softmax /8 PV, M32 | 1637.724 ms | 1677.268 ms |
| Manual C,16 QK M16 /8 softmax M32 /8 PV M32, local row join | 824.691 ms | 865.714 ms |

A/C/A uses2 warmups plus8 measured calls per arm; all30 full outputs are
bit-identical to the qualified output and across mappings. Bracketing A drift
is0.0042%. Execute includes configuration/launch/wait. Full pipeline additionally
includes CPU patch/norm construction, buffer copies/sync, output initialization,
and download; image file IO and numerical reference checks are excluded. A
background official32B weight download (~3.5MiB/s) continued; no concurrent
compilation or model execution took place during timing.

Both mappings stream the8GiB logical score array without materializing it in DDR.
Their external runtime descriptors are byte-identical and program5,389,680,640
payload bytes, including256 K/V rereads; these are programmed counts, not measured
physical memory traffic. Full549,755,813,888 QK MACs and137,438,953,472 PV MACs are
independently counted. C changes the number of QK workers and their row grouping;
it is hand-edited diagnostic IR, not Orbit-generated output.

The1.94× full-pipeline ratio is only relative to this one native mapping. Do not
present it as an advantage over the strongest STREAM mapping: the earlier
classifier's stronger14/7/7 native control reduced the manual advantage to14%,
and an equivalent native search has not been repeated here. This case supports
larger-data-scale reproducibility of the allocation opportunity, not the final
motivation or a novel representation claim.

Primary references: [Buades et al.](https://csc320.yani.ai/readings/Buades_CVPR2005.pdf),
[scikit-image parameter example](https://scikit-image.org/docs/0.25.x/auto_examples/filters/plot_nonlocal_means.html).
Raw sources, both recipes, data/references, native and manual IR, compiled ELF,
all qualification outputs, independent audits and individual timing samples are
in `nlm-full-image-v1-v2.tar.gz` in the durable triage directory.
Archive bytes50966718, members663 all hash-verified on readback; SHA256 `af1c732e3576c4ab50025f211fe5137f476d4d0cef1e97159ab84d4b5919bde4`.


### Larger LLM exploration: MoE dependency interfaces (2026-12-01)

The official Qwen3-30B-A3B has30,532,122,624 total parameters and approximately
3.3B active parameters. It is not a21B+ dense-compute replacement. Its48 layers
use128 experts with top8 routing. At BF16, KV sizes for8k/32k/128k contexts are
.75/3/12GiB; these are analytical storage counts, not device measurements.

A complete48-layer logical prefill/decode graph has1780 operators per phase and
96 KV input/output states. All18867 weight names match the official index;
config-derived shapes sum to the exact parameter count, but tensor headers have
not been independently read. Execution/lowering remains unimplemented. Separate
48-layer reduced-width random-weight prefill+4decode correctness checks are
structural controls, not30B performance. Actual-dimension8k/32k fixtures cover
48layers×4decode events and check expert views, partial KV pages and append
addresses; their runtime indices are synthetic, not trained router traces.

Seven complete ONNX entry probes distinguish concrete limitations in frozen
STREAM51e444e from performance claims. INT64 runtime index inputs are rejected
at type conversion. Legal INT32 Gather parses, but its index input is removed
from dependency edges and the source relation covers the full source axis;
fixed initializer indices also produce that conservative relation. Static
Slice(start3,step4) is represented accurately, whereas runtime INT32 starts
are dropped and the relation becomes offset0 identity. TopK→Gather fails at
missing TopK parser. Gather/Slice separately lack built-in AIE providers.
Static slice helpers accept concrete offsets; custom parsers/providers may
extend the current behavior. This does not prove fundamental impossibility.

In the128-to8 expert example, the conservative dependency union covers16times
as many rows as explicit indices. This is not a16× DMA measurement. Dense
attention still must read all attended KV; paged storage does not remove those
mandatory reads. No complete pretrained MoE inference, physical traffic
increase, or end-to-end speedup has been demonstrated, so this remains a
candidate interface limitation rather than accepted performance motivation.

The self-contained metadata/source/probe archive is
`large-moe-runtime-dependencies-v1.tar.gz` in the durable triage directory,
1,084,583 bytes,38 members verified on readback, SHA256
`b5c69987cb3539610222d5a6661a1dcf333962ecdbd267bda5ce34b457ef46fb`.
The separate dense branch targets actual Qwen2.5-32B-Instruct Q4_0. Its full64-layer
logical graph is likewise explicitly non-executable; CPU full-inference setup
is ready, and pretrained weights are still downloading at this checkpoint.


### Actual32B quantization interface qualification (2026-12-01)

Official Qwen2.5-32B-Instruct Q4_0 is32,763,876,352 parameters,64 layers,D5120,
FFN27648,Q40/KV8. Its five GGUF shards total18,640,231,072 bytes. Complete
prefill/decode CPU execution is prepared with no weight repacking and explicit
file paging; downloaded shard SHA validation and final full-header audit are
required before execution. Request timing separates load, complete model eval,
and logit capture, and records per-step physical reads, faults, RSS and swap.
At this checkpoint there is still no actual32B inference or acceleration result.

The reusable `scripts/import-gguf-llm-graph.py` emits a complete dense logical
prefill/decode program with1732 operators and128 input/output KV states per
phase. It validates tensor shapes, GQA, state identity and ordinary RoPE, rejects
unimplemented variants and missing headers by default, and labels lowering
unimplemented and execution null. Explicit partial-download mode marks every
unobserved tensor. Ten semantic/corrupt-input tests pass. This JSON is not yet
executable Orbit IR and does not itself prove optimizer scalability.

Q4_0 naming is insufficient to establish NPU compatibility. GGUF stores18 bytes
per32 weights with FP16 scale. An existing MLIR-AIE q4nx_dequant factory really
compiles to an AIE2P object, but its32×256 block input is5120 bytes versus4608
GGUF bytes, uses BF16 scales and different packing, and emits9216 bytes of BFP.
The packing probe retains all4-bit codes but changes227/256 synthetic FP16
scales when converting toBF16 (weight relativeL2 .001813 before additional BFP
rounding). Real downloaded block samples independently show the same precision
issue. These are weight-format diagnostics, not whole-model error measurements.

Packed weights can be expanded on chip, so BF16 DDR expansion is not inevitable.
The current Orbit/STREAM GEMM wrappers do take BF16 operands. Conditionally using
those wrappers entails62,411,243,520 projection operand bytes across64 layers,
or63,968,378,880 with the output head for one full weight traversal; this excludes
embedding/norm/bias. A layer is975,175,680 bytes, and the largest individual
matrix283,115,520 bytes, so layer/tile staging avoids a full65.5GB BF16 resident
copy. Prefill can reuse weights across prompt tokens; multiplying this traversal
by every prompt token would be an unjustified mandatory-traffic claim. These
are operand byte counts, not measured copies or bandwidth predictions.

Existing AIR DECODE_WGROUP and KV grouping already address4GiB buffer limits;
that limit alone is not a new bottleneck. Remaining32B model-registry/dimension,
provider numerical-contract and loader integration work must be separated from
STREAM representation limitations. No new quantized kernel or full NPU ELF was
implemented in this interface probe. Its36-member readback-verified archive is
`gguf-aie-compat-v1.tar.gz`,168,209 bytes,SHA256
`6c8d6e876e946a9e633d5401b21bd776765997435683dd034b3c97541bcc4d72`.


### Complete non-attention ELM: native allocation is a strong control (2026-12-01)

A full-image random-feature/regularized ELM classifier provides a different
complete application: all207400 Pavia pixels, padded to207872,128→4096→32,
GEMM→SiLU→GEMM,136,230,993,920 MACs.4096 training supports and38680 heldout
pixels produce89.78% FP32 heldout accuracy. This is a locally trained configured
instance of the ELM family using SiLU, not a pretrained published benchmark.
STREAM's fused runtime already eliminates the1,702,887,424-byte logical hidden
activation from external memory. Public post-op alternatives were investigated
but failed allocation; no unsupported speed result is assigned to them.

The first native program times out because each first-stage core consumes its
query token64 times while runtime supplies it once:415744 total acquisitions
versus6496 supplied. Earlier inter-core FIFO balance checks did not cover this
host-to-core requirement and are superseded by an explicit supply audit. Hoisting
query acquire/release fixes the lifetime without changing arithmetic. That version
finishes but fails the predeclared maxabs.05 gate (.058974). The SiLU LUT contract
requires caller rounding=conv_even; standalone SiLU cores had omitted it. Adding
the public initialization once on each of8 SiLU cores produces a qualified result.
All7 arithmetic kernel object bytes remain identical across these versions.
The early speculation that STREAM had selected the non-LUT factory default was
withdrawn after reading its binding: it already requests use_lut=True.

The qualified baseline compares all6,651,904 output elements: relativeL2 .00890813,
maxabs .04425049 and real-pixel label agreement .997078. Gates remain2%,.05,.99.
These are correctness repairs, not speedups, and neither failing program is
used as a performance baseline. Complete raw failures and repaired outputs are
retained in the baseline archive.

Two full-output-qualified traces of representative column0 cores show first
GEMM kernel windows99.43%, SiLU11.41% (lock wait88.31%), and second GEMM25.75%
(lock wait73.92%). All call markers are accounted for and traced outputs are
bit-identical. These are per-core event windows, not whole-NPU utilization or
peak throughput; a kernel window can include local-memory stalls.

Crucially, the public native allocation already improves this application:

| Full ELM configuration | Execute median | Upload/execute/download median |
|---|---:|---:|
| Correctness-repaired native8/8/8 | 282.608 ms | baseline details in raw samples |
| Same repairs, native14/7/7 M32 | 161.908 ms | 168.732 ms |

The direct A/B/A campaign holds the experiment lock throughout,2 warmups+8
measured calls per arm. All30 complete outputs share one raw hash, and A2/A1
drift is0.00053%. The1.7455× ratio is a STREAM native allocation improvement,
not an Orbit result or representational gap. Its native ordinary GEMM path
already gives interleaved queries independent accumulators. Parameter rereads
decrease812→464, programmed payload1.131GB→674.7MB; these are descriptor counts,
not physical-traffic measurements. A public16/8/8 candidate compiles until a
memtile needs7 MM2S channels with capacity6; it has no execution result.
Host-inclusive timing excludes source-image feature preprocessing and fitting;
it covers execution of the complete trained classifier including copies/launch.
Only the ongoing official32B download remained as background IO during timing.

The qualified baseline archive is `elm-full-qualified-native-baseline-v1.tar.gz`,
96,490,198 bytes,940 members readback-verified,SHA256
`6d03a6f2b2dc97fd784e7bc1df4f87e11c006f0d97478182cafb9a6e3fe89e3b`.
The dependent trace/native-allocation supplement is
`elm-native-allocation-trace-followup-v1.tar.gz`,19,434,480 bytes,602 members
readback-verified,SHA256
`06c28a3ad092d3587c9eaa050d806060c1ed4746d9ffb4a99ea926b4f969bc8f`.
Both are in the durable triage directory with adjacent readout/receipt JSONs.
This is a useful negative control for the proposed motivation: native STREAM
can resolve much of the observed stage imbalance on a real complete application.


### NLM matched-padding stronger-native control (2026-12-01)

The earlier NLM comparison now has the missing stronger-native control.
All three arms use66304 physical query rows, including768 zero padding rows,
and the same65536 real image pixels and65536 keys.66304 is divisible by both
256 and224, so mappings share exactly the same physical work. Real Q rows,K,V,
and FP32/ideal/staged reference prefixes are byte-identical to v2. Padding Q
is zero in every column, including the formerly constant feature; its reference
is the uniform mean of quantized BF16 V. Real-row error/PSNR gates remain separate
from padding gates, avoiding dilution of real error by padding. Two qualification
calls per arm pass all frozen gates and produce the same full2121728-element
raw hash. Real PSNR remains29.2173dB; padding maxabs.0016769 is below.02.

| Same-work complete NLM | Execute median | Full-pipeline median |
|---|---:|---:|
| A: native8/8/8, M32 | 1656.949 ms | 1695.842 ms |
| C: manual16/8/8 local row join | 834.207 ms | 873.718 ms |
| E: repaired-native14/7/7, M16 | 961.328 ms | 1002.152 ms |

A1/C1/E/C2/A2 uses2 warmups+8 measured calls per arm under one exclusive lock.
All50 complete physical outputs are bit-identical. A drift is.0042%, C drift
.0121%. The stronger E shrinks A/C1.986× to E/C1.152× execute and1.147× full
pipeline. E retains its native mapping, kernels, loops and runtime, with the
previously diagnosed seven FIFO-depth and14 per-query-state-buffer correctness
repairs. It uses28 cores and296 parameter waves; C uses32 cores and259 waves.
Generated payloads are6,228,787,200 bytes for E and5,452,840,960 for A/C, not
measured physical DDR traffic. Core count, tile shape/grouping and rereads differ,
so the remaining15.2% cannot be assigned solely to graph expressiveness or
communication. Neither C nor E is Orbit-generated, and this is the strongest
investigated native control, not a global optimality claim.

A separate agent verified the actual arrays and interpreted all three final
MLIR programs: each has556,198,264,832 QK MACs,139,049,566,208 PV MACs and
4,345,298,944 softmax elements. Review scripts, exact source hashes and limits
are retained. This result further weakens a general story based on default
stage allocation; larger all-pairs data alone does not make that story stronger.

The self-contained archive `nlm-matched-padding-strong-native-v1.tar.gz` includes
all materialized inputs/references, compiled objects, raw qualification outputs,
50 timing samples, exact source snapshots and independent review. It is
30,565,608 bytes,1135 members readback-verified,SHA256
`520e9697559bde02af70bbb039b63f84838bf7e47c8b5ae834a25eef4598cfdf`.
Its method provenance points to v2 reference SHA256
`7f88f3e3a154a9a275612bbeca2da2abb8c29511614da28fef9565f5e2dea640`;
no external prior archive is needed to inspect this control's materialized data.


### Complete pretrained 32B CPU qualification and AIR feasibility (2026-12-01)

The dense branch now has actual complete pretrained inference, superseding the
previous download-pending checkpoints. All five official GGUF shards passed
full-file SHA256 checks at revision a15e3cc10f8bbb2c0af6f8f1f34a32e3b060c09d.
All771 tensor headers were then strictly validated from the complete files.
The official Q4_0 release is mixed:449 Q4_0 matrices, one Q6_K output head,
and321 F32 norm/bias tensors. Tensor payload18,634,252,288 bytes plus headers
and alignment5,978,784 bytes equals the full18,640,231,072-byte release.
Do not convert the head toQ4 and describe that as the same numerical model.

The fixed llama.cpp CPU runner executed all64 layers of Qwen2.5-32B-Instruct
with D5120, FFN27648, Q40/KV8 and all152064 vocabulary logits. This is one
qualification request:46 prompt tokens and8 generated outputs, context512,
8 CPU threads, mmap, F16 KV and no weight repacking. It is not a completed
natural-language answer or a steady-state benchmark. Output begins
"Running a large language model (LLM". Every one of1,216,512 saved F32 logits
is finite, and each recorded token matches its full-vocabulary greedy argmax.
This verifies execution/capture consistency, not independent BF16 fidelity.

| Complete CPU request measurement | Observed value |
|---|---:|
| Model load, separate from request | 9957.29 ms |
| 46-token prefill | 7601.59 ms |
| Seven decode evaluations, total | 20814.5 ms |
| Decode evaluation median | 2848.64 ms/token |
| Request wall, including logit capture | 28455.6 ms |
| Full-logit/text capture, total | 16.0184 ms |
| Physical reads during seven decode evaluations | 25,862,238,208 bytes |

Each decode evaluation incurs2.525–4.206GB of process-attributed physical
storage reads and28,406–35,103 major faults. The prefill reads11.860GB.
Maximum sampled RSS is17,675,600KiB and sampled anonymous swap44,316KiB;
the256MiB swap abort guard is not reached. There is substantial paging during
evaluation, but these counters do not isolate storage's fraction of wall time.
SHA verification immediately preceded loading, so this is not a controlled
cold-cache experiment. A single request supplies no repeatability or resident
throughput result. No STREAM/NPU/Orbit speedup is established by this CPU run.

All raw logits, token text/events, execution logs, contracts and their history,
full-header logical graph, official download hashes, scripts and minimal runner
runtime are preserved in qwen32b-complete-cpu-qualification-v1.tar.gz in the
existing durable triage directory. Its78 members passed size/SHA256 readback;
archive10,468,566 bytes, SHA256
66c122cc7b611e229ef268d6b42db712f78b60b2c37a2b567d10d9e87eb7a849.
The18.64GB model payload and full llama.cpp build tree are deliberately excluded;
exact official revision/hash receipts and source revision identify those inputs.
Full saved logits SHA256 is
c6402d42f75790bc233cb993b0b9e8c20f12cad0f709d6ef574ddaf146bdffcb.

A separate bounded audit of the local MLIR-AIR fused_decode snapshot tested
original32B dimensions at context32768 without weights or board execution.
A registry-only paired configuration hits the DSL's65KiB live-buffer guard.
The existing PAIR_ROWS1 alternative, with corresponding phase/vocabulary chunk
counts, generates and verifies a208,220-byte AIR module. It retains64 decoder
waves, D5120/F27648, true40 Q heads/KV8, and152064 vocabulary entries plus1536
padding rows. Existing weight grouping gives eight2,437,939,200-byte decoder
BOs, and existing KV grouping gives two4GiB BOs. Thus neither default paired
allocation nor the4GiB grouping issue establishes a general capability gap.

IR verification is not executable-model qualification. In the tested2x4x1
attention geometry, GQA5 is padded to8 with2 KV heads per CU. The actual QK
kernel has out[4] but loops over five heads; PV normalization has invl[8] but
uses padded indices up to12. These are concrete source-level incompatibilities,
not observed compiler/runtime failures. The alternative1x8x1 geometry would
use8 CUs and satisfy its <=8 padded-head assertion; its placement is untested.
The successful IR also requests60KiB RMS private buffers plus6KiB stack, whose
physical placement remains unqualified. Mixed Q6_K head support and the earlier
GGUF FP16-scale versus packed BF16-scale arithmetic difference remain unresolved.
No provider/kernel/vendor code was changed, no NPU program compiled or run, and
runtime masks/head ordering/full logits were not verified by this IR audit.
These are adaptation obligations, not demonstrated STREAM performance bottlenecks.

Both probes and exact source snapshots are in
 air-qwen32b-config-feasibility-v1.tar.gz (1,029,872 bytes,36 members all verified),
SHA25640ab7f1ad644a7c3e5273353c3cfbd3b3521aad35c26686d233bc0a34304f7e2.
The broader motivation remains unproven: stronger native controls close most
of the complete-app allocation gap, and the32B CPU/AIR findings have not yet
provided a matched full-inference STREAM comparison.


## 32B component qualification and larger complete ELM follow-up

The original Qwen2.5-32B GGUF geometry is now registered in the isolated AIR
worktree `/home/shiran/.codex/worktrees/qwen32b-rms-buffer-reuse/mlir-air`.
This does not establish complete NPU inference or an Orbit/STREAM advantage.

- Real `blk.0.ffn_gate.weight`, 27648 by 5120: all 27648 NPU outputs pass the
  frozen rtol 0.016 / atol 0.0015 gate, twice with identical outputs. Original
  Q4_0 codes are preserved; FP16 scales are explicitly rounded to BF16.
  The actual decode kernel uses BF16 vector MACs, not BFP16 matrix multiply.
- Attention: all 40 heads pass seven cases in the production 4-CU, 2-KV/CU
  layout. A static-scratch wrapper retains original logical math and permits
  the shared 6144-byte stack. Full outputs match the prior eight-worker
  qualification bit for bit, including masking and repeated calls.
- RMS: explicit allocation reuse reduces eight distinct K-wide buffers to
  five. Actual AIR lowering, ELF addresses, and five board cases verify the
  sequence with 51200 buffer bytes and 6144 reserved stack bytes. Final
  residual maximum absolute error is 0.03125 under the unchanged gate;
  repeated execution is bit-identical, but CPU-reference output is not.
- Original Q6_K CPU head: mmap only the original 638668800-byte tensor and
  compute all 152064 logits from a synthetic 5120-element hidden vector.
  Outputs are finite and repeat identically. This has not consumed a real
  integrated decoder hidden vector; GGML Q8_K activation quantization remains
  part of the reference computation. Final RMSNorm integration is still open.

The first actual full-shape, 64-layer decoder compilation (context 512,
existing wave range 0 through 63, Q4 vocabulary waves excluded for the declared
Q6_K CPU head) fails in AIR-to-AIE with `aie.mem op has more than 16 blocks`.
The module itself verifies. Diagnosis identifies the RoPE core at (2,3):
14 QKV input blocks, one LUT block, one Q output, and two KV append blocks
require 18 local DMA blocks, exceeding 16. A model-specific whole-QKV receive
can reuse an existing generator path to reduce the 14 input blocks to one;
its full compilation and packet/runtime semantics are still under validation.
No ELF or complete inference is claimed from the first attempt.
Evidence: `/tmp/orbit-qwen32b-full-decode-compile-v1/build-result.json`.
Complete prefill, decoder runtime/KV handoff, final norm/head integration,
32-output model acceptance, and whole-request profiling remain required.

A separate complete Pavia image classification branch expands the ELM hidden
width from 4096 to 16384 on the same 207400 real pixels and train/test split.
Held-out accuracy improves from 89.7777% to 91.4297%. All physical rows have
FP32 and staged-BF16 references, prepared in 273.3 MiB peak RSS without storing
the 6.811 GB hidden matrix. Two native STREAM 14/7/7 layouts retain equal work
and core counts while generated weight DMA decreases from 2432696320 to
1216348160 bytes. Both compile and pass full-output checks. The A/B/A batch
(2 warmups and 8 measurements per arm) measures bracketed A at 645.2153 ms
execute / 653.6373 ms host-inclusive, versus B at 652.1000 / 659.3580 ms.
B is 1.067% slower in execute and 0.875% slower host-inclusive; A2/A1 drift
is 0.1144%. All 30 complete outputs are bit-identical. Reduced generated
weight payload does not yield a speedup here. No actual DRAM counter or
compute-fraction attribution is inferred from descriptors, and tiling changes
alongside traffic. This is a negative test of the weight-reload hypothesis,
not an Orbit advantage. Evidence root: `/tmp/orbit-stream-elm-wide-v1`.

Durable component archives reside in the existing STREAM bottleneck triage
evidence directory: `qwen32b-real-projection-npu-qualification-v1.tar.gz`,
`qwen32b-attention-physical4cu-v1.tar.gz`,
`qwen32b-rms-buffer-reuse-qualification-v1.tar.gz`, and
`qwen32b-original-q6k-cpu-head-v1.tar.gz`. Each archive has verified member
hashes and an adjacent receipt. These complement the earlier complete CPU
32B request; they do not replace the missing integrated NPU model gate.


### Full 32B prefill qualification and decoder build follow-up

The complete 64-layer decoder now compiles into an ELF. Whole-QKV receive
reduces RoPE descriptors from 18 to 5. For this declared CPU-Q6-head deployment,
removing the unreachable vocabulary RMS arm removes its output-channel merge
staging buffer: five K-wide buffers and a 6144-byte stack now fit. The other
26 core bodies and the runtime ABI remain unchanged. The repository build
entry reproduces ELF SHA256
`5c3244eb3b8a65997eecdee13b47709671c61b162462e9bcb116b0ace4c640dc`.
Eight absolute-layer-range ELFs also compile; their 27 core binaries and three
CDO binaries match across ranges. This enables a bounded runtime design with
one 2437939200-byte weight slot and 2574753792 bytes of main BOs, instead of
materializing both a 19.5035 GB host array and an equal-sized device BO set.
Real grouped decoding and its numerical acceptance are still pending.

The original full 32B model has now completed one actual 46-token prefill using
NPU BFP16 GEMM/attention, the shared CPU elementwise/norm operations, and the
original Q6_K CPU head. The frozen first-token mutual-top-5 check passes against
the saved same-input official-GGUF CPU result: both top-five lists are
`[18990, 32, 1249, 4498, 34253]`. All 152064 logits, all 64 layers' full hidden/KV
states, and 704 GEMM/attention output checks are finite. Full-logit cosine is
0.99920655 and relative L2 is 0.04915565 as diagnostics, not substituted gates.
This is one full-prefill first-token qualification, not the required 32-output
gate or full NPU decoding.

The 120.734-second qualification wall time includes on-demand weight preparation:
89.535 seconds reading/packing, 28.206 seconds creating/writing/synchronizing
weight BOs, and 2.536 seconds in layer compute scopes. These are host timing
boundaries; device waits are not total device execution. The run writes about
19.900 GB through transient packed part files while keeping peak RSS at
2017076 KiB with no process swap. It retains no full packed model. This reveals
a concrete cost in this adapter, not a STREAM runtime bottleneck. The run is
not a stable benchmark or a fair speedup comparison with the earlier CPU
prefill. A separate direct-to-BO packing implementation is being developed
with byte-equivalence checks before a matched timing comparison.

Durable evidence: `qwen32b-full-decode-compile-v3.tar.gz` and
`qwen32b-complete-prefill-firsttoken-qualification-v1.tar.gz` in the existing
triage directory. The passed-only KV handoff remains at
`/tmp/orbit-qwen32b-prefill-adaptation-v1/full-qualification/decode-handoff.json`.


## 32B direct-packing prefill and 32-output reference follow-up

The v2 prefill removes temporary packed-weight files and packs directly into
mapped weight BOs, with activation-buffer reuse across layers. All 576 packed
parts (19,865,272,320 bytes) match the v1 shared packer byte for byte. The complete
64-layer, 46-token NPU GEMM/attention plus declared CPU operations passed the
same first-token gate. Full logits, final hidden, normalized hidden, all-layer
K/V, and retained layer-7 hidden are byte-identical to v1. This is still one
prefill output, not the complete 32-output deployment gate.

The observed v2 complete request took 67.508 s (prefill including streaming
packing 67.149 s), compared with v1 121.119 s (120.734 s). v1 experienced resource
competition, so these two qualification runs are not a controlled speedup
measurement. v2 process write_bytes fell to 14,704,640 from 19,900,166,144;
peak RSS was 855,696 KiB with no process swap. Its dominant measured stage is
still direct read/packing, 61.368 s, followed by BO creation 2.477 s, BO sync
0.1785 s, layer scopes 2.845 s, and original CPU Q6_K head 0.0151 s. Device-wait
accumulation is not total device execution time. This exposes the current AIR
adaptation's host packing overhead, not a demonstrated STREAM bottleneck.

Eight range ELFs preserve the full 64-layer geometry while sharing one
2,437,939,200-byte weight slot. The first range (layers 0–7, position 46) passed
two actual runs: all 5120 hidden values finite and bit-identical between runs,
with exact intended KV append scope across all 64 layers. This is runtime sanity,
not model numerical acceptance. A missing installed Python scratchpad binding
was resolved with the installed C++ API; its core parameter readback is encoded
(value shifted left two bits), and the small no-kernel capability check passed.
Complete 64-layer decode and the full model gate remain pending.

The original pinned CPU binary has now produced 32 full-vocabulary output rows
for the same 46-token prompt, without EOS. All logits are finite and their argmax
matches the recorded tokens; the first eight rows are byte-identical to the
previous reference. Raw reference SHA256:
`e8642c55f83eea6a2ebc58fa8502447c1337f0bf209920c6adee684f16dd89ed`.
The repository's copied reference source rebuilds to the exact same executable
SHA256 `5af503882849c4bcbe2565cde8fb782ff9b617802f22b6bd614c233f24919915`.
The original quantized release is the reference; BF16-model fidelity is not
established. The new reference run's changing page-fault/read behavior also
precludes interpreting its timings as a controlled comparison with the earlier
8-output run.

Reproducible source is being collected in the attached AIR worktree at
`programming_examples/llms/qwen25_32b_gguf/`; the original Orbit logical importer
does not yet constitute executable Orbit lowering. No Orbit-over-STREAM claim
follows from these deployment and host-packing results.


## CPU/NPU system scope and corrected 32B quantization mode

The local machine reports Ryzen AI 9 HX 370, an amdxdna accelerator at PCI
0000:66:00.1 (1022:17f0, revision10). Frozen STREAM explicitly targets the Strix
XDNA2 npu2 4x8 compute array; this is the relevant real-silicon platform, not an
FPGA-only target. AIE2P provides nonlinear hardware instructions and LUT support;
softmax and sigmoid need not run on the host. The current AIR decoder uses LUT
exp and activation functions. Any CPU/NPU partitioning experiment must account
for loss of fusion, layout/precision conversion, ownership and synchronization,
even where physical DRAM is shared.

STREAM already models heterogeneous cores, memories, bandwidth and layout.
The scoped audit of frozen commit 51e444e307a4a3c1b2e49dae9c3088741894edd8 found
only the AIE2 execution codegen registration, not a complete CPU task runtime or
host cache/sync cost implementation. Shared-memory transfer branches set zero
cycles for object-FIFO lowering semantics; this is not evidence that their
model falsely measured CPU/NPU synchronization at zero. Joint CPU/NPU region
placement, data residence and overlap is a hypothesis to evaluate against
strong fused-NPU, optimized-CPU and manual-hybrid baselines. The ELM candidate
will permit AIE core reallocation when CPU offload frees cores and will count
all hidden-state DDR traffic. No novelty or performance advantage is established.

The first complete streamed32B decode executed all64 layers but FAILED the
unchanged numerical gate at row1: candidate token113290 vs reference264,
cosine0.1375 despite finite outputs and correct KV append scope. A complete
47-token prefill independently passed CPU row1, exposing the earliest divergence
at layer0 K/V, before attention. Code review found that the decoder build omitted
-DQ4_0 while its packed weights used signed two's-complement nibbles. The shared
projection kernel consequently used unsigned affine Q4. An independent host
unsigned interpretation reproduced old actual V (cosine0.999933/relL2 0.01158).
The prior standalone projection qualification had explicitly supplied -DQ4_0.
This was our integration bug, not a STREAM bottleneck.

The repository builder now explicitly selects signedQ4_0 and checks actual
preprocessor macros; its evidence includes kernel headers and build source.
Only proj_qmm.o changes; RMS, GLU, RoPE and attention objects remain byte-identical.
The corrected actual layer0 ran twice with bit-identical results and correct KV
write scope: hidden cosine0.999852/relL2 0.01736, K relL2 0.00627, V relL2 0.00786
against the qualified47-token prefill. These are diagnostic checks, not the full
model gate. Eight signed rangeELFs have now been rebuilt; old unsigned ELFs are
explicitly ineligible for deployment. Full64 row1 and32-output requalification
remain pending at this checkpoint.

Hardware/system evidence: /tmp/orbit-stream-cpu-npu-system-scope-v1/readout.json.
STREAM scope audit: /tmp/orbit-stream-multiapp-route-audit-v1/readout.json.
Signed layer0 evidence: /tmp/orbit-qwen32b-runtime-streaming-v1/signed-layer0-qualification/result.json.
