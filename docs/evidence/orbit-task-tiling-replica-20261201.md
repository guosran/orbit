# Task counter tiling and independent replicas

The public source materializer previously required every read and write to use
all counters at identical tensor rank. That excluded matrix M/N output splits,
K input/reduction splits, broadcasting, and transposed output coordinates.

The materializer now derives a bounded direct projection/permutation of counter
coordinates for each actual indexed access. A selected axis present in every
output gives disjoint output rectangles. Independent replicas require this
proof and no scalar loop-carried recurrence. Output-only axes (broadcasting)
are valid; input-only reduction axes are never independent replicas.

Tiling an axis absent from every output creates ordered state handoffs: each
child consumes the preceding child's write state, and the final state replaces
the original output. There is no overlapping-region join, partial-reduction
combiner, reassociation, or duplicated reduction seed. This preserves the
increasing accumulation order for every complete output coordinate. Global
scalar recurrence tiling retains the outermost-axis restriction to preserve the
complete lexicographic sequence.

Aliasing remains conservative: distinct roots need a no-alias/allocation proof;
exact same-root reads must use the exact output coordinate map. Complex address
expressions, multiple stores to one output, nested body regions, mismatched
multi-output maps, mixed disjoint/overlapping output slots, and unknown effects
remain unsupported. Direct output loads are allowed for actual accumulation
domains; pointwise in-place tasks still declare their input read state.

`analyzeTaskflowPartitionAxes` exposes actual input/output axis dependence,
output-dimension mapping, bounds, independent-output eligibility, and ordered
tiling requirements to source graph search. Source action enumeration consumes this classification directly, avoiding
trial proposals for known illegal reduction replicas. The matrix contract checks
that all three counter axes generate tiling actions while only M/N generate
replicas, with no unsupported-action diagnostics. Access classification does not
claim a physical placement/concurrency proof. Independent replicas retain the
existing explicit hierarchical resource obligation.

`taskflow-source-matrix-axes.cpp` executes normalized affine IR with scalar f32
rounding. Its oracle compares source and materialized candidates for 5x7x9
matrix accumulation into transposed C[N,M], uneven four-way M/N/K splits,
K-replica rejection, output-only broadcast axes, nonzero lower bounds, nested M
then K tiling, and both consumers of a shared intermediate. Existing public
factor/replay, alias, read-completion, multi-output and hierarchy tests remain
part of the required regression checks. Build/test results are recorded by the
integrating agent after the shared build completes.

Validation: the integrated `taskflow-source-matrix-axes-test` passed on
2026-12-01, including generic-analysis admission and the independent scalar
oracle. Existing `taskflow-source-tiling-test` and
`taskflow-source-replica-test` also passed with
`tiling-task-public-factors.mlir`. Negative-test diagnostics are intentional.

The generic materializer handles source Taskflow counter axes. Retained nested
affine K loops inside a hyperblock remain outside this contract; they are not
silently treated as independently replicable axes.

## Counterexample review

A second projected-out reduction R before K invalidates arbitrary K task
partitioning: moving K tile selection outside the task changes per-output
order from R0/all-K then R1/all-K into Ktile0/all-R then Ktile1/all-R. The
floating-point fixture gives 3.5 versus 7.0 for those orders. Ordered task tiling
therefore accepts only the outermost reduction axis whose extent exceeds one;
inner reduction axes with a preceding nontrivial omitted axis fail closed.
Output-axis partitions remain legal because those coordinates have independent
storage. A new dual-reduction test executes legal outer-R partitions and
rejects inner-K partitions.

Projected output rectangles may be written repeatedly over omitted reduction
axes. Their joins authenticate the rectangle of actual stores, while the
materializer separately proves same-coordinate memory dependence and preserves
per-output reduction order. Multiple output slots must use the same coordinate
map, have distinct storage, and agree on whether a selected axis partitions
outputs or requires ordering. Different output permutations across slots,
mixed output/accumulation axes, indirect indexing, nested retained affine K,
and parallel partial reductions with a combiner are not supported.

Input, intermediate, and output dimension coverage here means direct source
counter-coordinate projections: input-only K, output-only broadcast M, shared
input/output M/N, and a producer output consumed by two independently
partitionable consumer tasks. The original tensor storage remains the source
root; this is iteration-domain subdivision with exact access-region facts,
not arbitrary physical tensor slicing. Producer fanout is preserved through a
full completion join; this change does not add producer-consumer tile streaming
or remove that completion barrier.
