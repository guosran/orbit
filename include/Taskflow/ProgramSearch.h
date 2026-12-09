#ifndef ORBIT_TASKFLOW_PROGRAM_SEARCH_H
#define ORBIT_TASKFLOW_PROGRAM_SEARCH_H

#include "Taskflow/ConstraintSearch.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace orbit::taskflow {
struct ProgramSearchChoice {
  std::string id;
  llvm::json::Value binding = nullptr;
};
struct ProgramSearchDimension {
  std::string id, scope, status, reason;
  std::vector<ProgramSearchChoice> choices;
};
// A local compatibility table, never a catalogue of priced complete plans.
struct ProgramSearchConstraint {
  std::vector<size_t> dimensions;
  std::vector<std::vector<int64_t>> allowedTuples;
};
// A dimension is meaningful only if at least one source choice is selected.
// Otherwise its canonical value is zero. This is a declared domain constraint,
// not an inferred performance equivalence or a cache of measured prices.
struct ProgramSearchActivationTerm {
  size_t dimension = 0;
  std::vector<int64_t> choices;
};
struct ProgramSearchActivation {
  size_t dimension = 0;
  std::vector<ProgramSearchActivationTerm> anyOf;
};
struct ProgramSearchSpace {
  std::vector<ProgramSearchDimension> dimensions;
  std::vector<ProgramSearchConstraint> constraints;
  std::vector<ProgramSearchActivation> activations;
};
struct ProgramSearchEvaluation {
  bool feasible = false;
  // False means a checker/provider could not decide; it is not a proof of
  // infeasibility and prevents an exhaustive optimality claim.
  bool feasibilityKnown = true;
  std::optional<double> costMs;
  std::string message;
  llvm::json::Value result = nullptr;
  std::string sourceMLIR;
};
// A cheap ordering hint for a legal complete assignment, never an evaluator
// result, feasibility proof or bound on measured execution cost.
struct ProgramSearchPrediction {
  std::optional<double> predictedCostMs;
  std::string model;
  std::string message;
  llvm::json::Value details = nullptr;
};
struct ProgramSearchOptions {
  double wallSeconds = 600;
  int64_t maxEvaluations = 2048, maxVariables = 100000;
  int64_t maxConstraints = 500000;
  // Independently bounds compatibility+activation payload cells and, when
  // ranking is enabled, candidatePoolSize * dimensionCount retained assignment
  // cells. With priced-source local coverage it independently bounds the extra
  // sum(choice counts) counter cells. These are separate storage caps.
  int64_t maxTupleCells = 1000000;
  // Keep typed callers and JSON parsing on the same bounded solver contract.
  // Seeds are nonnegative signed integers; workers are in [1,16].
  int workers = 1, seed = 0;
  // Proposal ordering only. Adaptive alternates full-domain coverage with
  // nearest unchecked assignments around the best completely checked plan.
  // It never removes assignments or predicts their execution cost.
  // "multiscale-neighborhood" additionally alternates coordinate preferences
  // with soft moves of an entire dimension.scope group. Within that group
  // only choice coverage is penalized; changes outside remain legal.
  std::string proposalPolicy = "coverage";
  // Optional local ordering only; requires a neighborhood proposal policy.
  // "attempt" preserves the original exposure objective. "priced-source"
  // minimizes Hamming preference, same-context measured priced exposure of
  // changed choices, then positive source-order rank, in that strict order.
  // Unchanged center choices contribute zero. Global attempts, feasibility,
  // incumbent prices, domain exclusions and exhaustion remain unchanged.
  std::string localCoveragePolicy = "attempt";
  // Optional context coordinate for neighborhood ordering. Each choice keeps
  // its best measured, known-feasible, finitely priced center, independently
  // of the global winner. Rotate non-singleton contexts with independent
  // mode/scope cursors. This is a soft preference, never a domain restriction;
  // global coverage and the measured global objective remain unchanged.
  // Requires a neighborhood policy; index zero is valid.
  std::optional<size_t> proposalContextDimension;
  int globalCoveragePeriod = 3;
  // Proposal ordering is not the workload objective. Do not spend the whole
  // campaign proving the best coverage/Hamming score. Accept a feasible
  // proposal at this soft per-solve limit; if none is found, retry once as
  // pure satisfiability with the same cap and remaining shared wall budget.
  double proposalSolveSeconds = 1.0;
  // Optional ranking of a bounded pool of legal solver proposals. The zero
  // baseline is always measured first. A size of one disables prediction and
  // preserves the original proposal/check ordering. Larger pools require a
  // predictor; unknown/nonfinite/negative hints fall back to FIFO. Every Nth
  // selection explores the oldest pending proposal, regardless of its score.
  int candidatePoolSize = 1;           // [1,64]
  int predictionExplorationPeriod = 5; // [2,1024]
  std::function<ProgramSearchPrediction(const std::vector<int64_t> &)> predict;
  // Checked between construction, synchronous solves and checker callbacks.
  // An in-flight solver, predictor or backend/device callback is not interrupted.
  std::function<bool()> stopRequested;
};
struct ProgramSearchResult {
  ConstraintSearchStatus status = ConstraintSearchStatus::Unknown;
  bool hasBest = false;
  std::vector<int64_t> bestAssignment;
  ProgramSearchEvaluation bestEvaluation;
  llvm::json::Object report;
};
using ProgramSearchEvaluator =
    std::function<ProgramSearchEvaluation(const std::vector<int64_t> &)>;

// Validates and bounds the input domain, then checks the all-zero baseline
// before constructing the solver model. Oversized input domains are rejected
// before callback execution. Uses one model with integer choice
// variables and excludes each proposed assignment, retaining unmeasured pool
// entries until checked. Only measured costs choose the incumbent. No additive
// cost surrogate is inferred. Wall quota is shared by construction, solver,
// prediction and evaluator callbacks;
// callbacks are synchronous/nonpreemptive and may exceed this soft quota.
ProgramSearchResult searchProgramSpace(const ProgramSearchSpace &,
                                       const ProgramSearchEvaluator &,
                                       const ProgramSearchOptions & = {});
} // namespace orbit::taskflow
#endif
