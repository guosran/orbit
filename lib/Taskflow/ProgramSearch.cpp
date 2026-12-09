#include "Taskflow/ProgramSearch.h"
#include "Taskflow/detail/ProgramSearchLocalCoverage.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#ifdef ORBIT_HAS_ORTOOLS
#include "ortools/sat/cp_model.h"
#include "ortools/sat/cp_model_solver.h"
#include "ortools/sat/sat_parameters.pb.h"
#include "ortools/util/sorted_interval_list.h"
#endif

namespace orbit::taskflow {
ProgramSearchResult searchProgramSpace(const ProgramSearchSpace &space,
                                       const ProgramSearchEvaluator &evaluate,
                                       const ProgramSearchOptions &options) {
  using Clock = std::chrono::steady_clock;
  namespace j = llvm::json;
  const auto start = Clock::now();
  auto milliseconds = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };
  auto remaining = [&]() {
    return options.wallSeconds - milliseconds(start) / 1000.;
  };
  ProgramSearchResult result;
  j::Array evaluations, solves, dimensions, predictions;
  struct PendingCandidate {
    std::vector<int64_t> assignment;
    ProgramSearchPrediction prediction;
    size_t traceIndex = 0;
  };
  std::vector<PendingCandidate> pending;
  const bool rankingEnabled = options.candidatePoolSize > 1;
  int64_t predicted = 0, unknownPredictions = 0;
  int64_t explorationSelections = 0, pendingPeak = 0;
  std::optional<int64_t> pendingAssignmentCellBound = 0;
  double predictionMs = 0, predictionDeadlineOverrunMs = 0;
  std::optional<ConstraintSearchStatus> generationStopStatus;
  std::string generationStopReason;
  int64_t checked = 0, feasible = 0, unknownCosts = 0, unknownFeasibility = 0;
  int64_t variableCount = 0, constraintCount = 0;
  double callbackMs = 0, solveMs = 0, buildMs = 0;
  double callbackDeadlineOverrunMs = 0;
  bool exhausted = false;
  bool evaluationQuotaExhausted = false;
  std::vector<std::vector<int64_t>> exposures;
  std::vector<size_t> scopeGroups;
  std::vector<std::string> scopeNames;
  struct ContextCenter {
    double costMs = 0;
    // Reuse the existing evaluation trace; do not retain another assignment
    // or copy the potentially large evaluator result for each context.
    size_t evaluationIndex = 0;
    bool singletonProved = false, nextBlock = true;
    size_t nextScope = 0;
  };
  std::map<int64_t, ContextCenter> contextCenters;
  std::optional<int64_t> lastContext;
  int64_t bestCall = 0;
  double contextAnalysisMs = 0;
  int64_t selectorCount = 0, tupleCells = 0, activationCells = 0;
  int64_t pricedCoverageCells = 0;
  const char *localCoverageBuildPhase = "not-started";
  const bool pricedLocalCoverage = options.localCoveragePolicy == "priced-source";
  bool cancelled = false;
  auto cancellationRequested = [&] {
    if (options.stopRequested && options.stopRequested())
      cancelled = true;
    return cancelled;
  };
  auto finish = [&](ConstraintSearchStatus status, const std::string &reason) {
    if (cancelled)
      status = result.hasBest ? ConstraintSearchStatus::Feasible
                              : ConstraintSearchStatus::Unknown;
    result.status = status;
    auto &r = result.report;
    r["algorithm"] = "joint-cp-sat-branch-and-check";
    r["complete_plan_prepricing"] = false;
    r["objective"] = "full-checked-evaluator-cost-ms";
    r["solver_objective"] =
        "proposal ordering only; not latency or a cost surrogate";
    r["proposal_policy"] = options.proposalPolicy;
    r["local_coverage_policy"] = options.localCoveragePolicy;
    if (pricedLocalCoverage)
      r["local_coverage_build_phase"] = localCoverageBuildPhase;
    r["local_priced_coverage_cell_bound"] = pricedLocalCoverage
        ? j::Value(pricedCoverageCells) : j::Value(nullptr);
    r["local_coverage_cell_policy"] =
        "priced-source independently bounds sum(choice counts) by max_tuple_cells; one temporary table, not one per context";
    r["local_coverage_objective"] = pricedLocalCoverage
        ? "strict Hamming, same-context measured priced exposure of changed choices, positive source-order rank; global uses all attempts; no independent-scope coverage claim"
        : "legacy attempt exposure objective";
    r["proposal_context_dimension"] = options.proposalContextDimension
        ? j::Value(int64_t(*options.proposalContextDimension)) : j::Value(nullptr);
    r["proposal_context_policy"] =
        "round-robin measured priced non-singleton family centers; bootstrap from measured global incumbent when none is eligible; soft preference only; independent mode and scope cursors";
    r["proposal_context_singleton_proof"] =
        "each non-context coordinate has one choice or a nonempty context-conditioned compatibility projection equal to the measured center; other cases remain eligible";
    r["proposal_context_analysis_ms"] = contextAnalysisMs;
    j::Array centers;
    for (const auto &[context, center] : contextCenters)
      centers.push_back(j::Object{{"context", context},
          {"center_evaluation_call", int64_t(center.evaluationIndex + 1)},
          {"cost_ms", center.costMs},
          {"singleton_proved", center.singletonProved}});
    r["proposal_context_centers"] = std::move(centers);
    r["prediction_enabled"] = rankingEnabled;
    r["candidate_pool_size"] = options.candidatePoolSize;
    r["prediction_exploration_period"] = options.predictionExplorationPeriod;
    r["prediction_policy"] =
        "lowest valid predicted cost; periodic FIFO exploration; FIFO unknown fallback";
    r["prediction_objective"] =
        "ordering only; measured evaluator cost selects best";
    r["prediction_calls"] = predicted;
    r["unknown_predictions"] = unknownPredictions;
    r["prediction_ms"] = predictionMs;
    r["prediction_preemptible"] = false;
    r["prediction_deadline_overrun_ms"] = predictionDeadlineOverrunMs;
    r["prediction_exploration_selections"] = explorationSelections;
    r["pending_candidates"] = int64_t(pending.size());
    r["pending_candidates_peak"] = pendingPeak;
    r["candidate_pool_assignment_cell_bound"] = pendingAssignmentCellBound
        ? j::Value(*pendingAssignmentCellBound) : j::Value(nullptr);
    r["pending_assignment_cells"] = pending.empty() ? int64_t(0)
        : int64_t(pending.size()) * int64_t(space.dimensions.size());
    r["pending_assignment_cells_peak"] = pendingPeak == 0 ? int64_t(0)
        : pendingPeak * int64_t(space.dimensions.size());
    r["pending_assignment_cell_policy"] =
        "max_tuple_cells independently bounds pool size times dimension count; separate from compatibility and activation payload";
    r["proposal_generation_stopped"] = generationStopStatus.has_value();
    r["proposal_generation_stop_reason"] = generationStopReason;
    r["prediction_trace"] = std::move(predictions);
    r["proposal_policy_description"] = options.proposalPolicy == "multiscale-neighborhood"
        ? "alternate global coverage, incumbent coordinate preference and round-robin scope-block preference; no hard neighborhood cutoff"
        : options.proposalPolicy == "adaptive-neighborhood"
        ? "alternate global choice coverage with nearest unchecked incumbent neighbors; no hard neighborhood cutoff"
        : "minimize sum of prior exposure counts of selected local choices";
    if (options.proposalContextDimension)
      r["proposal_policy_description"] = options.proposalPolicy == "multiscale-neighborhood"
          ? "global coverage plus rotating measured context coordinate/scope preferences; independent family cursors; no hard neighborhood cutoff"
          : "global coverage plus rotating measured context coordinate preferences; no hard neighborhood cutoff";
    r["global_coverage_period"] = options.globalCoveragePeriod;
    r["proposal_solve_seconds"] = std::isfinite(options.proposalSolveSeconds)
                                      ? j::Value(options.proposalSolveSeconds)
                                      : j::Value(nullptr);
    r["proposal_timeout_fallback"] = "bounded satisfiability; no assignment or optimality fabricated";
    j::Array scopeReport;
    for (const auto &name : scopeNames) scopeReport.push_back(name);
    r["proposal_scope_groups"] = std::move(scopeReport);
    r["status"] = constraintSearchStatusName(status);
    r["reason"] = cancelled ? "Requested stop" : reason;
    r["stop_requested"] = cancelled;
    r["solver_preemptible"] = false;
    r["has_best"] = result.hasBest;
    r["finite_domain_exhausted"] = exhausted;
    r["all_feasibility_known"] = unknownFeasibility == 0;
    r["all_feasible_costs_known"] = unknownCosts == 0;
    r["finite_domain_optimality_proved"] =
        status == ConstraintSearchStatus::Optimal;
    r["evaluations"] = checked;
    r["feasible_evaluations"] = feasible;
    r["unknown_cost_evaluations"] = unknownCosts;
    r["unknown_feasibility_evaluations"] = unknownFeasibility;
    r["cache_hits"] = 0;
    r["cache_misses"] = checked;
    r["cache_policy"] = rankingEnabled
        ? "proposed assignments excluded; pending retained; no repeat callbacks"
        : "evaluated assignments excluded; no repeat callbacks";
    r["model_variables"] = variableCount;
    r["model_constraints"] = constraintCount;
    r["model_build_ms"] = buildMs;
    r["solve_ms"] = solveMs;
    r["callback_ms"] = callbackMs;
    r["total_ms"] = milliseconds(start);
    r["wall_seconds"] = std::isfinite(options.wallSeconds)
                            ? j::Value(options.wallSeconds)
                            : j::Value(nullptr);
    r["budget_exhausted"] =
        evaluationQuotaExhausted ||
        (std::isfinite(options.wallSeconds) && remaining() <= 0);
    r["evaluation_quota_exhausted"] = evaluationQuotaExhausted;
    r["callback_preemptible"] = false;
    r["deadline_overrun_ms"] =
        std::isfinite(options.wallSeconds)
            ? std::max(0., milliseconds(start) - options.wallSeconds * 1000.)
            : 0.;
    r["returned_after_deadline"] =
        std::isfinite(options.wallSeconds) && remaining() < 0;
    r["callback_deadline_overrun_ms"] = callbackDeadlineOverrunMs;
    r["max_evaluations"] = options.maxEvaluations;
    r["max_tuple_cells"] = options.maxTupleCells;
    r["compatibility_tuple_cells"] = tupleCells;
    r["activation_constraint_count"] = int64_t(space.activations.size());
    r["activation_literal_cells"] = activationCells;
    r["inactive_choice_policy"] = "declared inactive dimensions fixed to zero; no prices inferred";
    r["dimensions"] = std::move(dimensions);
    j::Array coverage;
    for (size_t i = 0; i < exposures.size(); ++i) {
      j::Array counts;
      for (int64_t count : exposures[i])
        counts.push_back(count);
      coverage.push_back(j::Object{{"dimension", space.dimensions[i].id},
                                   {"choice_exposures", std::move(counts)}});
    }
    r["choice_coverage"] = std::move(coverage);
    r["evaluation_trace"] = std::move(evaluations);
    r["solve_trace"] = std::move(solves);
    if (result.hasBest) {
      j::Array assignment;
      for (auto value : result.bestAssignment)
        assignment.push_back(value);
      r["best_assignment"] = std::move(assignment);
      r["best_cost_ms"] = result.bestEvaluation.costMs
                              ? j::Value(*result.bestEvaluation.costMs)
                              : j::Value(nullptr);
    }
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
      r["process_peak_rss_kib"] = int64_t(usage.ru_maxrss / 1024);
#else
      r["process_peak_rss_kib"] = int64_t(usage.ru_maxrss);
#endif
    }
#endif
    // Include report construction in the observed soft-deadline accounting.
    const double finalMs = milliseconds(start);
    r["total_ms"] = finalMs;
    r["returned_after_deadline"] = std::isfinite(options.wallSeconds) &&
                                   finalMs > options.wallSeconds * 1000.;
    r["wall_budget_exhausted"] = std::isfinite(options.wallSeconds) &&
                                 finalMs >= options.wallSeconds * 1000.;
    r["budget_exhausted"] = evaluationQuotaExhausted ||
        (std::isfinite(options.wallSeconds) && finalMs >= options.wallSeconds * 1000.);
    r["deadline_overrun_ms"] =
        std::isfinite(options.wallSeconds)
            ? std::max(0., finalMs - options.wallSeconds * 1000.)
            : 0.;
    if (!std::isfinite(options.wallSeconds))
      r["wall_seconds"] = nullptr;
    return std::move(result);
  };

  if (!evaluate || !std::isfinite(options.wallSeconds) ||
      options.wallSeconds <= 0 || options.maxEvaluations <= 0 ||
      options.maxVariables <= 0 || options.maxConstraints <= 0 ||
      options.maxTupleCells <= 0 || options.workers <= 0 ||
      options.workers > 16 || options.seed < 0 ||
      !std::isfinite(options.proposalSolveSeconds) || options.proposalSolveSeconds <= 0 ||
      (options.proposalPolicy != "coverage" && options.proposalPolicy != "adaptive-neighborhood" &&
       options.proposalPolicy != "multiscale-neighborhood") ||
      (options.localCoveragePolicy != "attempt" && !pricedLocalCoverage) ||
      (pricedLocalCoverage && options.proposalPolicy == "coverage") ||
      options.globalCoveragePeriod < 2 || options.globalCoveragePeriod > 1024 ||
      options.candidatePoolSize < 1 || options.candidatePoolSize > 64 ||
      options.predictionExplorationPeriod < 2 ||
      options.predictionExplorationPeriod > 1024 ||
      (rankingEnabled && !options.predict))
    return finish(ConstraintSearchStatus::InvalidInput,
                  "Invalid options or evaluator");
  if (options.proposalContextDimension &&
      (*options.proposalContextDimension >= space.dimensions.size() ||
       options.proposalPolicy == "coverage"))
    return finish(ConstraintSearchStatus::InvalidInput,
                  "Context dimension requires an in-range coordinate and neighborhood policy");
  if (cancellationRequested())
    return finish(ConstraintSearchStatus::Unknown, "Requested stop");
  // Bound all task/choice-indexed allocation and table payload before making
  // exposure arrays or allocating ordered ID-validation sets. Rejected input
  // domains have no model and need not invoke the baseline callback.
  if (space.dimensions.size() > static_cast<size_t>(options.maxVariables) ||
      space.constraints.size() > static_cast<size_t>(options.maxConstraints) ||
      space.activations.size() > static_cast<size_t>(options.maxConstraints) - space.constraints.size())
    return finish(ConstraintSearchStatus::ModelLimit,
                  "Domain dimensions exceed model limits");
  // A retained assignment owns one cell per dimension. Validate the whole
  // configured lookahead before callbacks, independently of table/guard cells
  // and of the remaining evaluation quota. Division guards multiplication.
  if (rankingEnabled) {
    const int64_t dimensionCount = int64_t(space.dimensions.size());
    if (dimensionCount > std::numeric_limits<int64_t>::max() /
                             options.candidatePoolSize) {
      pendingAssignmentCellBound.reset();
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Candidate pool assignment cell count overflows");
    }
    pendingAssignmentCellBound = dimensionCount * options.candidatePoolSize;
    if (*pendingAssignmentCellBound > options.maxTupleCells)
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Candidate pool assignment cell limit exceeded");
  }
  // Bound the optional temporary table before callbacks or allocation, including
  // singleton dimensions. Do not multiply by the number of context families.
  if (pricedLocalCoverage) {
    const auto validationStart = Clock::now();
    auto validationFinish = [&](ConstraintSearchStatus status, const char *reason) {
      buildMs += milliseconds(validationStart);
      return finish(status, reason);
    };
    size_t operations = 0;
    for (const auto &dimension : space.dimensions) {
      const unsigned __int128 cells = static_cast<unsigned __int128>(pricedCoverageCells) +
                                      dimension.choices.size();
      if (cells > static_cast<uint64_t>(options.maxTupleCells) ||
          cells > std::numeric_limits<size_t>::max() / sizeof(int64_t))
        return validationFinish(ConstraintSearchStatus::ModelLimit,
                      "Priced local coverage cell limit exceeded");
      pricedCoverageCells = static_cast<int64_t>(cells);
      if ((++operations % 256) == 0 &&
          (cancellationRequested() || remaining() <= 0))
        return validationFinish(ConstraintSearchStatus::Unknown,
                      "Deadline during priced local coverage validation");
    }
    if (cancellationRequested() || remaining() <= 0)
      return validationFinish(ConstraintSearchStatus::Unknown,
                    "Deadline during priced local coverage validation");
    buildMs += milliseconds(validationStart);
  }
  for (const auto &dimension : space.dimensions) {
    if (dimension.choices.size() <= 1)
      continue;
    if (dimension.choices.size() >
        static_cast<size_t>(options.maxVariables - selectorCount))
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Choice selector count exceeds configured limit");
    selectorCount += static_cast<int64_t>(dimension.choices.size());
  }
  const int64_t baseConstraints =
      static_cast<int64_t>(space.constraints.size() + space.activations.size()) +
      (space.dimensions.empty() ? 0 : 1);
  if (static_cast<int64_t>(space.dimensions.size()) >
          options.maxVariables - selectorCount ||
      baseConstraints > options.maxConstraints ||
      selectorCount > (options.maxConstraints - baseConstraints) / 2)
    return finish(ConstraintSearchStatus::ModelLimit,
                  "Choice coverage model exceeds configured limit");
  for (const auto &constraint : space.constraints) {
    const size_t arity = constraint.dimensions.size();
    if (arity == 0)
      return finish(ConstraintSearchStatus::InvalidInput,
                    "Empty compatibility scope");
    if (arity > static_cast<size_t>(options.maxTupleCells) ||
        constraint.allowedTuples.size() >
            static_cast<size_t>((options.maxTupleCells - tupleCells) /
                                static_cast<int64_t>(arity)))
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Compatibility tuple cell limit exceeded");
    tupleCells += static_cast<int64_t>(arity) *
                  static_cast<int64_t>(constraint.allowedTuples.size());
  }
  // One target-zero literal plus the trigger choice literals per guard. Bound
  // these payloads together with compatibility tables before allocating sets
  // or solver clauses; an OR over 53 placements never expands their product.
  for (const auto &activation : space.activations) {
    if (cancellationRequested() || remaining() <= 0)
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline during activation payload validation");
    if (activationCells >= options.maxTupleCells - tupleCells)
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Activation literal cell limit exceeded");
    ++activationCells;
    for (const auto &term : activation.anyOf) {
      if (cancellationRequested() || remaining() <= 0)
        return finish(ConstraintSearchStatus::Unknown,
                      "Deadline during activation payload validation");
      // An empty term contributes no literal cells. Reject it immediately so
      // arbitrarily many malformed zero-size terms cannot bypass both the
      // payload cap and cancellation until the later semantic validation.
      if (term.choices.empty())
        return finish(ConstraintSearchStatus::InvalidInput,
                      "Empty activation trigger choice domain");
      if (term.choices.size() > static_cast<size_t>(options.maxTupleCells - tupleCells - activationCells))
        return finish(ConstraintSearchStatus::ModelLimit,
                      "Activation literal cell limit exceeded");
      activationCells += static_cast<int64_t>(term.choices.size());
    }
  }
  std::set<std::string> ids;
  for (const auto &dimension : space.dimensions) {
    if (dimension.id.empty() || !ids.insert(dimension.id).second ||
        dimension.choices.empty())
      return finish(ConstraintSearchStatus::InvalidInput,
                    "Dimension IDs must be unique and choice domains nonempty");
    std::set<std::string> choiceIds;
    for (const auto &choice : dimension.choices)
      if (choice.id.empty() || !choiceIds.insert(choice.id).second)
        return finish(
            ConstraintSearchStatus::InvalidInput,
            "Choice IDs must be nonempty and unique within a dimension");
    dimensions.push_back(
        j::Object{{"id", dimension.id},
                  {"scope", dimension.scope},
                  {"status", dimension.status},
                  {"reason", dimension.reason},
                  {"choices", int64_t(dimension.choices.size())}});
    if (cancellationRequested() || remaining() <= 0)
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline during domain validation");
  }
  for (const auto &constraint : space.constraints) {
    if (constraint.dimensions.empty())
      return finish(ConstraintSearchStatus::InvalidInput,
                    "Empty compatibility scope");
    std::set<size_t> scope;
    for (size_t dimension : constraint.dimensions)
      if (dimension >= space.dimensions.size() ||
          !scope.insert(dimension).second)
        return finish(ConstraintSearchStatus::InvalidInput,
                      "Invalid compatibility scope");
    bool admitsBaseline = false;
    for (const auto &tuple : constraint.allowedTuples) {
      if (tuple.size() != constraint.dimensions.size())
        return finish(ConstraintSearchStatus::InvalidInput,
                      "Compatibility tuple arity mismatch");
      bool zero = true;
      for (size_t i = 0; i < tuple.size(); ++i) {
        if (tuple[i] < 0 ||
            static_cast<size_t>(tuple[i]) >=
                space.dimensions[constraint.dimensions[i]].choices.size())
          return finish(ConstraintSearchStatus::InvalidInput,
                        "Compatibility tuple outside domain");
        zero &= tuple[i] == 0;
      }
      admitsBaseline |= zero;
      if (cancellationRequested() || remaining() <= 0)
        return finish(ConstraintSearchStatus::Unknown,
                      "Deadline during compatibility validation");
    }
    if (!admitsBaseline)
      return finish(
          ConstraintSearchStatus::InvalidInput,
          "All-zero baseline must be admitted by compatibility tables");
  }
  std::set<size_t> activationTargets;
  for (const auto &activation : space.activations) {
    if (activation.dimension >= space.dimensions.size() ||
        !activationTargets.insert(activation.dimension).second)
      return finish(ConstraintSearchStatus::InvalidInput,
                    "Invalid or duplicate activation target");
    std::set<size_t> termDimensions;
    for (const auto &term : activation.anyOf) {
      if (term.dimension >= space.dimensions.size() ||
          term.dimension == activation.dimension || term.choices.empty() ||
          !termDimensions.insert(term.dimension).second)
        return finish(ConstraintSearchStatus::InvalidInput,
                      "Invalid activation trigger dimension");
      std::set<int64_t> termChoices;
      for (auto choice : term.choices)
        if (choice < 0 || uint64_t(choice) >= space.dimensions[term.dimension].choices.size() ||
            !termChoices.insert(choice).second)
          return finish(ConstraintSearchStatus::InvalidInput,
                        "Invalid activation trigger choice");
      if (cancellationRequested() || remaining() <= 0)
        return finish(ConstraintSearchStatus::Unknown,
                      "Deadline during activation validation");
    }
  }

  for (const auto &dimension : space.dimensions)
    exposures.emplace_back(dimension.choices.size(), 0);
  // Scope is a proposal grouping only. Empty scopes remain independent and
  // cannot silently turn every unannotated dimension into one giant block.
  std::map<std::string, size_t> scopeIDs;
  for (const auto &dimension : space.dimensions) {
    const std::string key = dimension.scope.empty() ? "dimension:" + dimension.id
                                                   : "scope:" + dimension.scope;
    auto [it, inserted] = scopeIDs.emplace(key, scopeNames.size());
    if (inserted) scopeNames.push_back(key);
    scopeGroups.push_back(it->second);
  }

  // A deliberately incomplete proof: a one-choice dimension is fixed, and a
  // compatibility table containing the context may project to a single value
  // for another coordinate. If this fixes every coordinate to the measured
  // center, no second legal assignment in that family exists. Never infer
  // singleton status from observed samples, cost, activation guesses, or an
  // empty projection. Ignoring other constraints can only miss a proof.
  auto singletonProved = [&](const std::vector<int64_t> &assignment) {
    const size_t contextDimension = *options.proposalContextDimension;
    std::vector<bool> fixed(space.dimensions.size(), false);
    for (size_t i = 0; i < fixed.size(); ++i)
      fixed[i] = i == contextDimension || space.dimensions[i].choices.size() == 1;
    size_t operations = 0;
    for (const auto &constraint : space.constraints) {
      auto position = std::find(constraint.dimensions.begin(),
                                constraint.dimensions.end(), contextDimension);
      if (position == constraint.dimensions.end()) continue;
      const size_t contextColumn = position - constraint.dimensions.begin();
      for (size_t column = 0; column < constraint.dimensions.size(); ++column) {
        const size_t dimension = constraint.dimensions[column];
        if (fixed[dimension]) continue;
        bool found = false, onlyCenter = true;
        for (const auto &tuple : constraint.allowedTuples) {
          if (tuple[contextColumn] == assignment[contextDimension]) {
            found = true;
            onlyCenter &= tuple[column] == assignment[dimension];
          }
          if (++operations % 256 == 0 &&
              (cancellationRequested() || remaining() <= 0)) return false;
        }
        fixed[dimension] = found && onlyCenter;
      }
    }
    return std::all_of(fixed.begin(), fixed.end(), [](bool value) { return value; });
  };

  auto checkAssignment = [&](const std::vector<int64_t> &assignment,
                             const PendingCandidate *candidate = nullptr,
                             const char *selection = "baseline") {
    for (size_t i = 0; i < assignment.size(); ++i)
      ++exposures[i][static_cast<size_t>(assignment[i])];
    const auto evaluationStart = Clock::now();
    auto evaluation = evaluate(assignment);
    const double duration = milliseconds(evaluationStart);
    callbackDeadlineOverrunMs = std::max(
        callbackDeadlineOverrunMs,
        std::max(0., milliseconds(start) - options.wallSeconds * 1000.));
    callbackMs += duration;
    ++checked;
    if (!evaluation.feasibilityKnown)
      ++unknownFeasibility;
    if (evaluation.feasible && evaluation.feasibilityKnown)
      ++feasible;
    if (evaluation.costMs &&
        (!std::isfinite(*evaluation.costMs) || *evaluation.costMs < 0)) {
      evaluation.costMs.reset();
      evaluation.message += "; invalid cost treated as unknown";
    }
    if (!evaluation.feasible || !evaluation.feasibilityKnown)
      evaluation.costMs.reset();
    if (evaluation.feasible && evaluation.feasibilityKnown &&
        !evaluation.costMs)
      ++unknownCosts;
    j::Array choices;
    for (auto value : assignment)
      choices.push_back(value);
    evaluations.push_back(
        j::Object{{"assignment", std::move(choices)},
                  {"call", checked},
                  {"model_variables", variableCount},
                  {"model_constraints", constraintCount},
                  {"elapsed_ms", milliseconds(start)},
                  {"feasible", evaluation.feasible},
                  {"feasibility_known", evaluation.feasibilityKnown},
                  {"cost_ms", evaluation.costMs ? j::Value(*evaluation.costMs)
                                                : j::Value(nullptr)},
                  {"callback_ms", duration},
                  {"message", evaluation.message}});
    if (rankingEnabled) {
      auto &row = *evaluations.back().getAsObject();
      row["selection_policy"] = selection;
      row["predicted_cost_ms"] =
          candidate && candidate->prediction.predictedCostMs
              ? j::Value(*candidate->prediction.predictedCostMs)
              : j::Value(nullptr);
      row["prediction_model"] = candidate ? candidate->prediction.model : "";
      if (candidate) {
        row["prediction_call"] = int64_t(candidate->traceIndex + 1);
        auto &predictionRow = *predictions[candidate->traceIndex].getAsObject();
        predictionRow["measured"] = true;
        predictionRow["evaluation_call"] = checked;
        predictionRow["measured_cost_ms"] = evaluation.costMs
            ? j::Value(*evaluation.costMs) : j::Value(nullptr);
        predictionRow["selection_policy"] = selection;
      }
    }
    if (options.proposalContextDimension && evaluation.feasible &&
        evaluation.feasibilityKnown && evaluation.costMs) {
      const int64_t context = assignment[*options.proposalContextDimension];
      auto [it, inserted] = contextCenters.try_emplace(context);
      if (inserted) {
        const auto analysisStart = Clock::now();
        it->second.singletonProved = singletonProved(assignment);
        contextAnalysisMs += milliseconds(analysisStart);
      }
      if (inserted || *evaluation.costMs < it->second.costMs) {
        it->second.costMs = *evaluation.costMs;
        it->second.evaluationIndex = evaluations.size() - 1;
      }
    }
    if (evaluation.feasible && evaluation.feasibilityKnown &&
        (!result.hasBest ||
         (evaluation.costMs &&
          (!result.bestEvaluation.costMs ||
           *evaluation.costMs < *result.bestEvaluation.costMs)))) {
      result.hasBest = true;
      result.bestAssignment = assignment;
      bestCall = checked;
      result.bestEvaluation = std::move(evaluation);
    }
  };
  std::vector<int64_t> baseline(space.dimensions.size(), 0);
  if (cancellationRequested() || remaining() <= 0)
    return finish(ConstraintSearchStatus::Unknown,
                  "Deadline before baseline check");
  checkAssignment(baseline);
  if (cancellationRequested())
    return finish(ConstraintSearchStatus::Unknown, "Requested stop");

#ifndef ORBIT_HAS_ORTOOLS
  return finish(ConstraintSearchStatus::Unavailable,
                "Built without ORBIT_HAS_ORTOOLS; baseline checked only");
#else
  using namespace operations_research;
  using namespace operations_research::sat;
  if (remaining() <= 0)
    return finish(ConstraintSearchStatus::Unknown,
                  "Baseline callback exhausted soft deadline");
  if (space.dimensions.size() > static_cast<size_t>(options.maxVariables) ||
      space.constraints.size() >= static_cast<size_t>(options.maxConstraints))
    return finish(ConstraintSearchStatus::ModelLimit,
                  "Initial model exceeds configured limit");
  CpModelBuilder builder;
  std::vector<IntVar> variables;
  std::vector<std::vector<BoolVar>> selectors;
  auto buildStart = Clock::now();
  size_t buildOperations = 0;
  auto buildDeadlineReached = [&]() {
    if (cancellationRequested())
      return true;
    if ((++buildOperations % 256) != 0 || remaining() > 0)
      return false;
    buildMs += milliseconds(buildStart);
    return true;
  };
  for (const auto &dimension : space.dimensions) {
    variables.push_back(builder.NewIntVar(
        Domain(0, static_cast<int64_t>(dimension.choices.size() - 1))));
    builder.AddHint(variables.back(), 0);
    selectors.emplace_back();
    if (dimension.choices.size() > 1)
      for (size_t c = 0; c < dimension.choices.size(); ++c) {
        BoolVar chosen = builder.NewBoolVar();
        builder.AddEquality(variables.back(), static_cast<int64_t>(c))
            .OnlyEnforceIf(chosen);
        builder.AddNotEqual(variables.back(), static_cast<int64_t>(c))
            .OnlyEnforceIf(chosen.Not());
        selectors.back().push_back(chosen);
        if (buildDeadlineReached())
          return finish(ConstraintSearchStatus::Unknown,
                        "Deadline during selector construction");
      }
    if (buildDeadlineReached())
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline during dimension construction");
  }
  for (const auto &constraint : space.constraints) {
    std::vector<IntVar> scope;
    for (size_t dimension : constraint.dimensions)
      scope.push_back(variables[dimension]);
    auto table = builder.AddAllowedAssignments(scope);
    for (const auto &tuple : constraint.allowedTuples) {
      table.AddTuple(tuple);
      if (buildDeadlineReached())
        return finish(ConstraintSearchStatus::Unknown,
                      "Deadline during compatibility construction");
    }
  }
  for (const auto &activation : space.activations) {
    // target == 0 OR any trigger choice. Existing exact-equality selectors
    // make this a single Boolean clause, with no extra choice dimension and
    // no synthetic complete-plan evaluation. Empty triggers fix target zero.
    if (selectors[activation.dimension].empty())
      continue; // The target is already the constant zero.
    std::vector<BoolVar> clause{selectors[activation.dimension][0]};
    bool alwaysActive = false;
    for (const auto &term : activation.anyOf) {
      if (selectors[term.dimension].empty()) {
        alwaysActive = true; // Valid singleton trigger necessarily selects 0.
        break;
      }
      for (auto choice : term.choices) {
        clause.push_back(selectors[term.dimension][choice]);
        if (buildDeadlineReached())
          return finish(ConstraintSearchStatus::Unknown,
                        "Deadline during activation construction");
      }
    }
    if (!alwaysActive)
      builder.AddBoolOr(clause);
    if (buildDeadlineReached())
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline during activation construction");
  }
  if (!variables.empty())
    builder.AddForbiddenAssignments(variables).AddTuple(baseline);
  buildMs += milliseconds(buildStart);
  auto exhaustedStatus = [&]() {
    if (unknownFeasibility || unknownCosts)
      return result.hasBest ? ConstraintSearchStatus::Feasible
                            : ConstraintSearchStatus::Unknown;
    return result.hasBest ? ConstraintSearchStatus::Optimal
                          : ConstraintSearchStatus::Infeasible;
  };
  if (variables.empty()) {
    exhausted = true;
    return finish(exhaustedStatus(),
                  "Empty-dimensional domain checked completely");
  }
  int64_t localProposals = 0, blockProposals = 0, rankedSelections = 0;
  bool solverDomainExhausted = false;
  auto stopGenerating = [&](ConstraintSearchStatus status,
                            const std::string &reason) {
    if (!rankingEnabled || pending.empty())
      return false;
    generationStopStatus = status;
    generationStopReason = reason;
    return true;
  };
  for (;;) {
    if (cancellationRequested() || remaining() <= 0)
      return finish(ConstraintSearchStatus::Unknown,
                    "Shared wall quota exhausted");
    if (rankingEnabled) {
      // Solver exhaustion alone excludes only proposed assignments. Pending
      // entries still require the real evaluator before any optimality claim.
      if (generationStopStatus && pending.empty())
        return finish(*generationStopStatus, generationStopReason);
      if (solverDomainExhausted && pending.empty()) {
        exhausted = true;
        return finish(exhaustedStatus(), "Every admitted assignment checked");
      }
      if (!pending.empty() && checked >= options.maxEvaluations) {
        evaluationQuotaExhausted = true;
        return finish(result.hasBest ? ConstraintSearchStatus::Feasible
                                     : ConstraintSearchStatus::Unknown,
                      "Evaluation quota reached; pending compatible assignments remain");
      }
      if (!pending.empty() &&
          (solverDomainExhausted || generationStopStatus ||
           pending.size() >= static_cast<size_t>(options.candidatePoolSize))) {
        const bool explore =
            (++rankedSelections % options.predictionExplorationPeriod) == 0;
        size_t selected = 0;
        const char *selection = explore ? "fifo-exploration" : "fifo-unknown";
        if (explore)
          ++explorationSelections;
        else {
          std::optional<double> lowest;
          for (size_t i = 0; i < pending.size(); ++i)
            if (pending[i].prediction.predictedCostMs &&
                (!lowest || *pending[i].prediction.predictedCostMs < *lowest)) {
              lowest = pending[i].prediction.predictedCostMs;
              selected = i;
              selection = "predicted-cost";
            }
        }
        checkAssignment(pending[selected].assignment, &pending[selected],
                        selection);
        pending.erase(pending.begin() + selected);
        continue;
      }
    }
    const auto snapshotStart = Clock::now();
    if (!variables.empty() &&
        checked > (std::numeric_limits<int64_t>::max() / 4) /
                      static_cast<int64_t>(variables.size()))
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Coverage objective coefficient magnitude limit");
    const bool checkingExhaustion = checked >= options.maxEvaluations;
    bool localProposal = !checkingExhaustion && result.hasBest && result.bestEvaluation.costMs &&
        options.proposalPolicy != "coverage" &&
        checked % options.globalCoveragePeriod != 1;
    std::vector<int64_t> contextAssignment;
    const std::vector<int64_t> *centerAssignment = &result.bestAssignment;
    int64_t centerCall = bestCall;
    std::optional<int64_t> preferredContext;
    ContextCenter *family = nullptr;
    bool contextBootstrap = false;
    if (localProposal && options.proposalContextDimension) {
      auto it = lastContext ? contextCenters.upper_bound(*lastContext) : contextCenters.begin();
      for (size_t visited = 0; visited < contextCenters.size(); ++visited) {
        if (it == contextCenters.end()) it = contextCenters.begin();
        if (!it->second.singletonProved) {
          preferredContext = it->first;
          lastContext = it->first;
          family = &it->second;
          centerCall = int64_t(family->evaluationIndex + 1);
          const auto &row = *evaluations[family->evaluationIndex].getAsObject();
          for (const auto &value : *row.getArray("assignment"))
            contextAssignment.push_back(*value.getAsInteger());
          centerAssignment = &contextAssignment;
          break;
        }
        ++it;
      }
      // Coverage may first find only an unknown expensive/resource-heavy
      // assignment. Until a priced non-singleton family exists, retain the
      // measured global incumbent as a soft Hamming center to reach a nearby
      // legal assignment across the singleton boundary. This is not a family
      // center or a forced context, and no unmeasured price is introduced.
      if (!family) contextBootstrap = true;
    }
    const bool blockProposal = localProposal && !contextBootstrap && options.proposalPolicy == "multiscale-neighborhood" &&
        (family ? family->nextBlock : localProposals % 2 == 0);
    size_t activeBlock = 0;
    if (localProposal) {
      if (family) {
        family->nextBlock = !family->nextBlock;
        if (blockProposal) {
          activeBlock = family->nextScope;
          family->nextScope = (family->nextScope + 1) % scopeNames.size();
        }
      } else if (!contextBootstrap) {
        ++localProposals;
        if (blockProposal) activeBlock = size_t(blockProposals++) % scopeNames.size();
      }
    }
    const bool pricedLocalProposal = localProposal && pricedLocalCoverage;
    std::vector<int64_t> localPricedExposures;
    std::vector<size_t> localPricedOffsets;
    int64_t localPricedRows = 0, localExposureWeight = 0, localHammingWeight = 0;
    std::optional<int64_t> localPricedContext;
    if (checkingExhaustion)
      builder.ClearObjective();
    else if (pricedLocalProposal) {
      // Reconstruct from sanitized actual evaluator rows, not predictions or
      // pending plans. Allocate just one bounded table for this selected family.
      auto localBuildStopped = [&] {
        return (++buildOperations % 256) == 0 &&
               (cancellationRequested() || remaining() <= 0);
      };
      auto localBuildExpired = [&] {
        buildMs += milliseconds(snapshotStart);
        return finish(ConstraintSearchStatus::Unknown,
                      "Deadline during priced local coverage construction");
      };
      auto localBuildLimited = [&](const char *reason) {
        buildMs += milliseconds(snapshotStart);
        return finish(ConstraintSearchStatus::ModelLimit, reason);
      };
      localCoverageBuildPhase = "table";
      if (cancellationRequested() || remaining() <= 0) return localBuildExpired();
      localPricedExposures.reserve(static_cast<size_t>(pricedCoverageCells));
      localPricedOffsets.reserve(space.dimensions.size());
      for (const auto &dimension : space.dimensions) {
        localPricedOffsets.push_back(localPricedExposures.size());
        for (size_t c = 0; c < dimension.choices.size(); ++c) {
          localPricedExposures.push_back(0);
          if (localBuildStopped()) return localBuildExpired();
        }
      }
      if (options.proposalContextDimension)
        localPricedContext = (*centerAssignment)[*options.proposalContextDimension];
      localCoverageBuildPhase = "evaluations";
      for (const auto &value : evaluations) {
        const auto &row = *value.getAsObject();
        const auto price = row.getNumber("cost_ms");
        const auto &assignment = *row.getArray("assignment");
        const bool sameContext = !localPricedContext ||
            assignment[*options.proposalContextDimension].getAsInteger() == *localPricedContext;
        if (sameContext && row.getBoolean("feasible").value_or(false) &&
            row.getBoolean("feasibility_known").value_or(false) &&
            price && std::isfinite(*price) && *price >= 0) {
          ++localPricedRows;
          for (size_t i = 0; i < assignment.size(); ++i) {
            ++localPricedExposures[localPricedOffsets[i] +
                                  static_cast<size_t>(*assignment[i].getAsInteger())];
            if (localBuildStopped()) return localBuildExpired();
          }
        }
        if (localBuildStopped()) return localBuildExpired();
      }
      using Wide = unsigned __int128;
      const Wide limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
      const Wide dimensionCount = variables.size();
      Wide rankBound = 0;
      localCoverageBuildPhase = "rank-bound";
      for (size_t i = 0; i < selectors.size(); ++i) {
        Wide maximum = 0;
        for (size_t c = 0; c < selectors[i].size(); ++c) {
          if (int64_t(c) != (*centerAssignment)[i])
            maximum = std::max(maximum, (dimensionCount + 1) * c + i + 1);
          if (localBuildStopped()) return localBuildExpired();
        }
        rankBound += maximum;
        if (rankBound > limit)
          return localBuildLimited("Priced local source-rank magnitude limit");
        if (localBuildStopped()) return localBuildExpired();
      }
      const auto weights = detail::pricedLocalWeights(
          variables.size(), static_cast<uint64_t>(localPricedRows),
          static_cast<uint64_t>(rankBound));
      if (!weights)
        return localBuildLimited("Priced local lexicographic weight magnitude limit");
      localExposureWeight = static_cast<int64_t>(weights->exposure);
      localHammingWeight = static_cast<int64_t>(weights->hamming);
      LinearExpr penalty;
      uint64_t coefficientMagnitude = 0;
      localCoverageBuildPhase = "coefficients";
      for (size_t i = 0; i < selectors.size(); ++i) {
        for (size_t c = 0; c < selectors[i].size(); ++c) {
          const bool changed = int64_t(c) != (*centerAssignment)[i];
          const bool distant = changed && (!blockProposal || scopeGroups[i] != activeBlock);
          const Wide rank = changed ? (dimensionCount + 1) * c + i + 1 : 0;
          const Wide exposure = changed
              ? static_cast<uint64_t>(localPricedExposures[localPricedOffsets[i] + c]) : 0;
          const auto coefficient = detail::pricedLocalCoefficient(
              distant, static_cast<uint64_t>(exposure), static_cast<uint64_t>(rank),
              *weights, coefficientMagnitude);
          if (!coefficient)
            return localBuildLimited("Priced local Boolean objective magnitude limit");
          penalty += LinearExpr(selectors[i][c]) * *coefficient;
          if (localBuildStopped()) return localBuildExpired();
        }
        if (localBuildStopped()) return localBuildExpired();
      }
      if (cancellationRequested() || remaining() <= 0) return localBuildExpired();
      localCoverageBuildPhase = "ready";
      builder.Minimize(penalty);
    } else {
      LinearExpr coveragePenalty;
      // The largest possible coverage penalty is checked * dimensions. A
      // one-unit Hamming distance therefore dominates its entire range.
      // This is a proposal preference, never a cost bound or a restriction.
      const int64_t distanceWeight = checked * int64_t(variables.size()) + 1;
      if (localProposal && distanceWeight > (std::numeric_limits<int64_t>::max() / 4) /
                                              int64_t(std::max<size_t>(1, variables.size())))
        return finish(ConstraintSearchStatus::ModelLimit,
                      "Neighborhood objective coefficient magnitude limit");
      unsigned __int128 coefficientMagnitude = 0;
      for (size_t i = 0; i < selectors.size(); ++i)
        for (size_t c = 0; c < selectors[i].size(); ++c) {
          const int64_t coefficient = exposures[i][c] +
              (localProposal && int64_t(c) != (*centerAssignment)[i] &&
               (!blockProposal || scopeGroups[i] != activeBlock) ? distanceWeight : 0);
          coefficientMagnitude += static_cast<uint64_t>(coefficient);
          if (coefficientMagnitude > uint64_t(std::numeric_limits<int64_t>::max() / 4))
            return finish(ConstraintSearchStatus::ModelLimit,
                          "Proposal Boolean objective magnitude limit");
          coveragePenalty += LinearExpr(selectors[i][c]) * coefficient;
          if (((++buildOperations) % 256) == 0 &&
              (cancellationRequested() || remaining() <= 0)) {
            buildMs += milliseconds(snapshotStart);
            return finish(ConstraintSearchStatus::Unknown,
                          "Deadline during coverage objective construction");
          }
        }
      builder.Minimize(coveragePenalty);
    }
    // The old all-zero hint becomes forbidden after callback one. Refresh
    // the complete assignment and selector hints from the checked incumbent;
    // hints are preferences and cannot override compatibility/exclusions.
    builder.ClearHints();
    const auto &hint = localProposal ? *centerAssignment
                                    : result.hasBest ? result.bestAssignment : baseline;
    for (size_t i = 0; i < variables.size(); ++i) {
      builder.AddHint(variables[i], hint[i]);
      for (size_t c = 0; c < selectors[i].size(); ++c)
        builder.AddHint(selectors[i][c], int64_t(c) == hint[i]);
    }
    const CpModelProto &proto = builder.Build();
    variableCount = proto.variables_size();
    constraintCount = proto.constraints_size();
    buildMs += milliseconds(snapshotStart);
    if (variableCount > options.maxVariables ||
        constraintCount > options.maxConstraints) {
      if (stopGenerating(ConstraintSearchStatus::ModelLimit,
                         "Accumulated model limit reached"))
        continue;
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Accumulated model limit reached");
    }
    if (cancellationRequested() || remaining() <= 0)
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline during model snapshot");
    auto solve = [&](const std::string &purpose, bool objectiveActive) {
      SatParameters parameters;
      const double limit = std::min(remaining(), options.proposalSolveSeconds);
      parameters.set_max_time_in_seconds(std::max(0., limit));
      parameters.set_num_search_workers(options.workers);
      parameters.set_random_seed(options.seed);
      parameters.set_log_search_progress(false);
      Model model;
      model.Add(NewSatParameters(parameters));
      const auto solveStart = Clock::now();
      auto response = SolveCpModel(builder.Build(), &model);
      const double duration = milliseconds(solveStart);
      solveMs += duration;
      solves.push_back(j::Object{
        {"call", int64_t(solves.size() + 1)},
        {"status", CpSolverStatus_Name(response.status())},
        {"purpose", purpose},
        {"time_limit_seconds", limit},
        {"solve_ms", duration},
        {"variables", variableCount},
        {"constraints", constraintCount},
        {"branches", response.num_branches()},
        {"conflicts", response.num_conflicts()},
        {"remaining_wall_ms", std::max(0., remaining() * 1000.)}});
      if (objectiveActive && (response.status() == CpSolverStatus::FEASIBLE ||
                              response.status() == CpSolverStatus::OPTIMAL))
        solves.back().getAsObject()->operator[]("proposal_objective") =
          response.objective_value();
      if (objectiveActive && blockProposal)
        solves.back().getAsObject()->operator[]("preferred_scope") = scopeNames[activeBlock];
      if (pricedLocalProposal && objectiveActive) {
        auto &row = *solves.back().getAsObject();
        row["local_coverage_policy"] = "priced-source";
        row["local_priced_row_count"] = localPricedRows;
        row["local_priced_context"] = localPricedContext
            ? j::Value(*localPricedContext) : j::Value(nullptr);
        row["local_exposure_weight"] = localExposureWeight;
        row["local_hamming_weight"] = localHammingWeight;
        row["evaluations_completed"] = checked;
        row["center_evaluation_call"] = centerCall;
      }
      if (options.proposalContextDimension) {
        auto &row = *solves.back().getAsObject();
        row["preferred_context"] = preferredContext ? j::Value(*preferredContext) : j::Value(nullptr);
        row["center_evaluation_call"] = localProposal ? j::Value(centerCall) : j::Value(nullptr);
        row["evaluations_completed"] = checked;
        row["center_kind"] = !localProposal ? "none"
            : family ? "measured-context" : "global-incumbent-bootstrap";
        row["context_fallback_reason"] = contextBootstrap
            ? j::Value("no-measured-non-singleton-context") : j::Value(nullptr);
        row["neighborhood_preference_active"] = objectiveActive && localProposal;
        row["context_preference_active"] = objectiveActive && localProposal && family;
        row["center_hint_active"] = localProposal;
        row["actual_context"] =
            response.status() == CpSolverStatus::FEASIBLE || response.status() == CpSolverStatus::OPTIMAL
                ? j::Value(SolutionIntegerValue(response, variables[*options.proposalContextDimension]))
                : j::Value(nullptr);
      }
      return response;
    };
    auto response = solve(checkingExhaustion ? "remaining-domain satisfiability"
                          : blockProposal ? "incumbent-scope-block with coverage tie-break"
                          : localProposal ? "incumbent-neighborhood with coverage tie-break"
                                          : "choice coverage", !checkingExhaustion);
    if (response.status() == CpSolverStatus::UNKNOWN && !checkingExhaustion &&
        !cancellationRequested() && remaining() > 0) {
      builder.ClearObjective();
      response = solve("proposal timeout satisfiability fallback", false);
    }
    if (cancellationRequested())
      return finish(ConstraintSearchStatus::Unknown, "Requested stop");
    if (response.status() == CpSolverStatus::MODEL_INVALID)
      return finish(ConstraintSearchStatus::InvalidInput,
                    response.solution_info());
    if (response.status() == CpSolverStatus::INFEASIBLE) {
      if (rankingEnabled && !pending.empty()) {
        solverDomainExhausted = true;
        continue;
      }
      exhausted = true;
      return finish(exhaustedStatus(), "Every admitted assignment checked");
    }
    if (response.status() != CpSolverStatus::FEASIBLE &&
        response.status() != CpSolverStatus::OPTIMAL) {
      if (stopGenerating(ConstraintSearchStatus::Unknown,
                         "CP-SAT returned no unchecked assignment"))
        continue;
      return finish(ConstraintSearchStatus::Unknown,
                    "CP-SAT returned no unchecked assignment");
    }
    if (checked >= options.maxEvaluations) {
      evaluationQuotaExhausted = true;
      return finish(
          result.hasBest ? ConstraintSearchStatus::Feasible
                         : ConstraintSearchStatus::Unknown,
          "Evaluation quota reached; unexamined compatible assignments remain");
    }
    if (cancellationRequested() || remaining() <= 0)
      return finish(ConstraintSearchStatus::Unknown,
                    "Deadline before checker callback");
    std::vector<int64_t> assignment;
    for (IntVar variable : variables)
      assignment.push_back(SolutionIntegerValue(response, variable));
    if (!rankingEnabled) {
      checkAssignment(assignment);
      if (cancellationRequested())
        return finish(ConstraintSearchStatus::Unknown, "Requested stop");
    }
    if (rankingEnabled && constraintCount >= options.maxConstraints) {
      if (stopGenerating(ConstraintSearchStatus::ModelLimit,
                         "Proposal exclusion exceeds configured model limit"))
        continue;
      return finish(ConstraintSearchStatus::ModelLimit,
                    "Proposal exclusion exceeds configured model limit");
    }
    const auto exclusionStart = Clock::now();
    builder.AddForbiddenAssignments(variables).AddTuple(assignment);
    buildMs += milliseconds(exclusionStart);
    if (rankingEnabled) {
      // Exclude before prediction so even an overrun/cancellation retains a
      // single pending record for this proposal and cannot cause re-proposal.
      pending.push_back({std::move(assignment), {}, predictions.size()});
      pendingPeak = std::max(pendingPeak, int64_t(pending.size()));
      const auto predictionStart = Clock::now();
      auto prediction = options.predict(pending.back().assignment);
      const double duration = milliseconds(predictionStart);
      predictionMs += duration;
      predictionDeadlineOverrunMs = std::max(
          predictionDeadlineOverrunMs,
          std::max(0., milliseconds(start) - options.wallSeconds * 1000.));
      ++predicted;
      if (prediction.predictedCostMs &&
          (!std::isfinite(*prediction.predictedCostMs) ||
           *prediction.predictedCostMs < 0)) {
        prediction.predictedCostMs.reset();
        prediction.message += "; invalid prediction treated as unknown";
      }
      if (!prediction.predictedCostMs)
        ++unknownPredictions;
      j::Array choices;
      for (auto value : pending.back().assignment)
        choices.push_back(value);
      predictions.push_back(j::Object{
          {"assignment", std::move(choices)}, {"call", predicted},
          {"predicted_cost_ms", prediction.predictedCostMs
              ? j::Value(*prediction.predictedCostMs) : j::Value(nullptr)},
          {"model", prediction.model}, {"message", prediction.message},
          {"details", std::move(prediction.details)},
          {"prediction_ms", duration}, {"elapsed_ms", milliseconds(start)},
          {"measured", false}});
      pending.back().prediction = std::move(prediction);
      if (cancellationRequested() || remaining() <= 0)
        return finish(ConstraintSearchStatus::Unknown,
                      "Prediction callback exhausted soft deadline");
    }
  }
#endif
}
} // namespace orbit::taskflow
