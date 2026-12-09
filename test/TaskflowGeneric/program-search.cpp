#include "Taskflow/NPUConstraintSchedule.h"
#include "Taskflow/ProgramSearch.h"
#include "llvm/Support/raw_ostream.h"
#include <chrono>
#include <limits>
#include <set>
#include <thread>
using namespace orbit::taskflow;

int main() {
  unsigned checks = 0;
  auto require = [&](bool condition, const char *message) {
    ++checks;
    if (!condition)
      llvm::errs() << "FAILED: " << message << "\n";
    return condition;
  };
  ProgramSearchSpace space;
  for (const char *id : {"placement", "residency"}) {
    ProgramSearchDimension dimension;
    dimension.id = id;
    dimension.scope = "source";
    dimension.status = "searched";
    for (const char *choice : {"baseline", "alternative"}) {
      ProgramSearchChoice value;
      value.id = choice;
      value.binding = llvm::json::Object{{"selection", choice}};
      dimension.choices.push_back(std::move(value));
    }
    space.dimensions.push_back(std::move(dimension));
  }
  int calls = 0;
  auto evaluator = [&](const std::vector<int64_t> &a) {
    ++calls;
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    // Both single changes are worse; only their joint selection improves.
    evaluation.costMs = a[0] && a[1] ? 1. : (!a[0] && !a[1] ? 10. : 20.);
    evaluation.result = llvm::json::Object{{"independent_checker", "passed"}};
    evaluation.sourceMLIR = "source identity";
    return evaluation;
  };
  ProgramSearchOptions options;
  options.wallSeconds = 5;
  {
    auto payload = space;
    payload.activations.push_back({1, {{0, {}}}});
    // The malformed empty first term must be rejected before traversing a
    // later literal tail large enough to hit the payload limit.
    for (int i = 0; i < 8; ++i)
      payload.activations.front().anyOf.push_back({0, {1}});
    auto payloadOptions = options;
    payloadOptions.maxTupleCells = 4;
    unsigned backendCalls = 0;
    auto forbiddenBackend = [&](const std::vector<int64_t> &) {
      ++backendCalls;
      return ProgramSearchEvaluation{};
    };
    auto bounded = searchProgramSpace(payload, forbiddenBackend, payloadOptions);
    if (!require(bounded.status == ConstraintSearchStatus::InvalidInput &&
                     backendCalls == 0 &&
                     bounded.report.getString("reason") == "Empty activation trigger choice domain",
                 "empty activation term rejected before zero-cell tail traversal"))
      return 1;
    payload.activations.front().anyOf.assign(4096, {0, {1}});
    payloadOptions.maxTupleCells = 1000000;
    unsigned polls = 0;
    payloadOptions.stopRequested = [&] { return ++polls >= 3; };
    bounded = searchProgramSpace(payload, forbiddenBackend, payloadOptions);
    if (!require(bounded.status == ConstraintSearchStatus::Unknown &&
                     backendCalls == 0 && polls == 3 &&
                     bounded.report.getString("reason") == "Requested stop" &&
                     bounded.report.getInteger("activation_literal_cells") == 1,
                 "activation payload accounting polls cancellation before scanning trigger tail"))
      return 1;
  }
  int disabledPredictions = 0;
  options.predict = [&](const std::vector<int64_t> &) {
    ++disabledPredictions;
    return ProgramSearchPrediction{};
  };
  auto result = searchProgramSpace(space, evaluator, options);
  if (!require(disabledPredictions == 0,
               "default pool never invokes predictor")) return 1;
  for (int invalidCase = 0; invalidCase < 7; ++invalidCase) {
    auto invalid = options;
    if (invalidCase == 0) invalid.candidatePoolSize = 0;
    if (invalidCase == 1) invalid.candidatePoolSize = 65;
    if (invalidCase == 2) invalid.predictionExplorationPeriod = 1;
    if (invalidCase == 3) invalid.predictionExplorationPeriod = 1025;
    if (invalidCase == 4) { invalid.candidatePoolSize = 2; invalid.predict = {}; }
    if (invalidCase == 5) invalid.candidatePoolSize = std::numeric_limits<int>::max();
    if (invalidCase == 6) invalid.predictionExplorationPeriod = -1;
    const int before = calls;
    auto rejected = searchProgramSpace(space, evaluator, invalid);
    if (!require(rejected.status == ConstraintSearchStatus::InvalidInput &&
                     calls == before && disabledPredictions == 0,
                 "ranking option bounds rejected before baseline or predictor")) return 1;
  }
  {
    auto boundedOptions = options;
    boundedOptions.candidatePoolSize = 3;
    boundedOptions.maxTupleCells = 5; // Two dimensions need six pool cells.
    int boundaryEvaluations = 0, boundaryPredictions = 0;
    boundedOptions.predict = [&](const std::vector<int64_t> &) {
      ++boundaryPredictions;
      return ProgramSearchPrediction{};
    };
    auto boundaryEvaluator = [&](const std::vector<int64_t> &) {
      ++boundaryEvaluations;
      ProgramSearchEvaluation evaluation;
      evaluation.feasible = true;
      evaluation.costMs = 1.;
      return evaluation;
    };
    auto bounded = searchProgramSpace(space, boundaryEvaluator, boundedOptions);
    if (!require(bounded.status == ConstraintSearchStatus::ModelLimit &&
                     boundaryEvaluations == 0 && boundaryPredictions == 0 &&
                     bounded.report.getInteger("candidate_pool_assignment_cell_bound") == 6 &&
                     bounded.report.getInteger("pending_assignment_cells") == 0 &&
                     bounded.report.getString("reason") ==
                         "Candidate pool assignment cell limit exceeded",
                 "pool assignment storage rejected before baseline and predictor")) return 1;
    // The independent table payload can consume the full six-cell allowance
    // too. This must not be silently charged against pending storage again.
    auto payloadSpace = space;
    payloadSpace.constraints.push_back({{0, 1}, {{0, 0}, {0, 1}, {1, 1}}});
    boundedOptions.maxTupleCells = 6;
    boundedOptions.maxEvaluations = 1;
    bounded = searchProgramSpace(payloadSpace, boundaryEvaluator, boundedOptions);
    if (!require(bounded.status != ConstraintSearchStatus::ModelLimit &&
                     bounded.status != ConstraintSearchStatus::InvalidInput &&
                     boundaryEvaluations == 1 && boundaryPredictions == 0 &&
                     bounded.report.getInteger("candidate_pool_assignment_cell_bound") == 6 &&
                     bounded.report.getInteger("compatibility_tuple_cells") == 6,
                 "pool and compatibility payload independently accept exact cell limit")) return 1;
  }
  if (!constraintSearchAvailable()) {
    if (!require(result.status == ConstraintSearchStatus::Unavailable &&
                     calls == 1 && result.hasBest &&
                     result.bestAssignment == std::vector<int64_t>({0, 0}),
                 "disabled build checks and retains only baseline"))
      return 1;
  } else {
    if (!require(result.status == ConstraintSearchStatus::Optimal &&
                     calls == 4 &&
                     result.bestAssignment == std::vector<int64_t>({1, 1}) &&
                     result.bestEvaluation.costMs == 1.,
                 "nonadditive joint optimum"))
      return 1;
    {
      ProgramSearchSpace rankedSpace;
      ProgramSearchDimension dimension;
      dimension.id = "ranked";
      for (int i = 0; i < 6; ++i)
        dimension.choices.push_back({std::to_string(i), nullptr});
      rankedSpace.dimensions.push_back(std::move(dimension));
      ProgramSearchOptions rankedOptions;
      rankedOptions.wallSeconds = 5;
      rankedOptions.candidatePoolSize = 3;
      rankedOptions.predictionExplorationPeriod = 2;
      std::vector<std::vector<int64_t>> predictedOrder, measuredOrder;
      rankedOptions.predict = [&](const std::vector<int64_t> &a) {
        predictedOrder.push_back(a);
        ProgramSearchPrediction prediction;
        // Prefer the newest proposal even though every nonbaseline plan is
        // measurably worse. A zero hint must never become the best cost.
        prediction.predictedCostMs = 100. - predictedOrder.size();
        prediction.model = "deliberately-misleading";
        prediction.details = llvm::json::Object{{"test", true}};
        return prediction;
      };
      auto measure = [&](const std::vector<int64_t> &a) {
        measuredOrder.push_back(a);
        ProgramSearchEvaluation evaluation;
        evaluation.feasible = true;
        evaluation.costMs = a[0] == 0 ? 1. : 10.;
        return evaluation;
      };
      auto ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      const std::set<std::vector<int64_t>> uniqueMeasured(measuredOrder.begin(), measuredOrder.end());
      const std::set<std::vector<int64_t>> uniquePredicted(predictedOrder.begin(), predictedOrder.end());
      if (!require(ranked.status == ConstraintSearchStatus::Optimal &&
                       measuredOrder.size() == 6 && uniqueMeasured.size() == 6 &&
                       predictedOrder.size() == 5 && uniquePredicted.size() == 5 &&
                       measuredOrder.front() == std::vector<int64_t>({0}) &&
                       measuredOrder[1] == predictedOrder[2] &&
                       measuredOrder[2] == predictedOrder[0] &&
                       ranked.bestAssignment == std::vector<int64_t>({0}) &&
                       ranked.bestEvaluation.costMs == 1. &&
                       ranked.report.getInteger("pending_candidates") == 0 &&
                       ranked.report.getInteger("pending_candidates_peak") == 3 &&
                       ranked.report.getInteger("candidate_pool_assignment_cell_bound") == 3 &&
                       ranked.report.getInteger("pending_assignment_cells") == 0 &&
                       ranked.report.getInteger("pending_assignment_cells_peak") == 3 &&
                       ranked.report.getInteger("prediction_exploration_selections") == 2,
                   "ranked pool explores FIFO, drains every unique candidate, and uses only measured winner")) return 1;
      bool explicitMeasurements = true;
      for (const auto &row : *ranked.report.getArray("prediction_trace")) {
        const auto *record = row.getAsObject();
        explicitMeasurements &= record->getBoolean("measured") == true &&
            record->getNumber("measured_cost_ms") == 10. &&
            record->getNumber("predicted_cost_ms").has_value();
      }
      if (!require(explicitMeasurements,
                   "prediction trace explicitly separates hints from measured costs")) return 1;
      rankedOptions.candidatePoolSize = 64;
      rankedOptions.maxEvaluations = 2;
      predictedOrder.clear();
      measuredOrder.clear();
      rankedOptions.predict = [&](const std::vector<int64_t> &a) {
        predictedOrder.push_back(a);
        ProgramSearchPrediction prediction;
        prediction.predictedCostMs = 0.;
        return prediction;
      };
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      if (!require(ranked.status == ConstraintSearchStatus::Feasible &&
                       measuredOrder.size() == 2 && predictedOrder.size() == 5 &&
                       ranked.bestEvaluation.costMs == 1. &&
                       ranked.report.getInteger("pending_candidates") == 4 &&
                       ranked.report.getInteger("pending_assignment_cells") == 4 &&
                       ranked.report.getInteger("candidate_pool_assignment_cell_bound") == 64 &&
                       ranked.report.getBoolean("finite_domain_exhausted") == false &&
                       ranked.report.getBoolean("finite_domain_optimality_proved") == false,
                   "solver exhaustion with skipped pending candidates cannot prove optimality or use zero hint as winner")) return 1;
      rankedOptions.candidatePoolSize = 3;
      rankedOptions.maxEvaluations = 6;
      predictedOrder.clear();
      measuredOrder.clear();
      rankedOptions.predict = [&](const std::vector<int64_t> &a) {
        predictedOrder.push_back(a);
        ProgramSearchPrediction prediction;
        switch (predictedOrder.size() % 4) {
        case 0: break; // Explicitly unknown.
        case 1: prediction.predictedCostMs = std::numeric_limits<double>::quiet_NaN(); break;
        case 2: prediction.predictedCostMs = std::numeric_limits<double>::infinity(); break;
        case 3: prediction.predictedCostMs = -1.; break;
        }
        return prediction;
      };
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      bool sanitizedPredictions = true;
      for (const auto &row : *ranked.report.getArray("prediction_trace"))
        sanitizedPredictions &= row.getAsObject()->get("predicted_cost_ms")->getAsNull().has_value();
      if (!require(ranked.status == ConstraintSearchStatus::Optimal &&
                       measuredOrder.size() == 6 &&
                       measuredOrder[1] == predictedOrder[0] &&
                       ranked.report.getInteger("unknown_predictions") == 5 &&
                       sanitizedPredictions && ranked.bestEvaluation.costMs == 1.,
                   "unknown and invalid predictions use FIFO without changing feasibility or measured optimum")) return 1;
      // Six exact-choice selectors need 12 channel constraints and the
      // baseline exclusion. Permit one more exclusion, then stop filling.
      rankedOptions.maxConstraints = 14;
      measuredOrder.clear();
      predictedOrder.clear();
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      if (!require(ranked.status == ConstraintSearchStatus::ModelLimit &&
                       measuredOrder.size() == 2 && predictedOrder.size() == 1 &&
                       ranked.report.getInteger("pending_candidates") == 0 &&
                       ranked.report.getBoolean("proposal_generation_stopped") == true &&
                       ranked.report.getBoolean("finite_domain_exhausted") == false &&
                       ranked.report.getBoolean("finite_domain_optimality_proved") == false,
                   "model cap drains an already scored partial pool without proving optimality")) return 1;
      rankedOptions.maxConstraints = 500000;
      rankedOptions.maxEvaluations = 1;
      measuredOrder.clear();
      predictedOrder.clear();
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      if (!require(measuredOrder.size() == 1 && predictedOrder.empty() &&
                       ranked.report.getInteger("pending_candidates") == 0,
                   "baseline-only evaluation quota avoids generating or scoring a pool")) return 1;
      rankedOptions.maxEvaluations = 6;
      bool stopFromPredictor = false;
      measuredOrder.clear();
      rankedOptions.stopRequested = [&] { return stopFromPredictor; };
      rankedOptions.predict = [&](const std::vector<int64_t> &) {
        stopFromPredictor = true;
        return ProgramSearchPrediction{};
      };
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      if (!require(ranked.report.getBoolean("stop_requested") == true &&
                       ranked.report.getInteger("prediction_calls") == 1 &&
                       ranked.report.getInteger("pending_candidates") == 1 &&
                       measuredOrder.size() == 1 && ranked.hasBest &&
                       ranked.report.getBoolean("finite_domain_optimality_proved") == false,
                   "predictor cancellation retains baseline and pending assignment without evaluating it")) return 1;
      rankedOptions.stopRequested = {};
      rankedOptions.wallSeconds = 0.2;
      rankedOptions.predict = [&](const std::vector<int64_t> &) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        ProgramSearchPrediction prediction;
        prediction.predictedCostMs = 0.;
        return prediction;
      };
      measuredOrder.clear();
      ranked = searchProgramSpace(rankedSpace, measure, rankedOptions);
      if (!require(ranked.report.getInteger("prediction_calls") == 1 &&
                       ranked.report.getBoolean("budget_exhausted") == true &&
                       ranked.report.getNumber("prediction_deadline_overrun_ms").value_or(0) > 0 &&
                       ranked.report.getInteger("pending_candidates") == 1 &&
                       measuredOrder.size() == 1 && ranked.hasBest,
                   "nonpreemptive prediction shares wall quota and reports its overrun")) return 1;
    }
    ProgramSearchConstraint constraint;
    constraint.dimensions = {0, 1};
    constraint.allowedTuples = {{0, 0}, {1, 1}};
    space.constraints.push_back(std::move(constraint));
    calls = 0;
    result = searchProgramSpace(space, evaluator, options);
    if (!require(result.status == ConstraintSearchStatus::Optimal && calls == 2,
                 "local compatibility excludes forbidden combinations"))
      return 1;
    options.maxEvaluations = 1;
    calls = 0;
    result = searchProgramSpace(space, evaluator, options);
    if (!require(result.status == ConstraintSearchStatus::Feasible &&
                     calls == 1 &&
                     result.bestAssignment == std::vector<int64_t>({0, 0}),
                 "evaluation cap preserves baseline without optimum claim"))
      return 1;
    if (!require(result.report.getArray("solve_trace")
                             ->back()
                             .getAsObject()
                             ->getString("purpose") ==
                         "remaining-domain satisfiability" &&
                     !result.report.getArray("solve_trace")
                          ->back()
                          .getAsObject()
                          ->get("proposal_coverage_penalty"),
                 "callback cap removes unneeded proposal optimization"))
      return 1;
    options.maxEvaluations = 2048;
    options.maxVariables = 1;
    calls = 0;
    result = searchProgramSpace(space, evaluator, options);
    if (!require(result.status == ConstraintSearchStatus::ModelLimit &&
                     !result.hasBest && calls == 0,
                 "oversized input domain rejected before indexed allocation or "
                 "callbacks"))
      return 1;
    options.maxVariables = 100000;
    options.maxTupleCells = 3;
    calls = 0;
    result = searchProgramSpace(space, evaluator, options);
    if (!require(result.status == ConstraintSearchStatus::ModelLimit &&
                     calls == 0,
                 "table payload cap counts tuple cells rather than one table "
                 "constraint"))
      return 1;
    options.maxTupleCells = 1000000;
    result = searchProgramSpace(
        space,
        [&](const std::vector<int64_t> &a) {
          auto e = evaluator(a);
          if (a[0])
            e.costMs.reset();
          return e;
        },
        options);
    if (!require(
            result.status == ConstraintSearchStatus::Feasible &&
                result.report.getBoolean("finite_domain_exhausted") == true &&
                result.report.getBoolean("finite_domain_optimality_proved") ==
                    false,
            "unknown full costs block finite optimality"))
      return 1;
    result = searchProgramSpace(
        space,
        [](const std::vector<int64_t> &) { return ProgramSearchEvaluation{}; },
        options);
    if (!require(result.status == ConstraintSearchStatus::Infeasible &&
                     !result.hasBest,
                 "infeasibility requires complete checked domain"))
      return 1;
    result = searchProgramSpace(
        space,
        [](const std::vector<int64_t> &) {
          ProgramSearchEvaluation e;
          e.costMs = std::numeric_limits<double>::infinity();
          return e;
        },
        options);
    bool sanitized = true;
    for (const auto &row : *result.report.getArray("evaluation_trace"))
      sanitized &= row.getAsObject()->get("cost_ms")->getAsNull().has_value();
    if (!require(
            sanitized && result.status == ConstraintSearchStatus::Infeasible,
            "infeasible provider rows cannot leak nonfinite costs into JSON"))
      return 1;
    ProgramSearchSpace wide;
    for (int i = 0; i < 8; ++i) {
      ProgramSearchDimension d;
      d.id = "binary-" + std::to_string(i);
      for (const char *name : {"zero", "one"}) {
        ProgramSearchChoice c;
        c.id = name;
        d.choices.push_back(std::move(c));
      }
      wide.dimensions.push_back(std::move(d));
    }
    options.maxEvaluations = 2;
    std::vector<std::vector<int64_t>> proposed;
    result = searchProgramSpace(
        wide,
        [&](const std::vector<int64_t> &a) {
          proposed.push_back(a);
          ProgramSearchEvaluation e;
          e.feasible = true;
          bool allOne = true;
          for (auto x : a)
            allOne &= x == 1;
          e.costMs = allOne ? 1. : 10.;
          return e;
        },
        options);
    if (!require(proposed.size() == 2 && result.bestEvaluation.costMs == 1. &&
                     result.status == ConstraintSearchStatus::Feasible,
                 "coverage proposal finds jointly improving all-one assignment "
                 "within two callbacks"))
      return 1;
    for (size_t i = 0; i < 8; ++i)
      if (!require(proposed[0][i] == 0 && proposed[1][i] == 1,
                   "all binary dimensions change before last-axis exhaustion"))
        return 1;
    // Kernel parameters are inactive when every operator stays on CPU. The
    // compact guard must preserve every native combination and its measured
    // joint optimum while removing only the declared inactive aliases.
    ProgramSearchSpace conditional;
    for (int d = 0; d < 3; ++d) {
      ProgramSearchDimension dim;
      dim.id = "conditional-" + std::to_string(d);
      for (int c = 0; c < (d == 2 ? 3 : 2); ++c)
        dim.choices.push_back({std::to_string(c), nullptr});
      conditional.dimensions.push_back(std::move(dim));
    }
    conditional.activations.push_back({2, {{0, {1}}, {1, {1}}}});
    ProgramSearchOptions guardOptions;
    guardOptions.wallSeconds = 5;
    guardOptions.maxEvaluations = 64;
    std::set<std::vector<int64_t>> actual, expected;
    for (int64_t a = 0; a < 2; ++a)
      for (int64_t b = 0; b < 2; ++b)
        for (int64_t k = 0; k < 3; ++k)
          if (a || b || k == 0) expected.insert({a, b, k});
    bool firstIsZero = false;
    auto conditionalEvaluator = [&](const std::vector<int64_t> &a) {
      if (actual.empty()) firstIsZero = a == std::vector<int64_t>({0, 0, 0});
      actual.insert(a);
      ProgramSearchEvaluation e;
      e.feasible = true;
      e.costMs = a == std::vector<int64_t>({1, 1, 2}) ? 1. : 10.;
      return e;
    };
    auto guarded = searchProgramSpace(conditional, conditionalEvaluator, guardOptions);
    if (!require(firstIsZero && actual == expected && actual.size() == 10 &&
                     guarded.status == ConstraintSearchStatus::Optimal &&
                     guarded.bestAssignment == std::vector<int64_t>({1, 1, 2}) &&
                     guarded.report.getInteger("activation_literal_cells") == 3,
                 "activation OR removes only inactive aliases, retaining complete joint optimum"))
      return 1;
    guardOptions.maxTupleCells = 2;
    actual.clear();
    guarded = searchProgramSpace(conditional, conditionalEvaluator, guardOptions);
    if (!require(guarded.status == ConstraintSearchStatus::ModelLimit && actual.empty(),
                 "activation payload bound precedes baseline callback")) return 1;
    guardOptions.maxTupleCells = 1000000;
    auto invalidGuard = conditional;
    invalidGuard.activations[0].anyOf[0].choices = {2};
    guarded = searchProgramSpace(invalidGuard, conditionalEvaluator, guardOptions);
    if (!require(guarded.status == ConstraintSearchStatus::InvalidInput && actual.empty(),
                 "out-of-range activation choices rejected before callback")) return 1;
    auto singleton = conditional;
    singleton.dimensions[0].choices.resize(1);
    singleton.activations[0].anyOf = {{0, {0}}};
    actual.clear();
    guarded = searchProgramSpace(singleton, conditionalEvaluator, guardOptions);
    if (!require(guarded.status == ConstraintSearchStatus::Optimal && actual.size() == 6,
                 "constant true activation retains every target choice")) return 1;
    singleton.activations[0].anyOf.clear();
    actual.clear();
    guarded = searchProgramSpace(singleton, conditionalEvaluator, guardOptions);
    if (!require(guarded.status == ConstraintSearchStatus::Optimal && actual.size() == 2,
                 "empty activation fixes the target to canonical zero")) return 1;
    for (int invalid = 0; invalid < 4; ++invalid) {
      auto malformed = conditional;
      if (invalid == 0) malformed.activations.push_back(malformed.activations.front());
      if (invalid == 1) malformed.activations[0].anyOf[0].dimension = 2;
      if (invalid == 2) malformed.activations[0].anyOf[0].choices = {1, 1};
      if (invalid == 3) malformed.activations[0].anyOf[0].choices.clear();
      actual.clear();
      guarded = searchProgramSpace(malformed, conditionalEvaluator, guardOptions);
      if (!require(guarded.status == ConstraintSearchStatus::InvalidInput && actual.empty(),
                   "malformed activation cannot launch baseline work")) return 1;
    }
    ProgramSearchSpace manyOperators;
    for (int d = 0; d < 58; ++d) {
      ProgramSearchDimension dim;
      dim.id = "operator-or-kernel-" + std::to_string(d);
      for (int c = 0; c < (d < 53 ? 2 : 3); ++c)
        dim.choices.push_back({std::to_string(c), nullptr});
      manyOperators.dimensions.push_back(std::move(dim));
    }
    for (size_t d = 53; d < 58; ++d) {
      ProgramSearchActivation activation;
      activation.dimension = d;
      for (size_t p = 0; p < 53; ++p) activation.anyOf.push_back({p, {1}});
      manyOperators.activations.push_back(std::move(activation));
    }
    guardOptions.maxEvaluations = 2;
    int largeCalls = 0;
    guarded = searchProgramSpace(manyOperators, [&](const std::vector<int64_t> &a) {
      ++largeCalls;
      ProgramSearchEvaluation e;
      e.feasible = true;
      e.costMs = 10.;
      return e;
    }, guardOptions);
    if (!require(largeCalls == 2 &&
                     guarded.report.getInteger("activation_literal_cells") == 270 &&
                     guarded.report.getInteger("compatibility_tuple_cells") == 0 &&
                     guarded.report.getInteger("model_variables").value_or(1000) < 256,
                 "53-source OR uses linear-size clauses without auxiliary choice dimensions"))
      return 1;
  }
  ProgramSearchSpace empty;
  options.wallSeconds = 0.001;
  result = searchProgramSpace(
      empty,
      [](const std::vector<int64_t> &) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        ProgramSearchEvaluation e;
        e.feasible = true;
        e.costMs = 1.;
        return e;
      },
      options);
  if (!require(
          result.hasBest &&
              result.report.getBoolean("budget_exhausted") == true &&
              result.report.getBoolean("returned_after_deadline") == true &&
              result.report.getNumber("deadline_overrun_ms").value_or(0) > 0 &&
              result.report.getNumber("callback_deadline_overrun_ms")
                      .value_or(0) > 0 &&
              (result.status == ConstraintSearchStatus::Unknown ||
               result.status == ConstraintSearchStatus::Unavailable),
          "nonpreemptive callback overrun remains visible and retains result"))
    return 1;
  // Invalid controls must be rejected before spending any evaluator work.
  for (int workers : {0, -1, 17, std::numeric_limits<int>::max()}) {
    ProgramSearchOptions invalid;
    invalid.workers = workers;
    const int before = calls;
    auto rejected = searchProgramSpace(space, evaluator, invalid);
    if (!require(rejected.status == ConstraintSearchStatus::InvalidInput &&
                     calls == before,
                 "worker range rejected before evaluator"))
      return 1;
  }
  {
    ProgramSearchOptions invalid;
    invalid.seed = -1;
    const int before = calls;
    auto rejected = searchProgramSpace(space, evaluator, invalid);
    if (!require(rejected.status == ConstraintSearchStatus::InvalidInput &&
                     calls == before,
                 "negative seed rejected before evaluator"))
      return 1;
    invalid.seed = std::numeric_limits<int>::max();
    invalid.maxEvaluations = 1;
    auto accepted = searchProgramSpace(space, evaluator, invalid);
    if (!require(accepted.hasBest && calls == before + 1 &&
                     accepted.status != ConstraintSearchStatus::InvalidInput,
                 "INT_MAX seed accepted with one worker and callback"))
      return 1;
  }
  if (constraintSearchAvailable()) {
    ConstraintSearchProblem cover;
    cover.taskCount = cover.tileCount = 1;
    ConstraintPattern singleton;
    singleton.tasks = {0};
    singleton.costNs = 1;
    cover.patterns.push_back(singleton);
    NPUScheduleProblem schedule;
    schedule.dmaResources.push_back({0, 2});
    schedule.tiles.push_back({0, 0, 2, 4, 0, 0, 0, 1});
    schedule.shards.push_back({0, 1, 1, 1, 4, 1, 1, {0}});
    for (int i = 0; i < 3; ++i) {
      ConstraintSearchOptions invalid;
      invalid.workers = i == 0 ? 0 : (i == 1 ? 17 : 1);
      invalid.randomSeed = i == 2 ? -1 : 0;
      // Invalid option values are rejected before constructing either model.
      auto coverResult = solveConstraintSearch(cover, invalid);
      auto scheduleResult = solveNPUConstraintSchedule(schedule, invalid);
      if (!require(coverResult.status == ConstraintSearchStatus::InvalidInput &&
                       scheduleResult.status ==
                           ConstraintSearchStatus::InvalidInput,
                   "typed cover/scheduler option bounds"))
        return 1;
    }
    ConstraintSearchOptions legal;
    legal.randomSeed = std::numeric_limits<int>::max();
    if (!require(solveConstraintSearch(cover, legal).status ==
                         ConstraintSearchStatus::Optimal &&
                     solveNPUConstraintSchedule(schedule, legal).status ==
                         ConstraintSearchStatus::Optimal,
                 "cover/scheduler INT_MAX seed with one worker"))
      return 1;
  }
  llvm::outs() << "{\"status\":\"passed\",\"checks\":" << checks << "}\n";
  return 0;
}
