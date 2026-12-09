#include "Taskflow/ProgramDataLayoutSearch.h"
#include <iostream>
#include <limits>
using namespace orbit::taskflow;

int main() {
  unsigned checks = 0;
  bool ok = true;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else
      std::cerr << "FAIL: " << label << '\n';
    return condition;
  };
  PhysicalLayout dense, packed;
  std::string error;
  if (!PhysicalLayout::rowMajor({4, 8}, dense, error) ||
      !PhysicalLayout::createFactored({4, 8}, {{4}, {2, 4}}, {1, 0, 2}, packed, error)) {
    std::cerr << error << '\n';
    return 1;
  }
  DataLayoutChoice baseline;
  baseline.id = "baseline";
  baseline.layout = dense;
  baseline.consumerSupported = true;
  baseline.consumerContractId = "test-full-plan-consumer-v1";
  auto alternate = baseline;
  alternate.id = "cached";
  alternate.layout = packed;
  alternate.persistentBytes = 128;
  DataLayoutChoiceGroup first;
  first.id = "first-weight-copy";
  first.sourceVersionKey = "weight-a:v1";
  first.immutableSource = true;
  first.choices = {baseline, alternate};
  auto second = first;
  second.id = "second-weight-copy";
  second.sourceVersionKey = "weight-b:v1";
  DataLayoutSearchOptions layoutOptions;
  layoutOptions.invocations = 8;
  ProgramSearchSpace space;
  ok &= require(buildProgramDataLayoutSearchSpace({first, second}, layoutOptions,
                                                 space, error) &&
                    space.dimensions.size() == 2 && space.dimensions[0].choices.size() == 2 &&
                    space.dimensions[0].choices[0].id == "baseline",
                "typed layout groups become baseline-first production dimensions");
  const auto *binding = space.dimensions[0].choices[1].binding.getAsObject();
  ok &= require(binding && binding->getString("source_version_key") == "weight-a:v1" &&
                    binding->getString("additional_persistent_bytes") == "128" &&
                    binding->getObject("layout") &&
                    binding->getObject("layout")->getArray("dimension_factors")->size() == 2,
                "binding carries exact layout, version and memory metadata");
  unsigned calls = 0;
  std::vector<size_t> firstSeen;
  auto evaluator = [&](const DataLayoutAssignment &a) {
    if (!calls)
      firstSeen = a.choiceIndices;
    ++calls;
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    // Coupled cost: two cached copies contend for a shared transfer engine.
    // The complete plan's best assignment differs from independent minimizers.
    evaluation.costMs = a.choiceIndices == std::vector<size_t>{0, 0} ? 100 :
                        a.choiceIndices == std::vector<size_t>{0, 1} ? 20 :
                        a.choiceIndices == std::vector<size_t>{1, 0} ? 30 : 200;
    evaluation.result = llvm::json::Object{{"complete_plan", true},
                                          {"source_version", a.sourceVersionKeys[0]}};
    evaluation.sourceMLIR = "test-source-full-plan-witness";
    return evaluation;
  };
  auto joint = searchProgramDataLayouts({first, second}, evaluator, layoutOptions);
  ok &= require(joint.baseline && firstSeen == std::vector<size_t>{0, 0} &&
                    joint.baseline->evaluation.costMs == 100,
                "actual ProgramSearch checks baseline first");
  const bool solverAvailable = joint.search.status != ConstraintSearchStatus::Unavailable;
  if (solverAvailable) {
    ok &= require(joint.search.status == ConstraintSearchStatus::Optimal &&
                      joint.search.bestAssignment == std::vector<int64_t>{0, 1} &&
                      joint.rankedIncumbent && joint.rankedIncumbent->evaluation.costMs == 20 &&
                      calls == 4 && joint.search.bestEvaluation.sourceMLIR ==
                                        "test-source-full-plan-witness" &&
                      joint.search.bestEvaluation.result.getAsObject()->getBoolean("complete_plan") == true,
                  "production joint search preserves coupled objective and complete evaluator payload");
    auto unpriced = searchProgramDataLayouts({first}, [](const auto &a) {
      ProgramSearchEvaluation e;
      e.feasible = true;
      if (!a.choiceIndices[0])
        e.costMs = 10;
      return e;
    });
    ok &= require(unpriced.search.status == ConstraintSearchStatus::Feasible &&
                      unpriced.rankedIncumbent && unpriced.feasibleUnpriced &&
                      unpriced.feasibleUnpriced->assignment.choiceIndices[0] == 1 &&
                      !unpriced.search.report.getBoolean("finite_domain_optimality_proved").value_or(true),
                  "unpriced feasible assignment kept separately and prevents production optimum");
    auto unknown = searchProgramDataLayouts({first}, [](const auto &a) {
      ProgramSearchEvaluation e;
      e.feasible = !a.choiceIndices[0];
      e.feasibilityKnown = !a.choiceIndices[0];
      if (e.feasible)
        e.costMs = 10;
      return e;
    });
    ok &= require(unknown.search.status == ConstraintSearchStatus::Feasible &&
                      !unknown.search.report.getBoolean("finite_domain_optimality_proved").value_or(true),
                  "unknown feasibility prevents production optimum");
  } else {
    ok &= require(calls == 1 && !joint.search.report.getBoolean("finite_domain_optimality_proved").value_or(true),
                  "missing optional solver checks baseline without optimum claim");
  }
  auto guarded = first;
  guarded.choices[1].consumerSupported = false;
  calls = 0;
  auto guardResult = searchProgramDataLayouts({guarded}, [&](const auto &a) {
    ++calls;
    ProgramSearchEvaluation e;
    e.feasible = true;
    e.costMs = 1;
    return e;
  });
  ok &= require(calls == 1 && guardResult.rankedIncumbent &&
                    guardResult.rankedIncumbent->assignment.choiceIndices[0] == 0,
                "consumer guard runs before production full-plan callback");
  auto capacity = layoutOptions;
  capacity.capacityBytes = 1;
  calls = 0;
  auto capacityResult = searchProgramDataLayouts({first}, [&](const auto &) {
    ++calls;
    ProgramSearchEvaluation e;
    e.feasible = true;
    e.costMs = 1;
    return e;
  }, capacity);
  ok &= require(calls == 1 && capacityResult.rankedIncumbent &&
                    capacityResult.rankedIncumbent->assignment.persistentBytes == 0,
                "capacity guard is shared with finite planner");
  auto invalidOptions = ProgramSearchOptions{};
  invalidOptions.wallSeconds = 0;
  ok &= require(searchProgramDataLayouts({first}, evaluator, {}, invalidOptions).search.status ==
                    ConstraintSearchStatus::InvalidInput, "zero original wall budget is invalid");
  invalidOptions.wallSeconds = std::numeric_limits<double>::quiet_NaN();
  ok &= require(searchProgramDataLayouts({first}, evaluator, {}, invalidOptions).search.status ==
                    ConstraintSearchStatus::InvalidInput, "NaN original wall budget is invalid");
  auto bounded = layoutOptions;
  bounded.maxDomainSize = 1;
  calls = 0;
  auto boundedResult = searchProgramDataLayouts({first}, evaluator, bounded);
  ok &= require(!calls && boundedResult.search.status == ConstraintSearchStatus::InvalidInput,
                "oversized domain rejected without callbacks");
  auto quota = layoutOptions;
  quota.maxEvaluations = 1;
  calls = 0;
  auto limited = searchProgramDataLayouts({first, second}, evaluator, quota);
  ok &= require(calls == 1 && limited.baseline && limited.rankedIncumbent &&
                    limited.search.status != ConstraintSearchStatus::Optimal,
                "layout evaluation quota bounds production driver");
  auto invalidEvaluation = searchProgramDataLayouts({first}, [](const auto &) {
    ProgramSearchEvaluation e;
    e.feasible = true;
    e.costMs = std::numeric_limits<double>::infinity();
    return e;
  });
  ok &= require(invalidEvaluation.search.status == ConstraintSearchStatus::InvalidInput &&
                    !invalidEvaluation.validationError.empty() &&
                    !invalidEvaluation.search.report.getBoolean("finite_domain_optimality_proved").value_or(true),
                "invalid full-plan cost cannot produce production optimum");
  std::cout << "program data layout search checks: " << checks
            << (solverAvailable ? " (production solver)" : " (baseline-only solver stub)") << '\n';
  return ok ? 0 : 1;
}
