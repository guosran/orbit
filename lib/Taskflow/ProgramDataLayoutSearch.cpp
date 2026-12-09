#include "Taskflow/ProgramDataLayoutSearch.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace orbit::taskflow {
namespace {
llvm::json::Object layoutMetadata(const PhysicalLayout &layout) {
  if (const auto *linear = layout.linearLayout()) {
    auto integers = [](const auto &values) {
      llvm::json::Array result;
      for (auto n : values) result.push_back(std::to_string(n));
      return result;
    };
    return llvm::json::Object{{"kind", "linear"},
      {"physical_shape", integers(linear->inputShape())},
      {"logical_shape", integers(linear->outputShape())},
      {"bases", integers(linear->bases())}};
  }
  llvm::json::Array shape, factors, order;
  for (uint64_t extent : layout.logicalShape())
    shape.push_back(std::to_string(extent));
  for (const auto &dimension : layout.dimensionFactors()) {
    llvm::json::Array values;
    for (uint64_t factor : dimension)
      values.push_back(std::to_string(factor));
    factors.push_back(std::move(values));
  }
  for (size_t axis : layout.physicalAxisOrder())
    order.push_back(std::to_string(axis));
  return llvm::json::Object{{"logical_shape", std::move(shape)},
                            {"dimension_factors", std::move(factors)},
                            {"physical_axis_order", std::move(order)}};
}
} // namespace

bool buildProgramDataLayoutSearchSpace(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const DataLayoutSearchOptions &layoutOptions, ProgramSearchSpace &out,
    std::string &error) {
  out = {};
  uint64_t domainSize = 0;
  if (!validateDataLayoutDomain(groups, layoutOptions, domainSize, error))
    return false;
  for (const auto &group : groups) {
    ProgramSearchDimension dimension;
    dimension.id = group.id;
    dimension.scope = "data-layout:" + group.sourceVersionKey;
    dimension.status = "finite-explicit-consumer-contracts";
    dimension.reason = "full-plan evaluator checks complete assignment; no additive cost surrogate";
    for (const auto &choice : group.choices) {
      ProgramSearchChoice binding;
      binding.id = choice.id;
      binding.binding = llvm::json::Object{
          {"source_version_key", group.sourceVersionKey},
          {"immutable_source", group.immutableSource},
          {"layout", layoutMetadata(choice.layout)},
          {"additional_persistent_bytes", std::to_string(choice.persistentBytes)},
          {"consumer_supported", choice.consumerSupported},
          {"consumer_contract_id", choice.consumerContractId},
          {"eligible", choice.eligible},
          {"ineligibility_reason", choice.ineligibilityReason}};
      dimension.choices.push_back(std::move(binding));
    }
    out.dimensions.push_back(std::move(dimension));
  }
  return true;
}

ProgramDataLayoutSearchResult searchProgramDataLayouts(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const ProgramDataLayoutPlanEvaluator &evaluator,
    const DataLayoutSearchOptions &layoutOptions,
    const ProgramSearchOptions &searchOptions) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  ProgramDataLayoutSearchResult result;
  ProgramSearchSpace space;
  auto invalid = [&](const std::string &message) {
    result.validationError = message;
    result.search.status = ConstraintSearchStatus::InvalidInput;
    result.search.report["status"] = "invalid-input";
    result.search.report["reason"] = message;
    result.search.report["finite_domain_optimality_proved"] = false;
  };
  if (!std::isfinite(searchOptions.wallSeconds) || searchOptions.wallSeconds <= 0 ||
      searchOptions.maxEvaluations <= 0 || searchOptions.maxVariables <= 0 ||
      searchOptions.maxConstraints <= 0 || searchOptions.maxTupleCells <= 0 ||
      searchOptions.workers < 1 || searchOptions.workers > 16 || searchOptions.seed < 0) {
    invalid("invalid production ProgramSearch options");
    return result;
  }
  if (!evaluator) {
    invalid("production layout search requires a full-plan evaluator");
    return result;
  }
  if (!buildProgramDataLayoutSearchSpace(groups, layoutOptions, space,
                                       result.validationError)) {
    invalid(result.validationError);
    return result;
  }
  ProgramSearchOptions options = searchOptions;
  // A uint64 layout quota above INT64_MAX does not restrict ProgramSearch's
  // signed quota; cast only after bounding to avoid implementation-defined wrap.
  const uint64_t signedLimit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const auto layoutLimit = static_cast<int64_t>(std::min(layoutOptions.maxEvaluations,
                                                        signedLimit));
  options.maxEvaluations = std::min(options.maxEvaluations, layoutLimit);
  const double validationSeconds = std::chrono::duration<double>(Clock::now() - start).count();
  options.wallSeconds = std::min(options.wallSeconds, layoutOptions.wallSeconds) - validationSeconds;
  if (options.wallSeconds <= 0) {
    result.search.status = ConstraintSearchStatus::Unknown;
    result.search.report["status"] = "unknown";
    result.search.report["reason"] = "deadline during layout-domain validation";
    result.search.report["finite_domain_optimality_proved"] = false;
    return result;
  }
  bool sawBaseline = false;
  uint64_t fullPlanCalls = 0;
  result.search = searchProgramSpace(space, [&](const std::vector<int64_t> &indices) {
    std::vector<size_t> selected;
    for (int64_t index : indices) {
      if (index < 0) {
        result.validationError = "negative production layout assignment index";
        ProgramSearchEvaluation unknown;
        unknown.feasibilityKnown = false;
        unknown.message = result.validationError;
        return unknown;
      }
      selected.push_back(static_cast<size_t>(index));
    }
    DataLayoutEvaluatedAssignment checked;
    ProgramSearchEvaluation full;
    std::string error;
    const bool valid = evaluateDataLayoutAssignment(
        groups, selected, layoutOptions, checked, error,
        [&](const DataLayoutAssignment &assignment) {
          ++fullPlanCalls;
          full = evaluator(assignment);
          return DataLayoutEvaluation{full.feasibilityKnown, full.feasible,
                                      full.costMs, full.message};
        });
    if (!valid) {
      if (result.validationError.empty())
        result.validationError = error;
      full = {};
      full.feasibilityKnown = false;
      full.message = error;
      return full;
    }
    if (!checked.evaluatorCalled) {
      full.feasible = checked.evaluation.feasible;
      full.feasibilityKnown = checked.evaluation.feasibilityKnown;
      full.costMs = checked.evaluation.costMs;
      full.message = checked.evaluation.message;
    }
    if (!sawBaseline) {
      result.baseline = checked;
      sawBaseline = true;
    }
    if (checked.evaluation.feasibilityKnown && checked.evaluation.feasible) {
      if (!checked.evaluation.costMs) {
        if (!result.feasibleUnpriced)
          result.feasibleUnpriced = checked;
      } else if (!result.rankedIncumbent ||
                 *checked.evaluation.costMs < *result.rankedIncumbent->evaluation.costMs) {
        result.rankedIncumbent = checked;
      }
    }
    return full;
  }, options);
  result.search.report["layout_adapter"] = "typed-layout-domain-full-plan-evaluator";
  result.search.report["layout_full_plan_calls"] = std::to_string(fullPlanCalls);
  result.search.report["layout_has_ranked_incumbent"] = result.rankedIncumbent.has_value();
  result.search.report["layout_has_feasible_unpriced"] = result.feasibleUnpriced.has_value();
  result.search.report["layout_objective"] = "complete-plan-invocation-horizon-cost-ms";
  if (!result.validationError.empty())
    invalid(result.validationError);
  return result;
}
} // namespace orbit::taskflow
