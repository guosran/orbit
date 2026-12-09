#include "Taskflow/DataLayoutSearch.h"
#include <chrono>
#include <cmath>
#include <limits>
#include <set>

namespace orbit::taskflow {
namespace {
using Clock = std::chrono::steady_clock;
bool validCost(const std::optional<double> &value) {
  return !value || (std::isfinite(*value) && *value >= 0);
}
void field(std::string &out, const std::string &value) {
  out += std::to_string(value.size()) + ":" + value;
}
void number(std::string &out, uint64_t value) {
  field(out, std::to_string(value));
}
void layoutIdentity(std::string &out, const PhysicalLayout &layout) {
  if (const auto *linear = layout.linearLayout()) {
    field(out, "f2-linear");
    number(out, linear->inputShape().size());
    for (auto n : linear->inputShape()) number(out, n);
    number(out, linear->outputShape().size());
    for (auto n : linear->outputShape()) number(out, n);
    number(out, linear->bases().size());
    for (auto n : linear->bases()) number(out, n);
    return;
  }
  field(out, "integer-split-permutation");
  number(out, layout.logicalShape().size());
  for (uint64_t extent : layout.logicalShape())
    number(out, extent);
  for (const auto &factors : layout.dimensionFactors()) {
    number(out, factors.size());
    for (uint64_t factor : factors)
      number(out, factor);
  }
  for (size_t axis : layout.physicalAxisOrder())
    number(out, axis);
}
bool addBytes(uint64_t &total, uint64_t bytes) {
  if (bytes > std::numeric_limits<uint64_t>::max() - total)
    return false;
  total += bytes;
  return true;
}
} // namespace

const char *dataLayoutSearchStatusName(DataLayoutSearchStatus status) {
  switch (status) {
  case DataLayoutSearchStatus::InvalidInput: return "invalid-input";
  case DataLayoutSearchStatus::Unknown: return "unknown";
  case DataLayoutSearchStatus::Infeasible: return "infeasible";
  case DataLayoutSearchStatus::Feasible: return "feasible";
  case DataLayoutSearchStatus::Optimal: return "optimal";
  }
  return "unknown";
}

bool validateDataLayoutDomain(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const DataLayoutSearchOptions &options, uint64_t &domainSize,
    std::string &error) {
  error.clear();
  domainSize = 0;
  auto fail = [&](const std::string &message) {
    domainSize = 0;
    error = message;
    return false;
  };
  if (!options.invocations || !options.maxDomainSize ||
      !options.maxEvaluations || !std::isfinite(options.wallSeconds) ||
      options.wallSeconds <= 0)
    return fail("invocations/domain/evaluation/wall budgets must be positive and finite");
  if (options.costScope != DataLayoutCostScope::Unspecified &&
      options.costScope != DataLayoutCostScope::ExplicitlySerial)
    return fail("invalid layout cost scope");

  domainSize = 1;
  std::set<std::string> groupIds;
  for (const auto &group : groups) {
    if (group.id.empty() || !groupIds.insert(group.id).second ||
        group.sourceVersionKey.empty() || group.choices.empty())
      return fail("groups require unique nonempty IDs, source/version keys, and baseline choices");
    if (group.choices.size() > options.maxDomainSize / domainSize)
      return fail("layout Cartesian domain exceeds maxDomainSize");
    domainSize *= group.choices.size();
    std::set<std::string> choiceIds;
    for (const auto &choice : group.choices) {
      if (choice.id.empty() || !choiceIds.insert(choice.id).second)
        return fail("choice IDs must be nonempty and unique within their group");
      if (!choice.layout.valid() ||
          choice.layout.logicalShape() != group.choices.front().layout.logicalShape())
        return fail("choices require valid layouts of the same logical shape");
      if (!validCost(choice.setupMs) || !validCost(choice.perInvocationMs))
        return fail("layout costs must be finite and nonnegative when supplied");
      if (choice.consumerSupported && choice.consumerContractId.empty())
        return fail("supported layout choices require a consumer contract ID");
    }
  }
  return true;
}

bool evaluateDataLayoutAssignment(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const std::vector<size_t> &indices,
    const DataLayoutSearchOptions &options,
    DataLayoutEvaluatedAssignment &out, std::string &error,
    const DataLayoutPlanEvaluator &evaluator) {
  error.clear();
  out = {};
  auto fail = [&](const std::string &message) {
    error = message;
    out = {};
    return false;
  };
  if (indices.size() != groups.size())
    return fail("layout assignment arity differs from domain");
  for (size_t i = 0; i < indices.size(); ++i)
    if (indices[i] >= groups[i].choices.size())
      return fail("layout assignment index outside domain");
  if (!evaluator && options.costScope != DataLayoutCostScope::ExplicitlySerial)
    return fail("supply a full-plan evaluator or an explicitly serial cost scope");
  auto &assignment = out.assignment;
  assignment.choiceIndices = indices;
  assignment.persistentBytes = options.baselinePersistentBytes;
  assignment.identity = "orbit-data-layout-v1:";
  number(assignment.identity, options.invocations);
  number(assignment.identity, options.baselinePersistentBytes);
  number(assignment.identity, groups.size());
  auto &evaluation = out.evaluation;
  evaluation.feasible = true;
  auto reject = [&](const std::string &reason) {
    evaluation.feasible = false;
    if (evaluation.message.empty())
      evaluation.message = reason;
  };
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto &group = groups[i];
    const auto &choice = group.choices[indices[i]];
    assignment.groupIds.push_back(group.id);
    assignment.choiceIds.push_back(choice.id);
    assignment.sourceVersionKeys.push_back(group.sourceVersionKey);
    field(assignment.identity, group.id);
    field(assignment.identity, group.sourceVersionKey);
    field(assignment.identity, choice.id);
    field(assignment.identity, choice.consumerContractId);
    number(assignment.identity, choice.persistentBytes);
    layoutIdentity(assignment.identity, choice.layout);
    if (!choice.eligible)
      reject(choice.ineligibilityReason.empty() ? "layout choice is ineligible" :
                                                choice.ineligibilityReason);
    if (!choice.consumerSupported)
      reject("consumer/backend does not support this layout choice");
    if (indices[i] && !group.immutableSource)
      reject("cached nonbaseline layout requires an immutable source/version");
    if (!addBytes(assignment.persistentBytes, choice.persistentBytes))
      reject("persistent byte count overflows uint64");
  }
  if (options.capacityBytes && assignment.persistentBytes > *options.capacityBytes)
    reject("persistent layout bytes exceed capacity");
  if (evaluation.feasible && evaluator) {
    out.evaluatorCalled = true;
    evaluation = evaluator(assignment);
    if (!validCost(evaluation.costMs))
      return fail("full-plan evaluator returned a nonfinite or negative cost");
    if (evaluation.costMs && (!evaluation.feasibilityKnown || !evaluation.feasible))
      return fail("full-plan cost requires known feasible evaluation");
  } else if (evaluation.feasible) {
    bool priced = true;
    long double setup = 0, steady = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
      const auto &choice = groups[i].choices[indices[i]];
      priced &= choice.setupMs.has_value() && choice.perInvocationMs.has_value();
      if (choice.setupMs)
        setup += static_cast<long double>(*choice.setupMs);
      if (choice.perInvocationMs)
        steady += static_cast<long double>(*choice.perInvocationMs);
    }
    if (priced) {
      long double cost = setup + static_cast<long double>(options.invocations) * steady;
      if (!std::isfinite(cost) || cost > std::numeric_limits<double>::max())
        return fail("serial layout objective overflows finite double cost");
      evaluation.costMs = static_cast<double>(cost);
    }
  }
  return true;
}

DataLayoutSearchResult searchDataLayouts(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const DataLayoutSearchOptions &options,
    const DataLayoutPlanEvaluator &evaluator) {
  const auto start = Clock::now();
  DataLayoutSearchResult result;
  auto elapsed = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  auto invalid = [&](const std::string &message) {
    result.status = DataLayoutSearchStatus::InvalidInput;
    result.message = message;
    result.statistics.elapsedMs = elapsed() * 1000;
    return result;
  };
  uint64_t domainSize = 0;
  std::string validationError;
  if (!validateDataLayoutDomain(groups, options, domainSize, validationError))
    return invalid(validationError);
  if (!evaluator && options.costScope != DataLayoutCostScope::ExplicitlySerial)
    return invalid("supply a full-plan evaluator or an explicitly serial cost scope");
  result.statistics.domainSize = domainSize;
  std::vector<size_t> indices(groups.size(), 0);
  bool allDecidedAndPriced = true;
  for (uint64_t ordinal = 0; ordinal < domainSize; ++ordinal) {
    if (result.statistics.evaluated >= options.maxEvaluations) {
      result.statistics.evaluationBudgetExhausted = true;
      break;
    }
    if (elapsed() >= options.wallSeconds) {
      result.statistics.wallBudgetExhausted = true;
      break;
    }
    DataLayoutEvaluatedAssignment candidate;
    std::string evaluationError;
    if (!evaluateDataLayoutAssignment(groups, indices, options, candidate,
                                      evaluationError, evaluator))
      return invalid(evaluationError);
    if (candidate.evaluatorCalled)
      ++result.statistics.evaluatorCalls;
    const auto &evaluation = candidate.evaluation;
    ++result.statistics.evaluated;
    if (!ordinal)
      result.baseline = candidate;
    if (!evaluation.feasibilityKnown) {
      ++result.statistics.unknownFeasibility;
      allDecidedAndPriced = false;
    } else if (!evaluation.feasible) {
      ++result.statistics.knownInfeasible;
    } else {
      ++result.statistics.knownFeasible;
      if (!evaluation.costMs) {
        ++result.statistics.feasibleUnpriced;
        allDecidedAndPriced = false;
        if (!result.feasibleUnpriced)
          result.feasibleUnpriced = candidate;
      } else if (!result.rankedIncumbent ||
                 *evaluation.costMs < *result.rankedIncumbent->evaluation.costMs) {
        result.rankedIncumbent = candidate;
      }
    }
    // Last group varies fastest. The empty Cartesian product has one plan.
    for (size_t i = groups.size(); i > 0; --i) {
      if (++indices[i - 1] < groups[i - 1].choices.size())
        break;
      indices[i - 1] = 0;
    }
  }
  result.complete = result.statistics.evaluated == domainSize;
  result.finiteDomainOptimum = result.complete && allDecidedAndPriced &&
                              result.rankedIncumbent.has_value();
  result.provedInfeasible = result.complete &&
                           result.statistics.knownInfeasible == domainSize;
  result.status = result.finiteDomainOptimum ? DataLayoutSearchStatus::Optimal :
                  result.provedInfeasible ? DataLayoutSearchStatus::Infeasible :
                  result.statistics.knownFeasible ? DataLayoutSearchStatus::Feasible :
                                                   DataLayoutSearchStatus::Unknown;
  if (result.statistics.wallBudgetExhausted)
    result.message = "soft wall-time budget exhausted";
  else if (result.statistics.evaluationBudgetExhausted)
    result.message = "evaluation budget exhausted";
  else if (!allDecidedAndPriced)
    result.message = "complete domain contains unknown feasibility or unpriced feasible plans";
  else
    result.message = "complete finite layout domain evaluated";
  result.statistics.elapsedMs = elapsed() * 1000;
  return result;
}
} // namespace orbit::taskflow
