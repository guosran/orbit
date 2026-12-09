#include "Taskflow/DataLayoutSearch.h"
#include <chrono>
#include <iostream>
#include <limits>
#include <thread>
using namespace orbit::taskflow;

int main() {
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (!condition)
      std::cerr << "FAIL: " << label << '\n';
    else
      ++checks;
    return condition;
  };
  bool ok = true;
  PhysicalLayout dense, packed;
  std::string error;
  ok &= require(PhysicalLayout::rowMajor({4, 8}, dense, error), "dense layout");
  ok &= require(PhysicalLayout::create({4, 8}, {2, 4}, {0, 2, 1, 3}, packed, error),
                "packed layout");
  if (!ok)
    return 1;
  DataLayoutChoice base;
  base.id = "dense";
  base.layout = dense;
  base.setupMs = 0;
  base.perInvocationMs = 10;
  base.consumerSupported = true;
  base.consumerContractId = "explicit-test-consumer-v1";
  DataLayoutChoice cached = base;
  cached.id = "packed";
  cached.layout = packed;
  cached.persistentBytes = 128;
  cached.setupMs = 15;
  cached.perInvocationMs = 8;
  DataLayoutChoiceGroup group;
  group.id = "weight-copy";
  group.sourceVersionKey = "weights:version-1";
  group.immutableSource = true;
  group.choices = {base, cached};
  DataLayoutSearchOptions serial;
  serial.costScope = DataLayoutCostScope::ExplicitlySerial;
  serial.invocations = 7;
  auto seven = searchDataLayouts({group}, serial);
  ok &= require(seven.finiteDomainOptimum && seven.complete &&
                    seven.rankedIncumbent->assignment.choiceIndices == std::vector<size_t>{0} &&
                    seven.rankedIncumbent->evaluation.costMs == 70,
                "seven invocations retain baseline");
  serial.invocations = 8;
  auto eight = searchDataLayouts({group}, serial);
  ok &= require(eight.finiteDomainOptimum &&
                    eight.rankedIncumbent->assignment.choiceIndices == std::vector<size_t>{1} &&
                    eight.rankedIncumbent->evaluation.costMs == 79,
                "eight invocations amortize packing");
  LinearLayout binary;
  PhysicalLayout swizzled;
  if (!LinearLayout::create({4, 8}, {4, 8}, {1, 2, 4, 9, 18}, binary, error) ||
      !PhysicalLayout::fromLinearLayout(binary, swizzled, error)) return 1;
  auto binaryGroup = group;
  binaryGroup.choices[1].layout = swizzled;
  auto binaryResult = searchDataLayouts({binaryGroup}, serial);
  ok &= require(binaryResult.rankedIncumbent &&
      binaryResult.rankedIncumbent->assignment.choiceIndices[0] == 1 &&
      binaryResult.rankedIncumbent->assignment.identity != eight.rankedIncumbent->assignment.identity,
      "F2 XOR layout participates in search with distinct exact mapping identity");
  auto tieGroup = group;
  tieGroup.choices[1].setupMs = 16;
  auto tie = searchDataLayouts({tieGroup}, serial);
  ok &= require(tie.rankedIncumbent->assignment.choiceIndices == std::vector<size_t>{0},
                "exact ties retain baseline");

  serial.baselinePersistentBytes = 128;
  serial.capacityBytes = 200;
  auto capacity = searchDataLayouts({group}, serial);
  ok &= require(capacity.finiteDomainOptimum && capacity.statistics.knownInfeasible == 1 &&
                    capacity.rankedIncumbent->assignment.choiceIndices[0] == 0,
                "capacity rejects simultaneous packed copy");
  serial.baselinePersistentBytes = 0;
  serial.capacityBytes.reset();
  auto second = group;
  second.id = "second-copy";
  second.sourceVersionKey = "other-weights:version-1";
  std::vector<std::vector<size_t>> order;
  auto coupled = searchDataLayouts({group, second}, {}, [&](const auto &a) {
    order.push_back(a.choiceIndices);
    double cost = a.choiceIndices == std::vector<size_t>{0, 0} ? 100 :
                  a.choiceIndices == std::vector<size_t>{0, 1} ? 20 :
                  a.choiceIndices == std::vector<size_t>{1, 0} ? 30 : 200;
    return DataLayoutEvaluation{true, true, cost, "shared-resource makespan"};
  });
  ok &= require(coupled.finiteDomainOptimum && coupled.statistics.evaluatorCalls == 4 &&
                    coupled.rankedIncumbent->assignment.choiceIndices == std::vector<size_t>{0, 1} &&
                    order == std::vector<std::vector<size_t>>{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
                "full-plan callback ranks coupled plans in deterministic order");

  auto budget = serial;
  budget.maxEvaluations = 1;
  auto limited = searchDataLayouts({group}, budget);
  ok &= require(limited.baseline && limited.rankedIncumbent && !limited.complete &&
                    !limited.finiteDomainOptimum && limited.statistics.evaluationBudgetExhausted,
                "evaluation budget retains checked baseline without proof");
  DataLayoutSearchOptions wall;
  wall.wallSeconds = 0.01;
  auto timed = searchDataLayouts({group}, wall, [](const auto &) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return DataLayoutEvaluation{true, true, 1, {}};
  });
  ok &= require(timed.baseline && timed.statistics.wallBudgetExhausted &&
                    !timed.complete && !timed.finiteDomainOptimum,
                "soft wall budget includes nonpreemptive evaluator time");

  auto unknown = searchDataLayouts({group}, {}, [](const auto &a) {
    if (a.choiceIndices[0])
      return DataLayoutEvaluation{false, false, {}, "unknown feasibility"};
    return DataLayoutEvaluation{true, true, 10, {}};
  });
  ok &= require(unknown.complete && unknown.rankedIncumbent &&
                    unknown.statistics.unknownFeasibility == 1 && !unknown.finiteDomainOptimum &&
                    !unknown.provedInfeasible, "unknown feasibility prevents proof");
  auto unpriced = searchDataLayouts({group}, {}, [](const auto &a) {
    return DataLayoutEvaluation{true, true, a.choiceIndices[0] ? std::optional<double>{} :
                                                        std::optional<double>{10}, {}};
  });
  ok &= require(unpriced.complete && unpriced.rankedIncumbent && unpriced.feasibleUnpriced &&
                    unpriced.feasibleUnpriced->assignment.choiceIndices[0] == 1 &&
                    !unpriced.finiteDomainOptimum && unpriced.statistics.feasibleUnpriced == 1,
                "retain feasible unpriced plan separately from ranked incumbent");
  auto noPrice = group;
  noPrice.choices[0].setupMs.reset();
  noPrice.choices[1].perInvocationMs.reset();
  auto serialUnknown = searchDataLayouts({noPrice}, serial);
  ok &= require(!serialUnknown.rankedIncumbent && serialUnknown.feasibleUnpriced &&
                    !serialUnknown.finiteDomainOptimum && !serialUnknown.provedInfeasible,
                "missing serial costs stay unknown");
  auto unknownOnly = searchDataLayouts({group}, {}, [](const auto &) {
    return DataLayoutEvaluation{false, false, {}, {}};
  });
  ok &= require(unknownOnly.status == DataLayoutSearchStatus::Unknown &&
                    !unknownOnly.provedInfeasible, "unknown is not infeasible");
  auto infeasible = searchDataLayouts({group}, {}, [](const auto &) {
    return DataLayoutEvaluation{true, false, {}, "full checker rejects"};
  });
  ok &= require(infeasible.provedInfeasible && infeasible.complete &&
                    infeasible.status == DataLayoutSearchStatus::Infeasible,
                "complete known infeasibility proof");

  auto version2 = group;
  version2.sourceVersionKey = "weights:version-2";
  auto changed = searchDataLayouts({version2}, serial);
  ok &= require(eight.rankedIncumbent->assignment.identity !=
                    changed.rankedIncumbent->assignment.identity &&
                    changed.rankedIncumbent->assignment.sourceVersionKeys[0] == "weights:version-2",
                "immutable source versions participate in plan identity");
  auto mutableGroup = group;
  mutableGroup.immutableSource = false;
  auto mutableResult = searchDataLayouts({mutableGroup}, serial);
  ok &= require(mutableResult.statistics.knownInfeasible == 1 &&
                    mutableResult.rankedIncumbent->assignment.choiceIndices[0] == 0,
                "mutable source cannot reuse alternate cached layout");
  auto unsupported = group;
  unsupported.choices[1].consumerSupported = false;
  auto unsupportedResult = searchDataLayouts({unsupported}, {}, [](const auto &) {
    return DataLayoutEvaluation{true, true, 1, {}};
  });
  ok &= require(unsupportedResult.statistics.evaluatorCalls == 1 &&
                    unsupportedResult.statistics.knownInfeasible == 1,
                "unsupported consumer excluded before full evaluation");
  auto ineligible = group;
  ineligible.choices[1].eligible = false;
  ineligible.choices[1].ineligibilityReason = "copy cannot persist";
  ok &= require(searchDataLayouts({ineligible}, serial).statistics.knownInfeasible == 1,
                "explicit eligibility guard");

  auto bad = serial;
  bad.maxDomainSize = 1;
  unsigned calls = 0;
  auto oversized = searchDataLayouts({group}, bad, [&](const auto &) {
    ++calls;
    return DataLayoutEvaluation{};
  });
  ok &= require(oversized.status == DataLayoutSearchStatus::InvalidInput && !calls,
                "domain bound validated before callbacks");
  auto missingVersion = group;
  missingVersion.sourceVersionKey.clear();
  ok &= require(searchDataLayouts({missingVersion}, serial).status ==
                    DataLayoutSearchStatus::InvalidInput, "missing version rejected");
  auto invalidLayout = group;
  invalidLayout.choices[1].layout = PhysicalLayout();
  ok &= require(searchDataLayouts({invalidLayout}, serial).status ==
                    DataLayoutSearchStatus::InvalidInput, "invalid layout rejected");
  auto invalidCost = group;
  invalidCost.choices[1].setupMs = std::numeric_limits<double>::quiet_NaN();
  ok &= require(searchDataLayouts({invalidCost}, serial).status ==
                    DataLayoutSearchStatus::InvalidInput, "NaN input cost rejected");
  auto badCallback = searchDataLayouts({group}, {}, [](const auto &) {
    return DataLayoutEvaluation{true, true, std::numeric_limits<double>::infinity(), {}};
  });
  ok &= require(badCallback.status == DataLayoutSearchStatus::InvalidInput &&
                    !badCallback.finiteDomainOptimum, "nonfinite callback cost rejected");
  auto huge = group;
  huge.choices[1].setupMs = std::numeric_limits<double>::max();
  huge.choices[1].perInvocationMs = std::numeric_limits<double>::max();
  ok &= require(searchDataLayouts({huge}, serial).status ==
                    DataLayoutSearchStatus::InvalidInput, "serial cost overflow rejected");
  auto byteOverflow = serial;
  byteOverflow.baselinePersistentBytes = std::numeric_limits<uint64_t>::max();
  auto bytes = searchDataLayouts({group}, byteOverflow);
  ok &= require(bytes.statistics.knownInfeasible == 1 &&
                    bytes.rankedIncumbent->assignment.choiceIndices[0] == 0,
                "persistent byte overflow cannot wrap into capacity");
  ok &= require(searchDataLayouts({group}).status == DataLayoutSearchStatus::InvalidInput,
                "serial assumption must be explicit");
  std::cout << "data layout search checks: " << checks << '\n';
  return ok ? 0 : 1;
}
