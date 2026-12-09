#ifndef ORBIT_TASKFLOW_DATA_LAYOUT_SEARCH_H
#define ORBIT_TASKFLOW_DATA_LAYOUT_SEARCH_H

#include "Taskflow/PhysicalLayout.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace orbit::taskflow {

struct DataLayoutChoice {
  std::string id;
  PhysicalLayout layout;
  // Additional simultaneously resident bytes above baselinePersistentBytes.
  uint64_t persistentBytes = 0;
  // Missing cost is unknown. Use an explicit zero for a free transform.
  std::optional<double> setupMs, perInvocationMs;
  // The caller supplies a real consumer/backend acceptance contract. The
  // physical layout itself is not evidence that any backend can consume it.
  bool consumerSupported = false;
  std::string consumerContractId;
  bool eligible = true;
  std::string ineligibilityReason;
};
struct DataLayoutChoiceGroup {
  std::string id;
  // Names the precise immutable tensor/copy version. Any source update must
  // change this key; the graph/runtime wrapper is responsible for verifying it.
  std::string sourceVersionKey;
  bool immutableSource = false;
  // Index zero is the baseline and is visited first. All choices have the same
  // logical shape. Nonbaseline cached choices require immutableSource.
  std::vector<DataLayoutChoice> choices;
};
struct DataLayoutAssignment {
  std::vector<size_t> choiceIndices;
  std::vector<std::string> groupIds, choiceIds, sourceVersionKeys;
  uint64_t persistentBytes = 0;
  // A deterministic length-prefixed serialization, not a cryptographic digest.
  // Includes source/version, layout, contract, and byte-count identity.
  std::string identity;
};
struct DataLayoutEvaluation {
  bool feasibilityKnown = true;
  bool feasible = false;
  // Cost for this entire assignment and invocation horizon, not a sum inferred
  // from per-copy costs. Absent means unknown even for a feasible assignment.
  std::optional<double> costMs;
  std::string message;
};
struct DataLayoutEvaluatedAssignment {
  DataLayoutAssignment assignment;
  DataLayoutEvaluation evaluation;
  bool evaluatorCalled = false;
};
using DataLayoutPlanEvaluator = std::function<DataLayoutEvaluation(
    const DataLayoutAssignment &)>;

enum class DataLayoutCostScope { Unspecified, ExplicitlySerial };
struct DataLayoutSearchOptions {
  uint64_t invocations = 1;
  uint64_t baselinePersistentBytes = 0;
  std::optional<uint64_t> capacityBytes;
  // Used only without a full-plan evaluator. ExplicitlySerial permits
  // sum(setupMs) + invocations * sum(perInvocationMs). This is not a model of
  // concurrent makespan or a shared-resource schedule.
  DataLayoutCostScope costScope = DataLayoutCostScope::Unspecified;
  uint64_t maxDomainSize = 1000000;
  uint64_t maxEvaluations = 2048;
  double wallSeconds = 600;
};
enum class DataLayoutSearchStatus {
  InvalidInput, Unknown, Infeasible, Feasible, Optimal
};
struct DataLayoutSearchStatistics {
  uint64_t domainSize = 0, evaluated = 0, evaluatorCalls = 0;
  uint64_t knownInfeasible = 0, knownFeasible = 0;
  uint64_t unknownFeasibility = 0, feasibleUnpriced = 0;
  bool evaluationBudgetExhausted = false, wallBudgetExhausted = false;
  double elapsedMs = 0;
};
struct DataLayoutSearchResult {
  DataLayoutSearchStatus status = DataLayoutSearchStatus::Unknown;
  std::string message;
  bool complete = false, finiteDomainOptimum = false, provedInfeasible = false;
  std::optional<DataLayoutEvaluatedAssignment> baseline;
  std::optional<DataLayoutEvaluatedAssignment> rankedIncumbent;
  // Kept independently: an unpriced feasible plan must not replace a ranked
  // incumbent or permit an optimality claim.
  std::optional<DataLayoutEvaluatedAssignment> feasibleUnpriced;
  DataLayoutSearchStatistics statistics;
};

// Validate once before evaluating assignments through the reusable helper below.
// Validation never invokes a cost evaluator.
bool validateDataLayoutDomain(const std::vector<DataLayoutChoiceGroup> &groups,
                             const DataLayoutSearchOptions &options,
                             uint64_t &domainSize, std::string &error);
// Requires a domain/options pair accepted by validateDataLayoutDomain. Checks
// assignment bounds and local guards, constructs identity, then invokes at most
// one full-plan callback. false means invalid assignment or evaluator output.
bool evaluateDataLayoutAssignment(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const std::vector<size_t> &choiceIndices,
    const DataLayoutSearchOptions &options,
    DataLayoutEvaluatedAssignment &out, std::string &error,
    const DataLayoutPlanEvaluator &evaluator = {});

// A bounded tiny layout subproblem, suitable for local candidate generation
// within ProgramSearch. Enumerates the Cartesian domain deterministically, with
// the all-zero baseline first and earlier choices winning exact cost ties.
// Capacity and explicit eligibility/consumer guards precede the evaluator.
// Unknown feasibility/cost prevents both optimality and infeasibility proofs.
// Callbacks must not throw and are synchronous/nonpreemptive: wall time is a
// soft quota including validation and evaluator time. No generic ProgramGraph
// acceptance or runtime source-version validation is implied by this API.
DataLayoutSearchResult searchDataLayouts(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const DataLayoutSearchOptions &options = {},
    const DataLayoutPlanEvaluator &evaluator = {});
const char *dataLayoutSearchStatusName(DataLayoutSearchStatus status);

} // namespace orbit::taskflow
#endif
