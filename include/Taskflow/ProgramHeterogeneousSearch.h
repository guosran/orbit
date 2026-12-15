#ifndef ORBIT_TASKFLOW_PROGRAM_HETEROGENEOUS_SEARCH_H
#define ORBIT_TASKFLOW_PROGRAM_HETEROGENEOUS_SEARCH_H
#include "Taskflow/HeterogeneousMapping.h"
#include "Taskflow/ProgramSearch.h"
namespace orbit::taskflow {
struct ProgramHeterogeneousSearchOptions {
  ProgramSearchOptions search;
  // Empty: {cpu,npu} for each task, with CPU as the all-zero baseline.
  // Otherwise one nonempty, duplicate-free row per original source task.
  std::vector<std::vector<std::string>> taskDeviceChoices;
  // Empty: {false,true} for each boundary. Otherwise one nonempty row per
  // boundary before tasks 1..N-1. Singleton rows freeze cuts or joins.
  std::vector<std::vector<bool>> boundaryChoices;
};
using ProgramHeterogeneousEvaluator =
    std::function<ProgramSearchEvaluation(const HeterogeneousMappingPlan &)>;
bool buildProgramHeterogeneousSearchSpace(
    const GenericAnalysis &, const ProgramHeterogeneousSearchOptions &,
    ProgramSearchSpace &, std::string &error);
std::string programHeterogeneousSearchSpaceIdentity(const GenericAnalysis &,
                                                    const ProgramSearchSpace &);
// Strict typed decoding of every dimension, binding and compatibility table.
// Device changes imply boundaries; an explicit cut there is a harmless alias.
// Mapping uses the existing public region/visibility/copy builder and checker.
bool materializeProgramHeterogeneousAssignment(const GenericAnalysis &,
                                               const ProgramSearchSpace &,
                                               const std::vector<int64_t> &,
                                               HeterogeneousMappingPlan &,
                                               std::string &error);
// A mapping the existing adapter cannot implement is UNKNOWN, not a proof of
// physical infeasibility. The caller alone supplies a complete cost/checker.
// result wraps its original JSON as cost_evaluation and appends heterogeneous
// source/choice/space/graph identities and the complete public graph.
ProgramSearchEvaluation evaluateProgramHeterogeneousAssignment(
    const GenericAnalysis &, const ProgramSearchSpace &,
    const std::vector<int64_t> &, const ProgramHeterogeneousEvaluator &);
ProgramSearchResult
searchProgramHeterogeneous(const GenericAnalysis &,
                           const ProgramHeterogeneousEvaluator &,
                           const ProgramHeterogeneousSearchOptions & = {});

// Generalized N-domain heterogeneous placement and link search over any
// StaticConfig (e.g. PS ARM + PL Fabric + AIE-ML), with spatial-static budget
// pruning (LUT/BRAM/URAM/DSP58), DMA capability filtering, streaming PLIO
// overlap, and host submission chaining.
struct HeterogeneousDomainTaskCandidate {
  std::string candidateId;
  HeterogeneousDomainTaskSpec spec;
};

struct HeterogeneousDomainEdgeCandidate {
  size_t producerTask = 0;
  size_t consumerTask = 0;
  int64_t payloadBytes = 0;
  int64_t dims = 1;
  int64_t maxStrideBytes = 0;
  int64_t streamTiles = 1;
  // Empty: auto-discover compatible links from StaticConfig::transfers (plus
  // "" for same-memory / shortest-path routing). Non-empty: restrict to these
  // explicit linkIds ("" allows automatic routing).
  std::vector<std::string> candidateLinkIds;
};

struct HeterogeneousDomainSearchProblem {
  std::vector<std::vector<HeterogeneousDomainTaskCandidate>> taskCandidates;
  std::vector<HeterogeneousDomainEdgeCandidate> edges;
  std::string hostDomain = "ps.arm";
  double submissionLatencyMs = 0.0;
};

struct HeterogeneousDomainSearchOptions {
  bool allowStreamingChaining = true;
  bool searchChainingPolicy = false;
  int64_t maxEvaluations = 262144;
  double wallSeconds = 60.0;
};

struct HeterogeneousDomainSearchResult {
  bool found = false;
  bool exhaustive = false;
  HeterogeneousDomainMappingChoice bestChoice;
  HeterogeneousDomainMappingResult bestEvaluation;
  std::vector<std::string> bestTaskCandidateIds;
  std::vector<std::string> bestEdgeLinkIds;
  int64_t evaluatedCount = 0;
  int64_t feasibleCount = 0;
  int64_t infeasibleCount = 0;
  int64_t prunedSpatialCount = 0;
  int64_t prunedDmaCount = 0;
  int64_t prunedEndpointCount = 0;
  std::string message;
};

bool buildHeterogeneousDomainSearchSpace(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchOptions &options,
    ProgramSearchSpace &space, std::string &error);

HeterogeneousDomainSearchResult searchHeterogeneousDomainMapping(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchOptions &options = {});

bool parseHeterogeneousDomainSearchProblem(
    const llvm::json::Value &input, HeterogeneousDomainSearchProblem &problem,
    std::string &error, const StaticConfig *target = nullptr);

llvm::json::Value serializeHeterogeneousDomainSearchResult(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchResult &result);
} // namespace orbit::taskflow
#endif
