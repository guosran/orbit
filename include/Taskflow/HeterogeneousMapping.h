#ifndef ORBIT_TASKFLOW_HETEROGENEOUS_MAPPING_H
#define ORBIT_TASKFLOW_HETEROGENEOUS_MAPPING_H

#include "Taskflow/ProgramMapping.h"

namespace orbit::taskflow {
struct HeterogeneousMappingChoice {
  std::vector<std::string> taskDevices; // exactly "cpu" or "npu"
  // Additional boundaries before these task indices. Device changes always
  // create a boundary; adjacent equal devices otherwise form one region.
  std::vector<size_t> cuts;
  // The parent owns host ABI copies and call lifecycle. A separately checked
  // implementation child owns its physical tiles, local buffers and DMA.
  // False retains the legacy full-tensor resident physical contract.
  bool implementationOwned = false;
};
struct HeterogeneousExecutionSlice {
  size_t beginTask = 0, endTask = 0;
  std::string device;
  std::vector<size_t> inputStorages, outputStorages, internalStorages;
  // Unaccessed readonly task state keeps its host identity across a cut. These
  // arguments carry ordering only, never a payload copy or device transfer.
  std::vector<size_t> orderOnlyStorages;
};
struct HeterogeneousMappingPlan {
  ProgramGraph graph; // the authoritative parent task/data graph
  HeterogeneousMappingChoice choice;
  std::vector<HeterogeneousExecutionSlice> slices;
  std::string sourceFingerprint, planId;
};
struct HeterogeneousRegionArgument {
  size_t parentStorage = 0, childArgument = 0, childStorage = 0;
  std::string role;       // input/output/state; state has one shared ABI root
  bool orderOnly = false; // input identity with no actual region access
  int64_t inputCopy = -1, outputCopy = -1; // parent graph copy identities
};
struct HeterogeneousRegionProjection {
  size_t region = 0;
  std::string parentGraphId, parentSourceFingerprint;
  std::string childSourceFingerprint, childGraphId;
  // Child task index -> parent task index, preserving actual source order.
  std::vector<size_t> parentTasks;
  std::vector<HeterogeneousRegionArgument> arguments;
};
bool buildHeterogeneousMapping(const GenericAnalysis &,
                               const HeterogeneousMappingChoice &,
                               HeterogeneousMappingPlan &, std::string &error);
bool checkHeterogeneousMapping(const GenericAnalysis &,
                               const HeterogeneousMappingChoice &,
                               const HeterogeneousMappingPlan &,
                               std::string &error);
bool materializeHeterogeneousRegion(const HeterogeneousMappingPlan &,
                                    size_t region,
                                    mlir::OwningOpRef<mlir::ModuleOp> &,
                                    HeterogeneousRegionProjection &,
                                    std::string &error);
// Bind a separately checked implementation child graph; this does not plan,
// price, or lower it. Its native L1/DMA remains authoritative at child scope.
bool bindHeterogeneousRegionGraph(const HeterogeneousMappingPlan &,
                                  const ProgramGraph &child,
                                  HeterogeneousRegionProjection &,
                                  std::string &error);
struct GenericMappingPlan;
bool bindHeterogeneousRegionNativePlan(const HeterogeneousMappingPlan &,
                                       const GenericMappingPlan &,
                                       HeterogeneousRegionProjection &,
                                       std::string &error);
llvm::json::Value
serializeHeterogeneousMapping(const HeterogeneousMappingPlan &);
llvm::json::Value
serializeHeterogeneousRegionProjection(const HeterogeneousRegionProjection &);

// Generalized N-domain heterogeneous tree mapping (e.g. PS ARM + PL Fabric +
// AIE-ML Array) supporting arbitrary StaticConfig resource domains, streaming
// vs. materialized edges, active transforming links, spatial-static fabric
// budgets, and region submission chaining.
struct HeterogeneousDomainTaskSpec {
  std::string id;
  std::string domain;   // any declared StaticConfig::domains id
  std::string resource; // compute resource owned inside domain
  std::string memory;   // accessible execution memory
  double computeMs = 0.0;
  std::map<std::string, int64_t> staticResourceDemands;
};

struct HeterogeneousDomainEdgeSpec {
  size_t producerTask = 0;
  size_t consumerTask = 0;
  std::string linkId; // optional explicit link; empty uses findMemoryPath
  int64_t payloadBytes = 0;
  int64_t dims = 1;
  int64_t maxStrideBytes = 0;
  int64_t streamTiles = 1;
};

struct HeterogeneousDomainMappingChoice {
  std::vector<HeterogeneousDomainTaskSpec> tasks;
  std::vector<HeterogeneousDomainEdgeSpec> edges;
  // Additional region boundaries before these task indices; domain changes
  // automatically create a boundary unless chained via a streaming link inside
  // a common ancestor device domain (chainStreamingRegions = true).
  std::vector<size_t> cuts;
  bool chainStreamingRegions = true;
  // Per-region host launch/sync overhead (e.g. XRT submit/wait) charged once
  // per distinct non-host execution region. Empty resolves from target domain
  // with kind == "host".
  std::string hostDomain;
  double submissionLatencyMs = 0.0;
};

struct HeterogeneousDomainMappingResult {
  std::vector<HeterogeneousExecutionSlice> slices;
  std::vector<double> taskStartMs, taskEndMs;
  std::map<std::string, int64_t> usedSpatialResources;
  int64_t submissionCount = 0;
  double computeMs = 0.0;
  double transferMs = 0.0;
  double submissionMs = 0.0;
  double makespanMs = 0.0;
};

bool evaluateHeterogeneousDomainMapping(
    const StaticConfig &target, const HeterogeneousDomainMappingChoice &choice,
    HeterogeneousDomainMappingResult &result, std::string &error);
} // namespace orbit::taskflow
#endif
