#ifndef ORBIT_TASKFLOW_SOURCE_DATA_SEARCH_H
#define ORBIT_TASKFLOW_SOURCE_DATA_SEARCH_H
#include "Taskflow/SourceSearch.h"
namespace orbit::taskflow {
// A provider's finite data domain is bound to this exact authenticated source
// AND normalization. Choices may jointly name layout, retention, copies,
// placement or other implemented data contracts; core invents no such support.
struct SourceDataSearchDomain {
  std::string identity, sourceFingerprint, normalizedFingerprint;
  ProgramSearchSpace space;
};
struct SourceDataSearchBackend {
  // evaluate is replaced by the composed evaluator below. Capability must be
  // independent of the eventual data choice: absence of a standalone data
  // policy or an expensive standalone task graph must not reject the graph.
  // Explicit extension actions remain available; core only disables the old
  // SourceSearch native-mapping compound stage to avoid a duplicate data path.
  SourceSearchBackend base;
  std::function<mlir::LogicalResult(
      mlir::ModuleOp, mlir::ModuleOp, llvm::ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &, SourceDataSearchDomain &,
      std::string &)>
      buildDataSpace;
  // Both modules and the domain are read-only, and belong to this exact graph.
  // The provider checks/prices the COMPLETE task+data plan and returns its
  // executable/replay payload. Missing costs and runtime failures stay unknown.
  std::function<ProgramSearchEvaluation(
      mlir::ModuleOp, mlir::ModuleOp, llvm::ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &, const SourceDataSearchDomain &,
      const std::vector<int64_t> &)>
      evaluatePlan;
};
struct SourceDataSearchOptions {
  SourceSearchOptions source;
  ProgramSearchOptions data;
  // Shared by every actual backend plan evaluation across all task graphs.
  uint64_t maxEvaluations = 2048;
  double wallSeconds = 600;
  // Exact compatibility-table simplification only: removes duplicate rows
  // and tables proved to cover their entire Cartesian scope. Original data
  // bindings/fingerprint remain the replay contract; no cost heuristic.
  bool simplifyCompatibilityTables = true;
  // Once any campaign/source/data stop callback returns true, stopping is
  // latched. In-flight synchronous solver/backend calls finish normally.
  std::function<bool()> stopRequested;
  // A bounded inner prefix prevents one graph's data Cartesian product from
  // consuming the whole campaign before any task rewrite is considered.
  SourceDataSearchOptions() { data.maxEvaluations = 16; }
};
struct SourceDataSearchResult {
  SourceSearchResult source;
  std::string bestDataDomainIdentity, bestDataDomainFingerprint;
  std::vector<int64_t> bestDataAssignment;
  llvm::json::Array bestDataBindings;
  llvm::json::Value bestBackendResult = nullptr;
  llvm::json::Object report;
};
// Reuses actual source transformations, exact ordered replay and normalization.
// Every visited task graph gets a freshly source-bound joint data domain. Its
// all-zero baseline is checked before alternatives; only complete task+data
// costs feed the outer beam. Evaluation/wall/cancellation quotas are shared.
mlir::LogicalResult searchTaskflowSourceData(
    mlir::ModuleOp parent, llvm::StringRef function,
    llvm::ArrayRef<NeighborhoodShape> initialShapes,
    const SourceDataSearchBackend &, const SourceDataSearchOptions &,
    SourceDataSearchResult &, std::string &error);
// Authenticate selected source replay, normalization and regenerated data
// domain/bindings. This is read-only and never prices or executes the backend;
// executable acceptance/numerical replay remains the provider's responsibility.
mlir::LogicalResult verifySourceDataSearchReplay(
    mlir::ModuleOp parent, llvm::StringRef function,
    llvm::ArrayRef<NeighborhoodShape> initialShapes,
    const SourceDataSearchBackend &, const SourceDataSearchOptions &,
    const SourceDataSearchResult &, std::string &error);
} // namespace orbit::taskflow
#endif
