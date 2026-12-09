#ifndef ORBIT_TASKFLOW_SEARCH_H
#define ORBIT_TASKFLOW_SEARCH_H
#include "Taskflow/GenericMapping.h"
#include "Taskflow/ProgramSearch.h"
#include "Taskflow/StructuredProgram.h"
#include "Taskflow/TaskTiling.h"
#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <set>
namespace orbit::taskflow {
struct SearchAction;
struct ProgramAllHeterogeneousCandidate;
// Extracted from JointNeighborhoodSearchPass::selectBeam. Both legacy Neura
// and structured search share scored-only, unique-key, diversity selection.
template <class State, class Less, class Scored, class Key, class Configuration>
std::vector<State> selectSearchBeam(std::vector<State> candidates,
                                    int64_t width, int64_t diversity, Less less,
                                    Scored scored, Key key,
                                    Configuration configuration) {
  std::stable_sort(candidates.begin(), candidates.end(), less);
  std::vector<size_t> indices;
  std::set<std::string> keys, configurations;
  const size_t costSlots = size_t(std::max<int64_t>(0, width - diversity));
  for (size_t i = 0; i < candidates.size() && indices.size() < costSlots; ++i) {
    if (!scored(candidates[i]) || key(candidates[i]).empty() ||
        !keys.insert(key(candidates[i])).second)
      continue;
    indices.push_back(i);
    configurations.insert(configuration(candidates[i]));
  }
  for (size_t i = 0; i < candidates.size() && indices.size() < size_t(width);
       ++i) {
    if (!scored(candidates[i]) || key(candidates[i]).empty() ||
        keys.count(key(candidates[i])) ||
        !configurations.insert(configuration(candidates[i])).second)
      continue;
    keys.insert(key(candidates[i]));
    indices.push_back(i);
  }
  for (size_t i = 0; i < candidates.size() && indices.size() < size_t(width);
       ++i) {
    if (!scored(candidates[i]) || key(candidates[i]).empty() ||
        !keys.insert(key(candidates[i])).second)
      continue;
    indices.push_back(i);
  }
  std::vector<State> selected;
  for (auto i : indices)
    selected.push_back(std::move(candidates[i]));
  return selected;
}
struct SearchOptions {
  std::string backend, evaluator, outputDir, targetConfigFile, checkpoint;
  int64_t maxRounds = 2, maxCandidates = 9, beamWidth = 1;
  bool resume = false;
  std::string
      nativeSourceMLIR; // optional actual-body candidates; same search driver
  // Backend plugins provide capabilities/evaluation without linking Core to a
  // target implementation. Native candidate/graph/cache handling stays here.
  std::string nativeBackendIdentity;
  std::function<llvm::json::Value(llvm::StringRef, const llvm::json::Value &,
                                  llvm::StringRef, std::string &)>
      nativeEvaluator;
  std::function<bool(mlir::ModuleOp, const SearchAction &, std::string &)>
      nativeApplyAction;
  std::vector<SearchAction> nativeActions;
  std::function<ProgramSearchEvaluation(
      const ProgramAllHeterogeneousCandidate &)>
      heterogeneousEvaluator;
};
struct SearchAction {
  std::string name;
  TransformOptions options;
  std::optional<ProgramMappingChoice> mapping;
  std::string implementation;
  int64_t vectorLanes = 1;
  int64_t partitionExtent =
      -1; // -1 unchanged, 0 single command, >0 program fission
  std::string backendAction;
  std::vector<int64_t> backendParameters;
  // Optional task-local source-axis tiles; never rewrites other task entries.
  std::optional<TaskTileChoice> taskTile;
};
// Target recommendations affect proposals only, never semantic legality.
struct SearchPreferences {
  int64_t m = 1, n = 1, k = 1;
};
// Finite target-aligned neighbors, not legality or a predictive cost model.
// The search re-analyzes materialized children and uses the public planner.
std::vector<SearchAction> generateNativeTileActions(
    const GenericAnalysis &, const std::array<int64_t, 3> &current,
    const GenericTargetCapabilities &, const SearchPreferences &, size_t limit);
// One deterministic page over every task/axis stream. The domain includes
// every positive extent; whole-source and target-aligned proposals come first.
// The round is one-based and part of search replay/cache identity.
std::vector<SearchAction> generateNativeTaskTileActions(
    const GenericAnalysis &, llvm::ArrayRef<TaskTileChoice> current,
    const GenericTargetCapabilities &, uint64_t round, size_t pageSlots);
std::vector<SearchAction> generateSearchActions(const Program &,
                                                const SearchPreferences & = {});
std::string canonicalSearchIdentity(const Program &);
bool runStructuredSearch(const Program &, const SearchOptions &,
                         std::string &error);
} // namespace orbit::taskflow
#endif
