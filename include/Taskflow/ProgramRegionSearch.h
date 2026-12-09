#ifndef ORBIT_TASKFLOW_PROGRAM_REGION_SEARCH_H
#define ORBIT_TASKFLOW_PROGRAM_REGION_SEARCH_H
#include "Taskflow/ProgramSearch.h"
#include <utility>

namespace orbit::taskflow {
// Atoms are immutable source instances (or public decision dimensions), not
// mutation-generated task ordinals. An alternative is stored once even when
// many overlapping optimization windows can select it. Equal coverage does
// NOT imply equal ABI, effects, placement or numerical semantics.
struct ProgramRegionAlternative {
  std::string id;
  std::vector<size_t> atoms;
  // Smaller hints are explored first. These may be analytical estimates, but
  // never participate in feasibility, incumbent scoring or dominance pruning.
  std::optional<double> priorityHint;
};
struct ProgramRegionDomain {
  std::string identity;
  std::vector<std::string> atoms;
  std::vector<ProgramRegionAlternative> alternatives;
  std::vector<size_t> baseline;
  // Undirected search hints only. Missing coupling never permits independent
  // evaluation: every complete selection goes through the global evaluator.
  std::vector<std::pair<size_t, size_t>> adjacency;
  // Local compound replacements, e.g. extracted e-graph covers. Every seed is
  // checked against the incumbent's complete source ownership before use.
  std::vector<std::vector<size_t>> compoundCovers;
};
struct ProgramRegionSearchOptions {
  uint64_t maxRounds = 4, maxEvaluations = 2048;
  uint64_t maxExpandedStates = 200000, maxStatesPerWindow = 4096;
  size_t maxWindowAtoms = 16;
  size_t cacheBytes = 16 * 1024 * 1024;
  double wallSeconds = 60;
  std::function<bool()> stopRequested;
  // Optional observation only; does not affect search choices or feasibility.
  std::function<void(llvm::StringRef phase, double elapsedSeconds)> progress;
};
struct ProgramRegionSearchResult {
  ConstraintSearchStatus status = ConstraintSearchStatus::Unknown;
  bool hasBest = false;
  std::vector<size_t> selected;
  ProgramSearchEvaluation evaluation;
  llvm::json::Object report;
};
bool parseProgramRegionSearchOptions(const llvm::json::Value &,
                                     ProgramRegionSearchOptions &,
                                     std::string &error);
using ProgramRegionEvaluator =
    std::function<ProgramSearchEvaluation(const std::vector<size_t> &)>;
// Lazy exact-cover enumeration inside overlapping, expanding neighborhoods.
// The checked incumbent stays pinned, independently of cache eviction. No
// additive objective, dominance rule, global optimality or backend capability
// is inferred from coverage. Callbacks are synchronous/nonpreemptive.
ProgramRegionSearchResult
searchProgramRegions(const ProgramRegionDomain &,
                     const ProgramRegionEvaluator &,
                     const ProgramRegionSearchOptions & = {});
// Native public-choice adapter: keeps the complete existing evaluator and its
// evidence. Compatibility tables are checked on the composed assignment.
ProgramSearchResult searchProgramSpaceRegions(
    const ProgramSearchSpace &, const ProgramSearchEvaluator &,
    const ProgramSearchOptions &, const ProgramRegionSearchOptions & = {});
} // namespace orbit::taskflow
#endif
