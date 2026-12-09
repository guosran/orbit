#ifndef ORBIT_TASKFLOW_PROGRAM_DATA_LAYOUT_SEARCH_H
#define ORBIT_TASKFLOW_PROGRAM_DATA_LAYOUT_SEARCH_H

#include "Taskflow/DataLayoutSearch.h"
#include "Taskflow/ProgramSearch.h"

namespace orbit::taskflow {

// Exposes layout groups as ordinary ProgramSearch dimensions. This performs
// shared layout-domain validation, preserves baseline index zero, and stores
// exact uint64 layout metadata as decimal strings in each choice binding.
// Local eligibility/capacity guards remain in the evaluation helper; this
// function does not claim any generic graph/backend accepts a layout.
bool buildProgramDataLayoutSearchSpace(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const DataLayoutSearchOptions &layoutOptions, ProgramSearchSpace &out,
    std::string &error);

using ProgramDataLayoutPlanEvaluator = std::function<ProgramSearchEvaluation(
    const DataLayoutAssignment &)>;
struct ProgramDataLayoutSearchResult {
  ProgramSearchResult search;
  std::optional<DataLayoutEvaluatedAssignment> baseline;
  std::optional<DataLayoutEvaluatedAssignment> rankedIncumbent;
  std::optional<DataLayoutEvaluatedAssignment> feasibleUnpriced;
  std::string validationError;
};

// Thin adapter over the existing production ProgramSearch branch-and-check
// driver, never a nested layout enumeration or additive objective. The callback
// checks/prices the complete plan, including copy coupling and shared-resource
// scheduling. It must verify sourceVersionKeys against the graph/runtime and
// supply the full invocation-horizon objective. Layout byte/consumer guards run
// before it. Both layout and ProgramSearch evaluation/wall quotas apply (the
// smaller quota wins); callbacks are synchronous and nonpreemptive. Without the
// optional ProgramSearch solver, only the baseline is checked and the returned
// production status remains Unavailable. No fallback optimum is fabricated.
ProgramDataLayoutSearchResult searchProgramDataLayouts(
    const std::vector<DataLayoutChoiceGroup> &groups,
    const ProgramDataLayoutPlanEvaluator &evaluator,
    const DataLayoutSearchOptions &layoutOptions = {},
    const ProgramSearchOptions &searchOptions = {});

} // namespace orbit::taskflow
#endif
