#ifndef ORBIT_TASKFLOW_PROGRAM_DATA_RETENTION_H
#define ORBIT_TASKFLOW_PROGRAM_DATA_RETENTION_H
#include "Taskflow/ProgramMapping.h"
#include "Taskflow/ProgramRegionSearch.h"
namespace orbit::taskflow {
// Rules select existing source region atoms. They do not split source accesses,
// change logical versions, or authorize retention across reconfiguration.
ProgramDataPolicy programRegionDataPolicy(
    ProgramDataPolicy fallback, llvm::ArrayRef<ProgramDataRetentionChoice>,
    const MappingRegion &, llvm::StringRef memory);
bool validateProgramDataRetention(
    const GenericAnalysis &, llvm::ArrayRef<MappingRegion>,
    llvm::ArrayRef<StaticMemory>, llvm::ArrayRef<ProgramDataRetentionChoice>,
    std::string &error);
llvm::json::Value serializeProgramDataRetention(
    llvm::ArrayRef<ProgramDataRetentionChoice>);
bool parseProgramDataRetention(const llvm::json::Value &,
                              std::vector<ProgramDataRetentionChoice> &,
                              std::string &error);
/// A source-bound binary domain which can be appended to a larger data search
/// space. Choice zero preserves the supplied baseline on every region/memory;
/// no complete candidate is priced while this domain is constructed.
struct ProgramDataReuseDomain {
  ProgramSearchSpace space;
  std::vector<ProgramDataRetentionChoice> decisions;
  std::vector<ProgramDataRetentionChoice> canonicalBaseline;
  std::string sourceGraphIdentity, targetIdentity, organizationIdentity;
  ConstraintSearchStatus status = ConstraintSearchStatus::InvalidInput;
};
bool buildProgramDataReuseDomain(
    const ProgramGraph &, const StaticConfig &,
    const ProgramDataOrganizationChoice &, ProgramDataReuseDomain &,
    std::string &error, const ProgramSearchOptions & = {},
    const ProgramRegionSearchOptions & = {});
/// Apply a sliced reuse assignment to an organization which may already carry
/// other data choices. Only retention selectors are replaced. Source graph,
/// target, placements, partition mode and baseline retention stay authenticated;
/// transfer routes, compute estimates and schedule policy may be composed.
/// Rejection leaves the caller's organization unchanged.
bool applyProgramDataReuseAssignment(
    const ProgramDataReuseDomain &, const ProgramGraph &, const StaticConfig &,
    llvm::ArrayRef<int64_t> assignment, ProgramDataOrganizationChoice &,
    std::string &error);
/// Materialize and independently check the complete composed assignment. The
/// planner rebuilds versions/copies/lifetimes, capacity and the full schedule.
/// Missing timing stays unknown (nullopt), never a zero-cost incumbent.
ProgramSearchEvaluation evaluateProgramDataReuseAssignment(
    const ProgramDataReuseDomain &, const ProgramGraph &, const StaticConfig &,
    llvm::ArrayRef<int64_t> assignment,
    const ProgramDataOrganizationChoice &composedOrganization,
    ProgramGraph *materialized = nullptr);
struct ProgramDataReuseSearchResult {
  ProgramSearchResult search;
  ProgramGraph graph;
  std::vector<ProgramDataRetentionChoice> decisions;
};
// Discover repeated consumption of existing version/region atoms in a memory.
// Compare local imports with retained copies through full whole-task rebuilding,
// independent checking and schedule evaluation. No operator fusion or additive
// transfer-only surrogate is used. Baseline may already contain disjoint rules.
// The graph's source instances, task placements and numerical work
// are fixed for this inner data subproblem; outer source search may vary them.
// Native device invocation/reconfiguration graphs require their existing backend
// residency evaluator and are rejected by this whole-task search adapter.
ProgramDataReuseSearchResult searchProgramDataReuse(
    const ProgramGraph &, const StaticConfig &,
    const ProgramDataOrganizationChoice &, const ProgramSearchOptions & = {},
    const ProgramRegionSearchOptions & = {});
} // namespace orbit::taskflow
#endif
