#ifndef ORBIT_TASKFLOW_PROGRAM_NATIVE_PROJECTION_H
#define ORBIT_TASKFLOW_PROGRAM_NATIVE_PROJECTION_H
#include "Taskflow/ProgramMapping.h"
namespace orbit::taskflow {
// Generate all native source choices on an internal numeric clone, then project
// its existing instance/version/slot/transfer ledger onto actual resources.
// The returned graph binds the caller's original source and all obligations.
bool planPhysicalNativeProgramMapping(const GenericAnalysis &,
                                      const StaticConfig &,
                                      llvm::ArrayRef<MappingTaskPlacement>,
                                      const llvm::json::Value &, ProgramGraph &,
                                      std::string &error);
// Materialize every task's writes at an explicit reconfiguration boundary.
// The graph records the actual exports/reloads; explicit retained native scopes
// must use the native projection entry point instead.
bool planPhysicalBoundaryDataOrganization(const GenericAnalysis &,
                                          const StaticConfig &,
                                          const ProgramDataOrganizationChoice &,
                                          llvm::StringRef materializationMemory,
                                          ProgramGraph &, std::string &error);
bool checkPhysicalBoundaryDataOrganization(
    const GenericAnalysis &, const StaticConfig &,
    const ProgramDataOrganizationChoice &,
    llvm::StringRef materializationMemory, const ProgramGraph &,
    std::string &error);
bool hasNativeProgramMappingChoices(mlir::ModuleOp);
} // namespace orbit::taskflow
#endif
