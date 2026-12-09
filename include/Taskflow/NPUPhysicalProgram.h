#ifndef ORBIT_TASKFLOW_NPU_PHYSICAL_PROGRAM_H
#define ORBIT_TASKFLOW_NPU_PHYSICAL_PROGRAM_H
#include "Taskflow/NPUIndependentShards.h"
#include "Taskflow/ProgramMapping.h"
namespace orbit::taskflow {
// Build one source-backed global ledger using exact concrete core/SRAM
// bindings. The owned normalized source outlives every SSA reference in graph.
// No child graph, event, version, or copy is spliced into this ledger.
bool buildNPUPhysicalProgram(
    mlir::ModuleOp, const llvm::json::Value &, llvm::ArrayRef<NPUShardBinding>,
    mlir::OwningOpRef<mlir::ModuleOp> &normalized, ProgramGraph &,
    llvm::json::Value &receipt, std::string &error,
    llvm::ArrayRef<MappingTaskPlacement> taskPlacements = {});
} // namespace orbit::taskflow
#endif
