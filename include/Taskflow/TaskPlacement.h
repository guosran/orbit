//===- TaskPlacement.h - Source-owned execution placement -------*- C++ -*-===//
#ifndef ORBIT_TASKFLOW_TASK_PLACEMENT_H
#define ORBIT_TASKFLOW_TASK_PLACEMENT_H

#include "Taskflow/ProgramMapping.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace orbit::taskflow {
/// Explicit choices live on their task, so inserting or partitioning other
/// tasks cannot retarget an ordinal policy. Indices below are projections into
/// the current analyzed task order, not serialized source identities.
/// Empty resource/memory/implementation names leave that binding to the target;
/// count and shape are still obligations, not evidence of physical support.
bool readTaskPlacementChoices(mlir::ModuleOp, llvm::StringRef function,
                              std::vector<MappingTaskPlacement> &,
                              std::string &error);
bool setTaskPlacementChoices(mlir::ModuleOp, llvm::StringRef function,
                             llvm::ArrayRef<MappingTaskPlacement>,
                             std::string &error);
/// Authenticate every explicit source obligation against an already realized
/// public graph. This never repairs, relabels or invents a placement.
bool checkTaskPlacementChoices(const GenericAnalysis &, const ProgramGraph &,
                               std::string &error);
} // namespace orbit::taskflow
#endif
