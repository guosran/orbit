//===- TaskflowDeferredPlan.h - Guarded dynamic source actions ---*- C++
//-*-===//
#ifndef ORBIT_TASKFLOW_DEFERRED_PLAN_H
#define ORBIT_TASKFLOW_DEFERRED_PLAN_H
#include "Taskflow/SourceActions.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "Taskflow/TaskflowSpecialization.h"
namespace orbit::taskflow {
/// Actions remain parameterized by the original source until the actual call
/// supplies its checked scalar values and memory shapes. No speculative extent
/// substitutes for an unbound source parameter.
struct TaskflowDeferredPlan {
  std::string function;
  std::vector<TaskflowArgumentBinding> arguments;
  std::vector<NeighborhoodAction> actions;
  std::vector<NeighborhoodShape> initialShapes;
  NeighborhoodShapeDomain shapeDomain;
};
struct TaskflowDeferredPlanResult {
  TaskflowDeferredPlan plan;
  TaskflowSpecializationWitness specialization;
  TaskflowSourceNormalizationWitness normalization;
  mlir::OwningOpRef<mlir::ModuleOp> specialized, source, normalized;
  std::vector<NeighborhoodShape> shapes;
};
/// Specialize actual arguments, materialize the ordered public action history,
/// independently replay it, then normalize the resulting real scalar program.
/// Publish no partial module on failure. Target physical checks remain
/// separate.
mlir::LogicalResult materializeTaskflowDeferredPlan(
    mlir::ModuleOp immutableSource, const TaskflowDeferredPlan &,
    TaskflowDeferredPlanResult &, std::string &error,
    const SourceActionExtension &extension = {});
/// Before dispatch, bind this proof to both immutable source and actual call.
/// Re-derive specialization, action history, and normalization independently.
mlir::LogicalResult verifyTaskflowDeferredPlan(
    mlir::ModuleOp immutableSource, const TaskflowDeferredPlanResult &,
    llvm::ArrayRef<TaskflowArgumentBinding> actual, std::string &error,
    const SourceActionExtension &extension = {});
llvm::json::Value
serializeTaskflowDeferredPlan(const TaskflowDeferredPlanResult &);
} // namespace orbit::taskflow
#endif
