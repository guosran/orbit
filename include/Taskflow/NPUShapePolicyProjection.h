#ifndef ORBIT_TASKFLOW_NPU_SHAPE_POLICY_PROJECTION_H
#define ORBIT_TASKFLOW_NPU_SHAPE_POLICY_PROJECTION_H
#include "Taskflow/TaskflowReplica.h"
#include "llvm/Support/JSON.h"
namespace orbit::taskflow {
// The caller owns expanded. Authenticate the actual numeric replica rewrite,
// then reindex nonnumeric native policy onto every authenticated descendant.
// Parent remains immutable. On failure the caller must discard expanded.
bool projectNPUReplicaPolicies(mlir::ModuleOp parent, mlir::ModuleOp expanded,
                               const TaskflowReplicaAction &,
                               llvm::json::Value &receipt, std::string &error);
} // namespace orbit::taskflow
#endif
