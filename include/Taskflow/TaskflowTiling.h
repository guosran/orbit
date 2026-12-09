//===- TaskflowTiling.h - Source counter-domain partitions ------*- C++ -*-===//
#ifndef ORBIT_TASKFLOW_TASKFLOW_TILING_H
#define ORBIT_TASKFLOW_TASKFLOW_TILING_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
namespace mlir {
class Pass;
}
namespace orbit::taskflow {
struct TaskflowTilingAction {
  std::string function, task;
  int64_t axis = 0;
  int64_t factor = 2;
};
/// Access-derived counter-axis classification. Output dimensions are one per
/// output slot (-1 when that slot does not depend on this counter). A counter
/// absent from an output is an ordered accumulation axis, never a parallel
/// partial-reduction axis. Intermediate tensors use the same storage contract.
struct TaskflowAxisAccess {
  int64_t axis = 0, lower = 0, upper = 0;
  bool readsInput = false, writesOutput = false;
  bool independentOutputs = false, requiresOrderedTiling = false;
  std::vector<int64_t> outputDimensions;
};
mlir::LogicalResult analyzeTaskflowPartitionAxes(
    mlir::Operation *task, std::vector<TaskflowAxisAccess> &axes,
    std::string &error);
enum class TaskflowDomainPartitionKind { Tiling, IndependentReplicas };
/// Shared checked interval partition used by tiling and independent replicas.
mlir::LogicalResult materializeTaskflowDomainPartition(
    mlir::ModuleOp module, const TaskflowTilingAction &action,
    TaskflowDomainPartitionKind kind, std::string &error);
/// Partition a verified source task into factor nonempty contiguous intervals.
/// All integer factors >=2 within the extent are admitted. Uneven remainders
/// go to earlier intervals. Axes omitted from every output use ordered write
/// state handoff; output axes use independently verified rectangle joins.
/// Failure leaves the caller's module unchanged.
mlir::LogicalResult
materializeTaskflowTiling(mlir::ModuleOp module,
                          const TaskflowTilingAction &action,
                          std::string &error);
/// Rebuild ordered actions from the pinned parent, including actions on prior
/// derived children, and compare exact generic MLIR without debug locations.
mlir::LogicalResult
verifyTaskflowTilingReplay(mlir::ModuleOp parent, mlir::ModuleOp candidate,
                           llvm::ArrayRef<TaskflowTilingAction> actions,
                           std::string &error);
std::unique_ptr<mlir::Pass> createTaskflowTilingPass();
} // namespace orbit::taskflow
#endif
