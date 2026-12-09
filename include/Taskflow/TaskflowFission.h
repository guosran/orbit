//===- TaskflowFission.h ---------------------------------------*- C++ -*-===//
//
// Source-owned, replayable Taskflow hyperblock DFG fission.
//
//===----------------------------------------------------------------------===//

#ifndef ORBIT_TASKFLOW_TASKFLOW_FISSION_H
#define ORBIT_TASKFLOW_TASKFLOW_FISSION_H

#include "TaskflowDialect/TaskflowOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mlir {
class Pass;
}

namespace orbit::taskflow {

/// One source-owned fission action. Function and task names resolve the exact
/// Taskflow task in the immutable canonical parent or a preceding replay step;
/// leftNodes
/// are increasing ordinals in its hyperblock's non-terminator operation list.
struct TaskflowFissionAction {
  std::string function;
  std::string task;
  llvm::SmallVector<unsigned> leftNodes;
};

/// Return up to maxCuts legal predecessor-closed cuts, ranked by structural
/// resource pressure and unique live-value traffic. Small DFGs are enumerated
/// exactly; larger DFGs use bounded frontier exploration. A nonempty diagnostic
/// records truncation; it is never a claim of complete-domain enumeration.
/// Unsupported tasks return a successful empty list with a diagnostic.
mlir::FailureOr<llvm::SmallVector<llvm::SmallVector<unsigned>>>
enumerateTaskflowFissionPartitions(mlir::taskflow::TaskflowTaskOp task,
                                   uint64_t maxCuts, std::string &error);

/// Materialize one validated source-side fission action in a module. The
/// selected task must be unique in the named function.
mlir::LogicalResult materializeTaskflowFission(
    mlir::ModuleOp module, llvm::StringRef function, llvm::StringRef task,
    llvm::ArrayRef<unsigned> leftNodes, std::string &error);

/// Prove that `candidate` is exactly the deterministic replay of `actions`
/// against the caller-pinned immutable canonical parent. Replay starts from a
/// clone of the parent and uses the same legality checker/materializer as the
/// public fission API; operation attributes are not accepted as authority.
/// An action may target a child produced by an earlier action, enabling ordered
/// multi-stage partitions while authenticating every derived source in replay.
/// Module comparison ignores debug locations but includes all operation
/// structure and attributes in generic MLIR form.
mlir::LogicalResult verifyTaskflowFissionReplay(
    mlir::ModuleOp canonicalParent, mlir::ModuleOp candidate,
    llvm::ArrayRef<TaskflowFissionAction> actions, std::string &error);

std::unique_ptr<mlir::Pass> createTaskflowFissionPass();

} // namespace orbit::taskflow

#endif // ORBIT_TASKFLOW_TASKFLOW_FISSION_H
