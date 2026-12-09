//===- TaskflowReplica.cpp - Independent source-domain replicas -----------===//
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
namespace orbit::taskflow {
namespace {
std::string witness(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return text;
}
} // namespace
LogicalResult
readTaskflowReplicaHierarchy(Operation *task,
                             std::vector<TaskflowReplicaLevel> &out,
                             std::string &error) {
  out.clear();
  bool present = false;
  for (NamedAttribute attr : task->getAttrs()) {
    StringRef name = attr.getName().strref();
    if (!name.starts_with("orbit.replica."))
      continue;
    present = true;
    if (name != "orbit.replica.group" && name != "orbit.replica.instance" &&
        name != "orbit.replica.count" &&
        name != "orbit.replica.requires_independent_resources" &&
        name != "orbit.replica.path" && name != "orbit.replica.level_counts" &&
        name != "orbit.replica.owners") {
      error = "unknown source replica resource obligation";
      return failure();
    }
  }
  if (!present)
    return success();
  auto group = task->getAttrOfType<StringAttr>("orbit.replica.group");
  auto instance = task->getAttrOfType<IntegerAttr>("orbit.replica.instance");
  auto count = task->getAttrOfType<IntegerAttr>("orbit.replica.count");
  if (!group || group.getValue().empty() || !instance || !count ||
      !instance.getType().isInteger(64) || !count.getType().isInteger(64) ||
      count.getInt() < 2 || instance.getInt() < 0 ||
      instance.getInt() >= count.getInt() ||
      !task->getAttrOfType<UnitAttr>(
          "orbit.replica.requires_independent_resources")) {
    error = "incomplete source replica resource obligation";
    return failure();
  }
  bool hierarchical = task->hasAttr("orbit.replica.path") ||
                      task->hasAttr("orbit.replica.level_counts") ||
                      task->hasAttr("orbit.replica.owners");
  if (!hierarchical) {
    out.push_back({group.getValue().str(), instance.getInt(), count.getInt()});
    return success();
  }
  auto path = task->getAttrOfType<DenseI64ArrayAttr>("orbit.replica.path");
  auto counts =
      task->getAttrOfType<DenseI64ArrayAttr>("orbit.replica.level_counts");
  auto owners = task->getAttrOfType<ArrayAttr>("orbit.replica.owners");
  if (!path || !counts || !owners || path.size() < 2 ||
      path.size() != counts.size() || path.size() != owners.size() ||
      path[0] != instance.getInt() || counts[0] != count.getInt()) {
    error =
        "replica hierarchy must preserve its complete outer ownership contract";
    return failure();
  }
  std::vector<TaskflowReplicaLevel> parsed;
  for (size_t level = 0; level < path.size(); ++level) {
    auto owner = dyn_cast<StringAttr>(owners[level]);
    if (!owner || owner.getValue().empty() || counts[level] < 2 ||
        path[level] < 0 || path[level] >= counts[level] ||
        (level == 0 && owner.getValue() != group.getValue())) {
      error = "invalid independent replica ownership path";
      return failure();
    }
    parsed.push_back({owner.getValue().str(), path[level], counts[level]});
  }
  out = std::move(parsed);
  return success();
}
LogicalResult validateTaskflowReplicaContract(Operation *task,
                                              std::string &error) {
  std::vector<TaskflowReplicaLevel> levels;
  return readTaskflowReplicaHierarchy(task, levels, error);
}
bool haveSameTaskflowReplicaContract(Operation *first, Operation *second) {
  std::string error;
  if (failed(validateTaskflowReplicaContract(first, error)) ||
      failed(validateTaskflowReplicaContract(second, error)))
    return false;
  for (StringRef name :
       {"orbit.replica.group", "orbit.replica.instance", "orbit.replica.count",
        "orbit.replica.requires_independent_resources", "orbit.replica.path",
        "orbit.replica.level_counts", "orbit.replica.owners"})
    if (first->getAttr(name) != second->getAttr(name))
      return false;
  return true;
}
void copyTaskflowReplicaContract(Operation *source, Operation *destination) {
  for (NamedAttribute attr : source->getAttrs())
    if (attr.getName().strref().starts_with("orbit.replica."))
      destination->setAttr(attr.getName(), attr.getValue());
}
LogicalResult materializeTaskflowReplicas(ModuleOp module,
                                          const TaskflowReplicaAction &action,
                                          std::string &error) {
  return materializeTaskflowDomainPartition(
      module, {action.function, action.task, action.axis, action.count},
      TaskflowDomainPartitionKind::IndependentReplicas, error);
}
LogicalResult
verifyTaskflowReplicaReplay(ModuleOp parent, ModuleOp candidate,
                            ArrayRef<TaskflowReplicaAction> actions,
                            std::string &error) {
  error.clear();
  if (!parent || !candidate || failed(verify(parent)) ||
      failed(verify(candidate))) {
    error = "replica replay requires verified parent and candidate modules";
    return failure();
  }
  OwningOpRef<ModuleOp> replay = parent.clone();
  for (const auto &action : actions)
    if (failed(materializeTaskflowReplicas(*replay, action, error)))
      return failure();
  if (witness(*replay) != witness(candidate)) {
    error = "candidate is not the exact independent-replica source replay";
    return failure();
  }
  return success();
}
bool hasTaskflowReplicaGroups(ModuleOp module) {
  bool found = false;
  if (module)
    module.walk([&](mlir::taskflow::TaskflowTaskOp task) {
      found |= task->hasAttr("orbit.replica.group");
    });
  return found;
}
} // namespace orbit::taskflow
