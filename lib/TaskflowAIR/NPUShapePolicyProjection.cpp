#include "Taskflow/NPUShapePolicyProjection.h"
#include "Taskflow/GenericMapping.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskTiling.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <map>
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
j::Value policySnapshot(ModuleOp module) {
  j::Object result;
  for (StringRef name :
       {"orbit.mapping", "orbit.task_tiles", "orbit.task_implementations",
        "orbit.implementation", "orbit.vector_lanes", "orbit.air_tile_sizes",
        "orbit.generated_initializer_tasks"})
    if (auto attr = module->getAttr(name)) {
      std::string text;
      llvm::raw_string_ostream stream(text);
      attr.print(stream);
      result[name] = stream.str();
    }
  return result;
}
} // namespace
bool orbit::taskflow::projectNPUReplicaPolicies(
    ModuleOp parent, ModuleOp expanded, const TaskflowReplicaAction &action,
    j::Value &receipt, std::string &error) {
  if (failed(verifyTaskflowReplicaReplay(parent, expanded, {action}, error)))
    return false;
  OwningOpRef<ModuleOp> beforeModule, afterModule;
  TaskflowSourceNormalizationWitness beforeWitness, afterWitness;
  GenericAnalysis before, after;
  if (failed(normalizeTaskflowSource(parent, beforeModule, beforeWitness,
                                     error)) ||
      failed(normalizeTaskflowSource(expanded, afterModule, afterWitness,
                                     error)) ||
      !analyzeGenericProgram(*beforeModule, before, error) ||
      !analyzeGenericProgram(*afterModule, after, error))
    return false;
  std::map<std::string, size_t> actualNames;
  for (size_t task = 0; task < after.tasks.size(); ++task) {
    auto operation =
        cast<mlir::taskflow::TaskflowTaskOp>(after.tasks[task].operation);
    if (!actualNames.emplace(operation.getTaskName().str(), task).second) {
      error = "NPU policy projection: duplicate authenticated task name";
      return false;
    }
  }
  std::vector<std::vector<size_t>> descendants(before.tasks.size());
  std::set<size_t> covered;
  j::Array mappings;
  for (size_t task = 0; task < before.tasks.size(); ++task) {
    auto operation =
        cast<mlir::taskflow::TaskflowTaskOp>(before.tasks[task].operation);
    std::vector<std::string> expected;
    if (operation.getTaskName() == action.task) {
      for (int64_t instance = 0; instance < action.count; ++instance)
        expected.push_back(action.task + ".replica." +
                           std::to_string(action.axis) + "." +
                           std::to_string(instance));
    } else {
      expected.push_back(operation.getTaskName().str());
    }
    j::Array actualTasks;
    for (const auto &name : expected) {
      auto found = actualNames.find(name);
      if (found == actualNames.end() || !covered.insert(found->second).second ||
          before.tasks[task].loops.size() !=
              after.tasks[found->second].loops.size()) {
        error = "NPU policy projection: incomplete descendant or source-axis "
                "binding";
        return false;
      }
      descendants[task].push_back(found->second);
      actualTasks.push_back(
          j::Object{{"task", int64_t(found->second)}, {"name", name}});
    }
    mappings.push_back(j::Object{{"parent_task", int64_t(task)},
                                 {"parent_name", operation.getTaskName().str()},
                                 {"descendants", std::move(actualTasks)}});
  }
  if (covered.size() != after.tasks.size()) {
    error = "NPU policy projection: unowned task after authenticated expansion";
    return false;
  }
  auto originalPolicy = policySnapshot(parent);
  std::vector<TaskTileChoice> tiles, projectedTiles;
  std::vector<NativeTaskImplementationChoice> implementations,
      projectedImplementations;
  std::vector<size_t> initializers;
  if (!readTaskTileChoices(parent, before.tasks.size(), tiles, error) ||
      !readNativeTaskImplementations(parent, before.tasks.size(),
                                     implementations, error) ||
      !readNativeInitializerTasks(before, initializers, error))
    return false;
  for (const auto &tile : tiles)
    for (size_t task : descendants[tile.task])
      projectedTiles.push_back({task, tile.sizes});
  for (const auto &implementation : implementations)
    for (size_t task : descendants[implementation.task])
      projectedImplementations.push_back(
          {task, implementation.kind, implementation.lanes});
  if (!setTaskTileChoices(expanded, after.tasks.size(), projectedTiles,
                          error) ||
      !setNativeTaskImplementations(expanded, after.tasks.size(),
                                    projectedImplementations, error))
    return false;
  SmallVector<int64_t> projectedInitializers;
  for (size_t initializer : initializers)
    for (size_t task : descendants[initializer])
      projectedInitializers.push_back(task);
  std::sort(projectedInitializers.begin(), projectedInitializers.end());
  if (projectedInitializers.empty()) {
    expanded->removeAttr("orbit.generated_initializer_tasks");
    afterModule->getOperation()->removeAttr(
        "orbit.generated_initializer_tasks");
  } else {
    auto table = Builder(parent.getContext())
                     .getDenseI64ArrayAttr(projectedInitializers);
    expanded->setAttr("orbit.generated_initializer_tasks", table);
    afterModule->getOperation()->setAttr("orbit.generated_initializer_tasks",
                                         table);
    std::vector<size_t> certified;
    if (!readNativeInitializerTasks(after, certified, error) ||
        certified.size() != projectedInitializers.size()) {
      error = "NPU policy projection: descendant initializer lost source proof";
      return false;
    }
  }
  if (parent->hasAttr("orbit.mapping")) {
    ProgramMappingChoice choice;
    if (!readNativeMappingChoice(parent, choice, error))
      return false;
    auto projectTasks = [&](std::vector<size_t> &tasks) {
      std::vector<size_t> projected;
      for (size_t task : tasks) {
        if (task >= descendants.size()) {
          error = "NPU policy projection: stale residency task index";
          return false;
        }
        projected.insert(projected.end(), descendants[task].begin(),
                         descendants[task].end());
      }
      std::sort(projected.begin(), projected.end());
      if (std::adjacent_find(projected.begin(), projected.end()) !=
          projected.end()) {
        error = "NPU policy projection: repeated residency task";
        return false;
      }
      tasks = std::move(projected);
      return true;
    };
    auto storageIndex = [&](size_t source, size_t &result) {
      if (source >= before.storages.size())
        return false;
      size_t matches = 0;
      for (size_t candidate = 0; candidate < after.storages.size(); ++candidate)
        if (before.storages[source].id == after.storages[candidate].id &&
            before.storages[source].shape == after.storages[candidate].shape &&
            before.storages[source].dtype == after.storages[candidate].dtype) {
          result = candidate;
          ++matches;
        }
      return matches == 1;
    };
    auto projectStorages = [&](std::vector<size_t> &storages) {
      for (auto &storage : storages)
        if (!storageIndex(storage, storage)) {
          error = "NPU policy projection: ambiguous source storage identity";
          return false;
        }
      return true;
    };
    if (!projectTasks(choice.taskGroup) ||
        !projectStorages(choice.retainedStorages))
      return false;
    for (auto &group : choice.residencyGroups)
      if (!projectTasks(group.tasks) ||
          !projectStorages(group.retainedStorages))
        return false;
    if (choice.storage >= 0) {
      size_t mapped;
      if (!storageIndex(choice.storage, mapped)) {
        error = "NPU policy projection: missing panel storage binding";
        return false;
      }
      choice.storage = mapped;
    }
    if (!setNativeMappingChoice(expanded, choice, error))
      return false;
  }
  if (failed(refreshSourceMappingActionBindings(parent, expanded,
                                                action.function, error)))
    return false;
  receipt = j::Object{
      {"schema", "orbit.npu-replica-policy-projection.v1"},
      {"source_replica_replay_verified", true},
      {"source_fingerprint", beforeWitness.sourceFingerprint},
      {"numeric_expansion_fingerprint", afterWitness.sourceFingerprint},
      {"task_descendants", std::move(mappings)},
      {"original_policy", std::move(originalPolicy)},
      {"projected_policy", policySnapshot(expanded)}};
  return true;
}
