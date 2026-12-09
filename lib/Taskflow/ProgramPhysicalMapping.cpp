#include "Taskflow/ProgramMapping.h"
#include "Taskflow/ProgramNativeProjection.h"
#include "Taskflow/ProgramReplicaPlacement.h"
#include "Taskflow/ProgramTargetBinding.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskflowReplica.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <map>
#include <set>
using namespace orbit::taskflow;

bool orbit::taskflow::checkProgramReplicaPlacements(
    const GenericAnalysis &source, const StaticConfig &architecture,
    llvm::ArrayRef<MappingTaskPlacement> placements, std::string &error) {
  auto reject = [&](llvm::StringRef reason) {
    error = ("physical program graph: " + reason).str();
    return false;
  };
  bool hierarchical = false;
  for (const auto &task : source.tasks) {
    std::vector<TaskflowReplicaLevel> levels;
    if (mlir::failed(
            readTaskflowReplicaHierarchy(task.operation, levels, error)))
      return false;
    hierarchical |= levels.size() > 1;
  }
  if (hierarchical)
    return checkProgramReplicaHierarchy(source, architecture, placements,
                                        error);
  bool hasReplicas = false;
  for (const auto &task : source.tasks) {
    if (mlir::failed(validateTaskflowReplicaContract(task.operation, error)))
      return false;
    hasReplicas |= task.operation->hasAttr("orbit.replica.group");
  }
  if (!hasReplicas)
    return true;
  if (placements.size() != source.tasks.size())
    return reject("one concrete placement is required for every source task");
  std::map<size_t, const MappingTaskPlacement *> byTask;
  for (const auto &placement : placements)
    if (placement.task >= source.tasks.size() ||
        !byTask.emplace(placement.task, &placement).second)
      return reject(
          "concrete task placement indices are incomplete or repeated");
  struct Instance {
    std::string resource, memory, owner;
  };
  struct Group {
    int64_t count = 0;
    std::map<int64_t, Instance> instances;
  };
  std::map<std::string, Group> groups;
  for (size_t task = 0; task < source.tasks.size(); ++task) {
    auto *operation = source.tasks[task].operation;
    if (mlir::failed(validateTaskflowReplicaContract(operation, error)))
      return false;
    auto groupName =
        operation->getAttrOfType<mlir::StringAttr>("orbit.replica.group");
    if (!groupName)
      continue;
    auto &group = groups[groupName.str()];
    auto count =
        operation->getAttrOfType<mlir::IntegerAttr>("orbit.replica.count")
            .getInt();
    auto instance =
        operation->getAttrOfType<mlir::IntegerAttr>("orbit.replica.instance")
            .getInt();
    if (group.count && group.count != count)
      return reject("replica group has inconsistent instance count");
    group.count = count;
    const auto &placement = *byTask.at(task);
    // A concrete shard occupies one actual target compute resource. Source
    // shape expansion must occur before this constructor, not be fabricated.
    if (placement.resourceCount != 1 ||
        (!placement.resourceShape.empty() &&
         placement.resourceShape != std::vector<int64_t>{1, 1}))
      return reject(
          "replica stage must name one concretely expanded compute resource");
    std::string owner, memoryOwner;
    if (!programResourceOwner(architecture, placement.resource, owner, error) ||
        !programMemoryOwner(architecture, placement.memory, memoryOwner, error))
      return false;
    if (owner.empty() || memoryOwner != owner)
      return reject(
          "replica local memory must belong to its actual compute owner");
    auto [it, inserted] = group.instances.emplace(
        instance, Instance{placement.resource, placement.memory, owner});
    if (!inserted && (it->second.resource != placement.resource ||
                      it->second.memory != placement.memory))
      return reject("sequential stages of one replica instance changed "
                    "physical placement");
  }
  for (const auto &[name, group] : groups) {
    if (group.instances.size() != uint64_t(group.count))
      return reject("replica group does not cover all declared instances");
    for (auto first = group.instances.begin(); first != group.instances.end();
         ++first) {
      auto second = first;
      for (++second; second != group.instances.end(); ++second) {
        const auto &a = first->second, &b = second->second;
        auto *ad = programDomain(architecture, a.owner);
        auto *bd = programDomain(architecture, b.owner);
        if (a.resource == b.resource || a.memory == b.memory ||
            programDomainContains(architecture, a.owner, b.owner) ||
            programDomainContains(architecture, b.owner, a.owner) ||
            (ad && bd && ad->parent == bd->parent && ad->kind == bd->kind &&
             !ad->coordinates.empty() && ad->coordinates == bd->coordinates))
          return reject(
              "independent replica instances overlap physical resources");
      }
    }
  }
  return true;
}
bool orbit::taskflow::buildPhysicalProgramGraph(
    const GenericAnalysis &source, const StaticConfig &architecture,
    llvm::ArrayRef<MappingTaskPlacement> placements, ProgramGraph &out,
    std::string &error) {
  return buildPhysicalProgramGraph(source, architecture, placements,
                                   llvm::json::Object{}, out, error);
}
bool orbit::taskflow::buildPhysicalProgramGraph(
    const GenericAnalysis &source, const StaticConfig &architecture,
    llvm::ArrayRef<MappingTaskPlacement> placements,
    const llvm::json::Value &mappingConfig, ProgramGraph &out,
    std::string &error) {
  out = {};
  if (!source.function) {
    error = "physical program graph requires an analyzed source function";
    return false;
  }
  if (!checkProgramReplicaPlacements(source, architecture, placements, error))
    return false;
  auto module = source.function->getParentOfType<mlir::ModuleOp>();
  auto function = source.function;
  if (module->hasAttr("orbit.source_mapping_binding") &&
      mlir::failed(checkSourceMappingActionBindings(
          module, function.getSymName(), error)))
    return false;
  bool nativeChoices = hasNativeProgramMappingChoices(module);
  if (auto *root = mappingConfig.getAsObject())
    if (auto *air = root->getObject("generic_air"))
      nativeChoices |= air->get("tile_sizes") || air->get("tiled");
  for (const auto &placement : placements)
    nativeChoices |= !placement.implementation.empty() &&
                     placement.implementation != "scalar";
  if (nativeChoices)
    return planPhysicalNativeProgramMapping(source, architecture, placements,
                                            mappingConfig, out, error);
  ProgramDataOrganizationChoice choice;
  choice.placements.assign(placements.begin(), placements.end());
  for (auto &placement : choice.placements)
    if (placement.implementation.empty())
      placement.implementation = "scalar";
  choice.partitionExactRegions = true;
  choice.semanticDependenciesOnly = true;
  std::string boundaryMemory;
  for (const auto &memory : architecture.memories)
    if (memory.kind == "system-bo") {
      if (!boundaryMemory.empty()) {
        error =
            "physical program graph requires one unambiguous system BO memory";
        return false;
      }
      boundaryMemory = memory.id;
    }
  if (boundaryMemory.empty()) {
    error = "physical program graph requires a declared system BO boundary";
    return false;
  }
  if (!planPhysicalBoundaryDataOrganization(source, architecture, choice,
                                            boundaryMemory, out, error))
    return false;
  // Exact cells are views into one complete host BO per logical source root.
  // Local allocations instead hold one exact cell at offset zero.
  std::map<std::pair<size_t, std::string>, size_t> hostBuffers;
  std::vector<MappingAllocation> allocations;
  std::vector<size_t> remap;
  for (auto allocation : out.allocations) {
    const auto *memory = programMemory(architecture, allocation.memory);
    if (memory && memory->kind == "system-bo") {
      auto key = std::make_pair(allocation.storage, allocation.memory);
      auto found = hostBuffers.find(key);
      if (found != hostBuffers.end()) {
        remap.push_back(found->second);
        continue;
      }
      const auto &storage = source.storages[allocation.storage];
      auto type = mlir::cast<mlir::MemRefType>(storage.root.getType());
      int64_t bytes = (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
      for (int64_t extent : storage.shape) {
        if (extent <= 0 || bytes > INT64_MAX / extent) {
          error = "physical program graph: host backing size overflows";
          return false;
        }
        bytes *= extent;
      }
      int64_t alignment = memory->alignmentBytes;
      if (alignment <= 0 || bytes > INT64_MAX - (alignment - 1)) {
        error = "physical program graph: host backing alignment overflows";
        return false;
      }
      allocation.bytes = ((bytes + alignment - 1) / alignment) * alignment;
      allocation.addressing = "region-addressed";
      allocation.spatialOwner = memory->domain;
      allocation.key = "host-backing-" + std::to_string(allocation.storage) +
                       "-" + allocation.memory;
      hostBuffers.emplace(std::move(key), allocations.size());
    } else if (memory && memory->kind == "local-sram") {
      allocation.addressing = "reusable-slot";
      allocation.spatialOwner = memory->domain;
    }
    remap.push_back(allocations.size());
    allocations.push_back(std::move(allocation));
  }
  for (auto &copy : out.copies)
    copy.allocation = remap[copy.allocation];
  out.allocations = std::move(allocations);
  return checkProgramGraph(out, error);
}
