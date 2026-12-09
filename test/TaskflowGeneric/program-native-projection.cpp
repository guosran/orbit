#include "Taskflow/GenericMapping.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/ProgramNativeProjection.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskTiling.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
func.func @pipeline(%state: memref<16xf32> {amoeba.noalias,orbit.role="state", orbit.name="KV"}) attributes {orbit.noalias} {
 %updated = taskflow.task @update will_reads(%state : memref<16xf32>) will_writes(%state : memref<16xf32>) [original_read_memrefs(%state : memref<16xf32>), original_write_memrefs(%state : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
 ^bb0(%read: memref<16xf32>, %write: memref<16xf32>):
  %zero = arith.constant 0 : index
  %oneIndex = arith.constant 1 : index
  %eight = arith.constant 16 : index
  %counter = taskflow.counter from %zero to %eight step %oneIndex : index
  "taskflow.hyperblock"(%counter) <{operandSegmentSizes = array<i32: 1, 0>}> ({
  ^bb0(%i: index):
   %v = memref.load %read[%i] : memref<16xf32>
   %one = arith.constant 1.0 : f32
   %next = arith.addf %v, %one : f32
   memref.store %next, %write[%i] : memref<16xf32>
   "taskflow.hyperblock.yield"() : () -> ()
  }) : (index) -> ()
  taskflow.yield done_writes(%write : memref<16xf32>)
 }
 return
}
})mlir";
int main() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, mlir::affine::AffineDialect,
                  mlir::arith::ArithDialect, mlir::memref::MemRefDialect,
                  mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  std::string error;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else
      llvm::errs() << label << ": " << error << '\n';
    return condition;
  };
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    return 1;
  if (!require(mlir::succeeded(materializeTaskflowReplicas(
                   *module, {"pipeline", "update", 0, 2}, error)),
               "real complete DFG source replicas"))
    return 1;
  std::vector<std::string> children;
  module->walk([&](mlir::taskflow::TaskflowTaskOp task) {
    children.push_back(task.getTaskName().str());
  });
  for (const auto &child : children)
    if (!require(mlir::succeeded(materializeTaskflowFission(*module, "pipeline",
                                                            child, {0}, error)),
                 "actual same-instance fission exports a private cut"))
      return 1;
  mlir::OwningOpRef<mlir::ModuleOp> normalized;
  TaskflowSourceNormalizationWitness witness;
  GenericAnalysis analysis;
  if (!require(mlir::succeeded(normalizeTaskflowSource(*module, normalized,
                                                       witness, error)) &&
                   analyzeGenericProgram(*normalized, analysis, error),
               "whole replicated pipeline normalizes"))
    return 1;
  std::set<size_t> cuts;
  size_t state = SIZE_MAX;
  for (size_t i = 0; i < analysis.storages.size(); ++i) {
    if (analysis.storages[i].role == "temporary")
      cuts.insert(i);
    if (analysis.storages[i].role == "state")
      state = i;
  }
  if (cuts.empty() || state == SIZE_MAX)
    return 1;
  ProgramMappingChoice mapping;
  mapping.residency = "tiled-phase-local";
  mapping.grouping = "tile-major";
  mapping.dataOrganization = "retain-across-users";
  std::vector<MappingTaskPlacement> placements;
  std::vector<TaskTileChoice> tiles;
  std::vector<NativeTaskImplementationChoice> implementations;
  for (int64_t instance = 0; instance < 2; ++instance) {
    ProgramResidencyGroup group;
    group.retainedStorages = {state};
    for (size_t task = 0; task < analysis.tasks.size(); ++task) {
      auto actual =
          analysis.tasks[task]
              .operation
              ->getAttrOfType<mlir::IntegerAttr>("orbit.replica.instance")
              .getInt();
      if (actual == instance)
        group.tasks.push_back(task);
    }
    for (size_t cut : cuts) {
      bool touched = false;
      for (size_t task : group.tasks)
        for (const auto &access : analysis.tasks[task].accesses)
          touched |= access.storage == cut;
      if (touched)
        group.retainedStorages.push_back(cut);
    }
    mapping.residencyGroups.push_back(group);
  }
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    auto instance =
        analysis.tasks[task]
            .operation
            ->getAttrOfType<mlir::IntegerAttr>("orbit.replica.instance")
            .getInt();
    placements.push_back({task,
                          "core" + std::to_string(instance),
                          "local" + std::to_string(instance),
                          "",
                          1,
                          {1, 1}});
    tiles.push_back({task, {4}});
    implementations.push_back({task, "scalar", 1});
  }
  if (!require(setNativeMappingChoice(*normalized, mapping, error) &&
                   setTaskTileChoices(*normalized, analysis.tasks.size(), tiles,
                                      error) &&
                   setNativeTaskImplementations(*normalized,
                                                analysis.tasks.size(),
                                                implementations, error) &&
                   setTaskPlacementChoices(*normalized, "pipeline", placements,
                                           error) &&
                   analyzeGenericProgram(*normalized, analysis, error),
               "actual task-local tiles, implementations and per-instance "
               "retained scopes bind source"))
    return 1;
  StaticConfig target;
  target.domains = {{"chip", "", "device", {}},
                    {"tile0", "chip", "tile", {{"column", 0}, {"row", 2}}},
                    {"tile1", "chip", "tile", {{"column", 1}, {"row", 2}}}};
  target.resources = {{"core0", "compute", "npu", 1, "tile0"},
                      {"core1", "compute", "npu", 1, "tile1"},
                      {"dma", "transfer", "npu", 1, "chip"}};
  target.memories = {{"host", 4096, {"npu"}, "chip", "system-bo"},
                     {"local0", 256, {"npu"}, "tile0", "local-sram"},
                     {"local1", 256, {"npu"}, "tile1", "local-sram"}};
  for (int i = 0; i < 2; ++i) {
    StaticTransfer link;
    link.id = "import" + std::to_string(i);
    link.source = "host";
    link.target = "local" + std::to_string(i);
    link.resource = "dma";
    target.links.push_back(link);
    std::swap(link.source, link.target);
    link.id = "export" + std::to_string(i);
    target.links.push_back(link);
  }
  for (const auto &storage : analysis.storages) {
    if (isInputStorageRole(storage.role))
      target.assumptions.initialLocations[storage.id] = "host";
    if (isOutputStorageRole(storage.role))
      target.assumptions.outputLocations[storage.id] = "host";
  }
  llvm::json::Value config = llvm::json::Object{
      {"generic_air", llvm::json::Object{{"capacity_bytes", 256}}}};
  ProgramGraph graph;
  if (!require(
          buildPhysicalProgramGraph(analysis, target, placements, config, graph,
                                    error),
          "complete native pipeline ledger projects to actual replica cores"))
    return 1;
  bool localCut = false, reused = false;
  std::set<std::string> owners;
  for (size_t a = 0; a < graph.allocations.size(); ++a) {
    const auto &allocation = graph.allocations[a];
    if (!cuts.count(allocation.storage))
      continue;
    if (!require(allocation.memory != "host",
                 "retained cut never materializes a host copy"))
      return 1;
    localCut = true;
    owners.insert(allocation.spatialOwner);
    std::set<size_t> regions;
    for (const auto &copy : graph.copies)
      if (copy.allocation == a)
        regions.insert(graph.versions[copy.version].region);
    reused |= regions.size() > 1;
  }
  if (!require(localCut && reused && owners.size() == 2 &&
                   graph.instances.size() > analysis.tasks.size() &&
                   graph.source.function == analysis.function &&
                   graph.bodyFingerprint == analysis.bodyFingerprint &&
                   checkProgramGraph(graph, error),
               "real source identities, tile instances, per-owner slots and "
               "reuse survive projection"))
    return 1;
  for (const auto &instance : graph.instances)
    for (const auto &bound : instance.domain)
      if (!require(bound.upper - bound.lower <= 4,
                   "task-local tile bound is consumed"))
        return 1;
  auto tampered = graph;
  tampered.instances[0].domain[0].upper++;
  if (!require(!checkProgramGraph(tampered, error),
               "forged tile/source coverage rejected after projection"))
    return 1;
  auto contradictory = placements;
  contradictory[mapping.residencyGroups[0].tasks.back()].resource = "core1";
  contradictory[mapping.residencyGroups[0].tasks.back()].memory = "local1";
  if (!require(!buildPhysicalProgramGraph(analysis, target, contradictory,
                                          config, tampered, error),
               "one retained private-L1 scope cannot silently broadcast across "
               "cores"))
    return 1;
  ProgramResidencyGroup authored;
  for (size_t task = 0; task < analysis.tasks.size(); ++task)
    authored.tasks.push_back(task);
  authored.retainedStorages = {state};
  authored.retainedStorages.insert(authored.retainedStorages.end(),
                                   cuts.begin(), cuts.end());
  mapping.residencyGroups = {authored};
  if (!require(setNativeMappingChoice(*normalized, mapping, error) &&
                   analyzeGenericProgram(*normalized, analysis, error) &&
                   buildPhysicalProgramGraph(analysis, target, placements,
                                             config, graph, error) &&
                   checkProgramGraph(graph, error),
               "one authored group projects all descendants into real "
               "per-owner retained scopes"))
    return 1;
  auto wide = mlir::OwningOpRef<mlir::ModuleOp>(normalized->clone());
  auto *wideOperation = wide->getOperation();
  wideOperation->setAttr(
      "orbit.implementation",
      mlir::StringAttr::get(&context, "independent-lane-f32"));
  wideOperation->setAttr(
      "orbit.vector_lanes",
      mlir::IntegerAttr::get(mlir::IntegerType::get(&context, 128),
                             llvm::APInt(128, 8)));
  GenericAnalysis wideAnalysis;
  if (!require(
          analyzeGenericProgram(*wide, wideAnalysis, error) &&
              !buildPhysicalProgramGraph(wideAnalysis, target, placements,
                                         config, tampered, error),
          "oversized external lane integer rejects before numeric conversion"))
    return 1;
  auto stale = mlir::OwningOpRef<mlir::ModuleOp>(normalized->clone());
  mlir::Builder builder(&context);
  llvm::SmallVector<mlir::Attribute> boundTasks, boundStorages;
  for (const auto &task : analysis.tasks)
    boundTasks.push_back(builder.getStringAttr(task.id));
  for (const auto &storage : analysis.storages)
    boundStorages.push_back(builder.getStringAttr(storage.id));
  stale->getOperation()->setAttr(
      "orbit.source_mapping_binding",
      builder.getDictionaryAttr(
          {builder.getNamedAttr(
               "body", builder.getStringAttr(analysis.bodyFingerprint)),
           builder.getNamedAttr("function", builder.getStringAttr("pipeline")),
           builder.getNamedAttr("tasks", builder.getArrayAttr(boundTasks)),
           builder.getNamedAttr("storages",
                                builder.getArrayAttr(boundStorages))}));
  GenericAnalysis staleAnalysis;
  if (!analyzeGenericProgram(*stale, staleAnalysis, error))
    return 1;
  staleAnalysis.tasks[0].operation->setAttr(
      "task_name", builder.getStringAttr("different_source"));
  if (!require(analyzeGenericProgram(*stale, staleAnalysis, error) &&
                   !buildPhysicalProgramGraph(staleAnalysis, target, placements,
                                              config, tampered, error) &&
                   !planPhysicalNativeProgramMapping(staleAnalysis, target,
                                                     placements, config,
                                                     tampered, error),
               "original stale source policy binding rejects both public "
               "entrypoints"))
    return 1;
  llvm::outs() << "native physical projection: " << checks << " checks\n";
  return 0;
}
