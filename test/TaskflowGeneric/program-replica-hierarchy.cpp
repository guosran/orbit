#include "Taskflow/ProgramMapping.h"
#include "Taskflow/ProgramReplicaPlacement.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
func.func @update(%state: memref<8xf32> {orbit.role="state", orbit.name="KV"}) attributes {orbit.noalias} {
 %updated = taskflow.task @update will_reads(%state : memref<8xf32>) will_writes(%state : memref<8xf32>) [original_read_memrefs(%state : memref<8xf32>), original_write_memrefs(%state : memref<8xf32>)] : (memref<8xf32>,memref<8xf32>) -> memref<8xf32> {
 ^bb0(%read: memref<8xf32>, %write: memref<8xf32>):
  %zero = arith.constant 0 : index
  %oneIndex = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %counter = taskflow.counter from %zero to %eight step %oneIndex : index
  "taskflow.hyperblock"(%counter) <{operandSegmentSizes = array<i32: 1, 0>}> ({
  ^bb0(%i: index):
   %v = memref.load %read[%i] : memref<8xf32>
   %one = arith.constant 1.0 : f32
   %next = arith.addf %v, %one : f32
   memref.store %next, %write[%i] : memref<8xf32>
   "taskflow.hyperblock.yield"() : () -> ()
  }) : (index) -> ()
  taskflow.yield done_writes(%write : memref<8xf32>)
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
  if (!module || !require(mlir::succeeded(materializeTaskflowReplicas(
                              *module, {"update", "update", 0, 2}, error)),
                          "real outer source replicas"))
    return 1;
  std::vector<std::string> parents;
  module->walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == "taskflow.task")
      parents.push_back(op->getAttrOfType<mlir::StringAttr>("task_name").str());
  });
  for (const auto &name : parents)
    if (!require(mlir::succeeded(materializeTaskflowReplicas(
                     *module, {"update", name, 0, 2}, error)),
                 "real child source replicas preserve outer ownership"))
      return 1;
  mlir::OwningOpRef<mlir::ModuleOp> normalized;
  TaskflowSourceNormalizationWitness witness;
  GenericAnalysis analysis;
  if (!require(mlir::succeeded(normalizeTaskflowSource(*module, normalized,
                                                       witness, error)) &&
                   analyzeGenericProgram(*normalized, analysis, error),
               "normalize actual nested source partitions"))
    return 1;
  StaticConfig target;
  target.domains.push_back({"chip", "", "device", {}});
  target.resources.push_back({"dma", "transfer", "npu", 1, "chip"});
  target.memories.push_back({"host", 4096, {"npu"}, "chip", "system-bo"});
  for (int c = 0; c < 2; ++c) {
    std::string column = "column" + std::to_string(c);
    target.domains.push_back(
        {column, "chip", "physical-column", {{"column", c}}});
    for (int r = 0; r < 2; ++r) {
      std::string id = std::to_string(c) + "." + std::to_string(r),
                  tile = "tile" + id;
      target.domains.push_back(
          {tile, column, "compute-tile", {{"column", c}, {"row", r}}});
      target.resources.push_back({"core" + id, "compute", "npu", 1, tile});
      target.memories.push_back(
          {"local" + id, 128, {"npu"}, tile, "local-sram"});
      StaticTransfer link;
      link.id = "import" + id;
      link.source = "host";
      link.target = "local" + id;
      link.resource = "dma";
      target.links.push_back(link);
      std::swap(link.source, link.target);
      link.id = "export" + id;
      target.links.push_back(link);
    }
  }
  target.assumptions.initialLocations["KV"] = "host";
  target.assumptions.outputLocations["KV"] = "host";
  std::vector<MappingTaskPlacement> placements;
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    std::vector<TaskflowReplicaLevel> levels;
    if (mlir::failed(readTaskflowReplicaHierarchy(
            analysis.tasks[task].operation, levels, error)) ||
        levels.size() != 2)
      return 1;
    std::string id = std::to_string(levels[0].instance) + "." +
                     std::to_string(levels[1].instance);
    placements.push_back(
        {task, "core" + id, "local" + id, "scalar", 1, {1, 1}});
  }
  if (!setTaskPlacementChoices(*normalized, "update", placements, error) ||
      !analyzeGenericProgram(*normalized, analysis, error))
    return 1;
  ProgramGraph graph;
  if (!require(buildPhysicalProgramGraph(analysis, target, placements, graph,
                                         error) &&
                   checkProgramGraph(graph, error),
               "nested outer columns and inner rows consume one authoritative "
               "physical graph"))
    return 1;
  auto flat = target;
  for (auto &domain : flat.domains)
    if (domain.kind == "compute-tile")
      domain.parent = "chip";
  if (!require(
          checkProgramReplicaHierarchy(analysis, flat, placements, error),
          "flat actual disjoint owners do not require invented subdomains"))
    return 1;
  auto overlap = placements;
  overlap[1].resource = overlap[0].resource;
  overlap[1].memory = overlap[0].memory;
  if (!require(!checkProgramReplicaHierarchy(analysis, target, overlap, error),
               "nested siblings cannot share a physical tile"))
    return 1;
  auto crossed = placements;
  std::swap(crossed[1].resource, crossed[2].resource);
  std::swap(crossed[1].memory, crossed[2].memory);
  if (!require(checkProgramReplicaHierarchy(analysis, target, crossed, error),
               "disjoint scope unions may both span physical columns"))
    return 1;
  auto alias = flat;
  for (auto &domain : alias.domains)
    if (domain.id == "tile1.0")
      domain.coordinates = {{"column", 0}, {"row", 0}};
  if (!require(
          !checkProgramReplicaHierarchy(analysis, alias, placements, error),
          "different owner names cannot alias the same physical coordinates"))
    return 1;
  auto ancestor = flat;
  for (auto &domain : ancestor.domains)
    if (domain.id == "tile1.0")
      domain.parent = "tile0.0";
  if (!require(
          !checkProgramReplicaHierarchy(analysis, ancestor, placements, error),
          "siblings cannot overlap an actual ancestor owner"))
    return 1;
  auto tampered = graph;
  tampered.domains = alias.domains;
  if (!require(
          !checkProgramGraph(tampered, error),
          "common checker rejects coordinate aliases between nested scopes"))
    return 1;
  auto staged = module->clone();
  if (mlir::failed(materializeTaskflowFission(
          staged, "update", "update.replica.0.0.replica.0.0", {0}, error)))
    return 1;
  mlir::OwningOpRef<mlir::ModuleOp> stagedNormalized;
  TaskflowSourceNormalizationWitness stagedWitness;
  GenericAnalysis stagedAnalysis;
  if (mlir::failed(normalizeTaskflowSource(staged, stagedNormalized,
                                           stagedWitness, error)) ||
      !analyzeGenericProgram(*stagedNormalized, stagedAnalysis, error))
    return 1;
  std::vector<MappingTaskPlacement> stagedPlacements;
  for (size_t task = 0; task < stagedAnalysis.tasks.size(); ++task) {
    std::vector<TaskflowReplicaLevel> levels;
    if (mlir::failed(readTaskflowReplicaHierarchy(
            stagedAnalysis.tasks[task].operation, levels, error)))
      return 1;
    std::string id = std::to_string(levels[0].instance) + "." +
                     std::to_string(levels[1].instance);
    stagedPlacements.push_back(
        {task, "core" + id, "local" + id, "scalar", 1, {1, 1}});
  }
  if (!require(checkProgramReplicaHierarchy(stagedAnalysis, flat,
                                            stagedPlacements, error),
               "real fission stages share their leaf resource obligation"))
    return 1;
  stagedPlacements[1].resource = "core0.1";
  stagedPlacements[1].memory = "local0.1";
  if (!require(!checkProgramReplicaHierarchy(stagedAnalysis, flat,
                                             stagedPlacements, error),
               "one leaf instance cannot split its sequential stages"))
    return 1;
  staged.erase();
  llvm::outs() << "nested physical replicas: " << checks << " checks\n";
  return 0;
}
