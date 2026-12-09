#include "Taskflow/ProgramMapping.h"
#include "Taskflow/TaskPlacement.h"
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
                          "materialize real disjoint state replicas"))
    return 1;
  mlir::OwningOpRef<mlir::ModuleOp> normalized;
  TaskflowSourceNormalizationWitness witness;
  GenericAnalysis analysis;
  if (!require(mlir::succeeded(normalizeTaskflowSource(*module, normalized,
                                                       witness, error)) &&
                   analyzeGenericProgram(*normalized, analysis, error),
               "global replica source normalizes without child graphs"))
    return 1;
  StaticConfig target;
  target.domains = {
      {"chip", "", "device", {}},
      {"tile0", "chip", "compute-tile", {{"column", 0}, {"row", 2}}},
      {"tile1", "chip", "compute-tile", {{"column", 1}, {"row", 2}}}};
  target.resources = {{"core0", "compute", "npu", 1, "tile0"},
                      {"core1", "compute", "npu", 1, "tile1"},
                      {"dma", "transfer", "npu", 1, "chip"}};
  target.resources.push_back(
      {"host-submission", "submission", "host", 1, "chip"});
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
  target.assumptions.initialLocations["KV"] = "host";
  target.assumptions.outputLocations["KV"] = "host";
  std::vector<MappingTaskPlacement> placements;
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    auto instance =
        analysis.tasks[task]
            .operation
            ->getAttrOfType<mlir::IntegerAttr>("orbit.replica.instance")
            .getInt();
    placements.push_back({task,
                          "core" + std::to_string(instance),
                          "local" + std::to_string(instance),
                          "scalar",
                          1,
                          {1, 1}});
  }
  if (!setTaskPlacementChoices(*normalized, "update", placements, error) ||
      !analyzeGenericProgram(*normalized, analysis, error))
    return 1;
  ProgramGraph graph;
  if (!require(
          buildPhysicalProgramGraph(analysis, target, placements, graph, error),
          "one complete global physical graph consumes actual replica "
          "placements"))
    return 1;
  size_t hostBuffers = 0;
  for (const auto &allocation : graph.allocations)
    if (allocation.memory == "host") {
      ++hostBuffers;
      if (!require(allocation.bytes == 32 &&
                       allocation.addressing == "region-addressed",
                   "state views use full fixed-capacity region-addressed host "
                   "backing"))
        return 1;
    }
  if (!require(hostBuffers == 1,
               "all state cell versions bind one actual host BO"))
    return 1;
  bool slots = true;
  for (const auto &allocation : graph.allocations)
    if (allocation.memory != "host")
      slots &= allocation.addressing == "reusable-slot" &&
               !allocation.spatialOwner.empty();
  if (!require(slots && graph.instances.size() == analysis.tasks.size() &&
                   checkProgramGraph(graph, error),
               "physical local slots and complete source instances "
               "independently verify"))
    return 1;
  auto reordered = graph;
  std::vector<size_t> eventOrder;
  std::vector<ProgramInvocationWave> waves;
  for (int owner = 0; owner < 2; ++owner) {
    size_t begin = eventOrder.size();
    for (size_t event = 0; event < graph.events.size(); ++event) {
      const auto &value = graph.events[event];
      bool belongs = value.kind != "transfer" &&
                     value.resource == "core" + std::to_string(owner);
      for (const auto *copies : {&value.reads, &value.writes})
        for (auto copy : *copies)
          belongs |= graph.allocations[graph.copies[copy].allocation].memory ==
                     "local" + std::to_string(owner);
      if (belongs)
        eventOrder.push_back(event);
    }
    waves.push_back({begin, eventOrder.size()});
  }
  if (!require(reorderProgramGraphEvents(reordered, eventOrder, error),
               "physical-owner complete event blocks preserve actual "
               "copy/version graph"))
    return 1;
  // Both state partitions are independent. Reversing their complete compute
  // blocks must preserve the source versions as well as the instance table.
  auto reverseOwners = graph;
  std::vector<size_t> reverseOrder(eventOrder.begin() + waves[0].endEvent,
                                   eventOrder.end());
  reverseOrder.insert(reverseOrder.end(), eventOrder.begin(),
                      eventOrder.begin() + waves[0].endEvent);
  if (!require(
          reorderProgramGraphEvents(reverseOwners, reverseOrder, error) &&
              checkProgramGraph(reverseOwners, error) &&
              reverseOwners.instances.front().task ==
                  graph.instances.back().task,
          "independent compute permutation keeps actual instance bindings"))
    return 1;
  if (!require(bindProgramInvocationWaves(reordered, waves, "host-submission",
                                          "host", error) &&
                   checkProgramGraph(reordered, error),
               "each executable wave has checked serial launch/wait and BO "
               "visibility"))
    return 1;
  if (!require(reordered.executionRegions.size() == 2 &&
                   reordered.regionEvents.size() == 8 &&
                   reordered.executionRegions[0].submissionCount == 1 &&
                   reordered.executionRegions[1].submissionCount == 1 &&
                   reordered.executionRegions[0].outputCopies.empty() &&
                   reordered.executionRegions[1].inputCopies.empty() &&
                   !reordered.schedule.estimatedMakespanMs,
               "two real invocations retain unknown costs and synchronize BOs "
               "only at sequence boundaries"))
    return 1;
  auto unsafeWave = reordered;
  unsafeWave.executionRegions[1].predecessorRegions.clear();
  if (!require(!checkProgramGraph(unsafeWave, error),
               "missing serial wave predecessor is rejected"))
    return 1;
  unsafeWave = reordered;
  unsafeWave.executionRegions[1].inputCopies =
      unsafeWave.executionRegions[0].inputCopies;
  if (!require(!checkProgramGraph(unsafeWave, error),
               "private/persistent BOs cannot be restaged on later waves"))
    return 1;
  auto overlapping = placements;
  for (auto &p : overlapping) {
    p.resource = "core0";
    p.memory = "local0";
  }
  ProgramGraph rejected;
  if (!require(
          !buildPhysicalProgramGraph(analysis, target, overlapping, rejected,
                                     error),
          "distinct replica instances cannot share one physical compute owner"))
    return 1;
  auto aliased = target;
  aliased.domains[2].coordinates = aliased.domains[1].coordinates;
  if (!require(!buildPhysicalProgramGraph(analysis, aliased, placements,
                                          rejected, error),
               "different resource names cannot alias identical physical "
               "coordinates"))
    return 1;
  auto tampered = graph;
  for (auto &placement : tampered.placements) {
    placement.resource = "core0";
    placement.memory = "local0";
  }
  if (!require(!checkProgramGraph(tampered, error),
               "common checker revalidates replica physical independence"))
    return 1;
  auto incomplete = placements;
  incomplete.pop_back();
  if (!require(!buildPhysicalProgramGraph(analysis, target, incomplete,
                                          rejected, error),
               "every actual source stage requires a concrete placement"))
    return 1;
  llvm::outs() << "physical program graph: " << checks << " checks\n";
  return 0;
}
