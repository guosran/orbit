#include "Taskflow/GenericMapping.h"
#include "Taskflow/HeterogeneousMapping.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/ProgramNativeProjection.h"
#include "Taskflow/TaskPlacement.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
func.func @pipeline(%a: memref<16xf32> {orbit.role="input",orbit.name="A"}, %s: memref<16xf32> {orbit.role="state",orbit.name="KV"}, %o: memref<16xf32> {orbit.role="output",orbit.name="O"}) attributes {orbit.noalias} {
 %cut = memref.alloc() : memref<16xf32>
 %p = taskflow.task @produce will_reads(%a,%s : memref<16xf32>,memref<16xf32>) will_writes(%cut : memref<16xf32>) [original_read_memrefs(%a,%s : memref<16xf32>,memref<16xf32>), original_write_memrefs(%cut : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
 ^bb0(%in: memref<16xf32>,%old: memref<16xf32>,%out: memref<16xf32>):
 affine.for %i=0 to 16 {
  %a0=affine.load %in[%i] : memref<16xf32>
  %s0=affine.load %old[%i] : memref<16xf32>
  %sum=arith.addf %a0,%s0 : f32
  affine.store %sum,%out[%i] : memref<16xf32>
 }
 taskflow.yield done_writes(%out : memref<16xf32>)
 }
 %q = taskflow.task @update will_reads(%p : memref<16xf32>) will_writes(%s : memref<16xf32>) [original_read_memrefs(%cut : memref<16xf32>), original_write_memrefs(%s : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
 ^bb0(%in: memref<16xf32>,%out: memref<16xf32>):
 affine.for %i=0 to 16 {
  %v=affine.load %in[%i] : memref<16xf32>
  affine.store %v,%out[%i] : memref<16xf32>
 }
 taskflow.yield done_writes(%out : memref<16xf32>)
 }
 %r:2 = taskflow.task @finish will_reads(%p,%q : memref<16xf32>,memref<16xf32>) will_writes(%s,%o : memref<16xf32>,memref<16xf32>) [original_read_memrefs(%cut,%s : memref<16xf32>,memref<16xf32>), original_write_memrefs(%s,%o : memref<16xf32>,memref<16xf32>)] : (memref<16xf32>,memref<16xf32>,memref<16xf32>,memref<16xf32>) -> (memref<16xf32>,memref<16xf32>) {
 ^bb0(%in: memref<16xf32>,%old: memref<16xf32>,%state: memref<16xf32>,%out: memref<16xf32>):
 affine.for %i=0 to 16 {
  %v=affine.load %in[%i] : memref<16xf32>
  %w=affine.load %old[%i] : memref<16xf32>
  %sum=arith.addf %v,%w : f32
  affine.store %sum,%state[%i] : memref<16xf32>
  affine.store %sum,%out[%i] : memref<16xf32>
 }
 taskflow.yield done_writes(%state,%out : memref<16xf32>,memref<16xf32>)
 }
 memref.dealloc %cut : memref<16xf32>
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
  bool ok = true;
  auto require = [&](bool value, const char *label) {
    if (value)
      ++checks;
    else {
      ok = false;
      llvm::errs() << label << ": " << error << '\n';
    }
  };
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  GenericAnalysis facts;
  require(module && analyzeGenericProgram(*module, facts, error),
          "fanout plus state RAW/WAR/WAW source analyzes");
  if (!module || facts.tasks.size() != 3)
    return 1;
  StaticConfig target;
  target.resources = {{"cpu", "compute", "cpu", 1},
                      {"npu", "compute", "npu", 2},
                      {"dma", "transfer", "system", 1}};
  target.memories = {{"host", 4096, {"cpu", "npu"}}, {"local", 4096, {"npu"}}};
  StaticTransfer in;
  in.id = "import";
  in.source = "host";
  in.target = "local";
  in.resource = "dma";
  StaticTransfer out = in;
  out.id = "export";
  out.source = "local";
  out.target = "host";
  target.links = {in, out};
  target.assumptions.initialLocations = {{"A", "host"}, {"KV", "host"}};
  target.assumptions.outputLocations = {{"KV", "host"}, {"O", "host"}};
  ProgramDataOrganizationChoice choice;
  choice.policy = ProgramDataPolicy::RetainAcrossUsers;
  choice.placements = {{0, "cpu", "host", "scalar", 1, {1}},
                       {1, "npu", "local", "scalar", 2, {1, 2}},
                       {2, "npu", "local", "scalar", 2, {1, 2}}};
  // Reconfiguration boundaries must spill private cuts too, then reload only
  // after the consumer's real source predecessors complete.
  auto boundaryChoice = choice;
  boundaryChoice.policy = ProgramDataPolicy::PhaseLocal;
  boundaryChoice.semanticDependenciesOnly = true;
  for (auto &placement : boundaryChoice.placements) {
    placement.resource = "npu";
    placement.memory = "local";
    placement.resourceCount = 1;
    placement.resourceShape = {1};
  }
  ProgramGraph boundary;
  require(planPhysicalBoundaryDataOrganization(facts, target, boundaryChoice,
                                               "host", boundary, error) &&
              checkPhysicalBoundaryDataOrganization(
                  facts, target, boundaryChoice, "host", boundary, error),
          "task boundaries materialize real fanout cuts and state versions");
  if (!boundary.events.empty()) {
    bool cutSpilled = false, cutReloaded = false;
    for (const auto &event : boundary.events)
      if (event.kind == "transfer") {
        auto storage =
            boundary
                .regions[boundary
                             .versions[boundary.copies[event.writes[0]].version]
                             .region]
                .storage;
        if (facts.storages[storage].role == "temporary") {
          cutSpilled |= event.memory == "host";
          cutReloaded |= event.memory == "local";
        }
      }
    require(cutSpilled && cutReloaded,
            "private fission cut has charged host export and device reload");
    auto forged = boundary;
    bool removed = false;
    for (size_t i = 0; i < forged.events.size() && !removed; ++i) {
      auto &event = forged.events[i];
      if (event.kind != "transfer" || event.memory != "local" ||
          facts.tasks[event.task].dependencies.empty())
        continue;
      size_t predecessor = facts.tasks[event.task].dependencies.front();
      for (auto it = event.dependencies.begin(); it != event.dependencies.end();
           ++it)
        if (forged.events[*it].kind == "compute" &&
            forged.events[*it].task == predecessor) {
          event.dependencies.erase(it);
          removed = true;
          break;
        }
    }
    require(removed &&
                !checkPhysicalBoundaryDataOrganization(
                    facts, target, boundaryChoice, "host", forged, error),
            "independent checker rejects prefetch before source barrier");
    require(!checkPhysicalBoundaryDataOrganization(
                facts, target, boundaryChoice, "local", boundary, error),
            "independent checker rejects a forged materialization memory");
  }
  ProgramGraph graph;
  require(
      planProgramDataOrganization(facts, target, choice, graph, error) &&
          checkProgramGraph(graph, error),
      "mixed placement and multidimensional resource demand realizes copies");
  if (!graph.events.empty()) {
    require(
        graph.instances.size() == 3 && graph.instances[1].resourceCount == 2 &&
            graph.instances[1].resourceShape == std::vector<int64_t>({1, 2}),
        "count and shape are carried to real task instances");
    auto json = serializeProgramGraph(graph);
    std::string text;
    llvm::raw_string_ostream stream(text);
    stream << json;
    stream.flush();
    require(text.find("RAW") != std::string::npos &&
                text.find("WAR") != std::string::npos &&
                text.find("WAW") != std::string::npos,
            "source graph exposes all three actual storage hazards");
    require(graph.transferBytes > 0 && graph.dataEdges.size() > 3,
            "fanout and real heterogeneous copy events coexist");
  }
  HeterogeneousMappingPlan heterogeneous;
  require(
      buildHeterogeneousMapping(facts, {{"cpu", "npu", "cpu"}, {}, true},
                                heterogeneous, error) &&
          checkHeterogeneousMapping(facts, heterogeneous.choice, heterogeneous,
                                    error),
      "CPU/NPU execution regions and launch edges compose with mutable state");
  if (!heterogeneous.graph.executionRegions.empty())
    require(heterogeneous.graph.executionRegions.size() == 3 &&
                !heterogeneous.graph.regionEvents.empty(),
            "three real regions expose submission and visibility events");
  // Remove the unrelated state from retention: the private DFG cut alone is
  // tile-local; state still has its actual import/export boundary.
  size_t cut = 0;
  for (size_t i = 0; i < facts.storages.size(); ++i)
    if (facts.storages[i].role == "temporary")
      cut = i;
  ProgramMappingChoice mapping;
  mapping.residency = "tiled-phase-local";
  mapping.grouping = "tile-major";
  mapping.dataOrganization = "retain-across-users";
  mapping.residencyGroups = {{{0, 1, 2}, {cut, 1}}};
  require(setNativeMappingChoice(*module, mapping, error) &&
              analyzeGenericProgram(*module, facts, error),
          "source choice binds private cut residency");
  llvm::json::Value config = llvm::json::Object{
      {"generic_air",
       llvm::json::Object{{"tile_sizes", llvm::json::Array{4}}}}};
  GenericMappingPlan native;
  require(planGenericMapping(facts, config, native, error) &&
              checkGenericMapping(facts, native, error),
          "tiled state/fanout graph keeps cut buffers local");
  if (!native.communication.events.empty()) {
    bool local = false, host = false, reused = false;
    for (size_t a = 0; a < native.communication.allocations.size(); ++a) {
      const auto &allocation = native.communication.allocations[a];
      if (allocation.storage != cut)
        continue;
      host |= allocation.memory == native.memoryBinding.hostMemory;
      if (allocation.memory == native.memoryBinding.localMemory) {
        local = true;
        std::set<size_t> regions;
        for (const auto &copy : native.communication.copies)
          if (copy.allocation == a)
            regions.insert(native.communication.versions[copy.version].region);
        reused |= allocation.addressing == "reusable-slot" &&
                  allocation.bytes < 64 && regions.size() > 1;
      }
    }
    require(local && !host && reused,
            "private fission cut reuses a smaller slot across source tiles "
            "without host materialization");
    auto broken = native;
    for (auto &copy : broken.communication.copies)
      if (copy.createdBy >= 0 && !copy.users.empty()) {
        copy.releasedAfter = copy.availableFrom;
        break;
      }
    require(!checkGenericMapping(facts, broken, error),
            "tile slot cannot release before its actual readers");
  }
  llvm::outs() << "program representation coverage: " << checks << " checks\n";
  return ok ? 0 : 1;
}
