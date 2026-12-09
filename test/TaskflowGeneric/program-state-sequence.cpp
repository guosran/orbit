#include "Taskflow/GenericMapping.h"
#include "Taskflow/ProgramMapping.h"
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
  affine.for %i = 0 to 8 {
   %v = affine.load %read[%i] : memref<8xf32>
   %one = arith.constant 1.0 : f32
   %next = arith.addf %v, %one : f32
   affine.store %next, %write[%i] : memref<8xf32>
  }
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
  bool ok = true;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else {
      ok = false;
      llvm::errs() << label << ": " << error << '\n';
    }
  };
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  GenericAnalysis analysis;
  require(module && analyzeGenericProgram(*module, analysis, error),
          "one initialized state root supports read/modify/write");
  if (!module || analysis.storages.empty())
    return 1;
  require(analysis.storages.size() == 1 &&
              analysis.storages[0].role == "state" &&
              analysis.tasks[0].accesses[0].readVersions.size() == 1,
          "KV input and output share one versioned logical storage");
  StaticConfig target;
  target.resources = {{"cpu", "compute", "cpu", 1}};
  target.memories = {{"dram", 256, {"cpu"}}};
  target.assumptions.initialLocations["KV"] = "dram";
  target.assumptions.outputLocations["KV"] = "dram";
  ProgramDataOrganizationChoice choice;
  choice.placements = {{0, "cpu", "dram", "scalar"}};
  ProgramGraph graph;
  require(planProgramDataOrganization(analysis, target, choice, graph, error),
          "state planner consumes initial and final boundaries");
  if (graph.events.empty())
    return 1;
  require(
      checkProgramGraph(graph, error) &&
          checkProgramDataOrganization(analysis, target, choice, graph, error),
      "source-derived state graph independently verifies");
  require(graph.inputLocations.count(0) && graph.outputLocations.count(0) &&
              graph.versions.size() == 2 && graph.dataEdges.size() == 1 &&
              graph.dataEdges[0].producer == -1,
          "real compute consumes initial state and creates final version");
  GenericMappingPlan native;
  require(planGenericMapping(analysis, llvm::json::Object{}, native, error) &&
              checkGenericMapping(analysis, native, error),
          "native state plan has checked bidirectional transfers");
  if (!native.transfers.empty()) {
    bool input = false, output = false;
    for (const auto &transfer : native.transfers) {
      input |= transfer.storage == 0 && transfer.direction == "host_to_l1";
      output |= transfer.storage == 0 && transfer.direction == "l1_to_host";
    }
    require(input && output, "same state storage is imported and exported");
  }
  GenericMappingPlan tiled;
  llvm::json::Value tileConfig = llvm::json::Object{
      {"generic_air",
       llvm::json::Object{{"tile_sizes", llvm::json::Array{4}}}}};
  bool tiledBuilt = planGenericMapping(analysis, tileConfig, tiled, error) &&
                    checkGenericMapping(analysis, tiled, error);
  require(tiledBuilt, "state RMW tile4 has a checked physical copy ledger");
  if (tiledBuilt) {
    bool incoming = false, outgoing = false;
    for (const auto &transfer : tiled.transfers) {
      if (transfer.direction == "host_to_l1")
        for (size_t copy : transfer.targetCopies)
          incoming |=
              llvm::StringRef(
                  tiled.communication
                      .allocations[tiled.communication.copies[copy].allocation]
                      .key)
                  .ends_with(".incoming");
      if (transfer.direction == "l1_to_host")
        for (size_t copy : transfer.sourceCopies)
          outgoing |=
              !llvm::StringRef(
                   tiled.communication
                       .allocations[tiled.communication.copies[copy].allocation]
                       .key)
                   .ends_with(".incoming");
    }
    require(
        incoming && outgoing,
        "state import uses incoming pool while final export reads data pool");
  }
  ProgramInvocationSequence sequence;
  std::vector<int64_t> visited;
  int64_t runtimeUpper = 7;
  require(buildProgramInvocationSequence(
              {1, runtimeUpper, 2, 3}, {{"cache", "KV", "KV", "dram"}},
              [&](int64_t iteration, ProgramGraph &out, std::string &) {
                visited.push_back(iteration);
                out = graph;
                return true;
              },
              sequence, error),
          "runtime trip count materializes actual source instances");
  require(visited == std::vector<int64_t>({1, 3, 5}) &&
              sequence.handoffs.size() == 2 &&
              checkProgramInvocationSequence(sequence, error),
          "each final copy becomes next invocation's actual initial state");
  require(!sequence.estimatedMakespanMs,
          "uncalibrated invocation costs stay unknown instead of zero");
  auto bad = sequence;
  if (!bad.handoffs.empty()) {
    bad.handoffs[0].consumerCopy = bad.steps[1].graph.copies.size();
    require(!checkProgramInvocationSequence(bad, error),
            "fabricated persistent copy binding rejected");
  }
  bad = sequence;
  bad.steps[1].iteration = 4;
  require(!checkProgramInvocationSequence(bad, error),
          "dynamic iteration witness cannot skip or relabel instances");
  bad = sequence;
  bad.steps[1].graph.events[0].reads.clear();
  require(!checkProgramInvocationSequence(bad, error),
          "sequence rechecks every underlying source graph");
  require(!buildProgramInvocationSequence(
              {0, -1, 1}, {},
              [](int64_t, ProgramGraph &, std::string &) { return true; }, bad,
              error) &&
              bad.steps.empty(),
          "unresolved/invalid dynamic bounds do not fabricate work");
  bad = sequence;
  bad.steps[1].graph.memories[0].capacityBytes *= 2;
  require(!checkProgramInvocationSequence(bad, error),
          "an empty target label cannot hide a changed physical architecture");
  bad = sequence;
  bad.peakMemoryBytes["dram"] = 0;
  require(!checkProgramInvocationSequence(bad, error),
          "state capacity is recomputed from actual copy lifetimes");
  require(!buildProgramInvocationSequence(
              {0, 5, 1, 2}, {},
              [](int64_t, ProgramGraph &, std::string &) { return true; }, bad,
              error) &&
              error.find("not proved infeasible") != std::string::npos,
          "materialization quota is not a legal iteration-count limit");
  std::vector<int64_t> executed;
  require(
      executeProgramInvocationSequence(
          sequence,
          [&](size_t index, int64_t iteration, const ProgramGraph &actual,
              llvm::ArrayRef<ProgramStateHandoff> handoffs, std::string &) {
            executed.push_back(iteration);
            return !actual.events.empty() && handoffs.size() == (index ? 1 : 0);
          },
          error) &&
          executed == visited,
      "runtime adapter consumes graphs and physical state handoffs in order");
  auto serialized = serializeProgramInvocationSequence(sequence);
  require(serialized.getAsObject()->getArray("state_handoffs")->size() == 2,
          "public ABI exposes actual cross-call copy references");
  // Each call executes its own real source prefix, with one fixed KV BO.
  std::vector<mlir::OwningOpRef<mlir::ModuleOp>> prefixOwners;
  std::vector<ProgramGraph> prefixGraphs;
  for (int64_t n : {4, 8}) {
    std::string text(source);
    text.replace(text.find("0 to 8"), 6, "0 to " + std::to_string(n));
    auto owner = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    GenericAnalysis prefixAnalysis;
    GenericMappingPlan prefixPlan;
    bool built = owner &&
                 analyzeGenericProgram(*owner, prefixAnalysis, error) &&
                 planGenericMapping(prefixAnalysis, llvm::json::Object{},
                                    prefixPlan, error);
    require(built, "actual fixed-capacity variable-prefix source maps");
    if (!built)
      return 1;
    prefixGraphs.push_back(prefixPlan.communication);
    prefixOwners.push_back(std::move(owner));
  }
  std::string backing =
      prefixGraphs[0].allocations[prefixGraphs[0].copies[0].allocation].memory;
  // Select the real host boundary location, not a guessed device memory name.
  backing = prefixGraphs[0].inputLocations.at(0);
  ProgramInvocationSequence prefixSequence;
  require(buildProgramInvocationSequence(
              {0, 2, 1, 2}, {{"growing-cache", "KV", "KV", backing}},
              [&](int64_t call, ProgramGraph &out, std::string &) {
                out = prefixGraphs[call];
                return true;
              },
              prefixSequence, error),
          "prefix4 then prefix8 retains one backing BO across different region "
          "partitions");
  bool untouched = false, updated = false;
  for (const auto &edge : prefixSequence.handoffs) {
    const auto &producer = prefixSequence.steps[edge.producerInvocation].graph;
    const auto &version =
        producer.versions[producer.copies[edge.producerCopy].version];
    untouched |= version.producer == -1 &&
                 edge.region.offsets == std::vector<int64_t>{4} &&
                 edge.region.sizes == std::vector<int64_t>{4};
    updated |= version.producer >= 0 &&
               edge.region.offsets == std::vector<int64_t>{0} &&
               edge.region.sizes == std::vector<int64_t>{4};
  }
  require(untouched && updated &&
              checkProgramInvocationSequence(prefixSequence, error),
          "updated prefix and untouched initial suffix keep their own real "
          "versions");
  if (!prefixSequence.handoffs.empty()) {
    auto corrupt = prefixSequence;
    corrupt.handoffs[0].region.sizes[0]++;
    require(!checkProgramInvocationSequence(corrupt, error),
            "handoff cannot fabricate overlap coverage");
  }
  llvm::outs() << "program state sequence: " << checks << " checks\n";
  return ok ? 0 : 1;
}
