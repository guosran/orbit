#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/ProgramDataRetention.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <sstream>

using namespace orbit::taskflow;

// Build executable source, not a hand-written graph ledger. Every task copies
// sixteen f32 values. Unused declared reads preserve source order without
// inventing actual data reads or keeping dead intermediate outputs alive.
static std::string sourceFixture() {
  std::ostringstream s;
  s << R"mlir(module {
 func.func @reuse_tradeoff(%a: memref<16xf32> {orbit.role="input",orbit.name="A"},
                          %b: memref<16xf32> {orbit.role="output",orbit.name="B"}) attributes {orbit.noalias} {
  %x = memref.alloc() : memref<16xf32>
  %y = memref.alloc() : memref<16xf32>
  %t0 = memref.alloc() : memref<16xf32>
  %t1 = memref.alloc() : memref<16xf32>
  %t2 = memref.alloc() : memref<16xf32>
)mlir";
  struct Task {
    const char *id, *result, *input, *order, *output;
  };
  const Task tasks[] = {
      {"produce_x", "%xd", "%a", nullptr, "%x"},
      {"produce_y", "%yd", "%a", "%xd", "%y"},
      {"read_x_first", "%t0d", "%xd", "%yd", "%t0"},
      {"read_y_first", "%t1d", "%yd", "%t0d", "%t1"},
      {"read_y_second", "%t2d", "%yd", "%t1d", "%t2"},
      {"read_x_last", "%bd", "%xd", "%t2d", "%b"}};
  for (const auto &t : tasks) {
    const std::string reads = std::string(t.input) + (t.order ? std::string(",") + t.order : "");
    const std::string readTypes = t.order ? "memref<16xf32>,memref<16xf32>" : "memref<16xf32>";
    s << "  " << t.result << " = taskflow.task @" << t.id
      << " will_reads(" << reads << " : " << readTypes << ") will_writes("
      << t.output << " : memref<16xf32>) [original_read_memrefs(" << reads
      << " : " << readTypes << "), original_write_memrefs(" << t.output
      << " : memref<16xf32>)] : (" << readTypes
      << ",memref<16xf32>) -> memref<16xf32> {\n"
      << "  ^bb0(%in: memref<16xf32>,"
      << (t.order ? "%orderOnly: memref<16xf32>," : "")
      << "%out: memref<16xf32>):\n"
      << "   affine.for %i=0 to 16 {\n"
      << "    %v=affine.load %in[%i] : memref<16xf32>\n"
      << "    affine.store %v,%out[%i] : memref<16xf32>\n"
      << "   }\n"
      << "   taskflow.yield done_writes(%out : memref<16xf32>)\n"
      << "  }\n";
  }
  for (const char *allocation : {"%x", "%y", "%t0", "%t1", "%t2"})
    s << "  memref.dealloc " << allocation << " : memref<16xf32>\n";
  s << "  return\n }\n}\n";
  return s.str();
}

int main(int argc, char **argv) {
  // The Python CLI regression consumes this same source fixture, avoiding a
  // second independently maintained copy of the six-task program.
  if (argc == 2 && std::string(argv[1]) == "--print-source") {
    llvm::outs() << sourceFixture();
    return 0;
  }
  if (argc != 1)
    return 1;
  mlir::DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, mlir::affine::AffineDialect,
                  mlir::memref::MemRefDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(sourceFixture(), &context);
  GenericAnalysis source;
  std::string error;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *message) {
    ++checks;
    if (!condition)
      llvm::errs() << message << ": " << error << "\n";
    return condition;
  };
  if (!require(module && analyzeGenericProgram(*module, source, error),
               "analyze six executable pointwise tasks") ||
      !require(source.tasks.size() == 6, "six source tasks remain intact"))
    return 1;

  StaticConfig target;
  target.resources = {{"cpu", "compute", "cpu", 1},
                      {"npu", "compute", "accel", 1},
                      {"dma", "transfer", "system", 1}};
  target.memories = {{"dram", 4096, {"cpu", "accel"}},
                     {"sram", 128, {"accel"}}};
  StaticTransfer import;
  import.id = "import";
  import.source = "dram";
  import.target = "sram";
  import.resource = "dma";
  import.latencyMs = 0.1;
  import.bandwidthBytesPerMs = 64;
  import.provenance = {"synthetic", "CPU regression constants; no hardware measurements"};
  target.links = {import};
  target.assumptions.initialLocations["A"] = "dram";
  target.assumptions.outputLocations["B"] = "sram";
  ProgramDataOrganizationChoice baselineChoice;
  for (size_t task = 0; task < source.tasks.size(); ++task) {
    baselineChoice.placements.push_back(
        {task, task < 2 ? "cpu" : "npu", task < 2 ? "dram" : "sram", "scalar"});
    MappingComputeEstimate estimate;
    estimate.task = task;
    estimate.resource = baselineChoice.placements.back().resource;
    estimate.implementation = "scalar";
    estimate.duration = 1;
    estimate.model = "synthetic";
    estimate.modelVersion = "1";
    estimate.provenance = "CPU regression explicit duration; not measured hardware";
    estimate.boundary = "compute only, supplied inputs";
    estimate.transportScope = MappingComputeTransportScope::ExcludesInterTaskTransfers;
    estimate.includedCosts = {"body compute"};
    estimate.excludedCosts = {"inter-task transfer"};
    estimate.supplyConditionsVerified = true;
    baselineChoice.computeEstimates.push_back(estimate);
  }
  auto writtenStorage = [&](size_t task) {
    for (const auto &access : source.tasks[task].accesses)
      if (access.write)
        return access.storage;
    return SIZE_MAX;
  };
  const size_t x = writtenStorage(0), y = writtenStorage(1);
  if (!require(x != SIZE_MAX && y != SIZE_MAX && x != y,
               "X and Y identities come from analyzed writes"))
    return 1;
  auto near = [](std::optional<double> value, double expected) {
    return value && std::abs(*value - expected) < 1e-9;
  };
  ProgramGraph baseline;
  if (!require(planProgramDataOrganization(source, target, baselineChoice, baseline, error) &&
                   checkProgramGraph(baseline, error),
               "build independently checked phase-local baseline") ||
      !require(baseline.transferBytes == 256 && baseline.peakMemoryBytes.at("sram") == 128 &&
                   near(baseline.estimatedMakespanMs, 10.4),
               "baseline costs six computes plus four 64-byte imports"))
    return 1;

  auto retainAll = baselineChoice;
  retainAll.policy = ProgramDataPolicy::RetainAcrossUsers;
  ProgramGraph overCapacity;
  if (!require(!planProgramDataOrganization(source, target, retainAll, overCapacity, error) &&
                   !error.empty(), "retaining X across Y exceeds 128-byte SRAM"))
    return 1;
  auto larger = target;
  larger.memories.back().capacityBytes = 192;
  ProgramGraph allWithEnoughMemory;
  if (!require(planProgramDataOrganization(source, larger, retainAll, allWithEnoughMemory, error) &&
                   checkProgramGraph(allWithEnoughMemory, error),
               "retain-all has a checked witness with sufficient capacity") ||
      !require(allWithEnoughMemory.transferBytes == 128 &&
                   allWithEnoughMemory.peakMemoryBytes.at("sram") == 192 &&
                   near(allWithEnoughMemory.estimatedMakespanMs, 8.2),
               "retain-all needs 192 bytes including concurrent output"))
    return 1;

  auto retainY = baselineChoice;
  retainY.retentionChoices = {{y, "sram", {0}, {16}, ProgramDataPolicy::RetainAcrossUsers}};
  ProgramGraph selective;
  if (!require(planProgramDataOrganization(source, target, retainY, selective, error) &&
                   checkProgramDataOrganization(source, target, retainY, selective, error) &&
                   checkProgramGraph(selective, error),
               "selectively retain only Y between its consecutive readers") ||
      !require(selective.transferBytes == 192 && selective.peakMemoryBytes.at("sram") == 128 &&
                   near(selective.estimatedMakespanMs, 9.3) &&
                   *selective.estimatedMakespanMs < *baseline.estimatedMakespanMs,
               "selective Y retention improves complete serial cost within capacity"))
    return 1;
  auto retainX = baselineChoice;
  retainX.retentionChoices = {{x, "sram", {0}, {16}, ProgramDataPolicy::RetainAcrossUsers}};
  if (!require(!planProgramDataOrganization(source, target, retainX, overCapacity, error),
               "selectively retaining X alone is also infeasible"))
    return 1;

  auto result = searchProgramDataReuse(baseline, target, baselineChoice);
  if (!require(result.search.hasBest && result.search.bestEvaluation.feasible &&
                   checkProgramGraph(result.graph, error),
               "source-bound reuse search returns an independently checked graph")) {
    llvm::errs() << llvm::json::Value(std::move(result.search.report)) << "\n";
    return 1;
  }
  if (!require(result.decisions.size() == 2 && result.graph.transferBytes == 192 &&
                   result.graph.peakMemoryBytes.at("sram") == 128 &&
                   near(result.graph.estimatedMakespanMs, 9.3) &&
                   near(result.search.bestEvaluation.costMs, 9.3),
               "global search finds selective Y rather than infeasible retain-all") ||
      !require(result.graph.instances.size() == 6 &&
                   result.graph.bodyFingerprint == baseline.bodyFingerprint &&
                   result.graph.source.tasks.size() == source.tasks.size(),
               "reuse changes copies and lifetimes without fusing task arithmetic")) {
    llvm::errs() << "decisions=" << result.decisions.size()
                 << " transfer_bytes=" << result.graph.transferBytes
                 << " peak_sram=" << result.graph.peakMemoryBytes.at("sram")
                 << " cost_ms=" << result.graph.estimatedMakespanMs.value_or(-1) << "\n"
                 << llvm::json::Value(std::move(result.search.report)) << "\n";
    return 1;
  }
  if (!require(std::all_of(result.decisions.begin(), result.decisions.end(),
                          [&](const auto &decision) {
                            return (decision.storage == x || decision.storage == y) &&
                                   decision.memory == "sram";
                          }) &&
                   std::count_if(result.decisions.begin(), result.decisions.end(),
                                 [&](const auto &decision) { return decision.storage == x; }) == 1 &&
                   std::count_if(result.decisions.begin(), result.decisions.end(),
                                 [&](const auto &decision) { return decision.storage == y; }) == 1,
               "only X and Y imports become candidates; already-local input A is excluded"))
    return 1;
  for (const auto &region : result.graph.regions)
    if (region.storage == x || region.storage == y)
      if (!require(programRegionDataPolicy(result.graph.dataPolicy, result.graph.retentionChoices,
                                           region, "sram") ==
                       (region.storage == y ? ProgramDataPolicy::RetainAcrossUsers
                                            : ProgramDataPolicy::PhaseLocal),
                   "selected source-region policies retain Y and reload X"))
        return 1;
  auto checkedChoice = baselineChoice;
  checkedChoice.retentionChoices = result.graph.retentionChoices;
  if (!require(checkProgramDataOrganization(source, target, checkedChoice, result.graph, error),
               "independent source checker reconstructs the selected policy"))
    return 1;
  size_t sharedY = SIZE_MAX, xVersion = SIZE_MAX, xImports = 0;
  for (size_t i = 0; i < result.graph.copies.size(); ++i) {
    const auto &copy = result.graph.copies[i];
    const auto &allocation = result.graph.allocations[copy.allocation];
    if (allocation.memory == "sram" && allocation.storage == y && copy.users.size() == 2)
      sharedY = i;
    if (allocation.memory == "sram" && allocation.storage == x) {
      ++xImports;
      xVersion = copy.version;
    }
  }
  if (!require(sharedY != SIZE_MAX && xVersion != SIZE_MAX && xImports == 2,
               "selected ledger shares one Y copy and has two real X imports"))
    return 1;
  auto forged = result.graph;
  forged.copies[sharedY].version = xVersion;
  if (!require(!checkProgramGraph(forged, error) && !error.empty(),
               "copy sharing cannot substitute a different source version"))
    return 1;
  auto cutAtom = retainY;
  cutAtom.retentionChoices.front().sizes = {8};
  if (!require(!planProgramDataOrganization(source, target, cutAtom, forged, error),
               "retention selector cannot cut an existing source region atom"))
    return 1;
  auto ambiguous = retainY;
  ambiguous.retentionChoices.push_back(ambiguous.retentionChoices.front());
  if (!require(!planProgramDataOrganization(source, target, ambiguous, forged, error),
               "overlapping retention selectors reject"))
    return 1;

  ProgramSearchOptions oneEvaluation;
  oneEvaluation.maxEvaluations = 1;
  auto limited = searchProgramDataReuse(baseline, target, baselineChoice, oneEvaluation);
  if (!require(limited.search.hasBest && checkProgramGraph(limited.graph, error) &&
                   limited.graph.transferBytes == 256 &&
                   near(limited.graph.estimatedMakespanMs, 10.4) &&
                   limited.search.report.getBoolean("finite_domain_optimality_proved") == false,
               "evaluation exhaustion preserves checked baseline without optimality claim"))
    return 1;
  ProgramSearchOptions oneVariable;
  oneVariable.maxVariables = 1;
  auto dimensionLimited = searchProgramDataReuse(baseline, target, baselineChoice, oneVariable);
  if (!require(!dimensionLimited.search.hasBest &&
                   dimensionLimited.search.status == ConstraintSearchStatus::ModelLimit,
               "candidate dimension budget is a model limit, not infeasibility"))
    return 1;
  ProgramRegionSearchOptions stoppedOptions;
  stoppedOptions.stopRequested = [] { return true; };
  auto stopped = searchProgramDataReuse(baseline, target, baselineChoice, {}, stoppedOptions);
  if (!require(!stopped.search.hasBest &&
                   stopped.search.status == ConstraintSearchStatus::Unknown &&
                   stopped.search.report.getString("termination") == "stop-requested",
               "preexisting stop request returns unknown before evaluating candidates"))
    return 1;
  ProgramSearchOptions selectorBudget;
  selectorBudget.maxTupleCells = 1;
  auto selectorLimited = searchProgramDataReuse(selective, target, retainY, selectorBudget);
  const auto limitReason = selectorLimited.search.report.getString("reason");
  if (!require(!selectorLimited.search.hasBest &&
                   selectorLimited.search.status == ConstraintSearchStatus::ModelLimit &&
                   limitReason && limitReason->contains("selector validation budget"),
               "selector validation work is bounded before search, without infeasibility claim"))
    return 1;
  llvm::outs() << "data reuse search: " << checks
               << " checks, source-derived selective Y retention 256->192 bytes, "
                  "SRAM 128 bytes, synthetic serial 10.4->9.3 ms PASS\n";
}
