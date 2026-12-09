// End-to-end task/data integration using executable source effects and complete
// checked graphs. All costs below are explicit synthetic CPU-model parameters.
#include "Taskflow/SourceDataSearch.h"
#include "Taskflow/ProgramDataRetention.h"
#include "Taskflow/GenericAnalysis.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>
using namespace mlir;
using namespace orbit::taskflow;

static std::string sourceText() {
  std::string text = R"mlir(module {
func.func @fanout(%a: memref<16xf32> {orbit.role="input",orbit.name="A"},
                  %b: memref<16xf32> {orbit.role="output",orbit.name="B"},
                  %c: memref<16xf32> {orbit.role="output",orbit.name="C"}) attributes {orbit.noalias} {
  %tmp = memref.alloc() : memref<16xf32>
)mlir";
  auto task = [&](StringRef name, StringRef read, StringRef root,
                  StringRef write, StringRef result, bool doubleValue,
                  bool orderRead) {
    std::string inputs = read.str();
    std::string roots = root.str();
    std::string types = "memref<16xf32>";
    std::string arguments = "%in: memref<16xf32>";
    if (orderRead) {
      inputs += ", %bd"; roots += ", %b"; types += ", memref<16xf32>";
      arguments += ", %order: memref<16xf32>";
    }
    text += "  " + result.str() + " = taskflow.task @" + name.str() +
        " will_reads(" + inputs + " : " + types + ") will_writes(" + write.str() +
        " : memref<16xf32>) [original_read_memrefs(" + roots + " : " + types +
        "), original_write_memrefs(" + write.str() + " : memref<16xf32>)] : (" +
        types + ", memref<16xf32>) -> memref<16xf32> {\n  ^bb0(" + arguments +
        ", %out: memref<16xf32>):\n"
        "    %zero = arith.constant 0 : index\n"
        "    %one = arith.constant 1 : index\n"
        "    %end = arith.constant 16 : index\n"
        "    %i = taskflow.counter from %zero to %end step %one : index\n"
        "    \"taskflow.hyperblock\"(%i) <{operandSegmentSizes = array<i32: 1, 0>}> ({\n"
        "    ^bb0(%x: index):\n"
        "      %v = memref.load %in[%x] : memref<16xf32>\n";
    if (doubleValue)
      text += "      %two = arith.constant 2.0 : f32\n"
              "      %r = arith.mulf %v, %two : f32\n";
    text += std::string("      memref.store ") + (doubleValue ? "%r" : "%v") +
        ", %out[%x] : memref<16xf32>\n"
        "      \"taskflow.hyperblock.yield\"() : () -> ()\n"
        "    }) : (index) -> ()\n"
        "    taskflow.yield done_writes(%out : memref<16xf32>)\n  }\n";
  };
  task("produce", "%a", "%a", "%tmp", "%xd", true, false);
  task("first", "%xd", "%tmp", "%b", "%bd", false, false);
  task("second", "%xd", "%tmp", "%c", "%cd", false, true);
  text += "  memref.dealloc %tmp : memref<16xf32>\n  return\n}}\n";
  return text;
}

struct PlanState {
  StaticConfig target;
  ProgramDataOrganizationChoice organization;
  ProgramGraph reference;
  ProgramDataReuseDomain reuse;
};
static bool rebuild(ModuleOp normalized, PlanState &state, std::string &error) {
  GenericAnalysis analysis;
  if (!analyzeGenericProgram(normalized, analysis, error)) return false;
  state = {};
  auto &target = state.target;
  target.resources = {{"cpu", "compute", "cpu", 1},
                      {"accelerator", "compute", "accel", 1},
                      {"dma", "transfer", "system", 1}};
  target.memories = {{"dram", 4096, {"cpu", "accel"}},
                     {"sram", 192, {"accel"}}};
  StaticTransfer transfer;
  transfer.id = "import"; transfer.source = "dram"; transfer.target = "sram";
  transfer.resource = "dma"; transfer.latencyMs = .1;
  transfer.bandwidthBytesPerMs = 64;
  transfer.provenance = {"synthetic", "CPU integration fixed setup + actual region bytes"};
  target.links = {transfer};
  target.assumptions.initialLocations["A"] = "dram";
  target.assumptions.outputLocations["B"] = "sram";
  target.assumptions.outputLocations["C"] = "sram";
  auto &organization = state.organization;
  organization.partitionExactRegions = true;
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    const auto &body = analysis.tasks[task];
    bool producer = StringRef(body.id).starts_with("produce");
    organization.placements.push_back(
        {task, producer ? "cpu" : "accelerator", producer ? "dram" : "sram", "scalar"});
    int64_t elements = 1;
    for (const auto &loop : body.loops)
      elements *= (loop.upper - loop.lower + loop.step - 1) / loop.step;
    MappingComputeEstimate compute;
    compute.task = task;
    compute.resource = organization.placements.back().resource;
    compute.implementation = "scalar";
    compute.duration = double(elements) * .01;
    compute.model = "synthetic-per-source-element"; compute.modelVersion = "1";
    compute.provenance = "CPU integration 0.01ms per actual source-loop iteration";
    compute.boundary = "compute only, supplied inputs";
    compute.transportScope = MappingComputeTransportScope::ExcludesInterTaskTransfers;
    compute.includedCosts = {"body compute"}; compute.excludedCosts = {"inter-task transfer"};
    compute.supplyConditionsVerified = true;
    organization.computeEstimates.push_back(compute);
  }
  return planProgramDataOrganization(analysis, target, organization, state.reference, error) &&
         checkProgramGraph(state.reference, error) &&
         buildProgramDataReuseDomain(state.reference, target, organization, state.reuse, error);
}

// Independent small interpreter executes the normalized source, including its
// actual loops and indexed loads/stores. There is no task-count cost oracle.
static bool numerical(ModuleOp normalized) {
  auto function = normalized.lookupSymbol<func::FuncOp>("fanout");
  using Buffer = std::shared_ptr<std::vector<float>>;
  llvm::DenseMap<Value, Buffer> memory;
  llvm::DenseMap<Value, double> values;
  for (auto argument : function.getArguments())
    memory[argument] = std::make_shared<std::vector<float>>(16, 0.f);
  for (size_t i = 0; i < 16; ++i) (*memory[function.getArgument(0)])[i] = float(i) - .5f;
  std::function<bool(Block &)> execute = [&](Block &block) {
    for (Operation &operation : block) {
      if (auto allocation = dyn_cast<memref::AllocOp>(operation))
        memory[allocation.getResult()] = std::make_shared<std::vector<float>>(16, 0.f);
      else if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
        if (auto integer = dyn_cast<IntegerAttr>(constant.getValue())) values[constant.getResult()] = integer.getInt();
        else if (auto real = dyn_cast<FloatAttr>(constant.getValue())) values[constant.getResult()] = real.getValueAsDouble();
        else return false;
      } else if (auto loop = dyn_cast<affine::AffineForOp>(operation)) {
        if (!loop.hasConstantLowerBound() || !loop.hasConstantUpperBound()) return false;
        for (int64_t i = loop.getConstantLowerBound(); i < loop.getConstantUpperBound(); i += loop.getStepAsInt()) {
          values[loop.getInductionVar()] = i;
          if (!execute(*loop.getBody())) return false;
        }
      } else if (auto load = dyn_cast<memref::LoadOp>(operation))
        values[load.getResult()] = memory[load.getMemRef()]->at(size_t(values[load.getIndices().front()]));
      else if (auto store = dyn_cast<memref::StoreOp>(operation))
        memory[store.getMemRef()]->at(size_t(values[store.getIndices().front()])) = float(values[store.getValue()]);
      else if (auto multiply = dyn_cast<arith::MulFOp>(operation))
        values[multiply.getResult()] = float(values[multiply.getLhs()] * values[multiply.getRhs()]);
      else if (auto task = dyn_cast<taskflow::TaskflowTaskOp>(operation)) {
        for (auto [argument, input] : llvm::zip(task.getBody().front().getArguments(), task->getOperands()))
          memory[argument] = memory[input];
        if (!execute(task.getBody().front())) return false;
        auto yield = cast<taskflow::TaskflowYieldOp>(task.getBody().front().getTerminator());
        for (auto [result, value] : llvm::zip(task->getResults(), yield->getOperands())) memory[result] = memory[value];
      } else if (auto join = dyn_cast<taskflow::TaskflowJoinOp>(operation))
        memory[join.getJoined()] = memory[join.getBase()];
      else if (!isa<memref::DeallocOp, affine::AffineYieldOp, taskflow::TaskflowYieldOp, func::ReturnOp>(operation))
        return false;
    }
    return true;
  };
  if (!execute(function.getBody().front())) return false;
  for (size_t i = 0; i < 16; ++i)
    for (unsigned output : {1u, 2u})
      if ((*memory[function.getArgument(output)])[i] != 2.f * (float(i) - .5f)) return false;
  return true;
}
static bool exactCoverage(const GenericAnalysis &analysis) {
  std::vector<std::vector<unsigned>> written(analysis.storages.size(), std::vector<unsigned>(16));
  for (const auto &task : analysis.tasks)
    for (const auto &access : task.accesses)
      if (access.write) {
        if (!access.exactRegion || access.region.size() != 1) return false;
        for (int64_t i = access.region[0].lower; i < access.region[0].upper; ++i)
          ++written[access.storage].at(size_t(i));
      }
  for (size_t storage = 0; storage < written.size(); ++storage) {
    unsigned expected = analysis.storages[storage].role == "input" ? 0 : 1;
    if (!llvm::all_of(written[storage], [&](unsigned count) { return count == expected; })) return false;
  }
  return true;
}

int main() {
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect, arith::ArithDialect,
                  func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  auto source = parseSourceString<ModuleOp>(sourceText(), &context);
  if (!source) return 1;
  SourceDataSearchBackend backend;
  backend.base.identity = "actual-counter-fanout-whole-graph";
  backend.base.capabilityIdentity = "row-major-exact-regions-and-selective-retention";
  backend.base.capability = [](ModuleOp, ArrayRef<NeighborhoodShape>, std::string &) { return true; };
  auto current = std::make_unique<PlanState>();
  struct Observation {
    size_t regions, copies, allocations, reuseDimensions;
    int64_t bytes, peakBytes;
    double work;
    bool fits160Bytes;
  };
  std::map<std::string, Observation> seen;
  unsigned priced = 0, checkedNumerical = 0;
  backend.buildDataSpace = [&](ModuleOp, ModuleOp normalized, ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &witness, SourceDataSearchDomain &domain,
      std::string &error) {
    if (!rebuild(normalized, *current, error) || !exactCoverage(current->reference.source) || !numerical(normalized))
      return failure();
    ++checkedNumerical;
    double work = 0;
    for (const auto &estimate : current->organization.computeEstimates) work += estimate.duration;
    const auto &graph = current->reference;
    auto tightTarget = current->target;
    tightTarget.memories.back().capacityBytes = 160;
    ProgramGraph tightGraph;
    std::string tightError;
    bool fits160 = planProgramDataOrganization(graph.source, tightTarget,
        current->organization, tightGraph, tightError);
    if (fits160) {
      if (!checkProgramGraph(tightGraph, error)) return failure();
    } else if (tightError.find("capacity") == std::string::npos) {
      error = "capacity probe failed for another reason: " + tightError;
      return failure();
    }
    seen[witness.sourceFingerprint] = {graph.regions.size(), graph.copies.size(), graph.allocations.size(),
        current->reuse.space.dimensions.size(), graph.transferBytes,
        graph.peakMemoryBytes.at("sram"), work, fits160};
    domain.identity = "actual-reuse-" + current->reuse.sourceGraphIdentity;
    domain.sourceFingerprint = witness.sourceFingerprint;
    domain.normalizedFingerprint = witness.normalizedFingerprint;
    domain.space = current->reuse.space;
    return success();
  };
  backend.evaluatePlan = [&](ModuleOp, ModuleOp normalized, ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &, const SourceDataSearchDomain &domain,
      const std::vector<int64_t> &assignment) {
    ProgramSearchEvaluation evaluation;
    if (domain.identity != "actual-reuse-" + current->reuse.sourceGraphIdentity) {
      evaluation.message = "domain source changed"; return evaluation;
    }
    ProgramGraph graph;
    evaluation = evaluateProgramDataReuseAssignment(current->reuse, current->reference,
        current->target, assignment, current->organization, &graph);
    if (evaluation.feasible && (!checkProgramGraph(graph, evaluation.message) ||
        !exactCoverage(graph.source) || !numerical(normalized))) {
      evaluation.feasible = false; return evaluation;
    }
    if (evaluation.feasible && evaluation.costMs) ++priced;
    return evaluation;
  };
  SourceDataSearchOptions options;
  options.source.actions.shapeDomain = {1, 1};
  options.source.actions.replica = false;
  options.source.maxRounds = 1;
  options.source.maxCandidateExpansions = 24;
  options.source.maxEvaluations = 24;
  options.source.beamWidth = 2;
  options.data.maxEvaluations = 16;
  options.maxEvaluations = 96;
  options.wallSeconds = 60;
  SourceDataSearchResult result;
  std::string error;
  if (failed(searchTaskflowSourceData(*source, "fanout", {}, backend, options, result, error)) ||
      !result.source.bestCostMs || seen.size() < 2 || !priced || !checkedNumerical) {
    llvm::errs() << error; return 2;
  }
  std::set<size_t> regions, copies, allocations, reuseDimensions;
  std::set<int64_t> peaks;
  std::set<bool> tightFeasibility;
  for (const auto &entry : seen) {
    regions.insert(entry.second.regions); copies.insert(entry.second.copies);
    allocations.insert(entry.second.allocations); reuseDimensions.insert(entry.second.reuseDimensions);
    peaks.insert(entry.second.peakBytes); tightFeasibility.insert(entry.second.fits160Bytes);
    if (entry.second.bytes != 128 || std::abs(entry.second.work - .48) > 1e-10) return 3;
  }
  if (regions.size() < 2 || copies.size() < 2 || allocations.size() < 2 ||
      reuseDimensions.size() < 2 || peaks.size() < 2 || tightFeasibility.size() != 2) return 4;
  if (failed(verifySourceDataSearchReplay(*source, "fanout", {}, backend, options, result, error))) {
    llvm::errs() << error; return 5;
  }
  PlanState final;
  if (!rebuild(result.source.bestNormalized.get(), final, error)) { llvm::errs() << error; return 6; }
  ProgramGraph accepted;
  auto finalEvaluation = evaluateProgramDataReuseAssignment(final.reuse, final.reference,
      final.target, result.bestDataAssignment, final.organization, &accepted);
  if (!finalEvaluation.feasible || finalEvaluation.costMs != result.source.bestCostMs ||
      !checkProgramGraph(accepted, error) || !numerical(result.source.bestNormalized.get()) ||
      !exactCoverage(accepted.source)) { llvm::errs() << error; return 7; }
  // A one-evaluation campaign must retain the authentic original all-zero plan.
  options.maxEvaluations = 1;
  SourceDataSearchResult baseline;
  if (failed(searchTaskflowSourceData(*source, "fanout", {}, backend, options, baseline, error)) ||
      !baseline.source.bestCostMs || !baseline.source.bestActions.empty() ||
      !llvm::all_of(baseline.bestDataAssignment, [](int64_t choice) { return choice == 0; }) ||
      failed(verifySourceDataSearchReplay(*source, "fanout", {}, backend, options, baseline, error))) return 8;
  llvm::outs() << "actual counter tiling rebuilds regions, copies, allocations and retention domains; "
                  "actual lifetimes change 160B capacity feasibility; per-element compute + actual DMA setup/bytes, "
                  "complete replay/numerics/graph checks PASS\n";
  return 0;
}
