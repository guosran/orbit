// Composable source-bound residency decisions; synthetic complete-graph costs.
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/ProgramDataRetention.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
using namespace mlir;
using namespace orbit::taskflow;
static const char *source = R"mlir(
module {
 func.func @fanout(%a: memref<16xf32> {orbit.role="input",orbit.name="A"},
                   %b: memref<16xf32> {orbit.role="output",orbit.name="B"},
                   %c: memref<16xf32> {orbit.role="output",orbit.name="C"}) attributes {orbit.noalias} {
  %x = memref.alloc() : memref<16xf32>
  %xd = taskflow.task @produce will_reads(%a : memref<16xf32>) will_writes(%x : memref<16xf32>) [original_read_memrefs(%a : memref<16xf32>), original_write_memrefs(%x : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
  ^bb0(%in: memref<16xf32>,%out: memref<16xf32>):
   affine.for %i=0 to 16 {
    %v=affine.load %in[%i] : memref<16xf32>
    %two=arith.constant 2.0 : f32
    %r=arith.mulf %v,%two : f32
    affine.store %r,%out[%i] : memref<16xf32>
   }
   taskflow.yield done_writes(%out : memref<16xf32>)
  }
  %bd = taskflow.task @first will_reads(%xd : memref<16xf32>) will_writes(%b : memref<16xf32>) [original_read_memrefs(%xd : memref<16xf32>), original_write_memrefs(%b : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
  ^bb0(%in: memref<16xf32>,%out: memref<16xf32>):
   affine.for %i=0 to 16 {
    %v=affine.load %in[%i] : memref<16xf32>
    affine.store %v,%out[%i] : memref<16xf32>
   }
   taskflow.yield done_writes(%out : memref<16xf32>)
  }
  %cd = taskflow.task @second will_reads(%xd,%bd : memref<16xf32>,memref<16xf32>) will_writes(%c : memref<16xf32>) [original_read_memrefs(%xd,%bd : memref<16xf32>,memref<16xf32>), original_write_memrefs(%c : memref<16xf32>)] : (memref<16xf32>,memref<16xf32>,memref<16xf32>) -> memref<16xf32> {
  ^bb0(%in: memref<16xf32>,%orderOnly: memref<16xf32>,%out: memref<16xf32>):
   affine.for %i=0 to 16 {
    %v=affine.load %in[%i] : memref<16xf32>
    affine.store %v,%out[%i] : memref<16xf32>
   }
   taskflow.yield done_writes(%out : memref<16xf32>)
  }
  memref.dealloc %x : memref<16xf32>
  return
 }
})mlir";
int main() {
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(source, &context);
  GenericAnalysis analysis;
  std::string error;
  if (!module || !analyzeGenericProgram(*module, analysis, error)) return 1;
  StaticConfig target;
  target.resources = {{"cpu", "compute", "cpu", 1},
                      {"accelerator", "compute", "accel", 1},
                      {"dma", "transfer", "system", 1}};
  target.memories = {{"dram", 4096, {"cpu", "accel"}},
                     {"sram", 192, {"accel"}}};
  StaticTransfer link;
  link.id = "import";
  link.source = "dram";
  link.target = "sram";
  link.resource = "dma";
  link.latencyMs = .1;
  link.bandwidthBytesPerMs = 64;
  link.provenance = {"synthetic", "explicit regression parameters, not hardware"};
  target.links = {link};
  link.id = "fast-import";
  link.bandwidthBytesPerMs = 256;
  target.links.push_back(link);
  target.assumptions.initialLocations["A"] = "dram";
  target.assumptions.outputLocations["B"] = "sram";
  target.assumptions.outputLocations["C"] = "sram";
  ProgramDataOrganizationChoice baseline;
  baseline.placements = {{0, "cpu", "dram", "scalar"},
                         {1, "accelerator", "sram", "scalar"},
                         {2, "accelerator", "sram", "scalar"}};
  for (size_t t = 0; t < 3; ++t) {
    MappingComputeEstimate estimate;
    estimate.task = t;
    estimate.resource = baseline.placements[t].resource;
    estimate.implementation = "scalar";
    estimate.duration = 1;
    estimate.model = "synthetic";
    estimate.modelVersion = "1";
    estimate.provenance = "CPU regression explicit duration";
    estimate.boundary = "compute only, supplied inputs";
    estimate.transportScope = MappingComputeTransportScope::ExcludesInterTaskTransfers;
    estimate.includedCosts = {"body compute"};
    estimate.excludedCosts = {"inter-task transfer"};
    estimate.supplyConditionsVerified = true;
    baseline.computeEstimates.push_back(estimate);
  }
  ProgramGraph reference;
  if (!planProgramDataOrganization(analysis, target, baseline, reference, error)) {
    llvm::errs() << error; return 2;
  }
  ProgramDataReuseDomain domain;
  if (!buildProgramDataReuseDomain(reference, target, baseline, domain, error) ||
      domain.decisions.size() != 1 || domain.space.dimensions.size() != 1 ||
      domain.space.dimensions.front().choices.size() != 2) {
    llvm::errs() << error; return 3;
  }
  const size_t storage = domain.decisions.front().storage;
  // A complete joint space has independent route choices, not a preselected
  // retention winner. Both choices are rebuilt together for every assignment.
  auto joint = domain.space;
  ProgramSearchDimension route;
  route.id = "first-import-route";
  route.scope = reference.bodyFingerprint;
  route.choices.push_back({"default", nullptr});
  route.choices.push_back({"fast-first-import", nullptr});
  route.choices.push_back({"fast-fresh-buffer-layout", nullptr});
  joint.dimensions.push_back(std::move(route));
  double costs[2][2] = {};
  double fastFreshCost = 0;
  unsigned evaluated = 0, rejectedInteractions = 0;
  auto evaluate = [&](const std::vector<int64_t> &assignment) {
    auto composed = baseline;
    if (assignment[1])
      composed.transferChoices.push_back(
          {storage, 1, "sram", "dram", {"fast-import"}});
    if (assignment[1] == 2) {
      composed.transferChoices.push_back(
          {storage, 2, "sram", "dram", {"fast-import"}});
      // Stand in for another checked data provider: its fresh-buffer layout
      // has a faster explicit synthetic compute model, but requires an import
      // for each consumer. Retaining the first import conflicts with that
      // requirement and is independently rejected by the planner below.
      for (size_t task : {size_t(1), size_t(2)}) {
        composed.computeEstimates[task].duration = .1;
        composed.computeEstimates[task].modelVersion = "fresh-buffer-test";
      }
    }
    const SmallVector<int64_t> reuse{assignment[0]};
    ProgramGraph graph;
    auto evaluation = evaluateProgramDataReuseAssignment(
        domain, reference, target, reuse, composed, &graph);
    ++evaluated;
    if (assignment[0] == 1 && assignment[1] == 2) {
      if (!evaluation.feasible && evaluation.feasibilityKnown &&
          evaluation.message.find("duplicate a retained target copy") != std::string::npos)
        ++rejectedInteractions;
      return evaluation;
    }
    if (!evaluation.feasible || !evaluation.costMs ||
        !checkProgramGraph(graph, error)) {
      llvm::errs() << "joint assignment: " << evaluation.message;
      evaluation.feasible = false;
      return evaluation;
    }
    if (assignment[1] < 2) costs[assignment[0]][assignment[1]] = *evaluation.costMs;
    else fastFreshCost = *evaluation.costMs;
    if (graph.transferBytes != (assignment[0] ? 64 : 128)) {
      evaluation.feasible = false;
      evaluation.message = "joint assignment did not preserve source byte accounting";
    }
    return evaluation;
  };
  // Exercise the helpers for every combination as well as through the public
  // composable search adapter (bounded region search need not exhaust a space).
  for (int64_t reuse = 0; reuse < 2; ++reuse)
    for (int64_t routeChoice = 0; routeChoice < 3; ++routeChoice)
      evaluate({reuse, routeChoice});
  if (evaluated != 6 || rejectedInteractions != 1 ||
      !(costs[1][0] < costs[0][0] && costs[1][1] < costs[1][0] &&
        costs[1][1] < costs[0][1] && fastFreshCost < costs[1][1])) return 4;
  ProgramSearchOptions searchOptions;
  ProgramRegionSearchOptions regionOptions;
  regionOptions.maxRounds = 8;
  auto search = searchProgramSpaceRegions(joint, evaluate, searchOptions, regionOptions);
  if (!search.hasBest || search.bestAssignment != std::vector<int64_t>({0, 2}) ||
      !search.bestEvaluation.costMs ||
      *search.bestEvaluation.costMs != fastFreshCost) return 5;
  // Applying retention preserves another decision, and malformed assignments
  // leave the original complete organization untouched.
  auto composed = baseline;
  composed.transferChoices.push_back({storage, 1, "sram", "dram", {"fast-import"}});
  const SmallVector<int64_t> retained{1}, invalid{2};
  auto applied = composed;
  if (!applyProgramDataReuseAssignment(domain, reference, target, retained, applied, error) ||
      applied.transferChoices.size() != 1 || applied.retentionChoices.empty()) return 6;
  auto unchanged = composed;
  if (applyProgramDataReuseAssignment(domain, reference, target, invalid, unchanged, error) ||
      !unchanged.retentionChoices.empty() || unchanged.transferChoices.size() != 1) return 7;
  auto unknown = baseline;
  unknown.computeEstimates.clear();
  auto unknownEvaluation = evaluateProgramDataReuseAssignment(
      domain, reference, target, retained, unknown);
  if (!unknownEvaluation.feasible || unknownEvaluation.costMs) return 8;
  // A changed target and a changed placement need a newly rebuilt domain.
  auto changedTarget = target;
  changedTarget.memories.back().capacityBytes += 64;
  if (evaluateProgramDataReuseAssignment(domain, reference, changedTarget,
          retained, baseline).feasible) return 9;
  auto changedPlacement = baseline;
  changedPlacement.placements.back().memory = "dram";
  if (applyProgramDataReuseAssignment(domain, reference, target,
          retained, changedPlacement, error)) return 10;
  // Actual source IR mutation must invalidate even an unchanged stale graph
  // object; its cached source fingerprint is not a freshness certificate.
  module->walk([&](arith::ConstantOp constant) {
    if (auto value = dyn_cast<FloatAttr>(constant.getValue()))
      constant.setValueAttr(FloatAttr::get(value.getType(), 3.0));
  });
  auto stale = baseline;
  if (applyProgramDataReuseAssignment(domain, reference, target,
          retained, stale, error)) return 11;
  GenericAnalysis changedAnalysis;
  ProgramGraph changedGraph;
  if (!analyzeGenericProgram(*module, changedAnalysis, error) ||
      !planProgramDataOrganization(changedAnalysis, target, baseline, changedGraph, error)) return 12;
  stale = baseline;
  if (applyProgramDataReuseAssignment(domain, changedGraph, target,
          retained, stale, error)) return 13;
  ProgramDataReuseDomain refreshed;
  if (!buildProgramDataReuseDomain(changedGraph, target, baseline, refreshed, error) ||
      refreshed.sourceGraphIdentity == domain.sourceGraphIdentity) return 14;
  llvm::outs() << "composable retention/route choices, full graph checks, unknown timing and stale source rejection PASS\n";
  return 0;
}
