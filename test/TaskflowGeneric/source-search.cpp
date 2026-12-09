// Synthetic evaluator tests the search contract, not hardware speedup.
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/SourceSearch.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskflowFission.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!parent)
    return 3;
  unsigned calls = 0;
  SourceSearchBackend backend;
  backend.identity = "synthetic-contract-v1";
  backend.capabilityIdentity = "source-normalization-unit-shape-v1";
  backend.capability = [](ModuleOp, ArrayRef<NeighborhoodShape> shapes,
                          std::string &reason) {
    for (const auto &shape : shapes)
      if (shape.rows != 1 || shape.cols != 1) {
        reason = "synthetic evaluator implements unit resource shape only";
        return false;
      }
    return true;
  };
  backend.evaluate = [&](ModuleOp source, ModuleOp physical,
                         ArrayRef<NeighborhoodShape> shapes,
                         const TaskflowSourceNormalizationWitness &witness) {
    ++calls;
    ProgramSearchEvaluation result;
    std::string error;
    GenericAnalysis analysis;
    if (failed(verifyTaskflowSourceNormalization(source, physical, witness,
                                                 error)) ||
        !analyzeGenericProgram(physical, analysis, error)) {
      result.feasibilityKnown = false;
      result.message = error;
      return result;
    }
    int64_t largest = 0;
    for (const auto &task : analysis.tasks)
      largest = std::max(largest,
                         task.loops.front().upper - task.loops.front().lower);
    result.feasible = true;
    result.costMs = largest + analysis.tasks.size() * 0.2;
    result.result = llvm::json::Object{{"synthetic_contract_only", true},
                                       {"physical_speedup_claim", false}};
    return result;
  };
  SourceSearchOptions options;
  options.maxRounds = 2;
  options.beamWidth = 2;
  options.actions.shapeDomain = {2, 2};
  options.actions.maxFissionActionsPerTask = 4;
  // This historical broad-vocabulary contract intentionally opts into the
  // legacy DFG actions; the public default is replica and dimension tiling.
  options.actions.fission = options.actions.fusion = true;
  SourceSearchResult result;
  std::string error;
  const std::vector<NeighborhoodShape> invalidShapes{{"unknown", 1, 1}};
  const std::vector<NeighborhoodShape> initialShapes{{"Pointwise", 1, 1}};
  if (succeeded(searchTaskflowSource(*parent, "pointwise", invalidShapes,
                                     backend, options, result, error)) ||
      calls)
    return 9;
  if (failed(searchTaskflowSource(*parent, "pointwise", {}, backend, options,
                                  result, error)) ||
      !result.bestCostMs || *result.bestCostMs >= 15.2 ||
      result.bestActions.empty() || !calls ||
      !result.report.getInteger("unknown").value_or(0) ||
      result.report.getBoolean("global_optimality_claim").value_or(true)) {
    llvm::errs() << error;
    return 4;
  }
  auto record = serializeSourceSearchReplay(
      "pointwise", backend.identity, backend.capabilityIdentity,
      result.bestActions, result.bestShapes);
  std::string function, identity, capability;
  std::vector<NeighborhoodAction> history;
  std::vector<NeighborhoodShape> shapes;
  if (failed(parseSourceSearchReplay(record, function, identity, capability,
                                     history, shapes, error)) ||
      identity != backend.identity ||
      capability != backend.capabilityIdentity ||
      failed(verifySourceActionReplay(*parent, *result.bestSource, function,
                                      history, initialShapes, shapes,
                                      options.actions.shapeDomain, error)))
    return 5;

  // A limited evaluation quota must sample both target families and both
  // actual source task scopes before taking a second option for one scope.
  auto fairSource = parent->clone();
  if (failed(materializeTaskflowFission(fairSource, "pointwise", "Pointwise",
                                        {0, 1}, error)))
    return 10;
  // Bind the baseline's unit choices in canonical IR. An otherwise-unbound
  // source acquiring its first explicit placement is a genuine source change
  // and must not consume this test's four backend-probe observations.
  std::vector<MappingTaskPlacement> fairPlacements;
  fairSource.walk([&](taskflow::TaskflowTaskOp) {
    fairPlacements.push_back(
        {static_cast<unsigned>(fairPlacements.size()), "", "", "", 1, {1, 1}});
  });
  if (!setTaskPlacementChoices(fairSource, "pointwise", fairPlacements, error))
    return 18;
  auto fairBackend = backend;
  fairBackend.materialize = [](ModuleOp trial, StringRef,
                               const NeighborhoodPrimitive &primitive,
                               std::string &) {
    trial->setAttr("orbit.synthetic_probe",
                   StringAttr::get(trial.getContext(), primitive.mode));
    return success();
  };
  fairBackend.enumerate =
      [](ModuleOp trial, StringRef, const SourceActionOptions &,
         std::vector<NeighborhoodAction> &actions, std::string &) {
        std::vector<std::string> tasks;
        trial.walk([&](taskflow::TaskflowTaskOp task) {
          tasks.push_back(task.getTaskName().str());
        });
        for (const auto &family : {"native-mapping", "native-task-tile"})
          for (const auto &task : tasks)
            for (unsigned option = 0; option < 8; ++option) {
              NeighborhoodPrimitive primitive;
              primitive.kind = "synthetic-probe";
              primitive.firstTask = task;
              primitive.mode = std::string(family) + ":" + task + ":" +
                               std::to_string(option);
              actions.push_back({family, primitive.mode, {primitive}});
            }
        return success();
      };
  auto fairOptions = options;
  fairOptions.maxRounds = 1;
  fairOptions.maxEvaluations = 5;
  fairOptions.actions.shapeDomain = {1, 1};
  fairOptions.actions.fission = fairOptions.actions.fusion = false;
  fairOptions.actions.tiling = fairOptions.actions.replica = false;
  SourceSearchResult fairResult;
  if (failed(searchTaskflowSource(fairSource, "pointwise", {}, fairBackend,
                                  fairOptions, fairResult, error)))
    return 11;
  std::set<std::string> sampled;
  for (const auto &observation : *fairResult.report.getArray("observations")) {
    auto *row = observation.getAsObject();
    auto action = row->getString("action");
    if (action && *action != "baseline")
      sampled.insert(action->str());
  }
  for (const auto &family : {"native-mapping", "native-task-tile"})
    for (const auto &task : {"Pointwise.split.0", "Pointwise.split.1"})
      if (!sampled.count(std::string(family) + ":" + task + ":0")) {
        llvm::errs() << "missing fairness probe: " << family << ":" << task
                     << ":0\n"
                     << llvm::json::Value(std::move(fairResult.report)) << '\n';
        return 12;
      }
  // Unit shape actions are semantic identities on this explicit placement.
  // They must not inject a second mapping menu ahead of the atomic rotation.
  if (fairResult.report.getInteger("compound_generated").value_or(-1) != 0)
    return 19;
  auto *timings = fairResult.report.getObject("phase_ms");
  if (!timings || timings->size() != 6 ||
      timings->getNumber("evaluation").value_or(-1) < 0)
    return 13;
  fairSource.erase();

  // Resume a compound action by replaying its actual ordered primitives. An
  // evaluation quota of two evaluates only baseline and this authenticated
  // seed.
  NeighborhoodAction compound;
  compound.family = "compound";
  compound.label = "tile-two-axes";
  compound.primitives = {{"tile", "Pointwise", "", "", 0, 3, {}},
                         {"tile", "Pointwise.tile.0.0", "", "", 1, 5, {}}};
  options.seedActions = {compound};
  options.maxEvaluations = 2;
  if (failed(searchTaskflowSource(*parent, "pointwise", {}, backend, options,
                                  result, error)) ||
      !result.bestCostMs || result.bestActions.size() != 1 ||
      result.bestActions.front().primitives.size() != 2 ||
      result.report.getString("termination") != "evaluation-budget")
    return 6;

  // Unknown/timeout-like observations and absent prices never enter the beam.
  options.seedActions.clear();
  options.maxEvaluations = 2;
  backend.evaluate = [](ModuleOp source, ModuleOp, ArrayRef<NeighborhoodShape>,
                        const TaskflowSourceNormalizationWitness &) {
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    unsigned tasks = 0;
    source.walk([&](taskflow::TaskflowTaskOp) { ++tasks; });
    if (tasks > 1)
      evaluation.costMs = 10.0;
    return evaluation;
  };
  if (failed(searchTaskflowSource(*parent, "pointwise", {}, backend, options,
                                  result, error)) ||
      !result.bestCostMs || result.bestActions.empty())
    return 14; // Unpriced original did not block supported, priced neighbors.
  backend.evaluate = [](ModuleOp, ModuleOp, ArrayRef<NeighborhoodShape>,
                        const TaskflowSourceNormalizationWitness &) {
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    evaluation.feasibilityKnown = false;
    evaluation.costMs = 0.0; // An unknown zero may never become the winner.
    evaluation.message = "synthetic timeout; no infeasibility proof";
    return evaluation;
  };
  if (failed(searchTaskflowSource(*parent, "pointwise", {}, backend, options,
                                  result, error)) ||
      result.bestCostMs ||
      result.report.getInteger("backend_rejected").value_or(-1) != 0)
    return 7;
  backend.evaluate = [](ModuleOp, ModuleOp physical,
                        ArrayRef<NeighborhoodShape>,
                        const TaskflowSourceNormalizationWitness &) {
    physical->setAttr("orbit.illegal_mutation",
                      UnitAttr::get(physical.getContext()));
    return ProgramSearchEvaluation{};
  };
  if (succeeded(searchTaskflowSource(*parent, "pointwise", {}, backend, options,
                                     result, error)) ||
      error.find("mutated") == std::string::npos)
    return 8;
  auto ndSource = parent->clone();
  const std::vector<MappingTaskPlacement> ndPlacement{
      {0, "", "", "", 1, {2, 3, 4}}};
  if (!setTaskPlacementChoices(ndSource, "pointwise", ndPlacement, error))
    return 16;
  SourceSearchOptions ndOptions;
  ndOptions.maxRounds = 1;
  ndOptions.maxEvaluations = 1;
  ndOptions.actions.shapeDomain = {0, 0, {4, 4, 4}};
  backend.capability = [](ModuleOp, ArrayRef<NeighborhoodShape> shapes,
                          std::string &) {
    return shapes.size() == 1 &&
           shapes.front().axes == std::vector<int64_t>({2, 3, 4});
  };
  backend.evaluate = [](ModuleOp, ModuleOp, ArrayRef<NeighborhoodShape>,
                        const TaskflowSourceNormalizationWitness &) {
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    evaluation.costMs = 1.0; // Synthetic contract only.
    return evaluation;
  };
  if (failed(searchTaskflowSource(ndSource, "pointwise", {}, backend, ndOptions,
                                  result, error)) ||
      !result.bestCostMs ||
      result.bestShapes.front().axes != std::vector<int64_t>({2, 3, 4}))
    return 17;
  ndSource.erase();
  llvm::outs() << "public beam search, synthetic pricing, replay and unknown "
                  "checks passed\n";
  return 0;
}
