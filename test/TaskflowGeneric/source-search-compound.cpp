// Synthetic whole-graph contract checks; no physical speedup claim.
#include "Taskflow/SourceSearch.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static unsigned taskCount(ModuleOp module) {
  unsigned count = 0;
  module.walk([&](taskflow::TaskflowTaskOp) { ++count; });
  return count;
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto source = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!source)
    return 3;
  SourceSearchBackend backend;
  backend.identity = "compound-whole-source-contract-v1";
  backend.capabilityIdentity = "synthetic-data-bound-to-task-count-v1";
  backend.materialize = [](ModuleOp trial, StringRef,
                           const NeighborhoodPrimitive &primitive,
                           std::string &error) {
    if (primitive.kind != "synthetic-data" ||
        primitive.mode != std::to_string(taskCount(trial))) {
      error = "data choice was not regenerated on the changed source graph";
      return failure();
    }
    trial->setAttr("orbit.synthetic_data_tasks",
                   IntegerAttr::get(IntegerType::get(trial.getContext(), 64),
                                    taskCount(trial)));
    return success();
  };
  backend.enumerate = [](ModuleOp trial, StringRef,
                         const SourceActionOptions &,
                         std::vector<NeighborhoodAction> &actions,
                         std::string &) {
    if (taskCount(trial) > 1) {
      NeighborhoodPrimitive primitive;
      primitive.kind = "synthetic-data";
      primitive.mode = std::to_string(taskCount(trial));
      actions.push_back({"native-mapping", "data-for-" + primitive.mode,
                         {primitive}});
    }
    return success();
  };
  backend.capability = [](ModuleOp trial, ArrayRef<NeighborhoodShape>,
                          std::string &error) {
    auto bound = trial->getAttrOfType<IntegerAttr>("orbit.synthetic_data_tasks");
    if (taskCount(trial) > 1 &&
        (!bound || bound.getInt() != taskCount(trial))) {
      error = "standalone task rewrite needs a new data policy";
      return false;
    }
    return true;
  };
  backend.evaluate = [](ModuleOp trial, ModuleOp,
                         ArrayRef<NeighborhoodShape>,
                         const TaskflowSourceNormalizationWitness &) {
    ProgramSearchEvaluation evaluation;
    evaluation.feasible = true;
    evaluation.costMs = taskCount(trial) > 1 ? 1.0 : 100.0;
    return evaluation;
  };
  SourceSearchOptions options;
  options.actions.shapeDomain = {1, 1};
  options.actions.replica = false;
  options.maxRounds = 1;
  options.beamWidth = 1;
  options.maxDataChoicesPerTaskAction = 1;
  SourceSearchResult result;
  std::string error;
  if (options.actions.fusion || options.actions.fission ||
      failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) ||
      result.bestCostMs != 1.0 || result.bestActions.size() != 2 ||
      !result.report.getInteger("compound_evaluations").value_or(0) ||
      result.report.getString("task_action_scope") != "replica-and-tiling") {
    llvm::errs() << "compound bridge failed: " << error << '\n';
    return 4;
  }
  if (failed(verifySourceActionReplay(
          *source, *result.bestSource, "pointwise", result.bestActions,
          {{"Pointwise", 1, 1}}, result.bestShapes,
          options.actions.shapeDomain, error, backend.materialize))) {
    llvm::errs() << error;
    return 5;
  }
  // Baseline stays an expansion root after the cheaper graph fills a width-one
  // beam, so later factor prefixes remain reachable from the original source.
  options.maxRounds = 3;
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) ||
      result.report.getInteger("baseline_expansions") != 3 ||
      result.bestCostMs != 1.0)
    return 6;
  options.maxEvaluations = 1;
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) ||
      result.bestCostMs != 100.0 || !result.bestActions.empty() ||
      result.report.getString("termination") != "evaluation-budget")
    return 7;
  // Capability-only unsupported states consume no evaluation quota. A separate
  // expansion quota still bounds an otherwise open-ended campaign.
  options.maxRounds = options.maxEvaluations = 0;
  options.maxCandidateExpansions = 6;
  backend.capability = [](ModuleOp, ArrayRef<NeighborhoodShape>, std::string &) {
    return false;
  };
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) ||
      result.bestCostMs || result.report.getInteger("generated") != 6 ||
      result.report.getInteger("evaluations") != 0 ||
      result.report.getString("termination") != "expansion-budget" ||
      result.report.getBoolean("global_optimality_claim").value_or(true))
    return 8;
  // Cancellation observed during a synchronous capability callback must stop
  // before normalization/evaluation, including on the initial baseline.
  bool cancelled = false;
  unsigned calls = 0;
  options.maxRounds = 1;
  options.maxCandidateExpansions = 64;
  options.stopRequested = [&] { return cancelled; };
  auto pricedEvaluator = backend.evaluate;
  backend.evaluate = [&](ModuleOp trial, ModuleOp normalized,
                         ArrayRef<NeighborhoodShape> shapes,
                         const TaskflowSourceNormalizationWitness &witness) {
    ++calls;
    return pricedEvaluator(trial, normalized, shapes, witness);
  };
  backend.capability = [&](ModuleOp, ArrayRef<NeighborhoodShape>, std::string &) {
    cancelled = true;
    return true;
  };
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) || calls ||
      result.report.getString("termination") != "requested-stop")
    return 9;
  // Likewise, a stop raised while regenerating data choices cannot start an
  // evaluator on either the standalone task candidate or its paired policies.
  cancelled = false;
  backend.capability = [](ModuleOp, ArrayRef<NeighborhoodShape>, std::string &) {
    return true;
  };
  auto dataEnumerator = backend.enumerate;
  unsigned callsWhenStopped = 0;
  backend.enumerate = [&](ModuleOp trial, StringRef function,
                          const SourceActionOptions &actionOptions,
                          std::vector<NeighborhoodAction> &actions,
                          std::string &reason) {
    auto status = dataEnumerator(trial, function, actionOptions, actions, reason);
    if (taskCount(trial) > 1) {
      cancelled = true;
      callsWhenStopped = calls;
    }
    return status;
  };
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) ||
      !cancelled || !callsWhenStopped || calls != callsWhenStopped ||
      result.bestCostMs != 100.0 ||
      result.report.getString("termination") != "requested-stop")
    return 10;
  // A wall deadline which has already expired during input preparation cannot
  // launch even the initial evaluator. In-flight callbacks remain synchronous.
  cancelled = false;
  calls = 0;
  options.wallSeconds = 1e-12;
  if (failed(searchTaskflowSource(*source, "pointwise", {}, backend, options,
                                  result, error)) || calls ||
      result.report.getString("termination") != "wall-budget")
    return 11;
  llvm::outs() << "compound task/data bridge, pinned baseline, bounded unknown "
                  "cancellation/deadline and scoped-default checks passed\n";
  return 0;
}
