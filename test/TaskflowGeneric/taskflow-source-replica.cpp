// Independent source partition proof, not evidence of physical concurrency.
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry
      .insert<taskflow::TaskflowDialect, affine::AffineDialect,
              arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();
  MLIRContext context(registry);
  auto source = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!source)
    return 3;
  std::string error;
  for (int64_t count : {3, 5, 6, 9}) {
    auto candidate = source->clone();
    TaskflowReplicaAction action{"pointwise", "Pointwise", 0, count};
    if (failed(materializeTaskflowReplicas(candidate, action, error)) ||
        !hasTaskflowReplicaGroups(candidate) ||
        failed(
            verifyTaskflowReplicaReplay(*source, candidate, {action}, error))) {
      llvm::errs() << error;
      return 4;
    }
    std::set<int64_t> instances;
    bool valid = true;
    candidate.walk([&](taskflow::TaskflowTaskOp task) {
      auto group = task->getAttrOfType<StringAttr>("orbit.replica.group");
      auto ordinal = task->getAttrOfType<IntegerAttr>("orbit.replica.instance");
      auto declared = task->getAttrOfType<IntegerAttr>("orbit.replica.count");
      valid &= group && group.getValue() == "pointwise/Pointwise" && ordinal &&
               declared && declared.getInt() == count &&
               instances.insert(ordinal.getInt()).second &&
               task->hasAttr("orbit.replica.requires_independent_resources");
    });
    if (!valid || instances.size() != static_cast<size_t>(count))
      return 5;
    OwningOpRef<ModuleOp> physical;
    TaskflowSourceNormalizationWitness witness;
    GenericAnalysis analysis;
    if (failed(normalizeTaskflowSource(candidate, physical, witness, error)) ||
        !hasTaskflowReplicaGroups(*physical) ||
        !analyzeGenericProgram(*physical, analysis, error)) {
      llvm::errs() << error;
      return 6;
    }
    int64_t iterations = 0;
    for (const auto &task : analysis.tasks) {
      int64_t work = 1;
      for (const auto &loop : task.loops)
        work *= loop.upper - loop.lower;
      iterations += work;
    }
    if (iterations != 150)
      return 7;
    bool changed = false;
    candidate.walk([&](taskflow::TaskflowTaskOp task) {
      if (!changed) {
        task->setAttr("orbit.replica.count",
                      IntegerAttr::get(IntegerType::get(&context, 64), 99));
        changed = true;
      }
    });
    if (succeeded(
            verifyTaskflowReplicaReplay(*source, candidate, {action}, error)))
      return 8;
    candidate.erase();
  }
  // An independent partition within an instance creates child ownership
  // domains. It never overwrites the original outer group/count/instance.
  OwningOpRef<ModuleOp> nested = source->clone();
  const std::vector<TaskflowReplicaAction> nestedActions{
      {"pointwise", "Pointwise", 0, 3},
      {"pointwise", "Pointwise.replica.0.0", 1, 2}};
  for (const auto &action : nestedActions)
    if (failed(materializeTaskflowReplicas(*nested, action, error)))
      return 15;
  if (failed(
          verifyTaskflowReplicaReplay(*source, *nested, nestedActions, error)))
    return 16;
  unsigned inner = 0, outer = 0;
  bool hierarchy = true;
  nested->walk([&](taskflow::TaskflowTaskOp task) {
    std::vector<TaskflowReplicaLevel> levels;
    hierarchy &= succeeded(readTaskflowReplicaHierarchy(task, levels, error)) &&
                 !levels.empty();
    if (levels.empty())
      return;
    hierarchy &= levels.front().owner == "pointwise/Pointwise" &&
                 levels.front().count == 3;
    if (levels.size() == 2) {
      ++inner;
      hierarchy &= levels.front().instance == 0 && levels.back().count == 2 &&
                   levels.back().owner == "pointwise/Pointwise.replica.0.0";
    } else
      ++outer;
  });
  if (!hierarchy || inner != 2 || outer != 2)
    return 17;
  // Checking the parent alone must authenticate its nested child's actual
  // leaves. Region attrs are not a certificate of the claimed child cover.
  auto forgedCoverage = nested->clone();
  taskflow::TaskflowJoinOp outerJoin, innerJoin;
  forgedCoverage.walk([&](taskflow::TaskflowJoinOp join) {
    for (Value state : join.getTileStates())
      if (auto inner = state.getDefiningOp<taskflow::TaskflowJoinOp>()) {
        outerJoin = join;
        innerJoin = inner;
      }
  });
  if (!outerJoin || !innerJoin || failed(outerJoin.verify()))
    return 21;
  auto childUpper = SmallVector<int64_t>(innerJoin.getRegionUpper());
  --childUpper[innerJoin.getAxis()];
  innerJoin->setAttr("region_upper",
                     DenseI64ArrayAttr::get(&context, childUpper));
  if (succeeded(outerJoin.verify()))
    return 22;
  forgedCoverage.erase();
  auto beforeSplit = nested->clone();
  const std::vector<TaskflowFissionAction> nestedCut{
      {"pointwise", "Pointwise.replica.0.0.replica.1.0", {0}}};
  if (failed(materializeTaskflowFission(*nested, "pointwise",
                                        nestedCut.front().task, {0}, error)) ||
      failed(
          verifyTaskflowFissionReplay(beforeSplit, *nested, nestedCut, error)))
    return 18;
  OwningOpRef<ModuleOp> nestedPhysical;
  TaskflowSourceNormalizationWitness nestedWitness;
  if (failed(normalizeTaskflowSource(*nested, nestedPhysical, nestedWitness,
                                     error)))
    return 19;
  bool changedHierarchy = false;
  nested->walk([&](taskflow::TaskflowTaskOp task) {
    if (!changedHierarchy && task->hasAttr("orbit.replica.path")) {
      task->setAttr("orbit.replica.path",
                    DenseI64ArrayAttr::get(&context, {1, 0}));
      changedHierarchy = true;
      hierarchy = failed(validateTaskflowReplicaContract(task, error));
    }
  });
  if (!changedHierarchy || !hierarchy ||
      succeeded(
          verifyTaskflowFissionReplay(beforeSplit, *nested, nestedCut, error)))
    return 20;
  beforeSplit.erase();
  // Exact same-coordinate in-place RMW has no cross-iteration dependency.
  // Bind both execution/provenance operands to one actual function argument;
  // no second host allocation or speculative no-alias witness is introduced.
  OwningOpRef<ModuleOp> inplace = source->clone();
  auto function = inplace->lookupSymbol<func::FuncOp>("pointwise");
  function.getArgument(1).replaceAllUsesWith(function.getArgument(0));
  OwningOpRef<ModuleOp> inplaceParent = inplace->clone();
  const std::vector<TaskflowReplicaAction> inplaceActions{
      {"pointwise", "Pointwise", 0, 3}};
  if (failed(materializeTaskflowReplicas(*inplace, inplaceActions.front(),
                                         error)) ||
      failed(verifyTaskflowReplicaReplay(*inplaceParent, *inplace,
                                         inplaceActions, error)))
    return 11;
  OwningOpRef<ModuleOp> inplacePhysical;
  TaskflowSourceNormalizationWitness inplaceWitness;
  if (failed(normalizeTaskflowSource(*inplace, inplacePhysical, inplaceWitness,
                                     error)))
    return 12;
  auto shifted = inplaceParent->clone();
  shifted.walk([&](memref::LoadOp load) {
    load.getIndicesMutable().slice(0, 1).assign(load.getIndices()[1]);
  });
  if (succeeded(
          materializeTaskflowReplicas(shifted, inplaceActions.front(), error)))
    return 13;
  shifted.erase();
  // Public resource schema rejects oversized integer fields before getInt;
  // malformed external IR must produce a diagnostic, never an assertion.
  auto wide = inplaceParent->clone();
  bool wideRejected = true;
  wide.walk([&](taskflow::TaskflowTaskOp task) {
    OpBuilder builder(&context);
    task->setAttr("orbit.replica.group", builder.getStringAttr("wide"));
    task->setAttr("orbit.replica.instance", builder.getI64IntegerAttr(0));
    task->setAttr(
        "orbit.replica.count",
        IntegerAttr::get(IntegerType::get(&context, 128), APInt(128, 3)));
    task->setAttr("orbit.replica.requires_independent_resources",
                  builder.getUnitAttr());
    wideRejected &= failed(validateTaskflowReplicaContract(task, error));
  });
  if (!wideRejected || succeeded(materializeTaskflowReplicas(
                           wide, inplaceActions.front(), error)))
    return 14;
  wide.erase();
  auto invalid = source->clone();
  if (succeeded(materializeTaskflowReplicas(
          invalid, {"pointwise", "Pointwise", 0, 16}, error)))
    return 9;
  unsigned tasks = 0;
  invalid.walk([&](taskflow::TaskflowTaskOp) { ++tasks; });
  if (tasks != 1 || hasTaskflowReplicaGroups(invalid))
    return 10;
  invalid.erase();
  llvm::outs()
      << "independent source replica coverage, work and replay checks passed\n";
  return 0;
}
