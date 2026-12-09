#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/GenericMapping.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!parent)
    return 3;
  std::string error;
  auto check = [&](ModuleOp source, size_t tasks) {
    OwningOpRef<ModuleOp> normalized;
    TaskflowSourceNormalizationWitness witness;
    if (failed(normalizeTaskflowSource(source, normalized, witness, error)) ||
        failed(verifyTaskflowSourceNormalization(source, *normalized, witness,
                                                 error)))
      return false;
    GenericAnalysis analysis;
    if (!analyzeGenericProgram(*normalized, analysis, error) ||
        analysis.tasks.size() != tasks || witness.normalizedTasks != tasks ||
        witness.normalizedCounters != tasks * 2)
      return false;
    for (const auto &task : analysis.tasks)
      if (task.loops.size() != 2)
        return false;
    // A forged certificate and a mutated physical module are independent
    // failures; a matching producer-supplied digest is never sufficient.
    auto forged = witness;
    ++forged.normalizedTasks;
    if (succeeded(verifyTaskflowSourceNormalization(source, *normalized, forged,
                                                    error)))
      return false;
    if (tasks == 3) {
      // Disjoint partial writers share one resident allocation by logical
      // region. They must not be modeled as a single repeatedly overwritten
      // physical slot; the final export consumes all three output regions.
      GenericMappingPlan mapping;
      llvm::json::Value target = llvm::json::Object{
          {"generic_air", llvm::json::Object{{"capacity_bytes", 24576}}}};
      if (!planGenericMapping(analysis, target, mapping, error) ||
          !checkGenericMapping(analysis, mapping, error))
        return false;
      auto forgedMapping = mapping;
      bool forgedAllocation = false;
      for (auto &allocation : forgedMapping.communication.allocations)
        if (allocation.memory == mapping.memoryBinding.localMemory &&
            analysis.storages[allocation.storage].role == "output") {
          allocation.addressing = "reusable-slot";
          forgedAllocation = true;
        }
      if (!forgedAllocation ||
          checkGenericMapping(analysis, forgedMapping, error))
        return false;
      // Returning a different same-typed input handle must not authenticate
      // an output completion just because the indexed stores are correct.
      auto badYield = normalized->clone();
      bool forgedYield = false;
      badYield.walk([&](taskflow::TaskflowTaskOp task) {
        if (!forgedYield) {
          auto yield = cast<taskflow::TaskflowYieldOp>(
              task.getBody().front().getTerminator());
          yield.getDoneWritesMutable().slice(0, 1).assign(
              task.getBody().front().getArgument(0));
          forgedYield = true;
        }
      });
      {
        ScopedDiagnosticHandler diagnostics(
            &context, [](Diagnostic &) { return success(); });
        if (!forgedYield || succeeded(verify(badYield)))
          return false;
      }
      badYield.erase();
      // Preserve a compatible cast of the actual output handle. Storage
      // identity, rather than literal SSA equality, is the required invariant.
      auto castYield = normalized->clone();
      castYield.walk([&](taskflow::TaskflowTaskOp task) {
        auto yield = cast<taskflow::TaskflowYieldOp>(
            task.getBody().front().getTerminator());
        Value output =
            task.getBody().front().getArgument(task.getWillReads().size());
        OpBuilder builder(yield);
        auto alias = builder.create<memref::CastOp>(task.getLoc(),
                                                    output.getType(), output);
        yield.getDoneWritesMutable().slice(0, 1).assign(alias.getResult());
      });
      if (failed(verify(castYield)))
        return false;
      castYield.erase();
      // Coordinate forgery invalidates the normalized join independently of
      // the replay witness. Change an actual store index, not metadata.
      auto badIndex = normalized->clone();
      bool changed = false;
      badIndex.walk([&](memref::StoreOp store) {
        if (!changed) {
          store.getIndicesMutable().slice(0, 1).assign(store.getIndices()[1]);
          changed = true;
        }
      });
      {
        ScopedDiagnosticHandler diagnostics(
            &context, [](Diagnostic &) { return success(); });
        if (!changed || succeeded(verify(badIndex)))
          return false;
      }
      badIndex.erase();
    }
    normalized.get()->setAttr("orbit.mutated", UnitAttr::get(&context));
    if (succeeded(verifyTaskflowSourceNormalization(source, *normalized,
                                                    witness, error)))
      return false;
    return true;
  };
  if (!check(*parent, 1)) {
    llvm::errs() << error;
    return 4;
  }
  auto tiled = parent->clone();
  if (failed(materializeTaskflowTiling(tiled, {"pointwise", "Pointwise", 0, 3},
                                       error)) ||
      !check(tiled, 3)) {
    llvm::errs() << error;
    return 5;
  }
  tiled.erase();
  auto split = parent->clone();
  if (failed(materializeTaskflowFission(split, "pointwise", "Pointwise", {0, 1},
                                        error)) ||
      !check(split, 2)) {
    llvm::errs() << error;
    return 6;
  }
  split.erase();
  auto recurrence = parseSourceFile<ModuleOp>(argv[2], &context);
  if (!recurrence)
    return 7;
  OwningOpRef<ModuleOp> recurrentPhysical;
  TaskflowSourceNormalizationWitness witness;
  if (failed(normalizeTaskflowSource(*recurrence, recurrentPhysical, witness,
                                     error)) ||
      failed(verifyTaskflowSourceNormalization(*recurrence, *recurrentPhysical,
                                               witness, error))) {
    llvm::errs() << error;
    return 8;
  }
  unsigned carriedLoops = 0;
  recurrentPhysical->walk([&](scf::ForOp loop) {
    if (loop.getNumRegionIterArgs() == 1) {
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      auto next = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
      if (next && next.getLhs() == loop.getRegionIterArgs().front())
        ++carriedLoops;
    }
  });
  if (carriedLoops != 1)
    return 9;
  // A real shared recurrence cannot cross a cut. Once an independent branch
  // uses only the original loaded input, the complete recurrence SCC may stay
  // in the prefix while its ordinary data output crosses to the suffix.
  auto legalCycle = recurrence->clone();
  legalCycle.walk([&](arith::MulIOp product) {
    memref::LoadOp load;
    product->getParentOp()->walk([&](memref::LoadOp found) { load = found; });
    product.getLhsMutable().assign(load.getResult());
    product.getRhsMutable().assign(load.getResult());
  });
  auto cycleParent = legalCycle.clone();
  const std::vector<TaskflowFissionAction> cycleActions{
      {"cycle", "Cycle", {0, 1, 2}}};
  if (succeeded(materializeTaskflowFission(*recurrence, "cycle", "Cycle",
                                           {0, 1, 2}, error)) ||
      failed(materializeTaskflowFission(legalCycle, "cycle", "Cycle", {0, 1, 2},
                                        error)) ||
      failed(verifyTaskflowFissionReplay(cycleParent, legalCycle, cycleActions,
                                         error))) {
    llvm::errs() << error;
    return 10;
  }
  OwningOpRef<ModuleOp> splitPhysical;
  if (failed(
          normalizeTaskflowSource(legalCycle, splitPhysical, witness, error)))
    return 11;
  cycleParent.erase();
  legalCycle.erase();
  const char *dynamicText = R"mlir(
module {
 func.func @dynamic(%a: memref<?xi32>, %b: memref<?xi32>, %n: index) {
  %out = taskflow.task @Dynamic will_reads(%a : memref<?xi32>)
    will_writes(%b : memref<?xi32>) value_inputs(%n : index)
    [original_read_memrefs(%a : memref<?xi32>), original_write_memrefs(%b : memref<?xi32>)]
    : (memref<?xi32>, memref<?xi32>, index) -> memref<?xi32> {
   ^bb0(%read: memref<?xi32>, %write: memref<?xi32>, %limit: index):
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %i = taskflow.counter from %zero to %limit step %one : index
    "taskflow.hyperblock"(%i) <{operandSegmentSizes = array<i32: 1, 0>}> ({
     ^bb0(%index: index):
      %value = memref.load %read[%index] : memref<?xi32>
      %positive = arith.cmpi sgt, %index, %zero : index
      scf.if %positive {
        memref.store %value, %write[%index] : memref<?xi32>
      }
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index) -> ()
    taskflow.yield done_writes(%write : memref<?xi32>)
  }
  return
 }
})mlir";
  auto dynamic = parseSourceString<ModuleOp>(dynamicText, &context);
  OwningOpRef<ModuleOp> dynamicPhysical;
  if (!dynamic ||
      failed(
          normalizeTaskflowSource(*dynamic, dynamicPhysical, witness, error)) ||
      failed(verifyTaskflowSourceNormalization(*dynamic, *dynamicPhysical,
                                               witness, error))) {
    llvm::errs() << error;
    return 12;
  }
  unsigned dynamicLoops = 0, conditionals = 0;
  dynamicPhysical->walk([&](scf::ForOp loop) {
    auto task = loop->getParentOfType<taskflow::TaskflowTaskOp>();
    if (loop.getUpperBound() == task.getBody().front().getArgument(2))
      ++dynamicLoops;
  });
  dynamicPhysical->walk([&](scf::IfOp) { ++conditionals; });
  if (dynamicLoops != 1 || conditionals != 1)
    return 13;
  dynamic->walk([&](taskflow::TaskflowCounterOp counter) {
    auto task = counter->getParentOfType<taskflow::TaskflowTaskOp>();
    counter.getStepMutable().assign(task.getBody().front().getArgument(2));
  });
  OwningOpRef<ModuleOp> rejected;
  if (succeeded(normalizeTaskflowSource(*dynamic, rejected, witness, error)) ||
      rejected)
    return 14;
  llvm::outs()
      << "source normalization, generic analysis and replay checks passed\n";
  return 0;
}
