// Public source-owned fission must work without including or linking Neura.
#include "Taskflow/TaskflowFission.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <vector>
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
  if (!parent || failed(verify(*parent)))
    return 3;
  taskflow::TaskflowTaskOp task;
  parent->walk([&](taskflow::TaskflowTaskOp found) { task = found; });
  std::string error;
  auto all = enumerateTaskflowFissionPartitions(task, 1000, error);
  if (failed(all) || all->empty() || !error.empty())
    return 4;
  auto bounded = enumerateTaskflowFissionPartitions(task, 1, error);
  if (failed(bounded) || bounded->size() != 1 || error.empty() ||
      bounded->front() != all->front())
    return 5;

  auto candidate = parent->clone();
  SmallVector<TaskflowFissionAction> actions = {
      {"source_fission", "Task_0", {0, 1}},
      {"source_fission", "Task_0.split.1", {0, 1}}};
  for (const auto &action : actions)
    if (failed(materializeTaskflowFission(candidate, action.function,
                                          action.task, action.leftNodes,
                                          error))) {
      llvm::errs() << error;
      return 6;
    }
  if (failed(verify(candidate)) ||
      failed(verifyTaskflowFissionReplay(*parent, candidate, actions, error))) {
    llvm::errs() << error;
    return 7;
  }
  unsigned stages = 0;
  bool pruned = true;
  candidate.walk([&](taskflow::TaskflowTaskOp derived) {
    ++stages;
    // All three stages need one input: original input or the previous cut.
    pruned &= derived.getWillReads().size() == 1;
  });
  if (stages != 3 || !pruned)
    return 8;
  candidate->setAttr("orbit.unrelated_change", UnitAttr::get(&context));
  if (succeeded(
          verifyTaskflowFissionReplay(*parent, candidate, actions, error)))
    return 9;
  candidate.erase();

  // Exercise bounded exploration on a DFG larger than the exact-enumeration
  // threshold. All parameters here are exploration budgets, not legal factors.
  auto large = parent->clone();
  memref::StoreOp store;
  large.walk([&](memref::StoreOp found) { store = found; });
  OpBuilder builder(store);
  Value chain = store.getValueToStore();
  for (unsigned index = 0; index < 20; ++index)
    chain = builder.create<arith::AddIOp>(store.getLoc(), chain, chain);
  store.getValueMutable().assign(chain);
  taskflow::TaskflowTaskOp largeTask;
  large.walk([&](taskflow::TaskflowTaskOp found) { largeTask = found; });
  auto largeCuts = enumerateTaskflowFissionPartitions(largeTask, 8, error);
  if (failed(largeCuts) || largeCuts->size() != 8 || error.empty())
    return 12;
  large.erase();

  // Metadata is never authority to start a replay from a purported derived
  // task that was not produced by an earlier verified action.
  task->setAttr("amoeba.fission.parent_task",
                StringAttr::get(&context, "fake"));
  auto forged = parent->clone();
  if (failed(materializeTaskflowFission(forged, actions[0].function,
                                        actions[0].task, actions[0].leftNodes,
                                        error)))
    return 10;
  if (succeeded(verifyTaskflowFissionReplay(
          *parent, forged, ArrayRef(actions).take_front(1), error)))
    return 11;
  forged.erase();
  const char *conditionalText = R"mlir(module {
 func.func @conditional(%a: memref<4xi32> {amoeba.noalias}, %y: memref<4xi32> {amoeba.noalias}, %z: memref<4xi32> {amoeba.noalias}) {
  %out:2 = taskflow.task @Branch will_reads(%a : memref<4xi32>)
   will_writes(%y, %z : memref<4xi32>, memref<4xi32>)
   [original_read_memrefs(%a : memref<4xi32>), original_write_memrefs(%y, %z : memref<4xi32>, memref<4xi32>)]
   : (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> (memref<4xi32>, memref<4xi32>) {
   ^bb0(%read: memref<4xi32>, %wy: memref<4xi32>, %wz: memref<4xi32>):
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %i = taskflow.counter from %zero to %four step %one : index
    "taskflow.hyperblock"(%i) <{operandSegmentSizes = array<i32: 1, 0>}> ({
     ^bb0(%index: index):
      %v = memref.load %read[%index] : memref<4xi32>
      %zv = arith.constant 0 : i32
      %condition = arith.cmpi sgt, %v, %zv : i32
      %selected = scf.if %condition -> (i32) {
        scf.yield %v : i32
      } else {
        %negative = arith.subi %zv, %v : i32
        scf.yield %negative : i32
      }
      memref.store %selected, %wy[%index] : memref<4xi32>
      %square = arith.muli %v, %v : i32
      memref.store %square, %wz[%index] : memref<4xi32>
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index) -> ()
    taskflow.yield done_writes(%wy, %wz : memref<4xi32>, memref<4xi32>)
  }
  return
 }
})mlir";
  auto branch = parseSourceString<ModuleOp>(conditionalText, &context);
  if (!branch)
    return 13;
  auto branchParent = branch->clone();
  const std::vector<TaskflowFissionAction> branchActions{
      {"conditional", "Branch", {0, 1, 2, 3, 4}}};
  if (failed(materializeTaskflowFission(*branch, "conditional", "Branch",
                                        branchActions.front().leftNodes,
                                        error)) ||
      failed(verifyTaskflowFissionReplay(branchParent, *branch, branchActions,
                                         error))) {
    llvm::errs() << error;
    return 14;
  }
  unsigned conditionals = 0;
  branch->walk([&](scf::IfOp conditional) {
    ++conditionals;
    if (conditional.getElseRegion().empty() || conditional.getNumResults() != 1)
      conditionals += 10;
  });
  if (conditionals != 1)
    return 15;
  // Captured memory remains a real effect: aliasing an output as an input is
  // rejected before mutation, even though it is hidden inside the condition.
  branchParent.walk([&](memref::LoadOp load) {
    auto owner = load->getParentOfType<taskflow::TaskflowTaskOp>();
    load.getMemrefMutable().assign(owner.getBody().front().getArgument(1));
  });
  if (succeeded(
          materializeTaskflowFission(branchParent, "conditional", "Branch",
                                     branchActions.front().leftNodes, error)))
    return 16;
  branchParent.erase();
  llvm::outs() << "public fission ranking, multi-stage replay and lineage "
                  "checks passed\n";
  return 0;
}
