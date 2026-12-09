#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static std::string text(ModuleOp module) {
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return bytes;
}
// Both effects are source outputs: an in-place state update and a distinct
// ordinary output. Every output must retain its actual child store and join.
static bool checkMultipleOutputs(MLIRContext &context, std::string &error) {
  auto source = parseSourceString<ModuleOp>(R"mlir(module {
  func.func @update(%state: memref<8xf32> {orbit.role="state"},
                    %output: memref<8xf32> {orbit.role="output"}) attributes {orbit.noalias} {
    %read, %state_done, %output_done = taskflow.task @Update
      will_reads(%state : memref<8xf32>)
      will_writes(%state, %output : memref<8xf32>, memref<8xf32>)
      [original_read_memrefs(%state : memref<8xf32>),
       original_write_memrefs(%state, %output : memref<8xf32>, memref<8xf32>)]
      : (memref<8xf32>, memref<8xf32>, memref<8xf32>) -> (memref<8xf32>, memref<8xf32>, memref<8xf32>) {
    ^bb0(%input: memref<8xf32>, %state_out: memref<8xf32>, %normal_out: memref<8xf32>):
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %i = taskflow.counter from %c0 to %c8 step %c1 : index
      "taskflow.hyperblock"(%i) <{operandSegmentSizes = array<i32: 1, 0>}> ({
      ^bb0(%index: index):
        %value = memref.load %input[%index] : memref<8xf32>
        %one = arith.constant 1.0 : f32
        %next = arith.addf %value, %one : f32
        memref.store %next, %state_out[%index] : memref<8xf32>
        %twice = arith.addf %next, %next : f32
        memref.store %twice, %normal_out[%index] : memref<8xf32>
        "taskflow.hyperblock.yield"() : () -> ()
      }) : (index) -> ()
      taskflow.yield done_reads(%input : memref<8xf32>)
        done_writes(%state_out, %normal_out : memref<8xf32>, memref<8xf32>)
    }
    %observe = memref.cast %read : memref<8xf32> to memref<8xf32>
    return
  }
})mlir",
                                            &context);
  if (!source)
    return false;
  for (bool replica : {false, true}) {
    auto candidate = source->clone();
    if (failed(replica ? materializeTaskflowReplicas(
                             candidate, {"update", "Update", 0, 3}, error)
                       : materializeTaskflowTiling(
                             candidate, {"update", "Update", 0, 3}, error))) {
      candidate.erase();
      return false;
    }
    unsigned joins = 0, barriers = 0;
    candidate.walk([&](taskflow::TaskflowJoinOp) { ++joins; });
    candidate.walk([&](taskflow::TaskflowReadCompletionJoinOp) { ++barriers; });
    OwningOpRef<ModuleOp> normalized;
    TaskflowSourceNormalizationWitness witness;
    GenericAnalysis analysis;
    if (joins != 2 || barriers != 1 ||
        failed(replica
                   ? verifyTaskflowReplicaReplay(*source, candidate,
                                                 {{"update", "Update", 0, 3}},
                                                 error)
                   : verifyTaskflowTilingReplay(*source, candidate,
                                                {{"update", "Update", 0, 3}},
                                                error)) ||
        failed(
            normalizeTaskflowSource(candidate, normalized, witness, error)) ||
        !analyzeGenericProgram(*normalized, analysis, error)) {
      candidate.erase();
      return false;
    }
    std::vector<int64_t> written(analysis.storages.size());
    for (const auto &task : analysis.tasks)
      for (const auto &access : task.accesses)
        if (access.write && access.exactRegion)
          written[access.storage] +=
              access.region.front().upper - access.region.front().lower;
    if (written.size() != 2 || written[0] != 8 || written[1] != 8) {
      candidate.erase();
      return false;
    }
    // Optional legacy region witnesses must agree with actual stores even on
    // the backend-neutral path. They cannot override or bypass that proof.
    candidate.walk([&](taskflow::TaskflowTaskOp task) {
      Builder builder(&context);
      auto wrong = builder.getDenseI64ArrayAttr({7});
      task->setAttr("amoeba.tiling.output_region_lowers",
                    builder.getArrayAttr({wrong, wrong}));
      task->setAttr("amoeba.tiling.output_region_uppers",
                    builder.getArrayAttr({wrong, wrong}));
    });
    if (succeeded(verify(candidate))) {
      candidate.erase();
      return false;
    }
    candidate.erase();
  }
  auto aliasedABI = source->clone();
  aliasedABI.lookupSymbol<func::FuncOp>("update")->setAttr(
      "orbit.noalias", BoolAttr::get(&context, false));
  bool aliasRejected = failed(
      materializeTaskflowTiling(aliasedABI, {"update", "Update", 0, 3}, error));
  aliasedABI.erase();
  if (!aliasRejected)
    return false;
  auto malformed = source->clone();
  malformed.walk([&](taskflow::TaskflowYieldOp yield) {
    yield.getDoneWritesMutable().slice(1, 1).assign(yield.getDoneWrites()[0]);
  });
  bool rejected = failed(
      materializeTaskflowTiling(malformed, {"update", "Update", 0, 3}, error));
  malformed.erase();
  return rejected;
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry
      .insert<taskflow::TaskflowDialect, affine::AffineDialect,
              arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!parent || failed(verify(*parent)))
    return 3;
  std::string error;
  for (int64_t factor : {3, 5, 6, 9}) {
    auto candidate = parent->clone();
    TaskflowTilingAction action{"pointwise", "Pointwise", 0, factor};
    if (failed(materializeTaskflowTiling(candidate, action, error)) ||
        failed(
            verifyTaskflowTilingReplay(*parent, candidate, {action}, error))) {
      llvm::errs() << error;
      return 4;
    }
    unsigned count = 0;
    candidate.walk([&](taskflow::TaskflowTaskOp) { ++count; });
    if (count != static_cast<unsigned>(factor))
      return 5;
    candidate.erase();
  }
  auto candidate = parent->clone();
  SmallVector<TaskflowTilingAction> actions = {
      {"pointwise", "Pointwise", 0, 3},
      {"pointwise", "Pointwise.tile.0.0", 1, 5}};
  for (const auto &action : actions)
    if (failed(materializeTaskflowTiling(candidate, action, error)))
      return 6;
  if (failed(verifyTaskflowTilingReplay(*parent, candidate, actions, error)))
    return 7;
  candidate->setAttr("orbit.forged", UnitAttr::get(&context));
  if (succeeded(verifyTaskflowTilingReplay(*parent, candidate, actions, error)))
    return 8;
  candidate.erase();

  // Output feedback is not an independent interval partition. Rejection must
  // happen without mutating the caller's module, even when it verifies as IR.
  auto feedback = parent->clone();
  feedback.walk([&](memref::LoadOp load) {
    auto task = load->getParentOfType<taskflow::TaskflowTaskOp>();
    load.getMemrefMutable().assign(task.getBody().front().getArgument(1));
  });
  auto before = text(feedback);
  if (succeeded(materializeTaskflowTiling(
          feedback, {"pointwise", "Pointwise", 0, 3}, error)) ||
      text(feedback) != before)
    return 9;
  feedback.erase();
  if (!checkMultipleOutputs(context, error)) {
    llvm::errs() << "multi-output coverage: " << error;
    return 10;
  }
  llvm::outs()
      << "public source tiling factors, replay and feedback checks passed\n";
  return 0;
}
