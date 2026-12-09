// Executes normalized source IR to check actual projected memory accesses and
// ordered floating-point accumulations, in addition to structural replay.
#include "Taskflow/TaskflowTiling.h"
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/SourceActions.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <vector>
using namespace mlir;
using namespace orbit::taskflow;
static constexpr const char *matrix = R"mlir(module {
func.func @matrix(%a: memref<5x9xf32> {orbit.role="input"},
                  %b: memref<9x7xf32> {orbit.role="input"},
                  %c: memref<7x5xf32> {orbit.role="state"},
                  %d: memref<7x5xf32> {orbit.role="state"},
                  %e: memref<7x5xf32> {orbit.role="state"}) attributes {orbit.noalias} {
  %done = taskflow.task @Gemm
    will_reads(%a, %b : memref<5x9xf32>, memref<9x7xf32>)
    will_writes(%c : memref<7x5xf32>)
    [original_read_memrefs(%a, %b : memref<5x9xf32>, memref<9x7xf32>),
     original_write_memrefs(%c : memref<7x5xf32>)]
    : (memref<5x9xf32>, memref<9x7xf32>, memref<7x5xf32>) -> memref<7x5xf32> {
  ^bb0(%aa: memref<5x9xf32>, %bb: memref<9x7xf32>, %cc: memref<7x5xf32>):
    %z = arith.constant 0 : index
    %o = arith.constant 1 : index
    %m = arith.constant 5 : index
    %n = arith.constant 7 : index
    %k = arith.constant 9 : index
    %i = taskflow.counter from %z to %m step %o : index
    %j = taskflow.counter parent(%i : index) from %z to %n step %o : index
    %r = taskflow.counter parent(%j : index) from %z to %k step %o : index
    "taskflow.hyperblock"(%i, %j, %r) <{operandSegmentSizes = array<i32: 3, 0>}> ({
    ^bb0(%x: index, %y: index, %q: index):
      %av = memref.load %aa[%x, %q] : memref<5x9xf32>
      %bv = memref.load %bb[%q, %y] : memref<9x7xf32>
      %old = memref.load %cc[%y, %x] : memref<7x5xf32>
      %p = arith.mulf %av, %bv : f32
      %next = arith.addf %old, %p : f32
      memref.store %next, %cc[%y, %x] : memref<7x5xf32>
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index, index, index) -> ()
    taskflow.yield done_writes(%cc : memref<7x5xf32>)
  }
  %left = taskflow.task @Left will_reads(%done : memref<7x5xf32>)
    will_writes(%d : memref<7x5xf32>)
    [original_read_memrefs(%c : memref<7x5xf32>), original_write_memrefs(%d : memref<7x5xf32>)]
    : (memref<7x5xf32>, memref<7x5xf32>) -> memref<7x5xf32> {
  ^bb0(%input: memref<7x5xf32>, %out: memref<7x5xf32>):
    %z = arith.constant 0 : index
    %o = arith.constant 1 : index
    %n = arith.constant 7 : index
    %m = arith.constant 5 : index
    %i = taskflow.counter from %z to %n step %o : index
    %j = taskflow.counter parent(%i : index) from %z to %m step %o : index
    "taskflow.hyperblock"(%i, %j) <{operandSegmentSizes = array<i32: 2, 0>}> ({
    ^bb0(%x: index, %y: index):
      %v = memref.load %input[%x, %y] : memref<7x5xf32>
      %v2 = arith.addf %v, %v : f32
      memref.store %v2, %out[%x, %y] : memref<7x5xf32>
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index, index) -> ()
    taskflow.yield done_writes(%out : memref<7x5xf32>)
  }
  %right = taskflow.task @Right will_reads(%done : memref<7x5xf32>)
    will_writes(%e : memref<7x5xf32>)
    [original_read_memrefs(%c : memref<7x5xf32>), original_write_memrefs(%e : memref<7x5xf32>)]
    : (memref<7x5xf32>, memref<7x5xf32>) -> memref<7x5xf32> {
  ^bb0(%input: memref<7x5xf32>, %out: memref<7x5xf32>):
    %z = arith.constant 0 : index
    %o = arith.constant 1 : index
    %n = arith.constant 7 : index
    %m = arith.constant 5 : index
    %i = taskflow.counter from %z to %n step %o : index
    %j = taskflow.counter parent(%i : index) from %z to %m step %o : index
    "taskflow.hyperblock"(%i, %j) <{operandSegmentSizes = array<i32: 2, 0>}> ({
    ^bb0(%x: index, %y: index):
      %v = memref.load %input[%x, %y] : memref<7x5xf32>
      %v2 = arith.mulf %v, %v : f32
      memref.store %v2, %out[%x, %y] : memref<7x5xf32>
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index, index) -> ()
    taskflow.yield done_writes(%out : memref<7x5xf32>)
  }
  return
}})mlir";

// Deliberately small interpreter for the normalized affine fixture. Unsupported
// operations fail, so cloning metadata cannot pass the numerical check.
static bool execute(ModuleOp source, std::vector<std::vector<float>> &buffers,
                    std::string &error) {
  OwningOpRef<ModuleOp> normalized;
  TaskflowSourceNormalizationWitness witness;
  if (failed(normalizeTaskflowSource(source, normalized, witness, error)))
    return false;
  GenericAnalysis analysis;
  if (!analyzeGenericProgram(*normalized, analysis, error))
    return false;
  llvm::DenseMap<Value, double> scalars;
  llvm::DenseMap<Value, std::vector<float> *> memories;
  auto function = normalized->lookupSymbol<func::FuncOp>("matrix");
  for (auto [arg, buffer] : llvm::zip(function.getArguments(), buffers))
    memories[arg] = &buffer;
  auto offset = [&](Value memory, ValueRange indices) {
    auto shape = cast<MemRefType>(memory.getType()).getShape();
    size_t offset = 0;
    for (auto [dimension, index] : llvm::enumerate(indices))
      offset = offset * shape[dimension] + static_cast<size_t>(scalars[index]);
    return offset;
  };
  std::function<bool(Block &)> block = [&](Block &body) {
    for (Operation &op : body) {
      if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
          scalars[c.getResult()] = i.getInt();
        else if (auto f = dyn_cast<FloatAttr>(c.getValue()))
          scalars[c.getResult()] = f.getValueAsDouble();
        else return false;
      } else if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
        if (!loop.hasConstantLowerBound() || !loop.hasConstantUpperBound())
          return false;
        for (int64_t i = loop.getConstantLowerBound();
             i < loop.getConstantUpperBound(); i += loop.getStepAsInt()) {
          scalars[loop.getInductionVar()] = i;
          if (!block(*loop.getBody())) return false;
        }
      } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
        scalars[load.getResult()] = memories[load.getMemRef()]->at(
            offset(load.getMemRef(), load.getIndices()));
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        memories[store.getMemRef()]->at(offset(store.getMemRef(), store.getIndices())) =
            static_cast<float>(scalars[store.getValue()]);
      } else if (auto add = dyn_cast<arith::AddFOp>(op)) {
        scalars[add.getResult()] = static_cast<float>(scalars[add.getLhs()] + scalars[add.getRhs()]);
      } else if (auto mul = dyn_cast<arith::MulFOp>(op)) {
        scalars[mul.getResult()] = static_cast<float>(scalars[mul.getLhs()] * scalars[mul.getRhs()]);
      } else if (auto task = dyn_cast<taskflow::TaskflowTaskOp>(op)) {
        for (auto [argument, operand] : llvm::zip(task.getBody().front().getArguments(), task->getOperands()))
          memories[argument] = memories[operand];
        if (!block(task.getBody().front())) return false;
        auto yield = cast<taskflow::TaskflowYieldOp>(task.getBody().front().getTerminator());
        for (auto [result, value] : llvm::zip(task->getResults(), yield->getOperands()))
          memories[result] = memories[value];
      } else if (auto join = dyn_cast<taskflow::TaskflowJoinOp>(op)) {
        memories[join.getJoined()] = memories[join.getBase()];
      } else if (!isa<affine::AffineYieldOp, taskflow::TaskflowYieldOp, func::ReturnOp>(op))
        return false;
    }
    return true;
  };
  return block(function.getBody().front());
}
int main() {
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto source = parseSourceString<ModuleOp>(matrix, &context);
  if (!source || failed(verify(*source))) return 1;
  std::string error;
  taskflow::TaskflowTaskOp gemm;
  source->walk([&](taskflow::TaskflowTaskOp task) {
    if (task.getTaskName() == "Gemm") gemm = task;
  });
  std::vector<TaskflowAxisAccess> axes;
  if (failed(analyzeTaskflowPartitionAxes(gemm, axes, error)) || axes.size() != 3 ||
      !axes[0].independentOutputs || axes[0].outputDimensions != std::vector<int64_t>{1} ||
      !axes[1].independentOutputs || axes[1].outputDimensions != std::vector<int64_t>{0} ||
      !axes[2].readsInput || axes[2].writesOutput || !axes[2].requiresOrderedTiling ||
      axes[2].independentOutputs) return 2;
  SourceActionOptions options;
  options.shapeDomain = {1, 1};
  std::vector<NeighborhoodAction> proposals;
  std::vector<std::string> diagnostics;
  if (failed(enumerateSourceActions(*source, "matrix", options, proposals,
                                    diagnostics, error))) return 16;
  unsigned gemmTiles = 0, gemmReplicas = 0;
  for (const auto &proposal : proposals)
    for (const auto &primitive : proposal.primitives) {
      if (primitive.firstTask != "Gemm") continue;
      if (primitive.kind == "tile") ++gemmTiles;
      if (primitive.kind == "replica") {
        ++gemmReplicas;
        if (primitive.axis == 2) return 17;
      }
    }
  if (gemmTiles != 3 || gemmReplicas != 2 || !diagnostics.empty()) return 18;
  std::vector<std::vector<float>> initial = {std::vector<float>(45), std::vector<float>(63),
      std::vector<float>(35, 0.25f), std::vector<float>(35), std::vector<float>(35)};
  const float sequence[] = {1e10f, 1.f, -1e10f, 3.f, -2.f, 0.5f, 4.f, -4.f, 2.f};
  for (unsigned m = 0; m < 5; ++m)
    for (unsigned k = 0; k < 9; ++k) initial[0][m*9+k] = sequence[k];
  for (unsigned k = 0; k < 9; ++k)
    for (unsigned n = 0; n < 7; ++n) initial[1][k*7+n] = n+1;
  auto expected = initial;
  if (!execute(*source, expected, error)) return 3;
  auto scalarOracle = initial;
  for (unsigned m = 0; m < 5; ++m)
    for (unsigned n = 0; n < 7; ++n) {
      float value = 0.25f;
      for (unsigned k = 0; k < 9; ++k) {
        float product = initial[0][m * 9 + k] * initial[1][k * 7 + n];
        value = value + product;
      }
      scalarOracle[2][n * 5 + m] = value;
      scalarOracle[3][n * 5 + m] = value + value;
      scalarOracle[4][n * 5 + m] = value * value;
    }
  if (scalarOracle != expected) return 13;
  for (bool replica : {false, true}) {
    for (int64_t axis : {0, 1, 2}) {
      auto candidate = source->clone();
      auto result = replica ? materializeTaskflowReplicas(candidate, {"matrix", "Gemm", axis, 4}, error)
                            : materializeTaskflowTiling(candidate, {"matrix", "Gemm", axis, 4}, error);
      if (replica && axis == 2) {
        if (succeeded(result)) return 4;
        candidate.erase(); continue;
      }
      if (failed(result)) { llvm::errs() << error; return 5; }
      if (axis == 2) {
        Value previous;
        unsigned parts = 0, joins = 0;
        bool ordered = true;
        candidate.walk([&](taskflow::TaskflowJoinOp) { ++joins; });
        candidate.walk([&](taskflow::TaskflowTaskOp task) {
          if (!task.getTaskName().starts_with("Gemm.tile.2.")) return;
          if (previous && task.getWillWrites().front() != previous) ordered = false;
          previous = task.getDoneWrites().front();
          ++parts;
        });
        if (!ordered || parts != 4 || joins != 0) return 15;
      }
      const std::vector<TaskflowReplicaAction> replicaActions{{"matrix", "Gemm", axis, 4}};
      const std::vector<TaskflowTilingAction> tilingActions{{"matrix", "Gemm", axis, 4}};
      if (failed(replica ? verifyTaskflowReplicaReplay(*source, candidate, replicaActions, error)
                         : verifyTaskflowTilingReplay(*source, candidate, tilingActions, error))) return 6;
      auto actual = initial;
      if (!execute(candidate, actual, error) || actual != expected) {
        llvm::errs() << "matrix semantics: " << error; return 7;
      }
      candidate.erase();
    }
  }
  // With two projected-out reductions R,K, splitting inner K would change
  // per-output order from R0/all-K,R1/all-K to Ktile0/all-R,Ktile1/all-R.
  // Only the outer reduction R may be split without a reassociation proof.
  std::string doubleReduction(matrix);
  auto counterPosition = doubleReduction.find(
      "%j = taskflow.counter parent(%i : index)");
  doubleReduction.insert(counterPosition,
      "%two = arith.constant 2 : index\n"
      "    %s = taskflow.counter parent(%i : index) from %z to %two step %o : index\n    ");
  auto parentPosition = doubleReduction.find("%j = taskflow.counter parent(%i : index)");
  doubleReduction.replace(parentPosition,
      std::string("%j = taskflow.counter parent(%i : index)").size(),
      "%j = taskflow.counter parent(%s : index)");
  auto argumentsPosition = doubleReduction.find(
      "\"taskflow.hyperblock\"(%i, %j, %r) <{operandSegmentSizes = array<i32: 3, 0>}>");
  doubleReduction.replace(argumentsPosition,
      std::string("\"taskflow.hyperblock\"(%i, %j, %r) <{operandSegmentSizes = array<i32: 3, 0>}>").size(),
      "\"taskflow.hyperblock\"(%i, %s, %j, %r) <{operandSegmentSizes = array<i32: 4, 0>}>");
  auto blockPosition = doubleReduction.find("^bb0(%x: index, %y: index, %q: index):");
  doubleReduction.replace(blockPosition,
      std::string("^bb0(%x: index, %y: index, %q: index):").size(),
      "^bb0(%x: index, %rr: index, %y: index, %q: index):");
  auto typePosition = doubleReduction.find("}) : (index, index, index) -> ()");
  doubleReduction.replace(typePosition,
      std::string("}) : (index, index, index) -> ()").size(),
      "}) : (index, index, index, index) -> ()");
  auto doubleSource = parseSourceString<ModuleOp>(doubleReduction, &context);
  if (!doubleSource || failed(verify(*doubleSource))) return 19;
  std::vector<NeighborhoodAction> doubleProposals;
  std::vector<std::string> doubleDiagnostics;
  if (failed(enumerateSourceActions(*doubleSource, "matrix", options,
          doubleProposals, doubleDiagnostics, error)) || !doubleDiagnostics.empty())
    return 24;
  unsigned outerReductionTiles = 0, innerReductionTiles = 0, outputReplicas = 0;
  for (const auto &proposal : doubleProposals)
    for (const auto &primitive : proposal.primitives) {
      if (primitive.firstTask != "Gemm") continue;
      if (primitive.kind == "tile" && primitive.axis == 1) ++outerReductionTiles;
      if (primitive.kind == "tile" && primitive.axis == 3) ++innerReductionTiles;
      if (primitive.kind == "replica") {
        ++outputReplicas;
        if (primitive.axis != 0 && primitive.axis != 2) return 25;
      }
    }
  if (outerReductionTiles != 1 || innerReductionTiles != 0 || outputReplicas != 2)
    return 26;
  auto doubleExpected = initial, doubleActual = initial;
  if (!execute(*doubleSource, doubleExpected, error)) return 20;
  float unsafeInterleaving = 0.25f;
  const int64_t cuts[] = {0, 3, 5, 7, 9};
  for (unsigned part = 0; part < 4; ++part)
    for (unsigned r = 0; r < 2; ++r)
      for (int64_t k = cuts[part]; k < cuts[part + 1]; ++k)
        unsafeInterleaving = unsafeInterleaving + initial[0][k];
  if (unsafeInterleaving == doubleExpected[2][0]) return 23;
  auto innerReduction = doubleSource->clone();
  if (succeeded(materializeTaskflowTiling(innerReduction,
          {"matrix", "Gemm", 3, 4}, error))) return 21;
  innerReduction.erase();
  if (failed(materializeTaskflowTiling(*doubleSource,
          {"matrix", "Gemm", 1, 2}, error)) ||
      !execute(*doubleSource, doubleActual, error) || doubleActual != doubleExpected)
    return 22;
  // A broadcast producer has an output-only M axis: no input indexing
  // depends on M, while output coordinates still give a disjoint partition.
  std::string broadcastText(matrix);
  auto loadBegin = broadcastText.find("      %av = memref.load");
  broadcastText.erase(loadBegin, broadcastText.find('\n', loadBegin) - loadBegin + 1);
  auto multiply = broadcastText.find("%p = arith.mulf %av, %bv");
  broadcastText.replace(multiply, std::string("%p = arith.mulf %av, %bv").size(),
                        "%p = arith.mulf %bv, %bv");
  auto broadcast = parseSourceString<ModuleOp>(broadcastText, &context);
  taskflow::TaskflowTaskOp broadcastTask;
  broadcast->walk([&](taskflow::TaskflowTaskOp task) {
    if (task.getTaskName() == "Gemm") broadcastTask = task;
  });
  if (failed(analyzeTaskflowPartitionAxes(broadcastTask, axes, error)) ||
      axes[0].readsInput || !axes[0].writesOutput || !axes[0].independentOutputs)
    return 10;
  auto broadcastExpected = initial, broadcastActual = initial;
  if (!execute(*broadcast, broadcastExpected, error) ||
      failed(materializeTaskflowReplicas(*broadcast, {"matrix", "Gemm", 0, 4}, error)) ||
      !execute(*broadcast, broadcastActual, error) || broadcastActual != broadcastExpected)
    return 11;
  // Nonzero starts remain exact subdomains, including ordered K partitions.
  std::string offsetText(matrix);
  size_t begin = 0;
  while ((begin = offsetText.find("%z = arith.constant 0", begin)) != std::string::npos) {
    offsetText.replace(begin, std::string("%z = arith.constant 0").size(),
                       "%z = arith.constant 1");
    ++begin;
  }
  auto offset = parseSourceString<ModuleOp>(offsetText, &context);
  auto offsetExpected = initial, offsetActual = initial;
  if (!execute(*offset, offsetExpected, error) ||
      failed(materializeTaskflowTiling(*offset, {"matrix", "Gemm", 2, 3}, error)) ||
      !execute(*offset, offsetActual, error) || offsetActual != offsetExpected)
    return 12;
  auto forged = source->clone();
  auto forgedFunction = forged.lookupSymbol<func::FuncOp>("matrix");
  forged.walk([&](taskflow::TaskflowTaskOp task) {
    if (task.getTaskName() == "Gemm")
      task.getOriginalWriteMemrefsMutable().assign(forgedFunction.getArgument(3));
  });
  if (succeeded(materializeTaskflowTiling(forged, {"matrix", "Gemm", 2, 4}, error)))
    return 14;
  forged.erase();
  auto combined = source->clone();
  if (failed(materializeTaskflowTiling(combined, {"matrix", "Gemm", 0, 3}, error)) ||
      failed(materializeTaskflowTiling(combined, {"matrix", "Gemm.tile.0.0", 2, 4}, error)) ||
      failed(materializeTaskflowReplicas(combined, {"matrix", "Left", 1, 3}, error))) {
    llvm::errs() << error; return 8;
  }
  auto actual = initial;
  if (!execute(combined, actual, error) || actual != expected) {
    llvm::errs() << error; return 9;
  }
  combined.erase();
  llvm::outs() << "M/N projected replicas, ordered K tiling, uneven bounds and intermediate fanout execute identically\n";
  return 0;
}
