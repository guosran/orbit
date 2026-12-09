// Execute actual normalized scalar SSA and SCF iter_args. This small
// interpreter is a semantic regression for prefix scans, not a target
// performance model.
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include <vector>
using namespace mlir;
using namespace orbit::taskflow;
namespace {
struct Interpreter {
  llvm::DenseMap<Value, int64_t> scalars;
  llvm::DenseMap<Value, unsigned> memories;
  std::vector<std::vector<int64_t>> buffers{{1, 2, 3, 4, 5, 6, 7, 8},
                                            std::vector<int64_t>(8, -1)};
  bool good = true;
  int64_t scalar(Value value) {
    auto found = scalars.find(value);
    if (found == scalars.end()) {
      good = false;
      return 0;
    }
    return found->second;
  }
  void bind(Value target, Value source) {
    if (isa<MemRefType>(target.getType())) {
      auto found = memories.find(source);
      if (found == memories.end())
        good = false;
      else
        memories[target] = found->second;
    } else
      scalars[target] = scalar(source);
  }
  size_t address(Value memref, ValueRange indices) {
    auto type = cast<MemRefType>(memref.getType());
    int64_t index = 0;
    for (auto [axis, operand] : llvm::enumerate(indices)) {
      int64_t coordinate = scalar(operand);
      if (coordinate < 0 || coordinate >= type.getDimSize(axis))
        good = false;
      index = index * type.getDimSize(axis) + coordinate;
    }
    if (index < 0 || index >= type.getNumElements()) {
      good = false;
      return 0;
    }
    return index;
  }
  SmallVector<int64_t> execute(Block &block) {
    for (Operation &operation : block) {
      if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
        auto integer = dyn_cast<IntegerAttr>(constant.getValue());
        if (!integer) {
          good = false;
          break;
        }
        scalars[constant.getResult()] = integer.getInt();
      } else if (auto poison = dyn_cast<ub::PoisonOp>(operation)) {
        // One arbitrary value for undefined empty-domain last results. Every
        // nonempty last-result regression must overwrite this sentinel.
        scalars[poison.getResult()] = -1000003;
      } else if (auto minimum = dyn_cast<arith::MinSIOp>(operation)) {
        scalars[minimum.getResult()] =
            std::min(scalar(minimum.getLhs()), scalar(minimum.getRhs()));
      } else if (auto add = dyn_cast<arith::AddIOp>(operation)) {
        scalars[add.getResult()] = scalar(add.getLhs()) + scalar(add.getRhs());
      } else if (auto allocation = dyn_cast<memref::AllocOp>(operation)) {
        memories[allocation.getResult()] = buffers.size();
        buffers.emplace_back(allocation.getType().getNumElements(), -1);
      } else if (auto load = dyn_cast<memref::LoadOp>(operation)) {
        size_t index = address(load.getMemRef(), load.getIndices());
        auto found = memories.find(load.getMemRef());
        if (found == memories.end()) {
          good = false;
          break;
        }
        scalars[load.getResult()] = buffers[found->second][index];
      } else if (auto store = dyn_cast<memref::StoreOp>(operation)) {
        size_t index = address(store.getMemRef(), store.getIndices());
        auto found = memories.find(store.getMemRef());
        if (found == memories.end() || found->second == 0) {
          good = false;
          break;
        }
        buffers[found->second][index] = scalar(store.getValueToStore());
      } else if (auto loop = dyn_cast<affine::AffineForOp>(operation)) {
        if (!loop.hasConstantLowerBound() || !loop.hasConstantUpperBound() ||
            loop.getNumIterOperands()) {
          good = false;
          break;
        }
        for (int64_t iv = loop.getConstantLowerBound();
             iv < loop.getConstantUpperBound(); iv += loop.getStepAsInt()) {
          scalars[loop.getInductionVar()] = iv;
          execute(*loop.getBody());
        }
      } else if (auto loop = dyn_cast<scf::ForOp>(operation)) {
        SmallVector<int64_t> state;
        for (Value initial : loop.getInitArgs())
          state.push_back(scalar(initial));
        int64_t upper = scalar(loop.getUpperBound());
        int64_t step = scalar(loop.getStep());
        if (step <= 0) {
          good = false;
          break;
        }
        for (int64_t iv = scalar(loop.getLowerBound()); iv < upper;
             iv += step) {
          scalars[loop.getInductionVar()] = iv;
          for (auto [argument, value] :
               llvm::zip(loop.getRegionIterArgs(), state))
            scalars[argument] = value;
          state = execute(*loop.getBody());
        }
        for (auto [result, value] : llvm::zip(loop.getResults(), state))
          scalars[result] = value;
      } else if (auto yield = dyn_cast<scf::YieldOp>(operation)) {
        SmallVector<int64_t> result;
        for (Value value : yield.getOperands())
          result.push_back(scalar(value));
        return result;
      } else if (auto task = dyn_cast<taskflow::TaskflowTaskOp>(operation)) {
        auto arguments = task.getBody().front().getArguments();
        for (auto [argument, operand] : llvm::zip(
                 arguments, task->getOperands().take_front(arguments.size())))
          bind(argument, operand);
        execute(task.getBody().front());
        auto yield = cast<taskflow::TaskflowYieldOp>(
            task.getBody().front().getTerminator());
        for (auto [result, value] :
             llvm::zip(task->getResults(), yield->getOperands()))
          bind(result, value);
      } else if (auto join = dyn_cast<taskflow::TaskflowJoinOp>(operation)) {
        bind(join.getJoined(), join.getBase());
      } else if (!isa<taskflow::TaskflowYieldOp, func::ReturnOp,
                      affine::AffineYieldOp>(operation)) {
        good = false;
        break;
      }
    }
    return {};
  }
  bool run(ModuleOp module,
           const std::vector<int64_t> &expected = {1, 3, 6, 10, 15, 21, 28, 36},
           bool inPlace = false) {
    auto function = module.lookupSymbol<func::FuncOp>("scan");
    memories[function.getArgument(0)] = inPlace ? 1 : 0;
    memories[function.getArgument(1)] = 1;
    if (inPlace)
      buffers[1] = buffers[0];
    execute(function.getBody().front());
    return good && buffers[1] == expected;
  }
};
} // namespace
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry
      .insert<taskflow::TaskflowDialect, arith::ArithDialect, func::FuncDialect,
              memref::MemRefDialect, scf::SCFDialect, affine::AffineDialect>();
  MLIRContext context(registry);
  auto source = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!source)
    return 3;
  std::string error;
  for (int64_t count : {1, 2, 3, 4}) {
    OwningOpRef<ModuleOp> candidate = source->clone();
    const std::vector<TaskflowTilingAction> actions{{"scan", "Scan", 0, count}};
    if (count > 1 && (failed(materializeTaskflowTiling(
                          *candidate, {"scan", "Scan", 0, count}, error)) ||
                      failed(verifyTaskflowTilingReplay(*source, *candidate,
                                                        actions, error)))) {
      llvm::errs() << error;
      return 4;
    }
    OwningOpRef<ModuleOp> partitioned = candidate->clone();
    std::vector<TaskflowFissionAction> cuts;
    if (count == 1)
      cuts.push_back({"scan", "Scan", {0, 1}});
    else
      for (int64_t part = 0; part < count; ++part)
        cuts.push_back({"scan", "Scan.tile.0." + std::to_string(part), {0, 1}});
    for (const auto &cut : cuts)
      if (failed(materializeTaskflowFission(*candidate, cut.function, cut.task,
                                            cut.leftNodes, error))) {
        llvm::errs() << error;
        return 7;
      }
    if (failed(
            verifyTaskflowFissionReplay(*partitioned, *candidate, cuts, error)))
      return 8;
    OwningOpRef<ModuleOp> normalized;
    TaskflowSourceNormalizationWitness witness;
    if (failed(
            normalizeTaskflowSource(*candidate, normalized, witness, error)) ||
        failed(verifyTaskflowSourceNormalization(*candidate, *normalized,
                                                 witness, error)) ||
        !Interpreter().run(*normalized)) {
      llvm::errs() << error;
      return 5;
    }
  }
  auto checkNormalized = [&](ModuleOp candidate,
                             const std::vector<int64_t> &expected,
                             bool inplace) {
    OwningOpRef<ModuleOp> normalized;
    TaskflowSourceNormalizationWitness witness;
    if (failed(
            normalizeTaskflowSource(candidate, normalized, witness, error)) ||
        failed(verifyTaskflowSourceNormalization(candidate, *normalized,
                                                 witness, error)) ||
        !Interpreter().run(*normalized, expected, inplace)) {
      llvm::errs() << error;
      return false;
    }
    return true;
  };
  // Counter-dependent bounds remain at their true outer-loop depth.
  auto triangle = source->clone();
  SmallVector<taskflow::TaskflowCounterOp> triangleCounters;
  triangle.walk([&](taskflow::TaskflowCounterOp counter) {
    triangleCounters.push_back(counter);
  });
  OpBuilder boundBuilder(triangleCounters[1]);
  auto bound = boundBuilder.create<arith::MinSIOp>(
      triangleCounters[1].getLoc(), triangleCounters[0].getCounterIndex(),
      triangleCounters[1].getUpperBound());
  triangleCounters[1].getUpperBoundMutable().assign(bound.getResult());
  if (!checkNormalized(triangle, {-1, -1, 3, -1, 8, 14, 21, 29}, false))
    return 9;
  triangle.erase();
  // Identity and invariant transitions can be duplicated only as the same
  // mathematical state, not by splitting a real producer recurrence SCC.
  for (bool invariant : {false, true}) {
    auto unchanged = source->clone();
    unchanged.walk([&](taskflow::TaskflowHyperblockOp body) {
      auto yield = cast<taskflow::TaskflowHyperblockYieldOp>(
          body.getBody().front().getTerminator());
      Value next = body.getBody().front().getArgument(2);
      if (invariant)
        next =
            OpBuilder(body).create<arith::ConstantIntOp>(body.getLoc(), 5, 32);
      yield.getIterArgsNextMutable().assign(ValueRange{next});
      yield.getResultsMutable().assign(ValueRange{next});
    });
    auto before = unchanged.clone();
    const std::vector<TaskflowFissionAction> action{{"scan", "Scan", {0, 1}}};
    if (failed(materializeTaskflowFission(unchanged, "scan", "Scan", {0, 1},
                                          error)) ||
        failed(verifyTaskflowFissionReplay(before, unchanged, action, error)) ||
        !checkNormalized(unchanged,
                         invariant
                             ? std::vector<int64_t>{1, 7, 8, 9, 10, 11, 12, 13}
                             : std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8},
                         false))
      return 10;
    before.erase();
    unchanged.erase();
  }
  // Distinct last-iteration output is the final input (8), not next carry (36).
  auto last = source->clone();
  taskflow::TaskflowTaskOp old;
  last.walk([&](taskflow::TaskflowTaskOp task) { old = task; });
  taskflow::TaskflowHyperblockOp lastBody;
  old.walk([&](taskflow::TaskflowHyperblockOp body) { lastBody = body; });
  memref::LoadOp lastLoad;
  lastBody.walk([&](memref::LoadOp load) { lastLoad = load; });
  cast<taskflow::TaskflowHyperblockYieldOp>(
      lastBody.getBody().front().getTerminator())
      .getResultsMutable()
      .assign(ValueRange{lastLoad.getResult()});
  OpBuilder taskBuilder(old);
  auto observed = taskBuilder.create<taskflow::TaskflowTaskOp>(
      old.getLoc(), old.getDoneReads().getTypes(),
      old.getDoneWrites().getTypes(), lastBody.getResultTypes(),
      old.getWillReads(), old.getWillWrites(), old.getValueInputs(),
      old.getTaskNameAttr(), old.getOriginalReadMemrefs(),
      old.getOriginalWriteMemrefs());
  IRMapping copied;
  old.getBody().cloneInto(&observed.getBody(), copied);
  auto taskYield = cast<taskflow::TaskflowYieldOp>(
      observed.getBody().front().getTerminator());
  taskYield.getValueResultsMutable().assign(
      ValueRange{copied.lookup(lastBody.getResult(0))});
  old.getDoneWrites().front().replaceAllUsesWith(
      observed.getDoneWrites().front());
  old.erase();
  auto function = last.lookupSymbol<func::FuncOp>("scan");
  function.setType(taskBuilder.getFunctionType(
      function.getArgumentTypes(), observed.getValueOutputs().getTypes()));
  function.getBody().front().getTerminator()->setOperands(
      observed.getValueOutputs());
  OwningOpRef<ModuleOp> normalizedLast;
  TaskflowSourceNormalizationWitness lastWitness;
  if (failed(normalizeTaskflowSource(last, normalizedLast, lastWitness, error)))
    return 11;
  Interpreter lastExecution;
  if (!lastExecution.run(*normalizedLast))
    return 12;
  taskflow::TaskflowTaskOp returnedTask;
  normalizedLast->walk(
      [&](taskflow::TaskflowTaskOp task) { returnedTask = task; });
  if (lastExecution.scalar(returnedTask.getValueOutputs().front()) != 8)
    return 13;
  last.erase();
  // Exact same-coordinate RMW creates a real prefix-read→suffix-write WAR,
  // including the original incoming write-version dependency.
  auto inplace = source->clone();
  auto inplaceFunction = inplace.lookupSymbol<func::FuncOp>("scan");
  inplaceFunction.getArgument(1).replaceAllUsesWith(
      inplaceFunction.getArgument(0));
  auto inplaceParent = inplace.clone();
  const std::vector<TaskflowFissionAction> inplaceAction{
      {"scan", "Scan", {0, 1}}};
  if (failed(
          materializeTaskflowFission(inplace, "scan", "Scan", {0, 1}, error)) ||
      failed(verifyTaskflowFissionReplay(inplaceParent, inplace, inplaceAction,
                                         error)) ||
      !checkNormalized(inplace, {1, 3, 6, 10, 15, 21, 28, 36}, true))
    return 14;
  bool realWar = false;
  inplace.walk([&](taskflow::TaskflowTaskOp task) {
    for (Value state : task.getWillWrites())
      if (auto producer = state.getDefiningOp<taskflow::TaskflowTaskOp>())
        realWar |= llvm::is_contained(producer.getDoneReads(), state);
  });
  if (!realWar)
    return 15;
  // The same WAR forwarding remains real when a surrounding static join
  // consumes the final stage's write token, including nonzero tile lowers.
  auto tiledInplace = inplaceParent.clone();
  if (failed(materializeTaskflowTiling(tiledInplace, {"scan", "Scan", 0, 2},
                                       error)))
    return 17;
  std::vector<std::string> inplaceTiles;
  tiledInplace.walk([&](taskflow::TaskflowTaskOp task) {
    inplaceTiles.push_back(task.getTaskName().str());
  });
  for (const auto &name : inplaceTiles) {
    auto before = tiledInplace.clone();
    const std::vector<TaskflowFissionAction> cut{{"scan", name, {0, 1}}};
    if (failed(materializeTaskflowFission(tiledInplace, "scan", name, {0, 1},
                                          error)) ||
        failed(verifyTaskflowFissionReplay(before, tiledInplace, cut, error)))
      return 18;
    before.erase();
  }
  if (!checkNormalized(tiledInplace, {1, 3, 6, 10, 15, 21, 28, 36}, true))
    return 19;
  tiledInplace.erase();
  inplaceParent.walk([&](memref::LoadOp load) {
    load.getIndicesMutable().slice(0, 1).assign(load.getIndices()[1]);
  });
  if (succeeded(materializeTaskflowFission(inplaceParent, "scan", "Scan",
                                           {0, 1}, error)))
    return 16;
  inplace.erase();
  inplaceParent.erase();
  if (succeeded(
          materializeTaskflowTiling(*source, {"scan", "Scan", 1, 2}, error)) ||
      succeeded(
          materializeTaskflowReplicas(*source, {"scan", "Scan", 0, 2}, error)))
    return 6;
  llvm::outs() << "actual normalized recurrence and serial tiling preserve "
                  "eight prefix-scan results\n";
  return 0;
}
