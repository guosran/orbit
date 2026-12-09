#include "TaskflowDialect/TaskflowOps.h"
#include "Taskflow/GraphRewriteLegality.h"
#include "Taskflow/OutputCoordinateProof.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::taskflow;

namespace {

static std::optional<int64_t> constantIndex(Value value) {
  if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>())
    return constant.value();
  return std::nullopt;
}

static FailureOr<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>>
regionFromOutputProof(const OutputCoordinateProof &proof, MemRefType baseType) {
  if (!baseType || !baseType.hasStaticShape() ||
      proof.producedLowers.size() != static_cast<size_t>(baseType.getRank()) ||
      proof.producedShape.size() != proof.producedLowers.size())
    return failure();

  SmallVector<int64_t> lower(proof.producedLowers.begin(),
                             proof.producedLowers.end());
  SmallVector<int64_t> upper(lower);
  for (auto [dimension, extent] : llvm::enumerate(proof.producedShape)) {
    if (extent <= 0 || lower[dimension] < 0 ||
        lower[dimension] > std::numeric_limits<int64_t>::max() - extent)
      return failure();
    upper[dimension] = lower[dimension] + extent;
    if (upper[dimension] > baseType.getShape()[dimension])
      return failure();
  }
  return std::make_pair(std::move(lower), std::move(upper));
}

static LogicalResult
verifyReplicaShardMetadata(TaskflowTaskOp task,
                           const OutputCoordinateProof &proof,
                           int64_t selectedAxis) {
  if (selectedAxis < 0 ||
      selectedAxis >= static_cast<int64_t>(proof.outputCounterAxes.size()))
    return failure();
  auto outputAxis =
      task->getAttrOfType<IntegerAttr>("amoeba.replica.output_shard_axis");
  auto shardAxis =
      task->getAttrOfType<IntegerAttr>("amoeba.replica.shard_axis");
  if ((outputAxis && outputAxis.getInt() != selectedAxis) ||
      (!outputAxis && (!shardAxis || shardAxis.getInt() != selectedAxis)))
    return failure();

  unsigned shardCounter = proof.outputCounterAxes[selectedAxis];
  if (shardCounter == OutputCoordinateProof::kConstantAxis ||
      shardCounter >= proof.taskLowers.size() ||
      shardCounter >= proof.taskUppers.size() || !shardAxis ||
      (outputAxis && shardAxis.getInt() != static_cast<int64_t>(shardCounter)))
    return failure();
  auto shardLower =
      task->getAttrOfType<IntegerAttr>("amoeba.replica.shard_lower");
  auto shardUpper =
      task->getAttrOfType<IntegerAttr>("amoeba.replica.shard_upper");
  if (!shardLower || !shardUpper ||
      shardLower.getInt() != proof.taskLowers[shardCounter] ||
      shardUpper.getInt() != proof.taskUppers[shardCounter])
    return failure();
  return success();
}

static Value stripTaskflowMemrefCasts(Value value) {
  while (auto cast = value.getDefiningOp<memref::CastOp>())
    value = cast.getSource();
  return value;
}

// Resolve a Taskflow dependence state to the exact storage value it forwards.
// Unsupported body aliases deliberately fail closed; this is used by the read
// completion barrier to ensure that its base state and original-root witness
// name the same memory object.
static FailureOr<Value> resolveTaskflowStorageRoot(Value value,
                                                   DenseSet<Value> &visited) {
  if (!value || !visited.insert(value).second)
    return failure();
  if (auto cast = value.getDefiningOp<memref::CastOp>())
    return resolveTaskflowStorageRoot(cast.getSource(), visited);
  if (auto channel = value.getDefiningOp<TaskflowChannelOp>())
    return resolveTaskflowStorageRoot(channel.getSource(), visited);
  if (auto join = value.getDefiningOp<TaskflowJoinOp>())
    return resolveTaskflowStorageRoot(join.getBase(), visited);
  if (auto join = value.getDefiningOp<TaskflowReadCompletionJoinOp>()) {
    if (failed(verify(join.getOperation())))
      return failure();
    return resolveTaskflowStorageRoot(join.getBaseState(), visited);
  }

  auto task = value.getDefiningOp<TaskflowTaskOp>();
  if (!task)
    return value;
  auto yield =
      dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
  if (!yield)
    return failure();
  unsigned bodyArgument = task.getBody().front().getNumArguments();
  auto read = llvm::find(task.getDoneReads(), value);
  if (read != task.getDoneReads().end()) {
    size_t resultIndex = read - task.getDoneReads().begin();
    if (resultIndex >= yield.getDoneReads().size())
      return failure();
    auto argument = dyn_cast<BlockArgument>(yield.getDoneReads()[resultIndex]);
    if (!argument || argument.getOwner() != &task.getBody().front() ||
        argument.getArgNumber() >= task.getWillReads().size())
      return failure();
    bodyArgument = argument.getArgNumber();
  } else {
    auto write = llvm::find(task.getDoneWrites(), value);
    if (write == task.getDoneWrites().end())
      return failure();
    size_t resultIndex = write - task.getDoneWrites().begin();
    if (resultIndex >= yield.getDoneWrites().size())
      return failure();
    auto argument = dyn_cast<BlockArgument>(yield.getDoneWrites()[resultIndex]);
    if (!argument || argument.getOwner() != &task.getBody().front() ||
        argument.getArgNumber() < task.getWillReads().size() ||
        argument.getArgNumber() >=
            task.getWillReads().size() + task.getWillWrites().size())
      return failure();
    bodyArgument = argument.getArgNumber();
  }
  if (bodyArgument >= task->getNumOperands())
    return failure();
  return resolveTaskflowStorageRoot(task->getOperand(bodyArgument), visited);
}

static bool taskReadResultInput(TaskflowTaskOp task, Value state,
                                unsigned &resultIndex, unsigned &inputIndex) {
  if (!task || !task.getBody().hasOneBlock())
    return false;
  auto result = llvm::find(task.getDoneReads(), state);
  auto yield =
      dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
  if (result == task.getDoneReads().end() || !yield)
    return false;
  resultIndex = static_cast<unsigned>(result - task.getDoneReads().begin());
  if (resultIndex >= yield.getDoneReads().size())
    return false;
  auto argument = dyn_cast<BlockArgument>(yield.getDoneReads()[resultIndex]);
  if (!argument || argument.getOwner() != &task.getBody().front() ||
      argument.getArgNumber() >= task.getWillReads().size() ||
      task.getOriginalReadMemrefs().size() != task.getWillReads().size())
    return false;
  inputIndex = argument.getArgNumber();
  return task.getWillReads()[inputIndex].getType() == state.getType();
}

static bool hasOnlyJoinUseThroughCasts(Value state, TaskflowJoinOp join) {
  Operation *expectedOwner = join.getOperation();
  while (auto cast = state.getDefiningOp<memref::CastOp>()) {
    if (!llvm::hasSingleElement(state.getUses()) ||
        state.use_begin()->getOwner() != expectedOwner)
      return false;
    expectedOwner = cast.getOperation();
    state = cast.getSource();
  }
  return llvm::hasSingleElement(state.getUses()) &&
         state.use_begin()->getOwner() == expectedOwner;
}

// Recursive completion proofs carry one local active set. Forged cyclic SSA
// must fail instead of recursing through completion metadata indefinitely.
static LogicalResult verifyJoinCoverage(TaskflowJoinOp join,
                                        DenseSet<Operation *> &active);
static LogicalResult verifyReadBarrier(TaskflowReadCompletionJoinOp barrier,
                                       DenseSet<Operation *> &active);

static FailureOr<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>>
stateRegion(Value state, Value expectedBase, int64_t selectedAxis,
            DenseSet<Operation *> &active) {
  // Compatible memref casts change the view type, not the storage or the
  // completion token. Do not follow subviews or other alias-producing ops.
  auto stripCasts = [](Value value) {
    while (auto cast = value.getDefiningOp<memref::CastOp>())
      value = cast.getSource();
    return value;
  };
  state = stripCasts(state);
  Value originalBase = stripCasts(expectedBase);
  if (auto join = state.getDefiningOp<TaskflowJoinOp>()) {
    if (stripCasts(join.getBase()) != originalBase ||
        failed(verifyJoinCoverage(join, active)))
      return failure();
    return std::make_pair(SmallVector<int64_t>(join.getRegionLower()),
                          SmallVector<int64_t>(join.getRegionUpper()));
  }
  auto baseType = dyn_cast<MemRefType>(expectedBase.getType());
  auto task = state.getDefiningOp<TaskflowTaskOp>();
  if (!task || !llvm::is_contained(task.getDoneWrites(), state) ||
      task.getDoneWrites().size() != task.getWillWrites().size() ||
      task.getWillWrites().size() != task.getOriginalWriteMemrefs().size())
    return failure();
  auto stateIt = llvm::find(task.getDoneWrites(), state);
  if (stateIt == task.getDoneWrites().end())
    return failure();
  const size_t writeIndex = stateIt - task.getDoneWrites().begin();
  Value writeVersion = stripCasts(task.getWillWrites()[writeIndex]);
  DenseSet<Value> forwarded;
  while (writeVersion != originalBase &&
         forwarded.insert(writeVersion).second) {
    if (auto reader = writeVersion.getDefiningOp<TaskflowTaskOp>()) {
      unsigned result = 0, input = 0;
      if (taskReadResultInput(reader, writeVersion, result, input)) {
        writeVersion = stripCasts(reader.getWillReads()[input]);
        continue;
      }
      // Ordered accumulation partitions forward a real previous write state.
      // This follows the dependence version only; the final child's actual
      // indexed stores below must still prove the complete output rectangle.
      auto write = llvm::find(reader.getDoneWrites(), writeVersion);
      if (write == reader.getDoneWrites().end())
        break;
      unsigned slot = write - reader.getDoneWrites().begin();
      auto yield = dyn_cast<TaskflowYieldOp>(
          reader.getBody().front().getTerminator());
      if (!yield || slot >= reader.getWillWrites().size() ||
          slot >= yield.getDoneWrites().size())
        break;
      auto argument = dyn_cast<BlockArgument>(yield.getDoneWrites()[slot]);
      if (!argument || argument.getOwner() != &reader.getBody().front() ||
          argument.getArgNumber() != reader.getWillReads().size() + slot)
        break;
      writeVersion = stripCasts(reader.getWillWrites()[slot]);
      continue;
    }
    if (auto barrier =
            writeVersion.getDefiningOp<TaskflowReadCompletionJoinOp>()) {
      auto kind =
          barrier->getAttrOfType<StringAttr>("orbit.read_completion.kind");
      if (!kind || kind.getValue() != "barrier" ||
          failed(verifyReadBarrier(barrier, active)))
        break;
      writeVersion = stripCasts(barrier.getBaseState());
      continue;
    }
    break;
  }
  if (writeVersion != originalBase)
    return failure();
  // The write dependence state can be a prior task's completion token while
  // the original-write operand remains its storage root. Preserve the exact
  // state-version/read-forwarding check above and independently authenticate
  // that root.
  DenseSet<Value> baseVisited, writeVisited;
  FailureOr<Value> baseRoot =
      resolveTaskflowStorageRoot(originalBase, baseVisited);
  FailureOr<Value> writeRoot = resolveTaskflowStorageRoot(
      task.getOriginalWriteMemrefs()[writeIndex], writeVisited);
  if (failed(baseRoot) || failed(writeRoot) || *baseRoot != *writeRoot)
    return failure();

  // A completion result forwards the storage named by its actual yield.
  // Equal memref types and a correct store rectangle do not prove that the
  // yielded handle denotes the declared output. Compatible casts and another
  // body argument naming the same storage remain valid aliases.
  if (!task.getBody().hasOneBlock())
    return failure();
  auto taskYield =
      dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
  if (!taskYield || writeIndex >= taskYield.getDoneWrites().size())
    return failure();
  Value yielded = stripCasts(taskYield.getDoneWrites()[writeIndex]);
  auto argument = dyn_cast<BlockArgument>(yielded);
  if (!argument || argument.getOwner() != &task.getBody().front() ||
      argument.getArgNumber() >= task->getNumOperands())
    return failure();
  DenseSet<Value> yieldedVisited;
  auto yieldedRoot = resolveTaskflowStorageRoot(
      task->getOperand(argument.getArgNumber()), yieldedVisited);
  if (failed(yieldedRoot) || *yieldedRoot != *baseRoot)
    return failure();

  // Multi-output post-Neura tasks carry one exact rectangle per completion
  // state.  A standalone join verifier must rederive that rectangle from the
  // indexed accesses for this write slot; materializer metadata is only a
  // witness which must agree with the independent proof.
  auto lowers =
      task->getAttrOfType<ArrayAttr>("amoeba.tiling.output_region_lowers");
  auto uppers =
      task->getAttrOfType<ArrayAttr>("amoeba.tiling.output_region_uppers");
  auto matchesOutputWitness = [&](ArrayRef<int64_t> lower,
                                  ArrayRef<int64_t> upper) {
    if (!lowers && !uppers)
      return true;
    if (!lowers || !uppers || lowers.size() != task.getWillWrites().size() ||
        uppers.size() != lowers.size())
      return false;
    auto claimedLower = dyn_cast<DenseI64ArrayAttr>(lowers[writeIndex]);
    auto claimedUpper = dyn_cast<DenseI64ArrayAttr>(uppers[writeIndex]);
    return claimedLower && claimedUpper &&
           llvm::equal(claimedLower.asArrayRef(), lower) &&
           llvm::equal(claimedUpper.asArrayRef(), upper);
  };
  bool publicBody = false;
  task.walk([&](Operation *operation) {
    publicBody |=
        isa<TaskflowHyperblockOp, affine::AffineForOp, scf::ForOp>(operation);
  });
  if (task.getWillWrites().size() > 1 && !publicBody) {
    auto proof = analyzeOutputCoordinates(task, selectedAxis,
                                          static_cast<unsigned>(writeIndex));
    if (!proof.proven) {
      task.emitError() << "authenticated multi-output coordinate proof failed: "
                       << proof.reason;
      return failure();
    }
    if (selectedAxis >= 0 &&
        task->hasAttr("amoeba.replica.output_counter_axes") &&
        failed(verifyReplicaShardMetadata(task, proof, selectedAxis)))
      return failure();
    auto actual = regionFromOutputProof(proof, baseType);
    if (failed(actual))
      return failure();
    if (!matchesOutputWitness(actual->first, actual->second))
      return failure();
    return std::move(*actual);
  }

  // Replica tasks carry a copied output-counter map only after the private
  // materializer has proved it from the actual Neura indexed accesses.  The
  // join verifier must independently re-derive that map; accepting the attr
  // by itself would let a forged permutation make a non-disjoint join look
  // legal.
  if (task->hasAttr("amoeba.replica.output_counter_axes")) {
    if (task.getWillWrites().size() != 1 || !baseType)
      return failure();
    auto proof = analyzeOutputCoordinates(task, selectedAxis);
    if (!proof.proven) {
      task.emitError() << "authenticated output-coordinate proof failed: "
                       << proof.reason;
      return failure();
    }
    if (proof.outputCounterAxes.size() !=
        static_cast<size_t>(baseType.getRank()))
      return failure();
    if (failed(verifyReplicaShardMetadata(task, proof, selectedAxis)))
      return failure();
    auto actual = regionFromOutputProof(proof, baseType);
    if (failed(actual))
      return failure();
    for (size_t dimension = 0; dimension < actual->first.size(); ++dimension)
      if (actual->second[dimension] <= actual->first[dimension])
        return failure();
    return std::move(*actual);
  }
  SmallVector<int64_t> lower;
  SmallVector<int64_t> upper;
  SmallVector<TaskflowCounterOp> counters;
  for (Operation &operation : task.getBody().front())
    if (auto counter = dyn_cast<TaskflowCounterOp>(&operation))
      counters.push_back(counter);
  size_t outputRank = baseType ? static_cast<size_t>(baseType.getRank()) : 0;
  if (counters.empty() && baseType && baseType.hasStaticShape()) {
    // Counter-to-loop normalization must preserve joins. Reconstruct the
    // rectangle from actual unconditional indexed stores, never copied tile
    // attributes. Tensor coordinates must be distinct direct induction values;
    // omitted reduction loops may revisit the same complete rectangle.
    struct LoopRegion {
      Operation *operation;
      Value induction;
      int64_t lower, upper;
    };
    SmallVector<LoopRegion> loops;
    memref::StoreOp outputStore;
    bool valid = true;
    Value output = task.getBody().front().getArgument(
        task.getWillReads().size() + writeIndex);
    task.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op == task.getOperation() || isa<TaskflowYieldOp>(op))
        return;
      if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
        if (!loop.hasConstantLowerBound() || !loop.hasConstantUpperBound() ||
            loop.getStepAsInt() != 1 || loop.getNumIterOperands() ||
            (!loops.empty() && !loops.back().operation->isProperAncestor(op))) {
          valid = false;
          return;
        }
        loops.push_back({op, loop.getInductionVar(),
                         loop.getConstantLowerBound(),
                         loop.getConstantUpperBound()});
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        auto lower = constantIndex(loop.getLowerBound());
        auto upper = constantIndex(loop.getUpperBound());
        auto step = constantIndex(loop.getStep());
        if (!lower || !upper || !step || *step != 1 ||
            (!loops.empty() && !loops.back().operation->isProperAncestor(op))) {
          valid = false;
          return;
        }
        loops.push_back({op, loop.getInductionVar(), *lower, *upper});
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (store.getMemRef() != output) {
          auto argument = dyn_cast<BlockArgument>(store.getMemRef());
          if (!argument || argument.getOwner() != &task.getBody().front() ||
              argument.getArgNumber() >= task->getNumOperands()) {
            valid = false;
            return;
          }
          DenseSet<Value> visited;
          auto root = resolveTaskflowStorageRoot(
              task->getOperand(argument.getArgNumber()), visited);
          if (failed(root) || !provesDistinctTaskStorage(*root, *baseRoot))
            valid = false;
          return;
        }
        if (outputStore)
          valid = false;
        outputStore = store;
      } else if (!isa<affine::AffineYieldOp, scf::YieldOp, memref::LoadOp>(
                     op) &&
                 (op->getNumRegions() || !isPure(op) ||
                  !isMemoryEffectFree(op))) {
        valid = false;
      }
    });
    if (!valid || !outputStore || loops.size() < outputRank ||
        outputStore.getIndices().size() != outputRank)
      return failure();
    DenseSet<Value> used;
    for (auto [axis, index] : llvm::enumerate(outputStore.getIndices())) {
      auto loop = llvm::find_if(
          loops, [&](auto candidate) { return candidate.induction == index; });
      if (loop == loops.end() || !used.insert(index).second ||
          !loop->operation->isProperAncestor(outputStore.getOperation()))
        return failure();
      int64_t lb = loop->lower;
      int64_t ub = loop->upper;
      if (lb < 0 || ub <= lb || ub > baseType.getDimSize(axis))
        return failure();
      lower.push_back(lb);
      upper.push_back(ub);
    }
    if (!matchesOutputWitness(lower, upper))
      return failure();
    return std::make_pair(std::move(lower), std::move(upper));
  }
  if (!baseType || counters.size() < outputRank)
    return failure();
  // Authenticate the counter chain before deriving each output dimension
  // from the actual store. Projected reduction axes are absent from the
  // completion rectangle; permutations retain their actual dimension order.
  for (auto [index, counter] : llvm::enumerate(counters)) {
    std::optional<int64_t> lb = constantIndex(counter.getLowerBound());
    std::optional<int64_t> ub = constantIndex(counter.getUpperBound());
    std::optional<int64_t> step = constantIndex(counter.getStep());
    if (!lb || !ub || !step || *step != 1 || *ub <= *lb ||
        (index == 0 && counter.getParentIndex()) ||
        (index != 0 &&
         counter.getParentIndex() != counters[index - 1].getCounterIndex()))
      return failure();
  }
  TaskflowHyperblockOp kernel;
  for (Operation &operation : task.getBody().front())
    if (auto body = dyn_cast<TaskflowHyperblockOp>(operation)) {
      if (kernel)
        return failure();
      kernel = body;
    }
  if (kernel) {
    if (!kernel.getBody().hasOneBlock() ||
        kernel.getIndices().size() != counters.size() ||
        kernel.getBody().front().getNumArguments() < outputRank)
      return failure();
    for (auto [axis, index] : llvm::enumerate(kernel.getIndices()))
      if (index != counters[axis].getCounterIndex())
        return failure();
    Value output = task.getBody().front().getArgument(
        task.getWillReads().size() + writeIndex);
    unsigned stores = 0;
    bool valid = true;
    kernel.walk([&](memref::StoreOp store) {
      if (store.getMemRef() == output) {
        ++stores;
        if (store->getBlock() != &kernel.getBody().front() ||
            store.getIndices().size() != outputRank) {
          valid = false;
          return;
        }
        DenseSet<Value> used;
        for (auto [dimension, index] : llvm::enumerate(store.getIndices())) {
          auto argument = dyn_cast<BlockArgument>(index);
          if (!argument || argument.getOwner() != &kernel.getBody().front() ||
              argument.getArgNumber() >= counters.size() ||
              !used.insert(index).second) {
            valid = false;
            return;
          }
          auto counter = counters[argument.getArgNumber()];
          int64_t lb = *constantIndex(counter.getLowerBound());
          int64_t ub = *constantIndex(counter.getUpperBound());
          if (lb < 0 || ub > baseType.getDimSize(dimension)) {
            valid = false;
            return;
          }
          lower.push_back(lb);
          upper.push_back(ub);
        }
        return;
      }
      auto argument = dyn_cast<BlockArgument>(store.getMemRef());
      if (!argument || argument.getOwner() != &task.getBody().front() ||
          argument.getArgNumber() >= task->getNumOperands()) {
        valid = false;
        return;
      }
      DenseSet<Value> visited;
      auto root = resolveTaskflowStorageRoot(
          task->getOperand(argument.getArgNumber()), visited);
      valid &= succeeded(root) && provesDistinctTaskStorage(*root, *baseRoot);
    });
    if (!valid || stores != 1)
      return failure();
  } else if (task.getWillWrites().size() > 1) {
    // Backend-specific multi-output bodies need the indexed-access provider
    // above; counter metadata alone cannot prove which slot was written.
    return failure();
  }
  if (!kernel) {
    for (auto counter : llvm::ArrayRef(counters).take_front(outputRank)) {
      lower.push_back(*constantIndex(counter.getLowerBound()));
      upper.push_back(*constantIndex(counter.getUpperBound()));
    }
  }
  if (lower.empty() || !matchesOutputWitness(lower, upper))
    return failure();
  return std::make_pair(std::move(lower), std::move(upper));
}

} // namespace

LogicalResult TaskflowTaskOp::verify() {
  if (!getBody().hasOneBlock())
    return emitOpError("requires exactly one body block");
  Block &body = getBody().front();
  SmallVector<Value> inputs(getWillReads());
  inputs.append(getWillWrites().begin(), getWillWrites().end());
  inputs.append(getValueInputs().begin(), getValueInputs().end());
  if (body.getNumArguments() != inputs.size())
    return emitOpError("body argument count must match execution inputs; "
                       "original memrefs are provenance only");
  for (auto [argument, input] : llvm::zip(body.getArguments(), inputs))
    if (argument.getType() != input.getType())
      return emitOpError("body argument type does not match execution input");
  auto yield = dyn_cast<TaskflowYieldOp>(body.getTerminator());
  if (!yield || yield->getNumOperands() != getNumResults())
    return emitOpError("yield arity must match task results");
  for (auto [result, yielded] : llvm::zip(getResults(), yield->getOperands()))
    if (result.getType() != yielded.getType())
      return emitOpError("yield type does not match task result");
  return success();
}

namespace {
static LogicalResult verifyJoinCoverage(TaskflowJoinOp join,
                                        DenseSet<Operation *> &active) {
  if (!active.insert(join.getOperation()).second)
    return join.emitOpError("contains a cyclic completion proof");
  auto cleanup =
      llvm::make_scope_exit([&] { active.erase(join.getOperation()); });
  if (join.getTileStates().size() < 2)
    return join.emitOpError("requires at least two tile states");
  auto type = dyn_cast<MemRefType>(join.getBase().getType());
  if (!type || !type.hasStaticShape() || join.getJoined().getType() != type)
    return join.emitOpError(
        "requires one static memref type for base, states, and result");
  int64_t axis = join.getAxis();
  ArrayRef<int64_t> parentLower = join.getRegionLower();
  ArrayRef<int64_t> parentUpper = join.getRegionUpper();
  if (axis < 0 || axis >= type.getRank() ||
      parentLower.size() != static_cast<size_t>(type.getRank()) ||
      parentUpper.size() != static_cast<size_t>(type.getRank()))
    return join.emitOpError("has invalid axis or parent region rank");
  for (int64_t dim = 0; dim < type.getRank(); ++dim)
    if (parentLower[dim] < 0 || parentUpper[dim] <= parentLower[dim] ||
        parentUpper[dim] > type.getShape()[dim])
      return join.emitOpError(
          "parent region is outside the static memref shape");

  SmallVector<std::pair<int64_t, int64_t>> intervals;
  llvm::SmallDenseSet<Value, 8> uniqueStates;
  for (Value state : join.getTileStates()) {
    if (state.getType() != type || !uniqueStates.insert(state).second)
      return join.emitOpError("requires distinct tile states of the base type");
    auto region = stateRegion(state, join.getBase(), axis, active);
    if (failed(region) || region->first.size() != parentLower.size() ||
        region->second.size() != parentUpper.size())
      return join.emitOpError(
          "cannot prove a tile state's static region and base");
    for (int64_t dim = 0; dim < type.getRank(); ++dim) {
      if (dim == axis)
        continue;
      if (region->first[dim] != parentLower[dim] ||
          region->second[dim] != parentUpper[dim])
        return join.emitOpError(
            "tile regions differ outside the selected axis");
    }
    intervals.push_back({region->first[axis], region->second[axis]});
  }
  llvm::sort(intervals);
  int64_t cursor = parentLower[axis];
  for (auto [lower, upper] : intervals) {
    if (lower != cursor || upper <= lower)
      return join.emitOpError("tile regions overlap or leave a gap");
    cursor = upper;
  }
  if (cursor != parentUpper[axis])
    return join.emitOpError(
        "tile regions do not exactly cover the parent region");
  return success();
}

} // namespace

LogicalResult TaskflowJoinOp::verify() {
  DenseSet<Operation *> active;
  return verifyJoinCoverage(*this, active);
}

namespace {
static LogicalResult verifyReadBarrier(TaskflowReadCompletionJoinOp barrier,
                                       DenseSet<Operation *> &active) {
  if (!active.insert(barrier.getOperation()).second)
    return barrier.emitOpError("contains a cyclic completion proof");
  auto cleanup =
      llvm::make_scope_exit([&] { active.erase(barrier.getOperation()); });
  if (auto kind =
          barrier->getAttrOfType<StringAttr>("orbit.read_completion.kind")) {
    if (kind.getValue() != "barrier" || barrier.getTileStates().size() < 2)
      return barrier.emitOpError(
          "requires a public barrier with at least two read states");
    DenseSet<Value> expectedVisited;
    auto expectedRoot =
        resolveTaskflowStorageRoot(barrier.getBaseState(), expectedVisited);
    if (failed(expectedRoot))
      return barrier.emitOpError(
          "read barrier base has no actual storage root");
    DenseSet<Operation *> readers;
    std::function<LogicalResult(Value)> collect =
        [&](Value token) -> LogicalResult {
      if (token.getType() != barrier.getBaseState().getType())
        return failure();
      if (auto nested = token.getDefiningOp<TaskflowReadCompletionJoinOp>()) {
        if (nested.getOriginalRoot() != barrier.getOriginalRoot() ||
            failed(verifyReadBarrier(nested, active)))
          return failure();
        for (Value member : nested.getTileStates())
          if (failed(collect(member)))
            return failure();
        return success();
      }
      auto task = token.getDefiningOp<TaskflowTaskOp>();
      unsigned result = 0, input = 0;
      if (!task || task->getParentRegion() != barrier->getParentRegion() ||
          !taskReadResultInput(task, token, result, input) ||
          task.getOriginalReadMemrefs()[input] != barrier.getOriginalRoot() ||
          !readers.insert(task.getOperation()).second)
        return failure();
      DenseSet<Value> visited;
      auto actualRoot =
          resolveTaskflowStorageRoot(task.getWillReads()[input], visited);
      return success(succeeded(actualRoot) && *actualRoot == *expectedRoot);
    };
    for (Value state : barrier.getTileStates())
      if (failed(collect(state)))
        return barrier.emitOpError(
            "read barrier requires distinct actual readers of "
            "one actual storage root");
    // The completion witness is real executable structure, never a bare root
    // or an integer identity. For a partition join all leaves must be readers;
    // for fission an actual stage output supplies the scheduling anchor.
    std::function<LogicalResult(Value)> anchor =
        [&](Value state) -> LogicalResult {
      state = stripTaskflowMemrefCasts(state);
      if (auto join = state.getDefiningOp<TaskflowJoinOp>()) {
        if (failed(verifyJoinCoverage(join, active)))
          return failure();
        for (Value child : join.getTileStates())
          if (failed(anchor(child)))
            return failure();
        return success();
      }
      auto task = state.getDefiningOp<TaskflowTaskOp>();
      return success(task && readers.contains(task.getOperation()) &&
                     llvm::is_contained(task.getDoneWrites(), state));
    };
    DenseSet<Value> baseVisited, rootVisited;
    auto base = resolveTaskflowStorageRoot(barrier.getBaseState(), baseVisited);
    auto root =
        resolveTaskflowStorageRoot(barrier.getOriginalRoot(), rootVisited);
    if (barrier.getJoined().getType() != barrier.getBaseState().getType() ||
        failed(base) || failed(root) || *base != *root ||
        failed(anchor(barrier.getWriteCompletion())))
      return barrier.emitOpError("read barrier has an invalid storage root or "
                                 "executable completion anchor");
    return success();
  }
  return barrier.emitOpError("requires a public read-completion barrier");
}
} // namespace

LogicalResult TaskflowReadCompletionJoinOp::verify() {
  // Public barriers assert only the conjunction of their real input tokens.
  // Completeness relative to a rewritten source is checked by source replay;
  // no replica id/count metadata is accepted as that proof.
  if ((*this)->hasAttr("orbit.read_completion.kind")) {
    DenseSet<Operation *> active;
    return verifyReadBarrier(*this, active);
  }
  if (getTileStates().size() < 2)
    return emitOpError("requires every state from at least two replicas");
  auto baseType = dyn_cast<MemRefType>(getBaseState().getType());
  auto rootType = dyn_cast<MemRefType>(getOriginalRoot().getType());
  if (!baseType || !rootType || getJoined().getType() != baseType ||
      rootType.getRank() != baseType.getRank() ||
      rootType.getElementType() != baseType.getElementType())
    return emitOpError("requires a compatible read-state, root, and result");
  if (!getOperation()->hasAttr("amoeba.semantic.completion_only") ||
      !getOperation()->hasAttr("amoeba.replica.completion_only"))
    return emitOpError("requires completion-only replica markers");

  auto writeJoin = getWriteCompletion().getDefiningOp<TaskflowJoinOp>();
  if (!writeJoin || writeJoin.getJoined() != getWriteCompletion() ||
      !writeJoin->hasAttr("amoeba.semantic.completion_only") ||
      !writeJoin->hasAttr("amoeba.replica.completion_only") ||
      failed(mlir::verify(writeJoin.getOperation())) ||
      writeJoin->getParentRegion() != getOperation()->getParentRegion() ||
      writeJoin.getTileStates().size() != getTileStates().size())
    return emitOpError(
        "must reference the verified output join for the same replica group");

  DenseMap<Operation *, std::pair<int64_t, int64_t>> outputReplicas;
  for (Value state : writeJoin.getTileStates()) {
    if (!hasOnlyJoinUseThroughCasts(state, writeJoin))
      return emitOpError("output completion state has an unexpected SSA user");
    TaskflowTaskOp task =
        stripTaskflowMemrefCasts(state).getDefiningOp<TaskflowTaskOp>();
    if (!task ||
        !llvm::is_contained(task.getDoneWrites(),
                            stripTaskflowMemrefCasts(state)) ||
        task->getParentRegion() != getOperation()->getParentRegion())
      return emitOpError("output join must contain direct replica done-writes");
    auto id = task->getAttrOfType<IntegerAttr>("amoeba.replica.id");
    auto count = task->getAttrOfType<IntegerAttr>("amoeba.replica.count");
    auto parent = task->getAttrOfType<StringAttr>("amoeba.replica.parent_task");
    if (!id || !count || !parent || parent.getValue().empty() ||
        id.getInt() < 0 || id.getInt() >= count.getInt() ||
        count.getInt() != static_cast<int64_t>(getTileStates().size()) ||
        !outputReplicas
             .insert(
                 std::make_pair(task.getOperation(),
                                std::make_pair(id.getInt(), count.getInt())))
             .second)
      return emitOpError("output join has incomplete replica identity");
  }

  DenseSet<Operation *> readReplicas;
  DenseSet<int64_t> readIds;
  std::optional<unsigned> commonResultIndex;
  std::optional<unsigned> commonInputIndex;
  std::optional<std::string> commonParent;
  DenseSet<int64_t> readCounts;
  for (Value state : getTileStates()) {
    if (state.getType() != baseType ||
        !llvm::hasSingleElement(state.getUses()) ||
        state.use_begin()->getOwner() != getOperation())
      return emitOpError("requires unique direct read-completion states");
    TaskflowTaskOp task = state.getDefiningOp<TaskflowTaskOp>();
    unsigned resultIndex = 0, inputIndex = 0;
    if (!task || task->getParentRegion() != getOperation()->getParentRegion() ||
        !taskReadResultInput(task, state, resultIndex, inputIndex) ||
        task.getDoneReads().size() != 1 || resultIndex != 0 ||
        task.getWillReads()[inputIndex] != getBaseState() ||
        task.getOriginalReadMemrefs()[inputIndex] != getOriginalRoot() ||
        !readReplicas.insert(task.getOperation()).second)
      return emitOpError(
          "read state does not preserve one exact will_reads version and root");
    auto output = outputReplicas.find(task.getOperation());
    auto id = task->getAttrOfType<IntegerAttr>("amoeba.replica.id");
    auto count = task->getAttrOfType<IntegerAttr>("amoeba.replica.count");
    auto parent = task->getAttrOfType<StringAttr>("amoeba.replica.parent_task");
    if (output == outputReplicas.end() || !id || !count || !parent ||
        output->second.first != id.getInt() ||
        output->second.second != count.getInt() ||
        !readIds.insert(id.getInt()).second)
      return emitOpError(
          "read completion and output joins contain different replica tasks");
    if (!commonResultIndex)
      commonResultIndex = resultIndex;
    if (!commonInputIndex)
      commonInputIndex = inputIndex;
    if (!commonParent)
      commonParent = parent.getValue().str();
    if (*commonResultIndex != resultIndex || *commonInputIndex != inputIndex ||
        *commonParent != parent.getValue().str())
      return emitOpError(
          "replicas disagree on read-result slot, input slot, or parent");
    readCounts.insert(static_cast<int64_t>(task.getDoneReads().size()));
  }
  if (readReplicas.size() != outputReplicas.size() ||
      readIds.size() != getTileStates().size() || readCounts.size() != 1)
    return emitOpError(
        "read completion does not cover the complete output replica set");

  DenseSet<Value> baseVisited, rootVisited;
  FailureOr<Value> baseRoot =
      resolveTaskflowStorageRoot(getBaseState(), baseVisited);
  FailureOr<Value> originalRoot =
      resolveTaskflowStorageRoot(getOriginalRoot(), rootVisited);
  if (failed(baseRoot) || failed(originalRoot) || *baseRoot != *originalRoot)
    return emitOpError(
        "base read state and original storage root do not resolve identically");
  return success();
}

//===----------------------------------------------------------------------===//
// TaskflowTaskOp
//===----------------------------------------------------------------------===//

ParseResult TaskflowTaskOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parses optional task name: @Task_0.
  StringAttr task_name;
  if (succeeded(parser.parseOptionalSymbolName(task_name))) {
    result.addAttribute("task_name", task_name);
  }

  // Parses will_reads(%arg0, %arg1 : memref<?xi32>, memref<?xi32>).
  SmallVector<OpAsmParser::UnresolvedOperand> read_operands;
  SmallVector<Type> read_types;
  if (succeeded(parser.parseOptionalKeyword("will_reads"))) {
    if (parser.parseLParen() || parser.parseOperandList(read_operands) ||
        parser.parseColonTypeList(read_types) || parser.parseRParen())
      return failure();
  }

  // Parses will_writes(%arg5 : memref<?xi32>).
  SmallVector<OpAsmParser::UnresolvedOperand> write_operands;
  SmallVector<Type> write_types;
  if (succeeded(parser.parseOptionalKeyword("will_writes"))) {
    if (parser.parseLParen() || parser.parseOperandList(write_operands) ||
        parser.parseColonTypeList(write_types) || parser.parseRParen())
      return failure();
  }

  // Parses value_inputs: value_inputs(%scalar : i32).
  SmallVector<OpAsmParser::UnresolvedOperand> value_operands;
  SmallVector<Type> value_types;
  if (succeeded(parser.parseOptionalKeyword("value_inputs"))) {
    if (parser.parseLParen() || parser.parseOperandList(value_operands) ||
        parser.parseColonTypeList(value_types) || parser.parseRParen())
      return failure();
  }

  // Parses original memrefs with explicit types:
  // [original_read_memrefs(%arg0, %arg1 : type1, type2),
  // original_write_memrefs(%arg5 : type3)].
  SmallVector<OpAsmParser::UnresolvedOperand> original_read_operands;
  SmallVector<Type> original_read_types;
  SmallVector<OpAsmParser::UnresolvedOperand> original_write_operands;
  SmallVector<Type> original_write_types;

  if (succeeded(parser.parseOptionalLSquare())) {
    // original_read_memrefs with types.
    if (succeeded(parser.parseOptionalKeyword("original_read_memrefs"))) {
      if (parser.parseLParen() ||
          parser.parseOperandList(original_read_operands) ||
          parser.parseColonTypeList(original_read_types) ||
          parser.parseRParen())
        return failure();
    }

    // optional comma.
    (void)parser.parseOptionalComma();

    // original_write_memrefs with types.
    if (succeeded(parser.parseOptionalKeyword("original_write_memrefs"))) {
      if (parser.parseLParen() ||
          parser.parseOperandList(original_write_operands) ||
          parser.parseColonTypeList(original_write_types) ||
          parser.parseRParen())
        return failure();
    }

    if (parser.parseRSquare())
      return failure();
  }

  // Validates operand/type count match.
  if (read_operands.size() != read_types.size() ||
      write_operands.size() != write_types.size() ||
      value_operands.size() != value_types.size() ||
      original_read_operands.size() != original_read_types.size() ||
      original_write_operands.size() != original_write_types.size()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "operand and type count mismatch");
  }

  // Resolves all operands.
  if (parser.resolveOperands(read_operands, read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(write_operands, write_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(value_operands, value_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(original_read_operands, original_read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(original_write_operands, original_write_types,
                             parser.getCurrentLocation(), result.operands))
    return failure();

  // Parses optional attributes.
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Parses function type: : (...) -> (...).
  FunctionType func_type;
  if (parser.parseColon() || parser.parseType(func_type))
    return failure();

  // Adds result types.
  result.addTypes(func_type.getResults());

  // Parses region.
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, /*args=*/{}, /*argTypes=*/{})) {
    return failure();
  }

  // Adds operand segment sizes.
  result.addAttribute(
      "operandSegmentSizes",
      parser.getBuilder().getDenseI32ArrayAttr(
          {static_cast<int32_t>(read_operands.size()),
           static_cast<int32_t>(write_operands.size()),
           static_cast<int32_t>(value_operands.size()),
           static_cast<int32_t>(original_read_operands.size()),
           static_cast<int32_t>(original_write_operands.size())}));

  // Adds result segment sizes. Read/write outputs are inferred from the
  // terminator, because multiple will_writes states may map to a single
  // done_writes state.
  size_t num_read_outputs = 0;
  size_t num_write_outputs = 0;
  if (!body->empty()) {
    if (auto yield_op =
            dyn_cast<TaskflowYieldOp>(body->front().getTerminator())) {
      num_read_outputs = yield_op.getDoneReads().size();
      num_write_outputs = yield_op.getDoneWrites().size();
    }
  }

  size_t num_value_outputs = 0;
  size_t total_memref_results = 0;
  for (Type t : func_type.getResults()) {
    if (isa<MemRefType>(t)) {
      total_memref_results++;
    } else {
      num_value_outputs++;
    }
  }
  if (total_memref_results != num_read_outputs + num_write_outputs) {
    return parser.emitError(parser.getCurrentLocation(),
                            "taskflow.yield memref result count does not "
                            "match task function result type");
  }
  result.addAttribute("resultSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(num_read_outputs),
                           static_cast<int32_t>(num_write_outputs),
                           static_cast<int32_t>(num_value_outputs)}));

  return success();
}

void TaskflowTaskOp::print(OpAsmPrinter &printer) {
  // Prints task name.
  printer << " @" << getTaskName();

  // Prints will_reads.
  if (!getWillReads().empty()) {
    printer << " will_reads(";
    llvm::interleaveComma(getWillReads(), printer);
    printer << " : ";
    llvm::interleaveComma(getWillReads().getTypes(), printer);
    printer << ")";
  }

  // Prints will_writes.
  if (!getWillWrites().empty()) {
    printer << " will_writes(";
    llvm::interleaveComma(getWillWrites(), printer);
    printer << " : ";
    llvm::interleaveComma(getWillWrites().getTypes(), printer);
    printer << ")";
  }

  // Prints value_inputs.
  if (!getValueInputs().empty()) {
    printer << " value_inputs(";
    llvm::interleaveComma(getValueInputs(), printer);
    printer << " : ";
    llvm::interleaveComma(getValueInputs().getTypes(), printer);
    printer << ")";
  }

  // Prints original memrefs with types.
  if (!getOriginalReadMemrefs().empty() || !getOriginalWriteMemrefs().empty()) {
    printer << " [";

    if (!getOriginalReadMemrefs().empty()) {
      printer << "original_read_memrefs(";
      llvm::interleaveComma(getOriginalReadMemrefs(), printer);
      printer << " : ";
      llvm::interleaveComma(getOriginalReadMemrefs().getTypes(), printer);
      printer << ")";
    }

    if (!getOriginalReadMemrefs().empty() && !getOriginalWriteMemrefs().empty())
      printer << ", ";

    if (!getOriginalWriteMemrefs().empty()) {
      printer << "original_write_memrefs(";
      llvm::interleaveComma(getOriginalWriteMemrefs(), printer);
      printer << " : ";
      llvm::interleaveComma(getOriginalWriteMemrefs().getTypes(), printer);
      printer << ")";
    }

    printer << "]";
  }

  // Prints attributes (skip operandSegmentSizes, resultSegmentSizes,
  // task_name).
  SmallVector<StringRef> elidedAttrs = {"operandSegmentSizes",
                                        "resultSegmentSizes", "task_name"};
  printer.printOptionalAttrDict((*this)->getAttrs(), elidedAttrs);

  // Prints function type.
  printer << " : (";
  llvm::interleaveComma(llvm::concat<const Type>(getWillReads().getTypes(),
                                                 getWillWrites().getTypes(),
                                                 getValueInputs().getTypes()),
                        printer);
  printer << ") -> (";
  llvm::interleaveComma(llvm::concat<const Type>(getDoneReads().getTypes(),
                                                 getDoneWrites().getTypes(),
                                                 getValueOutputs().getTypes()),
                        printer);
  printer << ")";

  // Prints region.
  printer << " ";
  printer.printRegion(getBody(), /*printEntryBlockArgs=*/true);
}

//===----------------------------------------------------------------------===//
// TaskflowYieldOp
//===----------------------------------------------------------------------===//

ParseResult TaskflowYieldOp::parse(OpAsmParser &parser,
                                   OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand> read_operands;
  SmallVector<Type> read_types;
  SmallVector<OpAsmParser::UnresolvedOperand> write_operands;
  SmallVector<Type> write_types;
  SmallVector<OpAsmParser::UnresolvedOperand> value_operands;
  SmallVector<Type> value_types;

  // Parses done_reads (WAR dependency passthrough).
  if (succeeded(parser.parseOptionalKeyword("done_reads"))) {
    if (parser.parseLParen() || parser.parseOperandList(read_operands) ||
        parser.parseColonTypeList(read_types) || parser.parseRParen())
      return failure();
  }

  // Parses done_writes.
  if (succeeded(parser.parseOptionalKeyword("done_writes"))) {
    if (parser.parseLParen() || parser.parseOperandList(write_operands) ||
        parser.parseColonTypeList(write_types) || parser.parseRParen())
      return failure();
  }

  // Parses values.
  if (succeeded(parser.parseOptionalKeyword("values"))) {
    if (parser.parseLParen() || parser.parseOperandList(value_operands) ||
        parser.parseColonTypeList(value_types) || parser.parseRParen())
      return failure();
  }

  if (parser.resolveOperands(read_operands, read_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(write_operands, write_types,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(value_operands, value_types,
                             parser.getCurrentLocation(), result.operands))
    return failure();

  result.addAttribute("operandSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(read_operands.size()),
                           static_cast<int32_t>(write_operands.size()),
                           static_cast<int32_t>(value_operands.size())}));

  return success();
}

void TaskflowYieldOp::print(OpAsmPrinter &printer) {
  if (!getDoneReads().empty()) {
    printer << " done_reads(";
    llvm::interleaveComma(getDoneReads(), printer);
    printer << " : ";
    llvm::interleaveComma(getDoneReads().getTypes(), printer);
    printer << ")";
  }

  if (!getDoneWrites().empty()) {
    printer << " done_writes(";
    llvm::interleaveComma(getDoneWrites(), printer);
    printer << " : ";
    llvm::interleaveComma(getDoneWrites().getTypes(), printer);
    printer << ")";
  }

  if (!getValueResults().empty()) {
    printer << " values(";
    llvm::interleaveComma(getValueResults(), printer);
    printer << " : ";
    llvm::interleaveComma(getValueResults().getTypes(), printer);
    printer << ")";
  }
}
