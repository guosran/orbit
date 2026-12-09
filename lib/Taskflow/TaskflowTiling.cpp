#include "Taskflow/TaskflowReplica.h"
//===- TileTaskPass.cpp - Static counter-domain task tiling -----*- C++ -*-===//
//
// Splits a canonical pre-lowering Taskflow task into exactly k tasks along
// one counter axis. Each part retains the counter chain and hyperblock. The
// selected intervals are disjoint and a taskflow.join combines their states.
//
//===----------------------------------------------------------------------===//

#include "Taskflow/GraphRewriteLegality.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>
#include <limits>
#include <string>

using namespace mlir;
using namespace mlir::taskflow;

namespace {

constexpr StringLiteral kParentTaskAttr = "amoeba.tiling.parent_task";
constexpr StringLiteral kAxisAttr = "amoeba.tiling.axis";
constexpr StringLiteral kFactorAttr = "amoeba.tiling.factor";
constexpr StringLiteral kPartIndexAttr = "amoeba.tiling.part_index";
constexpr StringLiteral kOriginalRangeAttr = "amoeba.tiling.original_range";
constexpr StringLiteral kDerivedRangeAttr = "amoeba.tiling.derived_range";

struct TilePlan {
  TaskflowTaskOp task;
  SmallVector<TaskflowCounterOp> counters;
  TaskflowHyperblockOp hyperblock;
  SmallVector<SmallVector<unsigned>> outputCoordinates;
  SmallVector<bool> inputAxes;
  bool ordered = false;
  int64_t axis = 0;
  int64_t factor = 0;
  int64_t lower = 0;
  int64_t upper = 0;
  orbit::taskflow::TaskflowDomainPartitionKind kind =
      orbit::taskflow::TaskflowDomainPartitionKind::Tiling;
};

static LogicalResult reject(Operation *operation, const Twine &message) {
  operation->emitError(message);
  return failure();
}

static bool isStructuralOrLineageAttribute(StringRef name) {
  return name == "operandSegmentSizes" || name == "resultSegmentSizes" ||
         name == "operand_segment_sizes" || name == "result_segment_sizes" ||
         name == "task_name" || name.starts_with("amoeba.tiling.") ||
         name.starts_with("amoeba.fission.") ||
         name.starts_with("orbit.replica.") || name == "orbit.placement";
}

static std::optional<int64_t> constantIndex(Value value) {
  if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>())
    return constant.value();
  return std::nullopt;
}

static bool isNoAliasFunctionArgument(Value value) {
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument)
    return false;
  auto function =
      dyn_cast_or_null<func::FuncOp>(argument.getOwner()->getParentOp());
  return function && argument.getOwner() == &function.getBody().front() &&
         mlir::taskflow::hasNoAliasTaskFunctionArgument(
             function, argument.getArgNumber());
}

static bool provesDistinctStorage(Value lhs, Value rhs) {
  if (lhs == rhs)
    return false;
  Operation *lhsDefinition = lhs.getDefiningOp();
  Operation *rhsDefinition = rhs.getDefiningOp();
  bool lhsAllocation =
      lhsDefinition && isa<memref::AllocOp, memref::AllocaOp>(lhsDefinition);
  bool rhsAllocation =
      rhsDefinition && isa<memref::AllocOp, memref::AllocaOp>(rhsDefinition);
  if (lhsAllocation && rhsAllocation)
    return lhsDefinition != rhsDefinition;
  if (lhsAllocation && isNoAliasFunctionArgument(rhs))
    return true;
  if (rhsAllocation && isNoAliasFunctionArgument(lhs))
    return true;
  return isNoAliasFunctionArgument(lhs) && isNoAliasFunctionArgument(rhs);
}

// Authenticate provenance against the actual execution-state forwarding chain.
// Equal types and user-provided original_memrefs are not a no-alias proof.
static Value executionStorageRoot(Value value, llvm::DenseSet<Value> &active) {
  if (!value || !active.insert(value).second)
    return Value();
  if (auto cast = value.getDefiningOp<memref::CastOp>())
    return executionStorageRoot(cast.getSource(), active);
  if (auto join = value.getDefiningOp<TaskflowJoinOp>())
    return executionStorageRoot(join.getBase(), active);
  if (auto barrier = value.getDefiningOp<TaskflowReadCompletionJoinOp>())
    return executionStorageRoot(barrier.getBaseState(), active);
  if (auto channel = value.getDefiningOp<TaskflowChannelOp>())
    return executionStorageRoot(channel.getSource(), active);
  auto task = value.getDefiningOp<TaskflowTaskOp>();
  if (!task)
    return value;
  auto yield = dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
  if (!yield)
    return Value();
  Value forwarded;
  auto read = llvm::find(task.getDoneReads(), value);
  if (read != task.getDoneReads().end()) {
    auto slot = read - task.getDoneReads().begin();
    if (slot >= static_cast<int64_t>(yield.getDoneReads().size()))
      return Value();
    forwarded = yield.getDoneReads()[slot];
  } else {
    auto write = llvm::find(task.getDoneWrites(), value);
    if (write == task.getDoneWrites().end())
      return Value();
    auto slot = write - task.getDoneWrites().begin();
    if (slot >= static_cast<int64_t>(yield.getDoneWrites().size()))
      return Value();
    forwarded = yield.getDoneWrites()[slot];
  }
  auto argument = dyn_cast<BlockArgument>(forwarded);
  if (!argument || argument.getOwner() != &task.getBody().front() ||
      argument.getArgNumber() >= task.getWillReads().size() +
                                     task.getWillWrites().size())
    return Value();
  return executionStorageRoot(task->getOperand(argument.getArgNumber()), active);
}

static FailureOr<TilePlan> analyzeTask(TaskflowTaskOp task, int64_t axis,
                                       int64_t factor) {
  if (!task || !task.getBody().hasOneBlock())
    return failure();
  std::string contractError;
  if (failed(orbit::taskflow::validateTaskflowReplicaContract(task,
                                                              contractError)))
    return reject(task, contractError);
  for (NamedAttribute attribute : task->getAttrs()) {
    StringRef name = attribute.getName().strref();
    if ((name == "dlp_replicable" || name == "runtime_managable") &&
        isa<BoolAttr>(attribute.getValue()))
      continue;
    if (!isStructuralOrLineageAttribute(name))
      return reject(task, Twine("tiling rejects unsupported task state '") +
                              attribute.getName().getValue() + "'");
  }
  if (task.getWillWrites().empty() ||
      task.getDoneWrites().size() != task.getWillWrites().size() ||
      task.getOriginalWriteMemrefs().size() != task.getWillWrites().size() ||
      task.getDoneReads().size() > task.getWillReads().size() ||
      task.getOriginalReadMemrefs().size() != task.getWillReads().size())
    return reject(task, "tiling requires matched output states, canonical "
                        "read completions");

  if (mlir::taskflow::isNamedControlPredecessor(task))
    return reject(task,
                  "tiling rejects tasks named by unsupported control edges");

  TilePlan plan;
  plan.task = task;
  plan.axis = axis;
  plan.factor = factor;
  for (Operation &operation : task.getBody().front()) {
    if (auto counter = dyn_cast<TaskflowCounterOp>(&operation)) {
      plan.counters.push_back(counter);
      continue;
    }
    if (auto hyperblock = dyn_cast<TaskflowHyperblockOp>(&operation)) {
      if (plan.hyperblock)
        return reject(task, "tiling requires exactly one hyperblock");
      plan.hyperblock = hyperblock;
      continue;
    }
    if (isa<TaskflowYieldOp, arith::ConstantOp>(&operation))
      continue;
    return reject(task,
                  "tiling requires canonical counters and one hyperblock");
  }
  if (!plan.hyperblock || plan.counters.empty() || axis < 0 ||
      axis >= static_cast<int64_t>(plan.counters.size()) || factor < 2)
    return reject(
        task, "tiling requires a valid static counter axis and factor >= 2");

  for (auto [index, counter] : llvm::enumerate(plan.counters)) {
    std::optional<int64_t> lower = constantIndex(counter.getLowerBound());
    std::optional<int64_t> upper = constantIndex(counter.getUpperBound());
    std::optional<int64_t> step = constantIndex(counter.getStep());
    if (!lower || !upper || !step || *step != 1 || *upper <= *lower ||
        (*lower < 0 && *upper > std::numeric_limits<int64_t>::max() + *lower))
      return reject(counter, "tiling requires constant unit-step counters");
    if ((index == 0 && counter.getParentIndex()) ||
        (index != 0 && counter.getParentIndex() !=
                           plan.counters[index - 1].getCounterIndex()))
      return reject(counter, "tiling requires one ordered counter chain");
  }
  if (plan.hyperblock.getIndices().size() != plan.counters.size())
    return reject(plan.hyperblock,
                  "hyperblock indices must match the counter chain");
  for (auto [index, value] : llvm::enumerate(plan.hyperblock.getIndices()))
    if (value != plan.counters[index].getCounterIndex())
      return reject(plan.hyperblock,
                    "hyperblock indices must match the counter chain");
  if (!plan.hyperblock.getIterArgs().empty() && axis != 0)
    return reject(
        plan.hyperblock,
        "recurrence tiling must preserve outermost lexicographic intervals");

  // Derive tensor coordinates from actual accesses. Output partitions use a
  // disjoint interval join; accumulation axes instead require ordered state
  // handoff and never manufacture a parallel partial-reduction combiner.
  Block &taskBody = task.getBody().front();
  Block &kernel = plan.hyperblock.getBody().front();
  unsigned expectedArguments = task.getWillReads().size() +
                               task.getWillWrites().size() +
                               task.getValueInputs().size();
  auto yield = dyn_cast<TaskflowYieldOp>(taskBody.getTerminator());
  auto kernelYield =
      dyn_cast<TaskflowHyperblockYieldOp>(kernel.getTerminator());
  if (taskBody.getNumArguments() != expectedArguments ||
      kernel.getNumArguments() !=
          plan.counters.size() + plan.hyperblock.getIterArgs().size() ||
      !yield || yield.getDoneReads().size() != task.getDoneReads().size() ||
      !llvm::equal(yield.getDoneReads(), taskBody.getArguments().take_front(
                                             task.getDoneReads().size())) ||
      (!yield.getValueResults().empty() &&
       !llvm::equal(yield.getValueResults(), plan.hyperblock.getResults())) ||
      !llvm::equal(yield.getDoneWrites(), taskBody.getArguments().slice(
                                              task.getWillReads().size(),
                                              task.getWillWrites().size())) ||
      !kernelYield ||
      kernelYield.getIterArgsNext().size() !=
          plan.hyperblock.getIterArgs().size() ||
      plan.hyperblock.getNumResults() != plan.hyperblock.getIterArgs().size() ||
      !llvm::equal(kernelYield.getResults(), kernelYield.getIterArgsNext()))
    return reject(task,
                  "tiling requires direct output state and counter yields");
  SmallVector<bool> hasStore(task.getWillWrites().size(), false);
  plan.outputCoordinates.resize(task.getWillWrites().size());
  plan.inputAxes.assign(plan.counters.size(), false);
  auto coordinates = [&](ValueRange indices, Value memory,
                         SmallVectorImpl<unsigned> &axes) -> bool {
    auto type = dyn_cast<MemRefType>(memory.getType());
    if (!type || !type.hasStaticShape() || !type.getLayout().isIdentity() ||
        indices.size() != static_cast<size_t>(type.getRank()))
      return false;
    llvm::SmallDenseSet<unsigned> used;
    for (auto [dimension, index] : llvm::enumerate(indices)) {
      auto argument = dyn_cast<BlockArgument>(index);
      if (!argument || argument.getOwner() != &kernel ||
          argument.getArgNumber() >= plan.counters.size() ||
          !used.insert(argument.getArgNumber()).second)
        return false;
      unsigned counterAxis = argument.getArgNumber();
      int64_t lower = *constantIndex(plan.counters[counterAxis].getLowerBound());
      int64_t upper = *constantIndex(plan.counters[counterAxis].getUpperBound());
      if (lower < 0 || upper > type.getDimSize(dimension))
        return false;
      axes.push_back(counterAxis);
    }
    return true;
  };
  struct ReadAccess { unsigned slot; SmallVector<unsigned> axes; };
  SmallVector<ReadAccess> reads;
  for (Operation &operation : kernel.without_terminator()) {
    if (operation.getNumRegions())
      return reject(task, "tiling rejects nested regions and unknown effects");
    if (auto load = dyn_cast<memref::LoadOp>(&operation)) {
      auto source = dyn_cast<BlockArgument>(load.getMemRef());
      SmallVector<unsigned> axes;
      if (!source || source.getOwner() != &taskBody ||
          source.getArgNumber() >= task.getWillReads().size() +
                                        task.getWillWrites().size() ||
          !coordinates(load.getIndices(), load.getMemRef(), axes))
        return reject(task, "tiling requires direct bounded coordinate loads");
      if (source.getArgNumber() < task.getWillReads().size())
        for (unsigned inputAxis : axes)
          plan.inputAxes[inputAxis] = true;
      reads.push_back({source.getArgNumber(), std::move(axes)});
    } else if (auto store = dyn_cast<memref::StoreOp>(&operation)) {
      auto output = dyn_cast<BlockArgument>(store.getMemRef());
      SmallVector<unsigned> axes;
      if (!output || output.getOwner() != &taskBody ||
          output.getArgNumber() < task.getWillReads().size() ||
          output.getArgNumber() >= task.getWillReads().size() +
                                        task.getWillWrites().size() ||
          !coordinates(store.getIndices(), store.getMemRef(), axes))
        return reject(task, "tiling requires direct bounded output coordinates");
      unsigned slot = output.getArgNumber() - task.getWillReads().size();
      if (hasStore[slot])
        return reject(task, "tiling requires one unconditional store per output");
      hasStore[slot] = true;
      plan.outputCoordinates[slot] = std::move(axes);
    } else if (!isPure(&operation) || !isMemoryEffectFree(&operation)) {
      return reject(task, "tiling rejects nested regions and unknown effects");
    }
    for (Value operand : operation.getOperands())
      if (isa<BaseMemRefType>(operand.getType()) &&
          !isa<memref::LoadOp, memref::StoreOp>(&operation))
        return reject(task, "tiling rejects unsupported memory aliases");
  }
  if (!llvm::all_of(hasStore, [](bool stored) { return stored; }))
    return reject(task, "tiling requires an actual store to its output");
  bool anyPartitioned = false, allPartitioned = true;
  for (const auto &axes : plan.outputCoordinates) {
    bool selected = llvm::is_contained(axes, static_cast<unsigned>(axis));
    anyPartitioned |= selected;
    allPartitioned &= selected;
  }
  if (anyPartitioned != allPartitioned)
    return reject(task, "tiling requires a common disjoint or ordered output axis");
  plan.ordered = !allPartitioned;
  if (plan.ordered)
    for (int64_t outer = 0; outer < axis; ++outer) {
      if (llvm::is_contained(plan.outputCoordinates.front(),
                             static_cast<unsigned>(outer)))
        continue;
      auto counter = plan.counters[outer];
      if (*constantIndex(counter.getUpperBound()) -
              *constantIndex(counter.getLowerBound()) > 1)
        return reject(task, "ordered tiling must select the outermost "
                            "nontrivial reduction axis");
    }
  // Reordering independent output coordinates around a reduction tile is safe
  // only when all colliding writes name the same complete output coordinate.
  for (const auto &axes : plan.outputCoordinates)
    if (axes != plan.outputCoordinates.front())
      return reject(task, "tiling requires identical coordinate maps across outputs");
  SmallVector<Value> states(task.getWillReads());
  llvm::append_range(states, task.getWillWrites());
  SmallVector<Value> roots(task.getOriginalReadMemrefs());
  llvm::append_range(roots, task.getOriginalWriteMemrefs());
  for (auto [state, root] : llvm::zip(states, roots)) {
    llvm::DenseSet<Value> stateActive, rootActive;
    Value actual = executionStorageRoot(state, stateActive);
    Value original = executionStorageRoot(root, rootActive);
    if (state.getType() != root.getType() || !actual || !original ||
        actual != original)
      return reject(task, "tiling state and original storage roots differ");
  }
  for (size_t first = 0; first < task.getOriginalWriteMemrefs().size(); ++first)
    for (size_t second = first + 1;
         second < task.getOriginalWriteMemrefs().size(); ++second)
      if (!provesDistinctStorage(task.getOriginalWriteMemrefs()[first],
                                 task.getOriginalWriteMemrefs()[second]))
        return reject(task, "different output slots require distinct storage");
  for (size_t first = 0; first < roots.size(); ++first)
    for (size_t second = first + 1; second < roots.size(); ++second)
      if (roots[first] != roots[second] &&
          !provesDistinctStorage(roots[first], roots[second]))
        return reject(task, "tiling requires identical coordinate roots or "
                            "proven distinct storage");
  for (const auto &read : reads)
    for (auto [output, axes] : llvm::enumerate(plan.outputCoordinates)) {
      unsigned outputSlot = task.getWillReads().size() + output;
      if (roots[read.slot] != roots[outputSlot])
        continue;
      if (read.axes != axes)
        return reject(task, "tiling rejects cross-coordinate output feedback");
      // Direct loads through output-only slots are certified only for a real
      // accumulation domain; pointwise tasks must declare their read state.
      if (read.slot >= task.getWillReads().size() &&
          axes.size() == plan.counters.size())
        return reject(task, "tiling requires declared pointwise input reads");
    }

  TaskflowCounterOp selected = plan.counters[axis];
  plan.lower = *constantIndex(selected.getLowerBound());
  plan.upper = *constantIndex(selected.getUpperBound());
  if (factor > plan.upper - plan.lower)
    return reject(task, "tiling factor must not exceed the selected extent");
  return plan;
}

static std::string partName(const TilePlan &plan, int64_t index) {
  bool replica =
      plan.kind ==
      orbit::taskflow::TaskflowDomainPartitionKind::IndependentReplicas;
  TaskflowTaskOp task = plan.task;
  return (Twine(task.getTaskName()) + (replica ? ".replica." : ".tile.") +
          Twine(plan.axis) + "." + Twine(index))
      .str();
}

static TaskflowTaskOp createPart(OpBuilder &builder, TilePlan &plan,
                                 int64_t partIndex, int64_t partLower,
                                 int64_t partUpper,
                                 ValueRange previousCarries,
                                 ValueRange previousWrites) {
  TaskflowTaskOp source = plan.task;
  std::string name = partName(plan, partIndex);
  SmallVector<Value> valueInputs(source.getValueInputs());
  llvm::append_range(valueInputs, previousCarries);
  TaskflowTaskOp part = builder.create<TaskflowTaskOp>(
      source.getLoc(), source.getDoneReads().getTypes(),
      source.getDoneWrites().getTypes(), plan.hyperblock.getResultTypes(),
      source.getWillReads(),
      previousWrites.empty() ? source.getWillWrites() : previousWrites, valueInputs,
      builder.getStringAttr(name), source.getOriginalReadMemrefs(),
      source.getOriginalWriteMemrefs());
  Block *body = new Block();
  part.getBody().push_back(body);
  IRMapping mapping;
  Block &sourceBody = source.getBody().front();
  for (auto [index, operand] : llvm::enumerate(source->getOperands())) {
    if (index >= sourceBody.getNumArguments())
      break;
    BlockArgument argument =
        body->addArgument(operand.getType(), source.getLoc());
    mapping.map(sourceBody.getArgument(index), argument);
  }
  SmallVector<Value> carryArguments;
  for (Value previous : previousCarries)
    carryArguments.push_back(
        body->addArgument(previous.getType(), source.getLoc()));
  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);
  for (Operation &operation : sourceBody) {
    if (!isa<TaskflowYieldOp>(&operation))
      bodyBuilder.clone(operation, mapping);
  }
  TaskflowHyperblockOp clonedHyperblock;
  for (Operation &operation : *body)
    if (auto candidate = dyn_cast<TaskflowHyperblockOp>(operation))
      clonedHyperblock = candidate;
  if (!carryArguments.empty())
    clonedHyperblock.getIterArgsMutable().assign(carryArguments);
  SmallVector<TaskflowCounterOp> clonedCounters;
  for (Operation &operation : *body)
    if (auto counter = dyn_cast<TaskflowCounterOp>(&operation))
      clonedCounters.push_back(counter);
  if (clonedCounters.size() != plan.counters.size())
    llvm_unreachable("validated counter chain changed while cloning");
  bodyBuilder.setInsertionPoint(clonedCounters[plan.axis]);
  Value lower =
      bodyBuilder.create<arith::ConstantIndexOp>(source.getLoc(), partLower);
  Value upper =
      bodyBuilder.create<arith::ConstantIndexOp>(source.getLoc(), partUpper);
  clonedCounters[plan.axis].getLowerBoundMutable().assign(lower);
  clonedCounters[plan.axis].getUpperBoundMutable().assign(upper);
  bodyBuilder.setInsertionPointToEnd(body);
  bodyBuilder.create<TaskflowYieldOp>(
      source.getLoc(),
      body->getArguments().take_front(source.getDoneReads().size()),
      body->getArguments().slice(source.getWillReads().size(),
                                 source.getWillWrites().size()),
      clonedHyperblock.getResults());
  for (StringRef name : {"dlp_replicable", "runtime_managable"})
    if (Attribute value = source->getAttr(name))
      part->setAttr(name, value);
  orbit::taskflow::copyTaskflowReplicaContract(source, part);
  if (Attribute placement = source->getAttr("orbit.placement"))
    part->setAttr("orbit.placement", placement);
  part->setAttr(kParentTaskAttr, builder.getStringAttr(source.getTaskName()));
  part->setAttr(kAxisAttr, builder.getI64IntegerAttr(plan.axis));
  part->setAttr(kFactorAttr, builder.getI64IntegerAttr(plan.factor));
  part->setAttr(kPartIndexAttr, builder.getI64IntegerAttr(partIndex));
  part->setAttr(kOriginalRangeAttr,
                builder.getDenseI64ArrayAttr({plan.lower, plan.upper}));
  part->setAttr(kDerivedRangeAttr,
                builder.getDenseI64ArrayAttr({partLower, partUpper}));
  if (plan.kind ==
      orbit::taskflow::TaskflowDomainPartitionKind::IndependentReplicas) {
    auto function = source->getParentOfType<func::FuncOp>();
    std::string owner =
        (Twine(function.getSymName()) + "/" + source.getTaskName()).str();
    if (source->hasAttr("orbit.replica.group")) {
      std::vector<orbit::taskflow::TaskflowReplicaLevel> levels;
      std::string error;
      if (failed(orbit::taskflow::readTaskflowReplicaHierarchy(source, levels,
                                                               error)))
        llvm_unreachable("validated source hierarchy changed during cloning");
      levels.push_back({owner, partIndex, plan.factor});
      SmallVector<int64_t> path, counts;
      SmallVector<Attribute> owners;
      for (const auto &level : levels) {
        path.push_back(level.instance);
        counts.push_back(level.count);
        owners.push_back(builder.getStringAttr(level.owner));
      }
      part->setAttr("orbit.replica.path", builder.getDenseI64ArrayAttr(path));
      part->setAttr("orbit.replica.level_counts",
                    builder.getDenseI64ArrayAttr(counts));
      part->setAttr("orbit.replica.owners", builder.getArrayAttr(owners));
    } else {
      part->setAttr("orbit.replica.group", builder.getStringAttr(owner));
      part->setAttr("orbit.replica.instance",
                    builder.getI64IntegerAttr(partIndex));
      part->setAttr("orbit.replica.count",
                    builder.getI64IntegerAttr(plan.factor));
      part->setAttr("orbit.replica.requires_independent_resources",
                    builder.getUnitAttr());
    }
  }
  return part;
}

static LogicalResult rewriteTask(TilePlan &plan, func::FuncOp function) {
  if (plan.kind ==
          orbit::taskflow::TaskflowDomainPartitionKind::IndependentReplicas &&
      (!plan.hyperblock.getIterArgs().empty() || plan.ordered))
    return reject(
        plan.task,
        "independent replicas require disjoint outputs and no loop-carried recurrence");
  for (int64_t part = 0; part < plan.factor; ++part) {
    std::string name = partName(plan, part);
    bool collision = false;
    function.walk([&](TaskflowTaskOp task) {
      collision |= task != plan.task && task.getTaskName() == name;
    });
    if (collision)
      return reject(plan.task,
                    "tiling-derived task name collides with an existing task");
  }

  OpBuilder builder(plan.task);
  SmallVector<SmallVector<Value>> tileStates(plan.task.getDoneWrites().size());
  SmallVector<SmallVector<Value>> readStates(plan.task.getDoneReads().size());
  int64_t extent = plan.upper - plan.lower;
  int64_t base = extent / plan.factor;
  int64_t remainder = extent % plan.factor;
  int64_t cursor = plan.lower;
  SmallVector<Value> previousCarries, previousWrites;
  for (int64_t part = 0; part < plan.factor; ++part) {
    int64_t width = base + (part < remainder ? 1 : 0);
    TaskflowTaskOp tile = createPart(builder, plan, part, cursor,
                                     cursor + width, previousCarries,
                                     plan.ordered ? ValueRange(previousWrites)
                                                  : ValueRange());
    if (plan.ordered)
      previousWrites.assign(tile.getDoneWrites().begin(),
                            tile.getDoneWrites().end());
    previousCarries.assign(tile.getValueOutputs().begin(),
                           tile.getValueOutputs().end());
    for (auto [index, state] : llvm::enumerate(tile.getDoneWrites()))
      tileStates[index].push_back(state);
    for (auto [index, state] : llvm::enumerate(tile.getDoneReads()))
      readStates[index].push_back(state);
    cursor += width;
  }
  SmallVector<Value> joins;
  if (plan.ordered) {
    // This is a state handoff, not a union of overlapping partial results.
    // Every child reads the complete preceding output version and continues
    // the original per-coordinate accumulation in increasing counter order.
    joins.assign(previousWrites.begin(), previousWrites.end());
  } else {
    for (auto [output, states] : llvm::enumerate(tileStates)) {
      SmallVector<int64_t> regionLower, regionUpper;
      int64_t outputAxis = -1;
      for (auto [dimension, counterAxis] :
           llvm::enumerate(plan.outputCoordinates[output])) {
        auto counter = plan.counters[counterAxis];
        regionLower.push_back(*constantIndex(counter.getLowerBound()));
        regionUpper.push_back(*constantIndex(counter.getUpperBound()));
        if (counterAxis == static_cast<unsigned>(plan.axis))
          outputAxis = dimension;
      }
      auto join = builder.create<TaskflowJoinOp>(
          plan.task.getLoc(), plan.task.getDoneWrites()[output].getType(), states,
          plan.task.getWillWrites()[output], builder.getI64IntegerAttr(outputAxis),
          builder.getDenseI64ArrayAttr(regionLower),
          builder.getDenseI64ArrayAttr(regionUpper));
      joins.push_back(join.getJoined());
    }
  }
  for (auto [index, original] : llvm::enumerate(plan.task.getDoneReads())) {
    if (original.use_empty())
      continue;
    auto barrier = builder.create<TaskflowReadCompletionJoinOp>(
        plan.task.getLoc(), original.getType(), readStates[index],
        plan.task.getWillReads()[index],
        plan.task.getOriginalReadMemrefs()[index], joins.front());
    barrier->setAttr("orbit.read_completion.kind",
                     builder.getStringAttr("barrier"));
    original.replaceAllUsesWith(barrier.getJoined());
  }
  for (auto [original, final] :
       llvm::zip(plan.task.getValueOutputs(), previousCarries))
    original.replaceAllUsesWith(final);
  for (auto [original, joined] : llvm::zip(plan.task.getDoneWrites(), joins))
    original.replaceAllUsesWith(joined);
  plan.task.erase();
  return success();
}

struct TileTaskPass
    : public PassWrapper<TileTaskPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileTaskPass)
  TileTaskPass() = default;
  TileTaskPass(const TileTaskPass &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "tile-task"; }
  StringRef getDescription() const override {
    return "Partition a static Taskflow counter domain into disjoint tasks";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    memref::MemRefDialect, TaskflowDialect>();
  }
  Option<std::string> taskName{*this, "task-name",
                               llvm::cl::desc("Exact Taskflow task name"),
                               llvm::cl::init("")};
  Option<int64_t> axis{*this, "axis", llvm::cl::desc("Counter axis"),
                       llvm::cl::init(-1)};
  Option<int64_t> factor{*this, "factor",
                         llvm::cl::desc("Number of disjoint domain parts"),
                         llvm::cl::init(0)};

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    SmallVector<TaskflowTaskOp> matches;
    function.walk([&](TaskflowTaskOp task) {
      if (task.getTaskName() == taskName)
        matches.push_back(task);
    });
    if (taskName.empty() || matches.size() != 1) {
      function.emitError()
          << "tile task name must select exactly one task (found "
          << matches.size() << ")";
      return signalPassFailure();
    }
    FailureOr<TilePlan> plan = analyzeTask(matches.front(), axis, factor);
    if (failed(plan))
      return signalPassFailure();
    if (failed(rewriteTask(*plan, function)))
      signalPassFailure();
  }
};

} // namespace

namespace orbit::taskflow {
namespace {
std::string moduleWitness(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return text;
}
} // namespace

LogicalResult analyzeTaskflowPartitionAxes(
    Operation *operation, std::vector<TaskflowAxisAccess> &axes,
    std::string &error) {
  axes.clear();
  error.clear();
  auto task = dyn_cast_or_null<TaskflowTaskOp>(operation);
  if (!task || !task.getBody().hasOneBlock()) {
    error = "partition axes require a single-block Taskflow task";
    return failure();
  }
  ScopedDiagnosticHandler diagnostics(task.getContext(), [&](Diagnostic &diag) {
    llvm::raw_string_ostream stream(error);
    diag.print(stream);
    return success();
  });
  unsigned count = 0;
  for (Operation &child : task.getBody().front())
    count += isa<TaskflowCounterOp>(child);
  for (unsigned axis = 0; axis < count; ++axis) {
    auto plan = analyzeTask(task, axis, 2);
    if (failed(plan))
      continue;
    TaskflowAxisAccess access;
    access.axis = axis;
    access.lower = plan->lower;
    access.upper = plan->upper;
    access.readsInput = plan->inputAxes[axis];
    access.writesOutput = !plan->ordered;
    access.requiresOrderedTiling = plan->ordered ||
                                  !plan->hyperblock.getIterArgs().empty();
    access.independentOutputs = !access.requiresOrderedTiling;
    for (const auto &coordinates : plan->outputCoordinates) {
      auto found = llvm::find(coordinates, axis);
      access.outputDimensions.push_back(found == coordinates.end()
                                            ? -1 : found - coordinates.begin());
    }
    axes.push_back(std::move(access));
  }
  if (axes.empty()) {
    if (error.empty())
      error = "task has no legal nonempty counter partition";
    return failure();
  }
  error.clear();
  return success();
}

LogicalResult materializeTaskflowDomainPartition(
    ModuleOp module, const TaskflowTilingAction &action,
    TaskflowDomainPartitionKind kind, std::string &error) {
  error.clear();
  if (!module || action.function.empty() || action.task.empty() ||
      (kind != TaskflowDomainPartitionKind::Tiling &&
       kind != TaskflowDomainPartitionKind::IndependentReplicas)) {
    error = "tiling requires a module, function and task";
    return failure();
  }
  ScopedDiagnosticHandler diagnostics(module.getContext(),
                                      [&](Diagnostic &diag) {
                                        llvm::raw_string_ostream stream(error);
                                        diag.print(stream);
                                        return success();
                                      });
  if (failed(verify(module)))
    return failure();
  OwningOpRef<ModuleOp> trial = module.clone();
  auto function = dyn_cast_or_null<func::FuncOp>(
      SymbolTable::lookupSymbolIn(*trial, action.function));
  if (!function) {
    error = "tiling requires an exact function symbol";
    return failure();
  }
  SmallVector<TaskflowTaskOp> matches;
  function.walk([&](TaskflowTaskOp task) {
    if (task.getTaskName() == action.task)
      matches.push_back(task);
  });
  if (matches.size() != 1) {
    error = "tiling requires one exact task name";
    return failure();
  }
  auto plan = analyzeTask(matches.front(), action.axis, action.factor);
  if (failed(plan))
    return failure();
  plan->kind = kind;
  if (failed(rewriteTask(*plan, function)) || failed(verify(*trial)))
    return failure();
  module.getBodyRegion().takeBody(trial->getBodyRegion());
  return success();
}

LogicalResult materializeTaskflowTiling(ModuleOp module,
                                        const TaskflowTilingAction &action,
                                        std::string &error) {
  return materializeTaskflowDomainPartition(
      module, action, TaskflowDomainPartitionKind::Tiling, error);
}

LogicalResult verifyTaskflowTilingReplay(ModuleOp parent, ModuleOp candidate,
                                         ArrayRef<TaskflowTilingAction> actions,
                                         std::string &error) {
  error.clear();
  if (!parent || !candidate || failed(verify(parent)) ||
      failed(verify(candidate))) {
    error = "tiling replay requires verified parent and candidate modules";
    return failure();
  }
  OwningOpRef<ModuleOp> replay = parent.clone();
  for (const auto &action : actions)
    if (failed(materializeTaskflowTiling(*replay, action, error)))
      return failure();
  if (moduleWitness(*replay) != moduleWitness(candidate)) {
    error = "candidate module is not the exact source tiling replay";
    return failure();
  }
  return success();
}

std::unique_ptr<Pass> createTaskflowTilingPass() {
  return std::make_unique<TileTaskPass>();
}
} // namespace orbit::taskflow
