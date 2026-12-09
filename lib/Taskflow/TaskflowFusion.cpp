#include "Taskflow/TaskflowReplica.h"
//===- TaskflowFusion.cpp - Source-owned Taskflow graph fusion ------------===//
#include "Taskflow/GraphRewriteLegality.h"
#include "Taskflow/SourceIterationDomain.h"
#include "Taskflow/TaskflowFusion.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace mlir::taskflow;
namespace {
//===----------------------------------------------------------------------===//
// Operand helpers
//===----------------------------------------------------------------------===//

// Resolves a value through a task's WAR/RAW dependency chain.
// If v is a done_reads or done_writes of the task,
// returns the corresponding input; otherwise returns v unchanged.
static Value resolveThrough(Value v, TaskflowTaskOp task) {
  for (unsigned i = 0; i < task.getDoneReads().size(); ++i)
    if (v == task.getDoneReads()[i])
      return task.getWillReads()[i];
  for (unsigned i = 0; i < task.getDoneWrites().size(); ++i)
    if (v == task.getDoneWrites()[i])
      return task.getWillWrites()[i];
  return v;
}

static Value peelChannels(Value value) {
  while (auto channel = value.getDefiningOp<TaskflowChannelOp>())
    value = channel.getSource();
  return value;
}

static bool
collectExclusiveChannelPath(Value producerResult, Value consumerInput,
                            SmallVectorImpl<TaskflowChannelOp> &channels) {
  Value current = consumerInput;
  while (auto channel = current.getDefiningOp<TaskflowChannelOp>()) {
    if (!current.hasOneUse())
      return false;
    channels.push_back(channel);
    current = channel.getSource();
  }
  return current == producerResult && producerResult.hasOneUse();
}

// Collects unique values from two ranges into a deduped vector with index map.
static void collectUnique(ValueRange a, ValueRange b,
                          SmallVectorImpl<Value> &result,
                          llvm::SmallDenseMap<Value, unsigned> &idx_map) {
  for (Value v : a) {
    idx_map[v] = result.size();
    result.push_back(v);
  }
  for (Value v : b)
    if (!idx_map.count(v)) {
      idx_map[v] = result.size();
      result.push_back(v);
    }
}

//===----------------------------------------------------------------------===//
// Counter chain & hyperblock utilities
//===----------------------------------------------------------------------===//

// Extracts all TaskflowCounterOps from a task body in definition order.
static SmallVector<TaskflowCounterOp> extractCounterChain(TaskflowTaskOp task) {
  SmallVector<TaskflowCounterOp> chain;
  for (Operation &op : task.getBody().front())
    if (auto c = dyn_cast<TaskflowCounterOp>(&op))
      chain.push_back(c);
  return chain;
}

// Returns true if two counter chains have identical bounds and steps.
static bool counterChainsMatch(SmallVectorImpl<TaskflowCounterOp> &a,
                               SmallVectorImpl<TaskflowCounterOp> &b) {
  if (a.size() != b.size()) {
    return false;
  }
  auto get_const_val = [](Value val) -> std::optional<int64_t> {
    if (auto cst = val.getDefiningOp<arith::ConstantIndexOp>()) {
      return cst.value();
    }
    if (auto cst = val.getDefiningOp<arith::ConstantIntOp>()) {
      return cst.value();
    }
    return std::nullopt;
  };
  for (unsigned i = 0; i < a.size(); ++i) {
    auto al = get_const_val(a[i].getLowerBound());
    auto bl = get_const_val(b[i].getLowerBound());
    auto au = get_const_val(a[i].getUpperBound());
    auto bu = get_const_val(b[i].getUpperBound());
    auto as_ = get_const_val(a[i].getStep());
    auto bs_ = get_const_val(b[i].getStep());
    if (!al || !bl || !au || !bu || !as_ || !bs_ || *al != *bl || *au != *bu ||
        *as_ != *bs_) {
      return false;
    }
  }
  return true;
}

// Finds the single TaskflowHyperblockOp in a task body. Returns nullptr
// if none or multiple exist.
static TaskflowHyperblockOp findHyperblock(TaskflowTaskOp task) {
  TaskflowHyperblockOp result = nullptr;
  for (Operation &op : task.getBody().front()) {
    if (auto hb = dyn_cast<TaskflowHyperblockOp>(&op)) {
      if (result)
        return nullptr; // multiple hyperblocks
      result = hb;
    }
  }
  return result;
}

// Finds the single scf::ForOp in a hyperblock body. Returns nullptr
// if none or multiple exist.
static scf::ForOp findInnerForOp(TaskflowHyperblockOp hb) {
  scf::ForOp result = nullptr;
  for (auto &op : hb.getBody().front()) {
    if (auto f = dyn_cast<scf::ForOp>(&op)) {
      if (result)
        return nullptr;
      result = f;
    }
  }
  return result;
}

// Returns true if two scf::ForOp loops have identical constant bounds
// and step.
static bool scfForBoundsMatch(scf::ForOp a, scf::ForOp b) {
  auto get_const = [](Value v) -> std::optional<int64_t> {
    if (auto cst = v.getDefiningOp<arith::ConstantIndexOp>())
      return cst.value();
    return std::nullopt;
  };
  auto al = get_const(a.getLowerBound()), bl = get_const(b.getLowerBound());
  auto au = get_const(a.getUpperBound()), bu = get_const(b.getUpperBound());
  auto as = get_const(a.getStep()), bs = get_const(b.getStep());
  return al && bl && au && bu && as && bs && *al == *bl && *au == *bu &&
         *as == *bs;
}

//===----------------------------------------------------------------------===//
// Legality checks
//===----------------------------------------------------------------------===//

// Returns true if task1 dominates task2 in the same block.
static bool canFuseTasks(TaskflowTaskOp t1, TaskflowTaskOp t2) {
  return t1 && t2 && t1 != t2 && t1->getBlock() == t2->getBlock() &&
         !t1->hasAttr("amoeba.control_predecessors") &&
         !t2->hasAttr("amoeba.control_predecessors") && t1->isBeforeInBlock(t2);
}

// Selected fusion is materialized at the second task. Crossing independent
// Taskflow tasks is safe because their effects are represented by SSA state;
// crossing any other operation, or a task that consumes a first-task result,
// would change ordering or violate dominance and is rejected.
static bool canMoveFirstToSecond(TaskflowTaskOp first, TaskflowTaskOp second) {
  if (!canFuseTasks(first, second))
    return false;
  llvm::SmallPtrSet<Operation *, 8> intervening;
  for (Operation *operation = first->getNextNode();
       operation && operation != second.getOperation();
       operation = operation->getNextNode()) {
    if (isa<TaskflowChannelOp>(operation))
      continue;
    if (!isa<TaskflowTaskOp>(operation))
      return false;
    intervening.insert(operation);
  }
  for (Value result : first->getResults())
    for (OpOperand &use : result.getUses())
      if (intervening.contains(use.getOwner()))
        return false;
  return true;
}

// Returns true if any write output of the producer feeds the consumer.
static bool hasProducerConsumerRelation(TaskflowTaskOp producer,
                                        TaskflowTaskOp consumer) {
  for (Value r : producer.getDoneWrites()) {
    for (Value in : consumer.getWillReads())
      if (r == in)
        return true;
    for (Value in : consumer.getWillWrites())
      if (r == in)
        return true;
  }
  for (Value r : producer.getValueOutputs())
    for (Value in : consumer.getValueInputs())
      if (r == in)
        return true;
  return false;
}

// Returns true if tasks share at least one input with no data dependency.
// Resolves WAR chains: if t2's input is t1's done_reads, traces
// back to the original memref for comparison.
static bool areSiblingTasks(TaskflowTaskOp t1, TaskflowTaskOp t2) {
  llvm::SmallPtrSet<Value, 8> t1_mem;
  for (Value v : t1.getWillReads())
    t1_mem.insert(v);
  for (Value v : t1.getWillWrites())
    t1_mem.insert(v);
  llvm::SmallPtrSet<Value, 8> t1_val(t1.getValueInputs().begin(),
                                     t1.getValueInputs().end());
  bool share = false;
  for (Value v : t2.getWillReads()) {
    Value resolved = resolveThrough(v, t1);
    if (t1_mem.count(resolved)) {
      share = true;
      break;
    }
  }
  if (!share)
    for (Value v : t2.getWillWrites()) {
      Value resolved = resolveThrough(v, t1);
      if (t1_mem.count(resolved)) {
        share = true;
        break;
      }
    }
  if (!share)
    for (Value v : t2.getValueInputs())
      if (t1_val.count(v)) {
        share = true;
        break;
      }
  return share && !hasProducerConsumerRelation(t1, t2) &&
         !hasProducerConsumerRelation(t2, t1);
}

// Returns true if any op between producer and consumer uses producer's results.
static bool hasInterveningUses(TaskflowTaskOp producer,
                               TaskflowTaskOp consumer) {
  llvm::SmallPtrSet<Value, 8> results;
  for (Value v : producer.getDoneReads())
    results.insert(v);
  for (Value v : producer.getDoneWrites())
    results.insert(v);
  for (Value v : producer.getValueOutputs())
    results.insert(v);
  bool in_range = false;
  for (Operation &op : *producer->getBlock()) {
    if (&op == producer.getOperation()) {
      in_range = true;
      continue;
    }
    if (&op == consumer.getOperation())
      break;
    if (in_range && !isa<TaskflowChannelOp>(&op))
      for (Value v : op.getOperands())
        if (results.count(v))
          return true;
  }
  return false;
}

// Clones non-structural ops from a task body (skips counters, hyperblocks,
// and yields).
static void cloneTaskBodyMiscOps(Block &body, OpBuilder &builder,
                                 IRMapping &mapping) {
  for (Operation &op : body) {
    if (isa<TaskflowCounterOp, TaskflowHyperblockOp, TaskflowYieldOp>(&op))
      continue;
    builder.clone(op, mapping);
  }
}

// Returns true if two tasks have compatible loop structures for merging.
// Handles both counter-chain and scf.for-inside-hyperblock cases.
static bool haveMatchingLoopStructure(TaskflowTaskOp t1, TaskflowTaskOp t2) {
  auto hb1 = findHyperblock(t1), hb2 = findHyperblock(t2);
  if (!hb1 || !hb2)
    return false;
  if (hb1.getIterArgs().size() > 0 || hb2.getIterArgs().size() > 0)
    return false;

  auto c1 = extractCounterChain(t1), c2 = extractCounterChain(t2);
  if (!c1.empty() && !c2.empty())
    return counterChainsMatch(c1, c2);

  // No counter chains: compares scf.for loops in hyperblock bodies.
  if (c1.empty() && c2.empty()) {
    auto f1 = findInnerForOp(hb1), f2 = findInnerForOp(hb2);
    if (f1 && f2)
      return scfForBoundsMatch(f1, f2);
    // Both have no loops: trivially compatible.
    if (!f1 && !f2)
      return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Producer-consumer fusion
//===----------------------------------------------------------------------===//

// Fuses a producer into its consumer by merging their counter chains and
// hyperblock bodies into a single task with direct SSA value forwarding
// for the intermediate memref.
static TaskflowTaskOp fuseProducerConsumerTasks(TaskflowTaskOp producer,
                                                TaskflowTaskOp consumer,
                                                Value producer_intermediate,
                                                Value consumer_intermediate,
                                                OpBuilder &builder) {
  Location loc = consumer.getLoc();
  auto prod_read = producer.getWillReads();
  auto prod_write = producer.getWillWrites();
  auto prod_val = producer.getValueInputs();
  auto cons_read = consumer.getWillReads();
  auto cons_write = consumer.getWillWrites();
  auto cons_val = consumer.getValueInputs();

  // The private intermediate has no memory accesses after forwarding, so it
  // must disappear from both the state inputs and original-memory summaries.
  SmallVector<Value> fused_read, fused_write, fused_val;
  for (Value v : prod_read)
    fused_read.push_back(v);
  for (Value v : cons_read)
    if (v != consumer_intermediate)
      fused_read.push_back(resolveThrough(v, producer));
  for (Value v : cons_write)
    if (v != consumer_intermediate)
      fused_write.push_back(resolveThrough(v, producer));
  for (Value v : prod_val)
    fused_val.push_back(v);
  for (Value v : cons_val)
    fused_val.push_back(resolveThrough(v, producer));

  // Read output types: passthrough of fused read inputs for WAR tracking.
  SmallVector<Type> read_out_types;
  for (Value v : fused_read)
    read_out_types.push_back(v.getType());

  // Write/value output types come from the consumer only.
  SmallVector<Type> write_out_types(consumer.getDoneWrites().getTypes());
  SmallVector<Type> val_out_types(consumer.getValueOutputs().getTypes());

  SmallVector<Value> orig_reads, orig_writes;
  for (Value v : producer.getOriginalReadMemrefs())
    orig_reads.push_back(v);
  for (auto [index, v] : llvm::enumerate(consumer.getOriginalReadMemrefs()))
    if (cons_read[index] != consumer_intermediate)
      orig_reads.push_back(v);
  for (Value v : consumer.getOriginalWriteMemrefs())
    orig_writes.push_back(v);

  auto fused = builder.create<TaskflowTaskOp>(
      loc, read_out_types, write_out_types, val_out_types, fused_read,
      fused_write, fused_val, builder.getStringAttr("fused_pc"), orig_reads,
      orig_writes);

  Block *body = new Block();
  fused.getBody().push_back(body);
  for (Value v : fused_read)
    body->addArgument(v.getType(), loc);
  for (Value v : fused_write)
    body->addArgument(v.getType(), loc);
  for (Value v : fused_val)
    body->addArgument(v.getType(), loc);

  unsigned fused_read_n = fused_read.size();
  unsigned fused_write_n = fused_write.size();

  // --- Maps producer block args to fused block args ---
  IRMapping mapping;
  Block &prod_body = producer.getBody().front();
  for (unsigned i = 0; i < prod_read.size(); ++i)
    mapping.map(prod_body.getArgument(i), body->getArgument(i));
  for (unsigned i = 0; i < prod_val.size(); ++i)
    mapping.map(prod_body.getArgument(prod_read.size() + prod_write.size() + i),
                body->getArgument(fused_read_n + fused_write_n + i));

  // Identifies the producer's task-body block arg for the intermediate write
  // memref. The intermediate_memref is the producer's write OUTPUT result;
  // finds which write output index it corresponds to, then gets the matching
  // write memref block arg.
  BlockArgument prod_intermediate_arg = nullptr;
  for (unsigned i = 0; i < producer.getDoneWrites().size(); ++i)
    if (producer.getDoneWrites()[i] == producer_intermediate)
      prod_intermediate_arg = prod_body.getArgument(prod_read.size() + i);

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(body);

  // --- Maps consumer block args to fused block args ---
  Block &cons_body = consumer.getBody().front();
  unsigned cons_read_fused = prod_read.size();
  for (unsigned i = 0; i < cons_read.size(); ++i) {
    if (cons_read[i] == consumer_intermediate) {
      if (prod_intermediate_arg)
        mapping.map(cons_body.getArgument(i),
                    mapping.lookupOrDefault(prod_intermediate_arg));
    } else {
      mapping.map(cons_body.getArgument(i),
                  body->getArgument(cons_read_fused++));
    }
  }
  unsigned cons_write_fused = fused_read_n;
  for (unsigned i = 0; i < cons_write.size(); ++i) {
    if (cons_write[i] == consumer_intermediate) {
      if (prod_intermediate_arg)
        mapping.map(cons_body.getArgument(cons_read.size() + i),
                    mapping.lookupOrDefault(prod_intermediate_arg));
    } else {
      mapping.map(cons_body.getArgument(cons_read.size() + i),
                  body->getArgument(cons_write_fused++));
    }
  }
  unsigned cons_val_fused = fused_read_n + fused_write_n + prod_val.size();
  for (unsigned i = 0; i < cons_val.size(); ++i)
    mapping.map(cons_body.getArgument(cons_read.size() + cons_write.size() + i),
                body->getArgument(cons_val_fused + i));

  // Clones non-counter, non-hyperblock, non-yield ops from both task bodies
  // FIRST (e.g. arith.constant for loop bounds) so they are in the mapping
  // before the counter chain is cloned.
  cloneTaskBodyMiscOps(prod_body, builder, mapping);
  cloneTaskBodyMiscOps(cons_body, builder, mapping);

  // Clones counter chain from producer.
  auto prod_counters = extractCounterChain(producer);
  for (auto ctr : prod_counters)
    builder.clone(*ctr, mapping);

  // Locates both hyperblocks.
  auto prod_hb = findHyperblock(producer);
  auto cons_hb = findHyperblock(consumer);
  Block &prod_hb_body = prod_hb.getBody().front();
  Block &cons_hb_body = cons_hb.getBody().front();

  // Creates fused hyperblock.
  SmallVector<Value> triggers;
  for (Value v : prod_hb.getIndices())
    triggers.push_back(mapping.lookupOrDefault(v));
  auto fused_hb = builder.create<TaskflowHyperblockOp>(loc, TypeRange{},
                                                       triggers, ValueRange{});
  Block *hb_body = &fused_hb.getBody().emplaceBlock();
  for (auto arg : prod_hb_body.getArguments())
    hb_body->addArgument(arg.getType(), loc);

  // Maps hyperblock block args.
  for (unsigned i = 0; i < prod_hb_body.getNumArguments(); ++i)
    mapping.map(prod_hb_body.getArgument(i), hb_body->getArgument(i));
  for (unsigned i = 0; i < cons_hb_body.getNumArguments(); ++i)
    mapping.map(cons_hb_body.getArgument(i), hb_body->getArgument(i));

  // Identifies the consumer's intermediate read block arg for load skipping.
  BlockArgument cons_intermediate_arg = nullptr;
  for (unsigned i = 0; i < cons_read.size(); ++i)
    if (cons_read[i] == consumer_intermediate)
      cons_intermediate_arg = cons_body.getArgument(i);

  {
    OpBuilder::InsertionGuard hb_guard(builder);
    builder.setInsertionPointToStart(hb_body);

    auto prod_for = findInnerForOp(prod_hb);
    auto cons_for = findInnerForOp(cons_hb);

    if (prod_for && cons_for) {
      // --- SCF loop fusion: merges for-body ops into a single scf.for ---

      // Clones non-for, non-yield ops from both hyperblock bodies.
      for (Operation &op : prod_hb_body) {
        if (isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op))
          continue;
        builder.clone(op, mapping);
      }
      for (Operation &op : cons_hb_body) {
        if (isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op))
          continue;
        builder.clone(op, mapping);
      }

      // Creates merged scf.for with producer's bounds.
      Value lb = mapping.lookupOrDefault(prod_for.getLowerBound());
      Value ub = mapping.lookupOrDefault(prod_for.getUpperBound());
      Value step = mapping.lookupOrDefault(prod_for.getStep());
      auto merged_for = builder.create<scf::ForOp>(loc, lb, ub, step);
      mapping.map(prod_for.getInductionVar(), merged_for.getInductionVar());
      mapping.map(cons_for.getInductionVar(), merged_for.getInductionVar());

      OpBuilder::InsertionGuard for_guard(builder);
      builder.setInsertionPoint(merged_for.getBody()->getTerminator());

      // Clones producer for-body; skips store to intermediate, records
      // the forwarded value.
      Value forwarded = nullptr;
      for (Operation &op : *prod_for.getBody()) {
        if (isa<scf::YieldOp>(&op))
          continue;
        if (auto store = dyn_cast<memref::StoreOp>(&op)) {
          if (prod_intermediate_arg &&
              store.getMemRef() == prod_intermediate_arg) {
            forwarded = mapping.lookupOrDefault(store.getValueToStore());
            continue;
          }
        }
        builder.clone(op, mapping);
      }

      // Clones consumer for-body; replaces loads from intermediate
      // with the forwarded value.
      for (Operation &op : *cons_for.getBody()) {
        if (isa<scf::YieldOp>(&op))
          continue;
        if (auto load = dyn_cast<memref::LoadOp>(&op)) {
          if (cons_intermediate_arg && forwarded &&
              load.getMemRef() == cons_intermediate_arg) {
            mapping.map(load.getResult(), forwarded);
            continue;
          }
        }
        builder.clone(op, mapping);
      }

    } else {
      // --- Counter-chain path: clones hyperblock bodies sequentially ---
      Value forwarded = nullptr;
      for (Operation &op : prod_hb_body) {
        if (isa<TaskflowHyperblockYieldOp>(&op))
          continue;
        if (auto store = dyn_cast<memref::StoreOp>(&op)) {
          if (prod_intermediate_arg &&
              store.getMemRef() == prod_intermediate_arg) {
            forwarded = mapping.lookupOrDefault(store.getValueToStore());
            continue;
          }
        }
        builder.clone(op, mapping);
      }
      for (Operation &op : cons_hb_body) {
        if (isa<TaskflowHyperblockYieldOp>(&op))
          continue;
        if (auto load = dyn_cast<memref::LoadOp>(&op)) {
          if (cons_intermediate_arg && forwarded &&
              load.getMemRef() == cons_intermediate_arg) {
            mapping.map(load.getResult(), forwarded);
            continue;
          }
        }
        builder.clone(op, mapping);
      }
    }

    builder.create<TaskflowHyperblockYieldOp>(loc);
  }

  // Creates the task yield from consumer's yield operands.
  auto cons_yield =
      cast<TaskflowYieldOp>(consumer.getBody().front().getTerminator());

  // Read yield outputs: passthrough fused read block args.
  SmallVector<Value> yield_reads;
  for (unsigned i = 0; i < fused_read.size(); ++i)
    yield_reads.push_back(body->getArgument(i));

  SmallVector<Value> yield_mem, yield_val;
  for (Value v : cons_yield.getDoneWrites())
    yield_mem.push_back(mapping.lookupOrDefault(v));
  for (Value v : cons_yield.getValueResults())
    yield_val.push_back(mapping.lookupOrDefault(v));
  builder.create<TaskflowYieldOp>(loc, yield_reads, yield_mem, yield_val);
  return fused;
}

//===----------------------------------------------------------------------===//
// Sibling fusion
//===----------------------------------------------------------------------===//

// Fuses two sibling tasks by merging their counter chains and hyperblock
// bodies into a single task with deduplicated inputs.
static TaskflowTaskOp fuseSiblingTasks(TaskflowTaskOp t1, TaskflowTaskOp t2,
                                       OpBuilder &builder) {
  Location loc = t1.getLoc();

  // Resolves t2's inputs through t1's WAR chains so that the fused task
  // references original memrefs rather than t1's passthrough results.
  SmallVector<Value> t2_read, t2_write, t2_val;
  for (Value v : t2.getWillReads())
    t2_read.push_back(resolveThrough(v, t1));
  for (Value v : t2.getWillWrites())
    t2_write.push_back(resolveThrough(v, t1));
  for (Value v : t2.getValueInputs())
    t2_val.push_back(resolveThrough(v, t1));

  // Deduplicates inputs across both tasks.
  SmallVector<Value> fused_read, fused_write, fused_val;
  llvm::SmallDenseMap<Value, unsigned> read_idx, write_idx, val_idx;
  collectUnique(t1.getWillReads(), t2_read, fused_read, read_idx);
  collectUnique(t1.getWillWrites(), t2_write, fused_write, write_idx);
  collectUnique(t1.getValueInputs(), t2_val, fused_val, val_idx);

  // Read output types: passthrough of fused read inputs for WAR tracking.
  SmallVector<Type> read_out_types;
  for (Value v : fused_read)
    read_out_types.push_back(v.getType());

  // Combined write/value output types.
  SmallVector<Type> write_out_types, val_out_types;
  write_out_types.append(t1.getDoneWrites().getTypes().begin(),
                         t1.getDoneWrites().getTypes().end());
  write_out_types.append(t2.getDoneWrites().getTypes().begin(),
                         t2.getDoneWrites().getTypes().end());
  val_out_types.append(t1.getValueOutputs().getTypes().begin(),
                       t1.getValueOutputs().getTypes().end());
  val_out_types.append(t2.getValueOutputs().getTypes().begin(),
                       t2.getValueOutputs().getTypes().end());

  // State operands and their original-storage summaries have the same ordinal
  // contract. Deduplicating a shared read must deduplicate its summary too;
  // otherwise later rewrites cannot revalidate the fused source bindings.
  SmallVector<Value> orig_reads(fused_read.size()), orig_writes;
  for (auto [state, original] :
       llvm::zip(t1.getWillReads(), t1.getOriginalReadMemrefs()))
    orig_reads[read_idx.lookup(state)] = original;
  for (auto [state, original] :
       llvm::zip(t2_read, t2.getOriginalReadMemrefs())) {
    unsigned index = read_idx.lookup(state);
    if (!orig_reads[index])
      orig_reads[index] = original;
  }
  for (Value v : t1.getOriginalWriteMemrefs())
    orig_writes.push_back(v);
  for (Value v : t2.getOriginalWriteMemrefs())
    orig_writes.push_back(v);

  auto fused = builder.create<TaskflowTaskOp>(
      loc, read_out_types, write_out_types, val_out_types, fused_read,
      fused_write, fused_val, builder.getStringAttr("fused_sibling"),
      orig_reads, orig_writes);

  Block *body = new Block();
  fused.getBody().push_back(body);
  for (Value v : fused_read)
    body->addArgument(v.getType(), loc);
  for (Value v : fused_write)
    body->addArgument(v.getType(), loc);
  for (Value v : fused_val)
    body->addArgument(v.getType(), loc);

  unsigned rn = fused_read.size(), wn = fused_write.size();

  // Lambda to map a task's block args to fused block args via index maps.
  // When is_t2 is true, resolves inputs through t1's WAR chains for lookup.
  auto mapBlockArgs = [&](TaskflowTaskOp task, IRMapping &m, bool is_t2) {
    Block &tb = task.getBody().front();
    auto r = task.getWillReads();
    auto w = task.getWillWrites();
    auto v = task.getValueInputs();
    for (unsigned i = 0; i < r.size(); ++i) {
      Value key = is_t2 ? resolveThrough(r[i], t1) : r[i];
      m.map(tb.getArgument(i), body->getArgument(read_idx[key]));
    }
    for (unsigned i = 0; i < w.size(); ++i) {
      Value key = is_t2 ? resolveThrough(w[i], t1) : w[i];
      m.map(tb.getArgument(r.size() + i),
            body->getArgument(rn + write_idx[key]));
    }
    for (unsigned i = 0; i < v.size(); ++i) {
      Value key = is_t2 ? resolveThrough(v[i], t1) : v[i];
      m.map(tb.getArgument(r.size() + w.size() + i),
            body->getArgument(rn + wn + val_idx[key]));
    }
  };

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(body);

  // Clones non-counter, non-hyperblock, non-yield ops from both task bodies
  // FIRST (e.g. arith.constant for loop bounds) so they are in the mapping
  // before the counter chain is cloned.
  IRMapping mapping;
  mapBlockArgs(t1, mapping, /*is_t2=*/false);
  Block &t1_body = t1.getBody().front();
  Block &t2_body = t2.getBody().front();
  IRMapping mapping2;
  mapBlockArgs(t2, mapping2, /*is_t2=*/true);
  cloneTaskBodyMiscOps(t1_body, builder, mapping);
  cloneTaskBodyMiscOps(t2_body, builder, mapping2);

  // Clones counter chain from t1.
  auto counters = extractCounterChain(t1);
  for (auto ctr : counters)
    builder.clone(*ctr, mapping);

  // Locates both hyperblocks.
  auto hb1 = findHyperblock(t1), hb2 = findHyperblock(t2);
  Block &hb1_body = hb1.getBody().front();
  Block &hb2_body = hb2.getBody().front();

  // Creates fused hyperblock.
  SmallVector<Value> triggers;
  for (Value v : hb1.getIndices())
    triggers.push_back(mapping.lookupOrDefault(v));
  auto fused_hb = builder.create<TaskflowHyperblockOp>(loc, TypeRange{},
                                                       triggers, ValueRange{});
  Block *hb_body = &fused_hb.getBody().emplaceBlock();
  for (auto arg : hb1_body.getArguments())
    hb_body->addArgument(arg.getType(), loc);

  // Maps hyperblock block args.
  for (unsigned i = 0; i < hb1_body.getNumArguments(); ++i)
    mapping.map(hb1_body.getArgument(i), hb_body->getArgument(i));
  for (unsigned i = 0; i < hb2_body.getNumArguments(); ++i)
    mapping2.map(hb2_body.getArgument(i), hb_body->getArgument(i));

  {
    OpBuilder::InsertionGuard hb_guard(builder);
    builder.setInsertionPointToStart(hb_body);

    auto for1 = findInnerForOp(hb1), for2 = findInnerForOp(hb2);

    if (for1 && for2) {
      // --- SCF loop fusion: merges for-body ops into a single scf.for ---

      // Clones non-for, non-yield ops from both hyperblock bodies.
      for (Operation &op : hb1_body) {
        if (isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op))
          continue;
        builder.clone(op, mapping);
      }
      for (Operation &op : hb2_body) {
        if (isa<TaskflowHyperblockYieldOp, scf::ForOp>(&op))
          continue;
        builder.clone(op, mapping2);
      }

      // Creates merged scf.for with t1's bounds.
      Value lb = mapping.lookupOrDefault(for1.getLowerBound());
      Value ub = mapping.lookupOrDefault(for1.getUpperBound());
      Value step = mapping.lookupOrDefault(for1.getStep());
      auto merged_for = builder.create<scf::ForOp>(loc, lb, ub, step);
      mapping.map(for1.getInductionVar(), merged_for.getInductionVar());
      mapping2.map(for2.getInductionVar(), merged_for.getInductionVar());

      OpBuilder::InsertionGuard for_guard(builder);
      builder.setInsertionPoint(merged_for.getBody()->getTerminator());

      // Clones t1 for-body.
      for (Operation &op : *for1.getBody()) {
        if (isa<scf::YieldOp>(&op))
          continue;
        builder.clone(op, mapping);
      }
      // Clones t2 for-body.
      for (Operation &op : *for2.getBody()) {
        if (isa<scf::YieldOp>(&op))
          continue;
        builder.clone(op, mapping2);
      }

    } else {
      // --- Counter-chain path: clones hyperblock bodies sequentially ---
      for (Operation &op : hb1_body) {
        if (isa<TaskflowHyperblockYieldOp>(&op))
          continue;
        builder.clone(op, mapping);
      }
      for (Operation &op : hb2_body) {
        if (isa<TaskflowHyperblockYieldOp>(&op))
          continue;
        builder.clone(op, mapping2);
      }
    }

    builder.create<TaskflowHyperblockYieldOp>(loc);
  }

  // Creates combined task yield.
  auto t1_yield = cast<TaskflowYieldOp>(t1.getBody().front().getTerminator());
  auto t2_yield = cast<TaskflowYieldOp>(t2.getBody().front().getTerminator());

  // Read yield outputs: passthrough fused read block args.
  SmallVector<Value> all_reads;
  for (unsigned i = 0; i < fused_read.size(); ++i)
    all_reads.push_back(body->getArgument(i));

  SmallVector<Value> all_mem, all_val;
  for (Value v : t1_yield.getDoneWrites())
    all_mem.push_back(mapping.lookupOrDefault(v));
  for (Value v : t1_yield.getValueResults())
    all_val.push_back(mapping.lookupOrDefault(v));
  for (Value v : t2_yield.getDoneWrites())
    all_mem.push_back(mapping2.lookupOrDefault(v));
  for (Value v : t2_yield.getValueResults())
    all_val.push_back(mapping2.lookupOrDefault(v));
  builder.create<TaskflowYieldOp>(loc, all_reads, all_mem, all_val);
  return fused;
}

static void replaceProducerConsumerResults(TaskflowTaskOp producer,
                                           TaskflowTaskOp consumer,
                                           Value consumerIntermediate,
                                           TaskflowTaskOp fused) {
  for (unsigned i = 0; i < producer.getDoneReads().size(); ++i) {
    Value original = producer.getWillReads()[i];
    for (unsigned j = 0; j < fused.getWillReads().size(); ++j)
      if (fused.getWillReads()[j] == original) {
        producer.getDoneReads()[i].replaceAllUsesWith(fused.getDoneReads()[j]);
        break;
      }
  }
  for (unsigned i = 0; i < consumer.getDoneReads().size(); ++i) {
    Value original = consumer.getWillReads()[i];
    if (original == consumerIntermediate)
      continue;
    Value resolved = resolveThrough(original, producer);
    for (unsigned j = 0; j < fused.getWillReads().size(); ++j)
      if (fused.getWillReads()[j] == resolved) {
        consumer.getDoneReads()[i].replaceAllUsesWith(fused.getDoneReads()[j]);
        break;
      }
  }
  for (auto [oldResult, newResult] :
       llvm::zip(consumer.getDoneWrites(), fused.getDoneWrites()))
    oldResult.replaceAllUsesWith(newResult);
  for (auto [oldResult, newResult] :
       llvm::zip(consumer.getValueOutputs(), fused.getValueOutputs()))
    oldResult.replaceAllUsesWith(newResult);
}

static void replaceSiblingResults(TaskflowTaskOp first, TaskflowTaskOp second,
                                  TaskflowTaskOp fused) {
  for (TaskflowTaskOp task : {first, second}) {
    for (unsigned i = 0; i < task.getDoneReads().size(); ++i) {
      Value original = task.getWillReads()[i];
      if (task == second)
        original = resolveThrough(original, first);
      for (unsigned j = 0; j < fused.getWillReads().size(); ++j)
        if (fused.getWillReads()[j] == original) {
          task.getDoneReads()[i].replaceAllUsesWith(fused.getDoneReads()[j]);
          break;
        }
    }
  }
  unsigned firstWrites = first.getDoneWrites().size();
  unsigned firstValues = first.getValueOutputs().size();
  for (unsigned i = 0; i < firstWrites; ++i)
    first.getDoneWrites()[i].replaceAllUsesWith(fused.getDoneWrites()[i]);
  for (unsigned i = 0; i < firstValues; ++i)
    first.getValueOutputs()[i].replaceAllUsesWith(fused.getValueOutputs()[i]);
  for (unsigned i = 0; i < second.getDoneWrites().size(); ++i)
    second.getDoneWrites()[i].replaceAllUsesWith(
        fused.getDoneWrites()[firstWrites + i]);
  for (unsigned i = 0; i < second.getValueOutputs().size(); ++i)
    second.getValueOutputs()[i].replaceAllUsesWith(
        fused.getValueOutputs()[firstValues + i]);
}

// Resolve dependence states back to storage without interpreting arbitrary
// views as distinct allocations. Original-memory summaries use these roots.
static Value fusionStorageRoot(Value value) {
  llvm::SmallPtrSet<Operation *, 8> visited;
  while (Operation *owner = value.getDefiningOp()) {
    if (!visited.insert(owner).second)
      return {};
    if (auto channel = dyn_cast<TaskflowChannelOp>(owner)) {
      value = channel.getSource();
      continue;
    }
    if (auto task = dyn_cast<TaskflowTaskOp>(owner)) {
      Value next = resolveThrough(value, task);
      if (next == value)
        return {};
      value = next;
      continue;
    }
    break;
  }
  return canonicalTaskStorageRoot(value);
}

static bool sameCoordinate(Value left, Value right, const IRMapping &axes,
                           unsigned depth = 0) {
  if (depth > 64)
    return false;
  if (left == right || (axes.contains(left) && axes.lookup(left) == right))
    return true;
  Operation *a = left.getDefiningOp(), *b = right.getDefiningOp();
  if (!a || !b || a->getName() != b->getName() ||
      a->getAttrs() != b->getAttrs() || a->getNumRegions() ||
      b->getNumRegions() || a->getNumOperands() != b->getNumOperands() ||
      !isMemoryEffectFree(a) || !isMemoryEffectFree(b))
    return false;
  auto ar = dyn_cast<OpResult>(left), br = dyn_cast<OpResult>(right);
  if (!ar || !br || ar.getResultNumber() != br.getResultNumber())
    return false;
  for (auto [lhs, rhs] : llvm::zip(a->getOperands(), b->getOperands()))
    if (!sameCoordinate(lhs, rhs, axes, depth + 1))
      return false;
  return true;
}

static LogicalResult checkSourceFusion(TaskflowTaskOp first,
                                       TaskflowTaskOp second, StringRef kind,
                                       std::string &error) {
  auto reject = [&](StringRef reason) {
    error = reason.str();
    return failure();
  };
  if (first->getAttr("orbit.placement") != second->getAttr("orbit.placement"))
    return reject("fusion requires identical task placement obligations");
  if (!orbit::taskflow::haveSameTaskflowReplicaContract(first, second))
    return reject(
        "fusion requires identical validated replica resource obligations");
  if (!canMoveFirstToSecond(first, second) ||
      isNamedControlPredecessor(first) || isNamedControlPredecessor(second) ||
      !haveMatchingLoopStructure(first, second))
    return reject("fusion requires movable tasks with matching source domains "
                  "and no named control edges");
  for (Operation *op = first->getNextNode(); op != second.getOperation();
       op = op->getNextNode())
    if (auto crossed = dyn_cast<TaskflowTaskOp>(op))
      if (hasConflictingOriginalMemoryEffects(first, crossed))
        return reject(
            "fusion crosses conflicting or unknown original-memory effects");

  auto firstHB = findHyperblock(first), secondHB = findHyperblock(second);
  auto firstCounters = extractCounterChain(first);
  auto secondCounters = extractCounterChain(second);
  IRMapping coordinateAxes;
  if (firstHB.getBody().front().getNumArguments() !=
          secondHB.getBody().front().getNumArguments() ||
      firstHB.getIndices().size() != firstCounters.size() ||
      secondHB.getIndices().size() != secondCounters.size() ||
      firstHB.getBody().front().getNumArguments() != firstCounters.size() ||
      firstHB->getNumResults() || secondHB->getNumResults())
    return reject(
        "fusion requires one-to-one source counter/hyperblock coordinates");
  for (unsigned i = 0; i < firstCounters.size(); ++i) {
    if (firstHB.getIndices()[i] != firstCounters[i].getCounterIndex() ||
        secondHB.getIndices()[i] != secondCounters[i].getCounterIndex() ||
        firstCounters[i]->getAttrs() != secondCounters[i]->getAttrs())
      return reject("fusion counter topology or hyperblock coordinates differ");
    auto firstParent = firstCounters[i].getParentIndex();
    auto secondParent = secondCounters[i].getParentIndex();
    if (bool(firstParent) != bool(secondParent) ||
        (firstParent && (!coordinateAxes.contains(firstParent) ||
                         coordinateAxes.lookup(firstParent) != secondParent)))
      return reject("fusion counter parent relations differ");
    coordinateAxes.map(firstCounters[i].getCounterIndex(),
                       secondCounters[i].getCounterIndex());
    coordinateAxes.map(firstHB.getBody().front().getArgument(i),
                       secondHB.getBody().front().getArgument(i));
  }
  auto firstFor = findInnerForOp(firstHB), secondFor = findInnerForOp(secondHB);
  if (bool(firstFor) != bool(secondFor))
    return reject("fusion inner loop structures differ");
  if (firstFor) {
    if (!firstFor.getInitArgs().empty() || !secondFor.getInitArgs().empty() ||
        !scfForBoundsMatch(firstFor, secondFor))
      return reject("fusion cannot merge loop-carried state");
    coordinateAxes.map(firstFor.getInductionVar(), secondFor.getInductionVar());
  }

  // A task may not hide side effects outside the scalar firing body. Keep
  // unknown operations and nested control out until they have a source proof.
  for (TaskflowTaskOp task : {first, second}) {
    auto hb = findHyperblock(task);
    auto inner = findInnerForOp(hb);
    if (task.getOriginalReadMemrefs().size() != task.getWillReads().size() ||
        task.getOriginalWriteMemrefs().size() != task.getWillWrites().size())
      return reject("fusion requires complete original-memory summaries");
    for (auto [state, original] :
         llvm::zip(task.getWillReads(), task.getOriginalReadMemrefs()))
      if (!fusionStorageRoot(state) ||
          fusionStorageRoot(state) != fusionStorageRoot(original))
        return reject(
            "fusion read summary does not match actual source storage");
    for (auto [state, original] :
         llvm::zip(task.getWillWrites(), task.getOriginalWriteMemrefs()))
      if (!fusionStorageRoot(state) ||
          fusionStorageRoot(state) != fusionStorageRoot(original))
        return reject(
            "fusion write summary does not match actual source storage");
    auto yield =
        dyn_cast<TaskflowYieldOp>(task.getBody().front().getTerminator());
    if (!yield)
      return reject("fusion requires a source task yield");
    for (unsigned i = 0; i < yield.getDoneReads().size(); ++i)
      if (i >= task.getWillReads().size() ||
          yield.getDoneReads()[i] != task.getBody().front().getArgument(i))
        return reject("fusion read-state result ordering is unsupported");
    for (unsigned i = 0; i < yield.getDoneWrites().size(); ++i)
      if (i >= task.getWillWrites().size() ||
          yield.getDoneWrites()[i] != task.getBody().front().getArgument(
                                          task.getWillReads().size() + i))
        return reject("fusion write-state result ordering is unsupported");
    for (Operation &op : task.getBody().front())
      if (!isa<TaskflowCounterOp, TaskflowHyperblockOp, TaskflowYieldOp>(op))
        for (Value operand : op.getOperands())
          if (operand.getDefiningOp<TaskflowCounterOp>())
            return reject("fusion task prefix captures a counter result");
    for (Operation &op : task.getBody().front())
      if (!isa<TaskflowCounterOp, TaskflowHyperblockOp, TaskflowYieldOp>(op) &&
          (op.getNumRegions() || !isMemoryEffectFree(&op)))
        return reject("fusion task has effects outside its hyperblock");
    for (Operation &op : hb.getBody().front()) {
      if (isa<TaskflowHyperblockYieldOp>(op))
        continue;
      if (inner && &op != inner.getOperation() &&
          (op.getNumRegions() || !isMemoryEffectFree(&op)))
        return reject(
            "fusion inner loop has unsupported prologue/epilogue effects");
    }
    Block &body = inner ? *inner.getBody() : hb.getBody().front();
    for (Operation &op : body) {
      if (op.hasTrait<OpTrait::IsTerminator>())
        continue;
      if (op.getNumRegions() || (!isa<memref::LoadOp, memref::StoreOp>(op) &&
                                 !isMemoryEffectFree(&op)))
        return reject(
            "fusion scalar body has unsupported control or side effects");
      Value memory;
      bool write = false;
      if (auto load = dyn_cast<memref::LoadOp>(op))
        memory = load.getMemRef();
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        memory = store.getMemRef();
        write = true;
      }
      if (!memory)
        continue;
      auto argument = dyn_cast<BlockArgument>(memory);
      unsigned reads = task.getWillReads().size();
      unsigned writes = task.getWillWrites().size();
      if (!argument || argument.getOwner() != &task.getBody().front() ||
          argument.getArgNumber() >= reads + writes ||
          (write && argument.getArgNumber() < reads))
        return reject(
            "fusion memory accesses must match declared task memory arguments");
    }
  }
  for (auto [index, input] : llvm::enumerate(first.getValueInputs()))
    for (auto [otherIndex, otherInput] :
         llvm::enumerate(second.getValueInputs()))
      if (input == otherInput)
        coordinateAxes.map(first.getBody().front().getArgument(
                               first.getWillReads().size() +
                               first.getWillWrites().size() + index),
                           second.getBody().front().getArgument(
                               second.getWillReads().size() +
                               second.getWillWrites().size() + otherIndex));

  Value intermediate;
  if (kind == "producer-consumer") {
    for (Value input : second.getWillReads())
      if (llvm::is_contained(first.getDoneWrites(), peelChannels(input))) {
        if (intermediate)
          return reject("fusion requires exactly one intermediate read input");
        intermediate = peelChannels(input);
      }
    if (!intermediate || first.getWillWrites().size() != 1 ||
        first.getDoneWrites().size() != 1)
      return reject("producer-consumer fusion requires one producer write and "
                    "one RAW edge");
    SmallVector<TaskflowChannelOp> channels;
    Value consumerInput;
    for (Value input : second.getWillReads())
      if (peelChannels(input) == intermediate)
        consumerInput = input;
    if (!collectExclusiveChannelPath(intermediate, consumerInput, channels) ||
        hasInterveningUses(first, second))
      return reject("forwarding requires an exclusive intermediate state edge");
    for (Value result : first.getValueOutputs())
      if (!result.use_empty())
        return reject(
            "producer has a live value output not preserved by forwarding");
    Value root = fusionStorageRoot(first.getOriginalWriteMemrefs().front());
    if (!root || !root.getDefiningOp() ||
        !isa<memref::AllocOp, memref::AllocaOp>(root.getDefiningOp()))
      return reject("forwarded intermediate must be private allocated storage");
    for (Value read : first.getOriginalReadMemrefs())
      if (!provesDistinctTaskStorage(root, fusionStorageRoot(read)))
        return reject("producer input may alias its forwarded intermediate");
    for (auto [index, read] : llvm::enumerate(second.getOriginalReadMemrefs()))
      if (peelChannels(second.getWillReads()[index]) != intermediate &&
          !provesDistinctTaskStorage(root, fusionStorageRoot(read)))
        return reject(
            "another consumer input may alias the forwarded intermediate");
    for (Operation *user : root.getUsers())
      if (user != first.getOperation() && user != second.getOperation() &&
          !isa<memref::DeallocOp>(user))
        return reject(
            "intermediate storage is observable outside the fused pair");
    unsigned readIndex = 0;
    for (; readIndex < second.getWillReads().size(); ++readIndex)
      if (peelChannels(second.getWillReads()[readIndex]) == intermediate)
        break;
    if (readIndex < second.getDoneReads().size() &&
        !second.getDoneReads()[readIndex].use_empty())
      return reject("intermediate read-state output escapes the fused pair");
    Value producerArg =
        first.getBody().front().getArgument(first.getWillReads().size());
    Value consumerArg = second.getBody().front().getArgument(readIndex);
    Block &producerBody =
        firstFor ? *firstFor.getBody() : firstHB.getBody().front();
    Block &consumerBody =
        secondFor ? *secondFor.getBody() : secondHB.getBody().front();
    memref::StoreOp store;
    for (Operation &op : producerBody) {
      if (auto load = dyn_cast<memref::LoadOp>(op))
        if (load.getMemRef() == producerArg)
          return reject("producer reads its forwarded intermediate");
      if (auto candidate = dyn_cast<memref::StoreOp>(op))
        if (candidate.getMemRef() == producerArg) {
          if (store)
            return reject("forwarding requires one unambiguous producer store");
          store = candidate;
        }
    }
    if (!store)
      return reject("forwarding requires a producer store");
    for (OpOperand &use : producerArg.getUses()) {
      auto yield = dyn_cast<TaskflowYieldOp>(use.getOwner());
      // The producer's dependence-state yield is erased with the old task;
      // it is not an additional access or escape of the private allocation.
      if (use.getOwner() != store.getOperation() &&
          (!yield || !llvm::is_contained(yield.getDoneWrites(), producerArg)))
        return reject("producer intermediate escapes its unique store");
    }
    for (OpOperand &use : consumerArg.getUses()) {
      auto load = dyn_cast<memref::LoadOp>(use.getOwner());
      auto yield = dyn_cast<TaskflowYieldOp>(use.getOwner());
      if ((!load || load.getMemRef() != consumerArg) &&
          (!yield || !llvm::is_contained(yield.getDoneReads(), consumerArg)))
        return reject("consumer intermediate escapes its forwarded loads");
    }

    // Every independent firing axis must be directly represented in an output
    // coordinate; equal constant indices alone do not prove iteration-locality.
    SmallVector<Value> firingAxes(firstHB.getBody().front().getArguments());
    if (firstFor)
      firingAxes.push_back(firstFor.getInductionVar());
    for (Value axis : firingAxes)
      if (!llvm::is_contained(store.getIndices(), axis))
        return reject(
            "forwarded store does not prove injective firing coordinates");
    unsigned loads = 0;
    for (Operation &op : consumerBody)
      if (auto load = dyn_cast<memref::LoadOp>(op))
        if (load.getMemRef() == consumerArg) {
          if (load.getIndices().size() != store.getIndices().size())
            return reject("forwarded load/store ranks differ");
          for (auto [a, b] : llvm::zip(store.getIndices(), load.getIndices()))
            if (!sameCoordinate(a, b, coordinateAxes))
              return reject("forwarded load/store coordinates differ");
          ++loads;
        }
    if (!loads)
      return reject("consumer has no matching intermediate load");
  } else if (kind != "sibling" || !areSiblingTasks(first, second)) {
    return reject("sibling fusion requires shared input and no "
                  "producer-consumer relation");
  }

  for (Value input : second.getValueInputs())
    if (peelChannels(input).getDefiningOp() == first.getOperation())
      return reject(
          "source fusion does not support producer scalar result forwarding");
  for (Value input : second.getWillReads())
    if (input != peelChannels(input) &&
        peelChannels(input).getDefiningOp() == first.getOperation() &&
        peelChannels(input) != intermediate)
      return reject(
          "source fusion does not support additional channel-mediated states");
  for (Value input : second.getWillWrites())
    if (peelChannels(input).getDefiningOp() == first.getOperation())
      return reject("source fusion does not support producer write-state "
                    "consumer outputs");
  // Only read/read sharing and the proved private RAW edge may cross firings.
  // Distinct SSA arguments are not, by themselves, an alias proof.
  for (auto [writeIndex, write] :
       llvm::enumerate(first.getOriginalWriteMemrefs())) {
    Value root = fusionStorageRoot(write);
    for (auto [readIndex, read] :
         llvm::enumerate(second.getOriginalReadMemrefs())) {
      if (intermediate && writeIndex == 0 &&
          peelChannels(second.getWillReads()[readIndex]) == intermediate)
        continue;
      if (!root || !provesDistinctTaskStorage(root, fusionStorageRoot(read)))
        return reject("fusion has unproved cross-task write/read aliasing");
    }
    for (Value other : second.getOriginalWriteMemrefs())
      if (!root || !provesDistinctTaskStorage(root, fusionStorageRoot(other)))
        return reject("fusion has unproved cross-task write/write aliasing");
  }
  for (Value write : second.getOriginalWriteMemrefs())
    for (Value read : first.getOriginalReadMemrefs())
      if (!provesDistinctTaskStorage(fusionStorageRoot(write),
                                     fusionStorageRoot(read)))
        return reject("fusion has unproved cross-task read/write aliasing");
  return success();
}

static LogicalResult fuseSelectedPair(func::FuncOp function,
                                      StringRef firstName, StringRef secondName,
                                      StringRef kind) {
  SmallVector<TaskflowTaskOp> firstMatches;
  SmallVector<TaskflowTaskOp> secondMatches;
  function.walk([&](TaskflowTaskOp task) {
    if (task.getTaskName() == firstName)
      firstMatches.push_back(task);
    if (task.getTaskName() == secondName)
      secondMatches.push_back(task);
  });
  if (firstMatches.size() != 1 || secondMatches.size() != 1) {
    function.emitError() << "selected fusion names must each identify one task";
    return failure();
  }
  TaskflowTaskOp first = firstMatches.front();
  TaskflowTaskOp second = secondMatches.front();
  std::string sourceError;
  if (failed(checkSourceFusion(first, second, kind, sourceError))) {
    function.emitError() << sourceError;
    return failure();
  }
  if (!canMoveFirstToSecond(first, second) ||
      !haveMatchingLoopStructure(first, second)) {
    function.emitError()
        << "selected fusion cannot safely move the first task to the second "
           "task's position or has mismatched loop domains";
    return failure();
  }
  std::string fusedName =
      (Twine(firstName) + ".fuse." + Twine(secondName)).str();
  bool nameCollision = false;
  function.walk([&](TaskflowTaskOp task) {
    if (task != first && task != second && task.getTaskName() == fusedName)
      nameCollision = true;
  });
  if (nameCollision) {
    function.emitError() << "selected fusion-derived task name already exists";
    return failure();
  }

  PatternRewriter rewriter(function.getContext());
  rewriter.setInsertionPoint(second);
  if (kind == "producer-consumer") {
    struct Intermediate {
      Value producerResult;
      Value consumerInput;
      SmallVector<TaskflowChannelOp> channels;
    };
    SmallVector<Intermediate> intermediates;
    for (Value input : second.getWillReads()) {
      Value source = peelChannels(input);
      if (!llvm::is_contained(first.getDoneWrites(), source))
        continue;
      Intermediate intermediate{source, input, {}};
      if (collectExclusiveChannelPath(source, input, intermediate.channels))
        intermediates.push_back(std::move(intermediate));
    }
    if (intermediates.size() != 1 || hasInterveningUses(first, second)) {
      function.emitError() << "selected producer-consumer fusion requires one "
                              "direct single-use RAW edge";
      return failure();
    }
    Intermediate &intermediate = intermediates.front();
    for (Value result : first.getDoneWrites()) {
      if (result != intermediate.producerResult && !result.use_empty()) {
        function.emitError()
            << "selected producer has another live write result";
        return failure();
      }
    }
    for (Value result : first.getValueOutputs()) {
      if (!result.use_empty()) {
        function.emitError()
            << "selected producer has another live value result";
        return failure();
      }
    }
    TaskflowTaskOp fused =
        fuseProducerConsumerTasks(first, second, intermediate.producerResult,
                                  intermediate.consumerInput, rewriter);
    orbit::taskflow::copyTaskflowReplicaContract(first, fused);
    if (Attribute placement = first->getAttr("orbit.placement"))
      fused->setAttr("orbit.placement", placement);
    fused->setAttr("task_name", rewriter.getStringAttr(fusedName));
    replaceProducerConsumerResults(first, second, intermediate.consumerInput,
                                   fused);
    rewriter.eraseOp(second);
    for (TaskflowChannelOp channel : intermediate.channels)
      rewriter.eraseOp(channel);
    rewriter.eraseOp(first);
    return success();
  }
  if (kind == "sibling") {
    if (!areSiblingTasks(first, second)) {
      function.emitError() << "selected sibling fusion requires shared input "
                              "and no inter-task dependence";
      return failure();
    }
    TaskflowTaskOp fused = fuseSiblingTasks(first, second, rewriter);
    orbit::taskflow::copyTaskflowReplicaContract(first, fused);
    if (Attribute placement = first->getAttr("orbit.placement"))
      fused->setAttr("orbit.placement", placement);
    fused->setAttr("task_name", rewriter.getStringAttr(fusedName));
    replaceSiblingResults(first, second, fused);
    rewriter.eraseOp(first);
    rewriter.eraseOp(second);
    return success();
  }
  function.emitError() << "fusion-kind must be producer-consumer or sibling";
  return failure();
}

} // namespace

namespace orbit::taskflow {
std::optional<TaskflowFusionKind> parseTaskflowFusionKind(StringRef kind) {
  if (kind == "producer-consumer")
    return TaskflowFusionKind::ProducerConsumer;
  if (kind == "sibling")
    return TaskflowFusionKind::Sibling;
  return std::nullopt;
}
static StringRef kindName(TaskflowFusionKind kind) {
  return kind == TaskflowFusionKind::ProducerConsumer ? "producer-consumer"
                                                      : "sibling";
}
LogicalResult checkTaskflowFusion(TaskflowTaskOp first, TaskflowTaskOp second,
                                  TaskflowFusionKind kind, std::string &error) {
  error.clear();
  if (!first || !second || first == second) {
    error = "fusion requires two distinct source tasks";
    return failure();
  }
  return checkSourceFusion(first, second, kindName(kind), error);
}
FailureOr<TaskflowTaskOp> materializeTaskflowFusion(func::FuncOp function,
                                                    StringRef first,
                                                    StringRef second,
                                                    TaskflowFusionKind kind,
                                                    std::string &error) {
  error.clear();
  if (!function || first.empty() || second.empty() || first == second) {
    error = "fusion requires a function and distinct source task names";
    return failure();
  }
  std::string name = (Twine(first) + ".fuse." + second).str();
  // Preserve the diagnostic-bearing legacy helper while exposing a normal
  // bool/error boundary to search. No partially changed IR is produced on any
  // expected legality failure; validation precedes materialization.
  ScopedDiagnosticHandler handler(function.getContext(), [&](Diagnostic &diag) {
    llvm::raw_string_ostream stream(error);
    diag.print(stream);
    return success();
  });
  if (failed(fuseSelectedPair(function, first, second, kindName(kind))))
    return failure();
  TaskflowTaskOp result;
  function.walk([&](TaskflowTaskOp task) {
    if (task.getTaskName() == name)
      result = task;
  });
  if (!result) {
    error = "fusion did not produce its deterministic derived task";
    return failure();
  }
  return result;
}
LogicalResult verifyTaskflowFusionReplay(ModuleOp canonicalParent,
                                         ModuleOp candidate,
                                         ArrayRef<TaskflowFusionAction> actions,
                                         std::string &error) {
  if (!canonicalParent || !candidate) {
    error = "fusion replay requires canonical parent and candidate modules";
    return failure();
  }
  OwningOpRef<ModuleOp> replay = canonicalParent.clone();
  for (const auto &action : actions) {
    auto function = replay->lookupSymbol<func::FuncOp>(action.function);
    if (!function ||
        failed(materializeTaskflowFusion(function, action.first, action.second,
                                         action.kind, error))) {
      if (error.empty())
        error = "fusion replay function is missing";
      return failure();
    }
  }
  std::string actual, expected;
  llvm::raw_string_ostream actualStream(actual), expectedStream(expected);
  candidate.print(actualStream, OpPrintingFlags().printGenericOpForm());
  replay->print(expectedStream, OpPrintingFlags().printGenericOpForm());
  if (actual != expected) {
    error = "candidate differs from deterministic source fusion replay";
    return failure();
  }
  return success();
}
namespace {
struct TaskflowFusionPass
    : PassWrapper<TaskflowFusionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TaskflowFusionPass)
  TaskflowFusionPass() = default;
  TaskflowFusionPass(const TaskflowFusionPass &other) : PassWrapper(other) {}
  StringRef getArgument() const final { return "taskflow-fuse"; }
  StringRef getDescription() const final {
    return "Materialize a selected source Taskflow fusion without backend "
           "policy";
  }
  Option<std::string> first{*this, "first-task", llvm::cl::init("")};
  Option<std::string> second{*this, "second-task", llvm::cl::init("")};
  Option<std::string> kind{*this, "fusion-kind", llvm::cl::init("")};
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<TaskflowDialect, arith::ArithDialect, memref::MemRefDialect,
                    func::FuncDialect, scf::SCFDialect>();
  }
  void runOnOperation() final {
    auto parsed = parseTaskflowFusionKind(kind);
    std::string error;
    if (!parsed || failed(materializeTaskflowFusion(getOperation(), first,
                                                    second, *parsed, error))) {
      getOperation().emitError() << (parsed ? error : "unknown fusion-kind");
      signalPassFailure();
    }
  }
};
} // namespace
std::unique_ptr<Pass> createTaskflowFusionPass() {
  return std::make_unique<TaskflowFusionPass>();
}
} // namespace orbit::taskflow
