#include "Taskflow/SourceActions.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowFusion.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static const char *fixture = R"mlir(module {
 func.func @source(%a: memref<2x2xi32> {amoeba.noalias}, %d: memref<2x2xi32> {amoeba.noalias}) -> memref<2x2xi32> {
 %t = memref.alloc() : memref<2x2xi32>
 %p = taskflow.task @producer will_reads(%a : memref<2x2xi32>) will_writes(%t : memref<2x2xi32>) [original_read_memrefs(%a : memref<2x2xi32>), original_write_memrefs(%t : memref<2x2xi32>)] : (memref<2x2xi32>, memref<2x2xi32>) -> memref<2x2xi32> {
 ^bb0(%read: memref<2x2xi32>, %write: memref<2x2xi32>):
 %z = arith.constant 0 : index
 %o = arith.constant 1 : index
 %b = arith.constant 2 : index
 %m = taskflow.counter from %z to %b step %o : index
 %n = taskflow.counter parent(%m : index) from %z to %b step %o : index
 "taskflow.hyperblock"(%m, %n) <{operandSegmentSizes = array<i32: 2, 0>}> ({
 ^bb0(%i: index, %j: index):
 %v = memref.load %read[%i, %j] : memref<2x2xi32>
 memref.store %v, %write[%i, %j] : memref<2x2xi32>
 "taskflow.hyperblock.yield"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> ()
 }) : (index, index) -> ()
 taskflow.yield done_writes(%write : memref<2x2xi32>)
 }
 %q = taskflow.task @consumer will_reads(%p : memref<2x2xi32>) will_writes(%d : memref<2x2xi32>) [original_read_memrefs(%t : memref<2x2xi32>), original_write_memrefs(%d : memref<2x2xi32>)] : (memref<2x2xi32>, memref<2x2xi32>) -> memref<2x2xi32> {
 ^bb0(%read: memref<2x2xi32>, %write: memref<2x2xi32>):
 %z = arith.constant 0 : index
 %o = arith.constant 1 : index
 %b = arith.constant 2 : index
 %m = taskflow.counter from %z to %b step %o : index
 %n = taskflow.counter parent(%m : index) from %z to %b step %o : index
 "taskflow.hyperblock"(%m, %n) <{operandSegmentSizes = array<i32: 2, 0>}> ({
 ^bb0(%i: index, %j: index):
 %v = memref.load %read[%i, %j] : memref<2x2xi32>
 memref.store %v, %write[%i, %j] : memref<2x2xi32>
 "taskflow.hyperblock.yield"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> ()
 }) : (index, index) -> ()
 taskflow.yield done_writes(%write : memref<2x2xi32>)
 }
return %q : memref<2x2xi32>
 }
}
)mlir";
static std::string replace(std::string text, StringRef old, StringRef value) {
  size_t position = text.find(old.str());
  if (position != std::string::npos)
    text.replace(position, old.size(), value.str());
  return text;
}
static std::string print(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  return text;
}
int main() {
  DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, arith::ArithDialect,
                  memref::MemRefDialect, func::FuncDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  bool ok = true;
  unsigned checks = 0;
  std::string error;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else {
      ok = false;
      llvm::errs() << label << ": " << error << '\n';
    }
  };
  auto parent = parseSourceString<ModuleOp>(fixture, &context);
  require(bool(parent), "source fusion fixture parses without Neura");
  if (!parent)
    return 1;
  OwningOpRef<ModuleOp> candidate = parent->clone();
  auto fused = materializeTaskflowFusion(
      candidate->lookupSymbol<func::FuncOp>("source"), "producer", "consumer",
      TaskflowFusionKind::ProducerConsumer, error);
  require(succeeded(fused), "private elementwise producer-consumer fuses");
  if (succeeded(fused)) {
    require(succeeded(verify(*candidate)), "fused source verifies");
    unsigned loads = 0, stores = 0;
    (*fused).walk([&](memref::LoadOp) { ++loads; });
    (*fused).walk([&](memref::StoreOp) { ++stores; });
    require(loads == 1 && stores == 1, "intermediate store/load eliminated");
    require((*fused).getWillWrites().size() == 1 &&
                (*fused).getOriginalWriteMemrefs().size() == 1 &&
                (*fused).getWillReads().size() == 1 &&
                (*fused).getOriginalReadMemrefs().size() == 1,
            "state and memory summaries exclude eliminated intermediate");
    TaskflowFusionAction action{"source", "producer", "consumer",
                                TaskflowFusionKind::ProducerConsumer};
    require(succeeded(verifyTaskflowFusionReplay(*parent, *candidate, {action},
                                                 error)),
            "independent canonical source replay matches");
    // Fusion produces WAR completion results even when the source has no
    // readers of those states. Unused canonical completions must not prevent
    // a later DFG fission from making a large fused graph map-able.
    NeighborhoodPrimitive fusePrimitive;
    fusePrimitive.kind = "fusion";
    fusePrimitive.firstTask = "producer";
    fusePrimitive.secondTask = "consumer";
    fusePrimitive.mode = "producer-consumer";
    NeighborhoodAction fuseAction{"fusion", "fuse-source", {fusePrimitive}};
    auto fusedAction =
        applySourceAction(*parent, "source", fuseAction, {}, {1, 1}, error);
    require(succeeded(fusedAction), "joint fusion action materializes");
    if (succeeded(fusedAction)) {
      NeighborhoodPrimitive splitPrimitive;
      splitPrimitive.kind = "fission";
      splitPrimitive.firstTask = (*fused).getTaskName().str();
      splitPrimitive.leftNodes = {0};
      NeighborhoodAction splitAction{
          "fission", "split-fused-source", {splitPrimitive}};
      auto split =
          applySourceAction(*fusedAction->module, "source", splitAction,
                            fusedAction->shapes, {1, 1}, error);
      require(succeeded(split),
              "unused fused read completions allow DFG fission");
      if (succeeded(split)) {
        const std::vector<NeighborhoodShape> initial{{"producer", 1, 1},
                                                     {"consumer", 1, 1}};
        const std::vector<NeighborhoodAction> history{fuseAction, splitAction};
        require(succeeded(verifySourceActionReplay(
                    *parent, *split->module, "source", history, initial,
                    split->shapes, {1, 1}, error)),
                "fusion then fission replays from immutable original source");
      }
      for (const auto &kind : {"tile", "replica"}) {
        NeighborhoodPrimitive partition;
        partition.kind = kind;
        partition.firstTask = (*fused).getTaskName().str();
        partition.axis = 0;
        partition.factor = 2;
        NeighborhoodAction partitionAction{kind, kind, {partition}};
        auto parts =
            applySourceAction(*fusedAction->module, "source", partitionAction,
                              fusedAction->shapes, {1, 1}, error);
        require(succeeded(parts),
                "unused fused completions permit domain partition");
        if (succeeded(parts)) {
          const std::vector<NeighborhoodShape> initial{{"producer", 1, 1},
                                                       {"consumer", 1, 1}};
          const std::vector<NeighborhoodAction> history{fuseAction,
                                                        partitionAction};
          require(succeeded(verifySourceActionReplay(
                      *parent, *parts->module, "source", history, initial,
                      parts->shapes, {1, 1}, error)),
                  "fusion then tile/replica replays from immutable original");
          unsigned tasks = 0;
          int64_t work = 0;
          parts->module->walk([&](taskflow::TaskflowTaskOp child) {
            ++tasks;
            int64_t iterations = 1;
            for (Operation &operation : child.getBody().front())
              if (auto counter =
                      dyn_cast<taskflow::TaskflowCounterOp>(operation)) {
                auto lower = counter.getLowerBound()
                                 .getDefiningOp<arith::ConstantIndexOp>();
                auto upper = counter.getUpperBound()
                                 .getDefiningOp<arith::ConstantIndexOp>();
                iterations *= upper.value() - lower.value();
              }
            work += iterations;
          });
          require(tasks == 2 && work == 4,
                  "partition executes original four iterations exactly once");
          require(hasTaskflowReplicaGroups(*parts->module) ==
                      (StringRef(kind) == "replica"),
                  "replica keeps independent resource obligation distinct from "
                  "tiling");
        }
      }
      OwningOpRef<ModuleOp> used = fusedAction->module->clone();
      auto function = used->lookupSymbol<func::FuncOp>("source");
      taskflow::TaskflowTaskOp task;
      function.walk([&](taskflow::TaskflowTaskOp found) { task = found; });
      cast<func::ReturnOp>(function.getBody().front().getTerminator())
          ->setOperand(0, task.getDoneReads().front());
      const std::string usedTask = task.getTaskName().str();
      for (StringRef kind : {"fission", "tile", "replica"}) {
        OwningOpRef<ModuleOp> rewritten = used->clone();
        LogicalResult result = failure();
        if (kind == "fission")
          result = materializeTaskflowFission(*rewritten, "source", usedTask,
                                              {0}, error);
        else if (kind == "tile")
          result = materializeTaskflowTiling(*rewritten,
                                             {"source", usedTask, 0, 2}, error);
        else
          result = materializeTaskflowReplicas(
              *rewritten, {"source", usedTask, 0, 2}, error);
        require(
            succeeded(result) && succeeded(verify(*rewritten)),
            "used read completion is preserved by an executable WAR barrier");
        taskflow::TaskflowReadCompletionJoinOp barrier;
        rewritten->walk([&](taskflow::TaskflowReadCompletionJoinOp found) {
          barrier = found;
        });
        require(barrier && barrier.getTileStates().size() == 2,
                "WAR barrier contains both actual transformed readers");
        if (succeeded(result)) {
          if (kind == "fission")
            require(succeeded(verifyTaskflowFissionReplay(
                        *used, *rewritten, {{"source", usedTask, {0}}}, error)),
                    "used WAR fission replays exactly");
          else if (kind == "tile")
            require(
                succeeded(verifyTaskflowTilingReplay(
                    *used, *rewritten, {{"source", usedTask, 0, 2}}, error)),
                "used WAR tiling replays exactly");
          else
            require(
                succeeded(verifyTaskflowReplicaReplay(
                    *used, *rewritten, {{"source", usedTask, 0, 2}}, error)),
                "used WAR replica replays exactly");
        }
        if (barrier) {
          auto token = barrier.getTileStates().front();
          barrier.getTileStatesMutable().slice(1, 1).assign(token);
          ScopedDiagnosticHandler quiet(&context,
                                        [](Diagnostic &) { return success(); });
          require(failed(verify(*rewritten)),
                  "duplicate reader cannot forge a WAR conjunction");
        }
      }
      // A replica instance can contain sequential stages. Splitting preserves
      // the exact resource obligation; fusing those stages cannot erase it.
      OwningOpRef<ModuleOp> grouped = fusedAction->module->clone();
      require(succeeded(materializeTaskflowReplicas(
                  *grouped, {"source", usedTask, 0, 2}, error)),
              "create source replica group");
      const std::string instance = usedTask + ".replica.0.0";
      OwningOpRef<ModuleOp> groupParent = grouped->clone();
      require(succeeded(materializeTaskflowFission(*grouped, "source", instance,
                                                   {0}, error)),
              "DFG fission inside one replica instance is legal");
      require(succeeded(verifyTaskflowFissionReplay(
                  *groupParent, *grouped, {{"source", instance, {0}}}, error)),
              "replica fission exact replay");
      unsigned instanceStages = 0;
      grouped->walk([&](taskflow::TaskflowTaskOp found) {
        auto id = found->getAttrOfType<IntegerAttr>("orbit.replica.instance");
        if (id && id.getInt() == 0)
          ++instanceStages;
      });
      require(instanceStages == 2,
              "one resource instance owns both fission stages");
      require(
          succeeded(materializeTaskflowFusion(
              grouped->lookupSymbol<func::FuncOp>("source"),
              instance + ".split.0", instance + ".split.1",
              TaskflowFusionKind::ProducerConsumer, error)),
          "same-instance stages can fuse while retaining resource obligation");
      OwningOpRef<ModuleOp> groupTile = groupParent->clone();
      require(succeeded(materializeTaskflowTiling(
                  *groupTile, {"source", instance, 1, 2}, error)),
              "tile within a replica resource instance");
      require(succeeded(verifyTaskflowTilingReplay(*groupParent, *groupTile,
                                                   {{"source", instance, 1, 2}},
                                                   error)),
              "replica tiling exact replay");
      OwningOpRef<ModuleOp> wrong = fusedAction->module->clone();
      wrong->walk([&](taskflow::TaskflowTaskOp found) { task = found; });
      auto yield = cast<taskflow::TaskflowYieldOp>(
          task.getBody().front().getTerminator());
      yield.getDoneReadsMutable().slice(0, 1).assign(
          task.getBody().front().getArgument(task.getWillReads().size()));
      require(
          failed(materializeTaskflowFission(*wrong, "source",
                                            task.getTaskName(), {0}, error)),
          "unused read completions still require exact source read binding");
      require(
          failed(materializeTaskflowTiling(
              *wrong, {"source", task.getTaskName().str(), 0, 2}, error)) &&
              failed(materializeTaskflowReplicas(
                  *wrong, {"source", task.getTaskName().str(), 0, 2}, error)),
          "tile/replica reject unused completions with wrong source binding");
    }
    (*fused)->setAttr("orbit.fake_source", UnitAttr::get(&context));
    require(failed(verifyTaskflowFusionReplay(*parent, *candidate, {action},
                                              error)),
            "replay rejects candidate metadata drift");
  }
  auto rejected = [&](const std::string &text, TaskflowFusionKind kind,
                      const char *label) {
    auto module = parseSourceString<ModuleOp>(text, &context);
    require(bool(module), "negative fixture parses");
    if (!module)
      return;
    std::string before = print(*module);
    auto result =
        materializeTaskflowFusion(module->lookupSymbol<func::FuncOp>("source"),
                                  "producer", "consumer", kind, error);
    require(failed(result), label);
    require(before == print(*module), "failed fusion leaves source unchanged");
  };
  std::string transpose = fixture;
  // Replace only the consumer occurrence, after its task marker.
  size_t consumer = transpose.find("taskflow.task @consumer");
  std::string prefix = transpose.substr(0, consumer);
  transpose = prefix + replace(transpose.substr(consumer),
                               "%v = memref.load %read[%i, %j]",
                               "%v = memref.load %read[%j, %i]");
  rejected(transpose, TaskflowFusionKind::ProducerConsumer,
           "transpose cannot forward current producer element");
  std::string noninjective = replace(fixture, "memref.store %v, %write[%i, %j]",
                                     "memref.store %v, %write[%z, %z]");
  consumer = noninjective.find("taskflow.task @consumer");
  noninjective =
      noninjective.substr(0, consumer) +
      replace(noninjective.substr(consumer), "%v = memref.load %read[%i, %j]",
              "%v = memref.load %read[%z, %z]");
  rejected(noninjective, TaskflowFusionKind::ProducerConsumer,
           "equal but noninjective indices cannot forward across firings");
  std::string exposed =
      replace(fixture, "%t = memref.alloc() : memref<2x2xi32>", "");
  exposed = replace(exposed, "func.func @source(",
                    "func.func @source(%t: memref<2x2xi32> {amoeba.noalias}, ");
  rejected(exposed, TaskflowFusionKind::ProducerConsumer,
           "externally visible intermediate store cannot disappear");
  std::string observed =
      replace(fixture, "return %q",
              "%zero = arith.constant 0 : index\n %observe = memref.load "
              "%t[%zero, %zero] : memref<2x2xi32>\n return %q");
  rejected(observed, TaskflowFusionKind::ProducerConsumer,
           "private allocation with external observer cannot forward");
  std::string alias = replace(fixture, "%a: memref<2x2xi32> {amoeba.noalias}",
                              "%a: memref<2x2xi32>");
  rejected(alias, TaskflowFusionKind::ProducerConsumer,
           "distinct function arguments without alias proof cannot reorder");
  std::string sibling = fixture;
  sibling =
      replace(sibling, "@consumer will_reads(%p", "@consumer will_reads(%a");
  consumer = sibling.find("taskflow.task @consumer");
  sibling = sibling.substr(0, consumer) + replace(sibling.substr(consumer),
                                                  "original_read_memrefs(%t",
                                                  "original_read_memrefs(%a");
  auto siblingModule = parseSourceString<ModuleOp>(sibling, &context);
  require(bool(siblingModule), "sibling fixture parses");
  if (siblingModule) {
    auto result = materializeTaskflowFusion(
        siblingModule->lookupSymbol<func::FuncOp>("source"), "producer",
        "consumer", TaskflowFusionKind::Sibling, error);
    require(succeeded(result) && succeeded(verify(*siblingModule)),
            "independent shared-input siblings fuse");
    if (succeeded(result))
      require((*result).getDoneWrites().size() == 2 &&
                  (*result).getWillReads().size() == 1 &&
                  (*result).getOriginalReadMemrefs().size() == 1 &&
                  (*result).getOriginalReadMemrefs().front() ==
                      (*result).getWillReads().front(),
              "sibling outputs and deduplicated source summaries align");
  }
  std::string conflict = replace(
      sibling, "@consumer will_reads(%a : memref<2x2xi32>) will_writes(%d",
      "@consumer will_reads(%a : memref<2x2xi32>) will_writes(%t");
  consumer = conflict.find("taskflow.task @consumer");
  conflict = conflict.substr(0, consumer) +
             replace(conflict.substr(consumer), "original_write_memrefs(%d",
                     "original_write_memrefs(%t");
  rejected(conflict, TaskflowFusionKind::Sibling,
           "sibling write aliases rejected");
  require(!parseTaskflowFusionKind("invalid"), "unknown fusion kind rejected");
  llvm::outs() << "source fusion: " << checks << " checks\n";
  return ok ? 0 : 1;
}
