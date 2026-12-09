// Runtime bounds must describe the actual invocation, not a tuning hint.
#include "Taskflow/GenericMapping.h"
#include "Taskflow/TaskflowInvocation.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "Taskflow/TaskflowSpecialization.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
 func.func @step(%kv: memref<?xf32> {orbit.role="state", orbit.name="KV"}, %n: index) attributes {orbit.noalias} {
  %result = taskflow.task @update will_reads(%kv : memref<?xf32>)
   will_writes(%kv : memref<?xf32>) value_inputs(%n : index)
   [original_read_memrefs(%kv : memref<?xf32>), original_write_memrefs(%kv : memref<?xf32>)]
   : (memref<?xf32>, memref<?xf32>, index) -> memref<?xf32> {
  ^bb0(%read: memref<?xf32>, %write: memref<?xf32>, %limit: index):
   %zero = arith.constant 0 : index
   %one = arith.constant 1 : index
   %i = taskflow.counter from %zero to %limit step %one : index
   "taskflow.hyperblock"(%i) <{operandSegmentSizes=array<i32: 1, 0>}> ({
    ^bb0(%index: index):
     %old = memref.load %read[%index] : memref<?xf32>
     %two = arith.constant 2.0 : f32
     %next = arith.mulf %old, %two : f32
     memref.store %next, %write[%index] : memref<?xf32>
     "taskflow.hyperblock.yield"() : () -> ()
   }) : (index) -> ()
   taskflow.yield done_writes(%write : memref<?xf32>)
  }
  return
 }
})mlir";
int main() {
  DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                  func::FuncDialect>();
  MLIRContext context(registry);
  auto original = parseSourceString<ModuleOp>(source, &context);
  if (!original)
    return 1;
  std::string error;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (condition) {
      ++checks;
      return true;
    }
    llvm::errs() << label << ": " << error << '\n';
    return false;
  };
  for (int64_t length : {4, 8}) {
    std::vector<TaskflowArgumentBinding> arguments{{0, std::nullopt, {length}},
                                                   {1, length, {}}};
    OwningOpRef<ModuleOp> specialized, normalized;
    TaskflowSpecializationWitness witness;
    TaskflowSourceNormalizationWitness normalization;
    if (!require(
            succeeded(specializeTaskflowArguments(*original, "step", arguments,
                                                  specialized, witness, error)),
            "specialize") ||
        !require(succeeded(verifyTaskflowSpecialization(*original, *specialized,
                                                        witness, error)),
                 "replay") ||
        !require(checkTaskflowInvocationArguments(witness, arguments, error),
                 "actual runtime dispatch guard") ||
        !require(succeeded(normalizeTaskflowSource(*specialized, normalized,
                                                   normalization, error)),
                 "normalize actual extent"))
      return 2;
    GenericAnalysis facts;
    GenericMappingPlan plan;
    llvm::json::Value target = llvm::json::Object{
        {"generic_air", llvm::json::Object{{"capacity_bytes", 24576}}}};
    if (!require(analyzeGenericProgram(*normalized, facts, error), "analyze") ||
        !require(facts.function.getNumArguments() == 1 &&
                     facts.storages.size() == 1 &&
                     facts.storages[0].role == "state" &&
                     facts.storages[0].shape == std::vector<int64_t>{length},
                 "one concrete state storage retains identity") ||
        !require(planGenericMapping(facts, target, plan, error) &&
                     checkGenericMapping(facts, plan, error),
                 "actual state plan"))
      return 3;
    auto wrong = arguments;
    wrong[1].scalar = length + 1;
    if (!require(!checkTaskflowInvocationArguments(witness, wrong, error),
                 "different runtime bound rejects cached code"))
      return 4;
    auto forged = witness;
    forged.specializedFingerprint = "forged";
    if (!require(failed(verifyTaskflowSpecialization(*original, *specialized,
                                                     forged, error)),
                 "forged result rejects"))
      return 5;
    wrong = arguments;
    wrong.push_back(arguments[0]);
    OwningOpRef<ModuleOp> rejected;
    if (!require(failed(specializeTaskflowArguments(*original, "step", wrong,
                                                    rejected, forged, error)) &&
                     !rejected,
                 "duplicate binding fails transactionally"))
      return 6;
  }
  TaskflowInvocationSequence sequence;
  std::vector<TaskflowArgumentBinding> actual{{0, std::nullopt, {8}},
                                              {1, 8, {}}};
  if (!require(
          materializeTaskflowInvocationSequence(
              *original, {0, 3, 1, 3}, {{"kv", "KV", "KV", "system_memory_bo"}},
              [&](int64_t, TaskflowDeferredPlan &plan, std::string &) {
                plan.function = "step";
                plan.arguments = actual;
                plan.shapeDomain = {4, 4};
                return true;
              },
              [&](ModuleOp module, ProgramGraph &graph, std::string &error) {
                GenericAnalysis facts;
                GenericMappingPlan plan;
                if (!analyzeGenericProgram(module, facts, error) ||
                    !planGenericMapping(facts, llvm::json::Object{}, plan,
                                        error) ||
                    !checkGenericMapping(facts, plan, error))
                  return false;
                graph = std::move(plan.communication);
                return true;
              },
              sequence, error),
          "runtime provider owns all actual call modules"))
    return 7;
  unsigned submitted = 0;
  auto executor =
      [&](size_t index, int64_t iteration, const ProgramGraph &graph,
          llvm::ArrayRef<ProgramStateHandoff> handoffs, std::string &) {
        ++submitted;
        return index == size_t(iteration) && !graph.events.empty() &&
               handoffs.size() == (index ? 1 : 0);
      };
  if (!require(
          executeTaskflowInvocationSequence(
              *original, sequence,
              [&](int64_t iteration, std::vector<TaskflowArgumentBinding> &out,
                  std::string &) {
                out = actual;
                if (iteration == 2)
                  out[1].scalar = 7;
                return true;
              },
              executor, error) == false &&
              submitted == 0,
          "validate every actual call before any backend submission") ||
      !require(executeTaskflowInvocationSequence(
                   *original, sequence,
                   [&](int64_t, std::vector<TaskflowArgumentBinding> &out,
                       std::string &) {
                     out = actual;
                     return true;
                   },
                   executor, error) &&
                   submitted == 3,
               "actual source graphs and persistent allocation handoffs reach "
               "backend"))
    return 8;
  auto record = serializeTaskflowInvocationSequence(sequence);
  if (!require(record.getAsObject()->getArray("calls")->size() == 3,
               "guarded invocation evidence is serializable"))
    return 9;
  llvm::outs() << checks
               << " actual-bound specialization/state checks passed\n";
  return 0;
}
