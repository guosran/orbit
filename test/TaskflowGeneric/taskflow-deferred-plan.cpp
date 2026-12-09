// Deferred transformations are instantiated from real invocation arguments;
// this is a correctness/mapping contract, not physical speedup evidence.
#include "Taskflow/GenericMapping.h"
#include "Taskflow/TaskflowDeferredPlan.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static const char *fixture = R"mlir(module {
 func.func @dynamic(%a: memref<?xf32> {amoeba.noalias, orbit.role="input"},
                    %b: memref<?xf32> {amoeba.noalias, orbit.role="output"}, %n: index)
                    attributes {orbit.noalias} {
  %out = taskflow.task @Scale will_reads(%a : memref<?xf32>)
    will_writes(%b : memref<?xf32>) value_inputs(%n : index)
    [original_read_memrefs(%a : memref<?xf32>), original_write_memrefs(%b : memref<?xf32>)]
    : (memref<?xf32>, memref<?xf32>, index) -> memref<?xf32> {
   ^bb0(%read: memref<?xf32>, %write: memref<?xf32>, %limit: index):
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %i = taskflow.counter from %zero to %limit step %one : index
    "taskflow.hyperblock"(%i) <{operandSegmentSizes = array<i32: 1, 0>}> ({
     ^bb0(%index: index):
      %value = memref.load %read[%index] : memref<?xf32>
      %two = arith.constant 2.0 : f32
      %scaled = arith.mulf %value, %two : f32
      memref.store %scaled, %write[%index] : memref<?xf32>
      "taskflow.hyperblock.yield"() : () -> ()
    }) : (index) -> ()
    taskflow.yield done_writes(%write : memref<?xf32>)
  }
  return
 }
})mlir";
int main() {
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto original = parseSourceString<ModuleOp>(fixture, &context);
  if (!original)
    return 1;
  unsigned checks = 0;
  std::string error;
  auto require = [&](bool condition, StringRef label) {
    if (condition) {
      ++checks;
      return true;
    }
    llvm::errs() << label << ": " << error << '\n';
    return false;
  };
  for (int64_t extent : {8, 15}) {
    TaskflowDeferredPlan plan;
    plan.function = "dynamic";
    plan.arguments = {{0, std::nullopt, {extent}},
                      {1, std::nullopt, {extent}},
                      {2, extent, {}}};
    plan.shapeDomain = {4, 4};
    NeighborhoodPrimitive tile;
    tile.kind = "tile";
    tile.firstTask = "Scale";
    tile.factor = 3;
    NeighborhoodPrimitive cut;
    cut.kind = "fission";
    cut.firstTask = "Scale.tile.0.2";
    cut.leftNodes = {0};
    plan.actions = {{"tiling", "actual-extent", {tile}},
                    {"fission", "nonzero-interval", {cut}}};
    TaskflowDeferredPlanResult result;
    if (!require(succeeded(materializeTaskflowDeferredPlan(*original, plan,
                                                           result, error)),
                 "instantiate actual dynamic source") ||
        !require(succeeded(verifyTaskflowDeferredPlan(*original, result,
                                                      plan.arguments, error)),
                 "independent full proof"))
      return 2;
    GenericAnalysis facts;
    GenericMappingPlan mapping;
    llvm::json::Value target = llvm::json::Object{
        {"generic_air", llvm::json::Object{{"capacity_bytes", 32768}}}};
    if (!require(analyzeGenericProgram(*result.normalized, facts, error),
                 "actual transformed analysis") ||
        !require(planGenericMapping(facts, target, mapping, error),
                 "actual source planner") ||
        !require(checkGenericMapping(facts, mapping, error),
                 "independent source mapping checker"))
      return 3;
    auto different = plan.arguments;
    different.back().scalar = extent + 1;
    if (!require(failed(verifyTaskflowDeferredPlan(*original, result, different,
                                                   error)),
                 "runtime scalar guard rejects mismatch"))
      return 4;
    different = plan.arguments;
    different.front().shape.front() += 1;
    if (!require(failed(verifyTaskflowDeferredPlan(*original, result, different,
                                                   error)),
                 "runtime memory shape guard rejects mismatch"))
      return 5;
    auto record = serializeTaskflowDeferredPlan(result);
    if (!require(record.getAsObject() &&
                     record.getAsObject()->getObject("guard"),
                 "serializable source identity and guard"))
      return 6;
    result.normalized.get()->setAttr("orbit.forged", UnitAttr::get(&context));
    if (!require(failed(verifyTaskflowDeferredPlan(*original, result,
                                                   plan.arguments, error)),
                 "normalized forgery rejects"))
      return 7;
    plan.arguments.erase(plan.arguments.begin());
    TaskflowDeferredPlanResult rejected;
    if (!require(failed(materializeTaskflowDeferredPlan(*original, plan,
                                                        rejected, error)) &&
                     !rejected.source && !rejected.normalized,
                 "missing runtime shape rejects without partial publication"))
      return 8;
  }
  llvm::outs() << "guarded deferred source plan: " << checks << " checks\n";
  return 0;
}
