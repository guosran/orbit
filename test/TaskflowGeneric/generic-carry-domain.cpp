#include "Taskflow/GenericMapping.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
 func.func @carry(%out: memref<8xf32> {orbit.role="output",orbit.name="O"}, %total: memref<1xf32> {orbit.role="output",orbit.name="T"}) attributes {orbit.noalias} {
 %r:2 = taskflow.task @scan will_writes(%out,%total : memref<8xf32>,memref<1xf32>) [original_write_memrefs(%out,%total : memref<8xf32>,memref<1xf32>)] : (memref<8xf32>,memref<1xf32>) -> (memref<8xf32>,memref<1xf32>) {
 ^bb0(%o: memref<8xf32>, %t: memref<1xf32>):
 %z=arith.constant 0 : index
 %n=arith.constant 8 : index
 %one=arith.constant 1 : index
 %seed=arith.constant 0.0 : f32
 %v=scf.for %i=%z to %n step %one iter_args(%acc=%seed) -> (f32) {
  %increment=arith.constant 1.0 : f32
  %next=arith.addf %acc,%increment : f32
  memref.store %next,%o[%i] : memref<8xf32>
  scf.yield %next : f32
 }
 memref.store %v,%t[%z] : memref<1xf32>
 taskflow.yield done_writes(%o,%t : memref<8xf32>,memref<1xf32>)
 }
 return
 }
})mlir";
int main() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, mlir::arith::ArithDialect,
                  mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  std::string error;
  unsigned checks = 0;
  bool ok = true;
  auto require = [&](bool value, const char *label) {
    if (value)
      ++checks;
    else {
      ok = false;
      llvm::errs() << label << ": " << error << '\n';
    }
  };
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  GenericAnalysis facts;
  require(module && analyzeGenericProgram(*module, facts, error),
          "static scalar recurrence source is analyzed");
  if (facts.tasks.empty())
    return 1;
  require(facts.tasks[0].loops.size() == 1 &&
              facts.tasks[0].loops[0].loopCarried,
          "source axis records real loop-carried state");
  GenericMappingPlan plan;
  llvm::json::Value full = llvm::json::Object{
      {"generic_air",
       llvm::json::Object{{"tile_sizes", llvm::json::Array{8}}}}};
  require(planGenericMapping(facts, full, plan, error) &&
              checkGenericMapping(facts, plan, error),
          "complete recurrence axis maps without resetting iter_args");
  llvm::json::Value split = llvm::json::Object{
      {"generic_air",
       llvm::json::Object{{"tile_sizes", llvm::json::Array{4}}}}};
  GenericMappingPlan rejected;
  require(!planGenericMapping(facts, split, rejected, error),
          "raw partial tile cannot reset scalar carry");
  if (!plan.communication.instances.empty()) {
    auto bad = plan.communication;
    bad.instances[0].domain[0].upper = 4;
    require(!checkProgramGraph(bad, error),
            "public graph rejects forged recurrence split");
  }
  // A compatible top-level view keeps one real static storage; no new alias
  // storage or fabricated dynamic extent is introduced by parameter binding.
  auto function = module->lookupSymbol<mlir::func::FuncOp>("carry");
  mlir::OpBuilder builder(&context);
  builder.setInsertionPointToStart(&function.front());
  auto argument = function.getArgument(0);
  auto dynamic =
      mlir::MemRefType::get({mlir::ShapedType::kDynamic}, builder.getF32Type());
  auto cast = builder.create<mlir::memref::CastOp>(function.getLoc(), dynamic,
                                                   argument);
  auto fixed = builder.create<mlir::memref::CastOp>(
      function.getLoc(), argument.getType(), cast.getResult());
  argument.replaceUsesWithIf(fixed.getResult(), [&](mlir::OpOperand &use) {
    return use.getOwner() != cast.getOperation();
  });
  GenericAnalysis rebound;
  require(
      analyzeGenericProgram(*module, rebound, error) &&
          rebound.storages.size() == 2 && rebound.storages[0].root == argument,
      "verified compatible casts retain the concrete static source identity");
  llvm::outs() << "generic carry domain: " << checks << " checks\n";
  return ok ? 0 : 1;
}
