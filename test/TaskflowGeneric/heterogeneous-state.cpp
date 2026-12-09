// A mutable boundary has one storage root and two versioned directions.
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/HeterogeneousMapping.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static const char *source = R"mlir(module {
func.func @update(%kv: memref<8xf32> {orbit.role="state", orbit.name="KV"}) attributes {orbit.noalias} {
 %first = taskflow.task @first will_reads(%kv : memref<8xf32>) will_writes(%kv : memref<8xf32>) [original_read_memrefs(%kv : memref<8xf32>), original_write_memrefs(%kv : memref<8xf32>)] : (memref<8xf32>, memref<8xf32>) -> memref<8xf32> {
 ^bb0(%read: memref<8xf32>, %write: memref<8xf32>):
  affine.for %i = 0 to 8 {
   %v = affine.load %read[%i] : memref<8xf32>
   %one = arith.constant 1.0 : f32
   %next = arith.addf %v, %one : f32
   affine.store %next, %write[%i] : memref<8xf32>
  }
  taskflow.yield done_writes(%write : memref<8xf32>)
 }
 %last = taskflow.task @last will_reads(%first : memref<8xf32>) will_writes(%first : memref<8xf32>) [original_read_memrefs(%kv : memref<8xf32>), original_write_memrefs(%kv : memref<8xf32>)] : (memref<8xf32>, memref<8xf32>) -> memref<8xf32> {
 ^bb0(%read: memref<8xf32>, %write: memref<8xf32>):
  affine.for %i = 0 to 8 {
   %v = affine.load %read[%i] : memref<8xf32>
   %two = arith.constant 2.0 : f32
   %next = arith.mulf %v, %two : f32
   affine.store %next, %write[%i] : memref<8xf32>
  }
  taskflow.yield done_writes(%write : memref<8xf32>)
 }
 return
}})mlir";
int main() {
  DialectRegistry registry;
  registry
      .insert<mlir::taskflow::TaskflowDialect, affine::AffineDialect,
              arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(source, &context);
  GenericAnalysis analysis;
  std::string error;
  if (!module || !analyzeGenericProgram(*module, analysis, error)) {
    llvm::errs() << error;
    return 1;
  }
  for (const std::vector<std::string> devices :
       {std::vector<std::string>{"cpu", "npu"},
        std::vector<std::string>{"npu", "cpu"},
        std::vector<std::string>{"npu", "npu"}}) {
    HeterogeneousMappingChoice choice;
    choice.taskDevices = devices;
    choice.implementationOwned = true;
    HeterogeneousMappingPlan plan;
    if (!buildHeterogeneousMapping(analysis, choice, plan, error) ||
        !checkHeterogeneousMapping(analysis, choice, plan, error)) {
      llvm::errs() << error;
      return 2;
    }
    for (size_t region = 0; region < plan.slices.size(); ++region) {
      OwningOpRef<ModuleOp> child;
      HeterogeneousRegionProjection projection;
      if (!materializeHeterogeneousRegion(plan, region, child, projection,
                                          error)) {
        llvm::errs() << error;
        return 3;
      }
      GenericAnalysis facts;
      if (!analyzeGenericProgram(*child, facts, error) ||
          facts.function.getNumArguments() != 1 || facts.storages.size() != 1 ||
          facts.storages[0].role != "state" ||
          projection.arguments.size() != 1 ||
          projection.arguments[0].inputCopy < 0 ||
          projection.arguments[0].outputCopy < 0 ||
          projection.arguments[0].inputCopy ==
              projection.arguments[0].outputCopy)
        return 4;
    }
  }
  llvm::outs() << "CPU/NPU state cuts preserve one ABI root and both boundary "
                  "versions\n";
  return 0;
}
