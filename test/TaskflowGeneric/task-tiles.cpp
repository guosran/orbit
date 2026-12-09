#include "Taskflow/GenericMapping.h"
#include "Taskflow/HeterogeneousMapping.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/TaskTiling.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  mlir::DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, mlir::affine::AffineDialect,
                  mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::math::MathDialect, mlir::memref::MemRefDialect,
                  mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
  if (!module)
    return 2;
  std::string error;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *name) {
    if (condition) {
      ++checks;
      return true;
    }
    llvm::errs() << name << ": " << error << "\n";
    return false;
  };
  // Real source tasks have different ranks. Choices use source iterations,
  // not a shared global M/N/K triple, and survive initializer insertion.
  if (!require(
          setTaskTileChoices(*module, 2, {{0, {3, 5, 16}}, {1, {7, 6}}}, error),
          "set local choices") ||
      !require(distributeNativeInitialization(*module, error),
               "distribute initializer"))
    return 1;
  GenericAnalysis source;
  if (!require(analyzeGenericProgram(*module, source, error), "analyze") ||
      !require(source.tasks.size() == 3, "initializer source lineage"))
    return 1;
  std::vector<TaskTileChoice> choices;
  if (!require(readTaskTileChoices(*module, 3, choices, error), "read") ||
      !require(choices.size() == 2 && choices[0].task == 1 &&
                   choices[1].task == 2,
               "reindexed choices"))
    return 1;
  if (!require(setNativeAIRTileSizes(*module, 16, 16, 16, error),
               "set module fallback"))
    return 1;
  GenericMappingPlan plan;
  if (!require(planGenericMapping(source, llvm::json::Object{}, plan, error),
               "plan local tiles"))
    return 1;
  size_t matrixPhases = 0, reluPhases = 0;
  for (const auto &phase : plan.phases) {
    matrixPhases += phase.task == 1;
    reluPhases += phase.task == 2;
  }
  if (!require(matrixPhases == 24 && reluPhases == 9,
               "independent non-divisor tiles with tails") ||
      !require(checkGenericMapping(source, plan, error), "checked plan"))
    return 1;
  auto forged = plan;
  forged.taskTileSizes[1][0] = 4;
  if (!require(!checkGenericMapping(source, forged, error),
               "reject forged local selection"))
    return 1;
  if (!require(!setTaskTileChoices(*module, 3, {{1, {0, 5, 16}}}, error),
               "reject zero") ||
      !require(!setTaskTileChoices(*module, 3, {{3, {3}}}, error),
               "reject out of range") ||
      !require(!setTaskTileChoices(*module, 3, {{1, {3}}, {1, {5}}}, error),
               "reject duplicate"))
    return 1;
  if (!require(setTaskTileChoices(*module, 3, {{1, {3}}}, error),
               "syntactic axis request") ||
      !require(!planGenericMapping(source, llvm::json::Object{}, forged, error),
               "reject incomplete source axes") ||
      !require(setTaskTileChoices(*module, 3, choices, error), "restore"))
    return 1;
  HeterogeneousMappingChoice devices;
  // Keep initializer and accumulator together: splitting their in-place
  // storage across devices is unsupported by the current distinct-ABI bridge.
  devices.taskDevices = {"cpu", "cpu", "npu"};
  devices.implementationOwned = true;
  HeterogeneousMappingPlan parent;
  if (!require(buildHeterogeneousMapping(source, devices, parent, error),
               "heterogeneous parent"))
    return 1;
  for (size_t region = 0; region < parent.slices.size(); ++region) {
    mlir::OwningOpRef<mlir::ModuleOp> child;
    HeterogeneousRegionProjection projection;
    if (!require(materializeHeterogeneousRegion(parent, region, child,
                                                projection, error),
                 "materialize region"))
      return 1;
    std::vector<TaskTileChoice> selected;
    if (!require(readTaskTileChoices(*child, projection.parentTasks.size(),
                                     selected, error),
                 "read projected tile choices"))
      return 1;
    if (parent.slices[region].device == "cpu") {
      if (!require(selected.empty(), "CPU selectors inactive"))
        return 1;
    } else if (!require(selected.size() == 1 && selected[0].task == 0 &&
                            selected[0].sizes == choices[1].sizes,
                        "nonzero parent task reindexed to child zero"))
      return 1;
  }
  llvm::outs() << "Task-local source tiling: " << checks << " checks passed\n";
  return 0;
}
