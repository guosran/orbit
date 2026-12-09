// Public search actions must be executable without the Neura backend.
#include "Taskflow/SourceActions.h"
#include "Taskflow/SourceSearch.h"
#include "Taskflow/TaskPlacement.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
static std::string text(ModuleOp module) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  return result;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, arith::ArithDialect,
                  affine::AffineDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  auto fissionParent = parseSourceFile<ModuleOp>(argv[2], &context);
  if (!parent || !fissionParent)
    return 3;
  std::string original = text(*parent), error;
  NeighborhoodPrimitive tile{"tile", "Pointwise", "", "", 0, 3};
  NeighborhoodAction compound{"tiling-plus-shape",  "compound", {tile},
                              "Pointwise.tile.0.0", 3,          3};
  auto result =
      applySourceAction(*parent, "pointwise", compound, {}, {4, 4}, error);
  if (failed(result) || text(*parent) != original ||
      failed(verifySourceActionReplay(*parent, *result->module, "pointwise",
                                      {compound}, {}, result->shapes, {4, 4},
                                      error))) {
    llvm::errs() << error;
    return 4;
  }
  std::vector<MappingTaskPlacement> stored;
  if (!readTaskPlacementChoices(*result->module, "pointwise", stored, error) ||
      stored.size() != 1 ||
      stored[0].resourceShape != std::vector<int64_t>{3, 3})
    return 13;
  // A resource decision belongs to source tasks, including their derived
  // children. The legacy shape vector is only a checked compatibility view.
  auto placed = parent->clone();
  if (!setTaskPlacementChoices(placed, "pointwise",
                               {{0, "", "", "", 1, {2, 3}}}, error))
    return 14;
  NeighborhoodAction partition{"tiling", "inherit-placement", {tile}};
  const std::vector<NeighborhoodShape> wrongMirror{{"Pointwise", 1, 1}};
  auto inherited =
      applySourceAction(placed, "pointwise", partition, {}, {4, 4}, error);
  if (failed(inherited) ||
      !readTaskPlacementChoices(*inherited->module, "pointwise", stored,
                                error) ||
      stored.size() != 3 ||
      llvm::any_of(stored,
                   [](const auto &placement) {
                     return placement.resourceShape !=
                            std::vector<int64_t>{2, 3};
                   }) ||
      succeeded(applySourceAction(placed, "pointwise", partition, wrongMirror,
                                  {4, 4}, error)))
    return 15;
  const std::vector<MappingTaskPlacement> ndPlacement{
      {0, "", "", "", 1, {2, 3, 4}}};
  if (!setTaskPlacementChoices(placed, "pointwise", ndPlacement, error))
    return 16;
  const NeighborhoodShapeDomain ndDomain{4, 4, {4, 4, 4}};
  auto nd =
      applySourceAction(placed, "pointwise", partition, {}, ndDomain, error);
  const std::vector<NeighborhoodAction> ndHistory{partition};
  if (failed(nd) || nd->shapes.size() != 3 ||
      llvm::any_of(nd->shapes,
                   [](const NeighborhoodShape &shape) {
                     return shape.axes != std::vector<int64_t>{2, 3, 4};
                   }) ||
      failed(verifySourceActionReplay(placed, *nd->module, "pointwise",
                                      ndHistory, {}, nd->shapes, ndDomain,
                                      error)))
    return 17;
  auto ndRecord = serializeSourceSearchReplay("pointwise", "contract-only",
                                              "nd", ndHistory, nd->shapes);
  std::vector<NeighborhoodAction> parsedActions;
  std::vector<NeighborhoodShape> parsedShapes;
  std::string parsedFunction, backend, capability;
  if (failed(parseSourceSearchReplay(ndRecord, parsedFunction, backend,
                                     capability, parsedActions, parsedShapes,
                                     error)) ||
      parsedShapes.front().axes != std::vector<int64_t>({2, 3, 4}))
    return 18;
  parsedShapes.front().axes.back() = 3;
  if (succeeded(verifySourceActionReplay(placed, *nd->module, "pointwise",
                                         ndHistory, {}, parsedShapes, ndDomain,
                                         error)))
    return 19;
  NeighborhoodAction flatten;
  flatten.shapeTask = "Pointwise";
  flatten.shapeRows = 2;
  flatten.shapeCols = 3;
  if (succeeded(
          applySourceAction(placed, "pointwise", flatten, {}, ndDomain, error)))
    return 20;
  placed.erase();
  result->module.get()->setAttr("orbit.forged", UnitAttr::get(&context));
  if (succeeded(verifySourceActionReplay(*parent, *result->module, "pointwise",
                                         {compound}, {}, result->shapes, {4, 4},
                                         error)))
    return 5;
  // A later failing primitive must roll back an already materialized prefix.
  NeighborhoodPrimitive invalid{"tile", "Pointwise.tile.0.0", "", "", 0, 999};
  NeighborhoodAction bad{"compound", "rollback", {tile, invalid}};
  if (succeeded(
          applySourceAction(*parent, "pointwise", bad, {}, {4, 4}, error)) ||
      text(*parent) != original)
    return 6;
  NeighborhoodAction reduction{"reduction",
                               "needs-target",
                               {{"k-partition", "Pointwise", "", "", 0, 3}}};
  if (succeeded(applySourceAction(*parent, "pointwise", reduction, {}, {4, 4},
                                  error)) ||
      error.find("target extension") == std::string::npos)
    return 7;
  NeighborhoodAction probe{"target", "extension", {{"target-probe"}}};
  bool called = false;
  auto extension = [&](ModuleOp trial, llvm::StringRef,
                       const NeighborhoodPrimitive &, std::string &) {
    called = true;
    trial->setAttr("orbit.target_probe", UnitAttr::get(&context));
    return success();
  };
  auto extended = applySourceAction(*parent, "pointwise", probe, {}, {4, 4},
                                    error, extension);
  if (!called || failed(extended) ||
      !extended->module.get()->hasAttr("orbit.target_probe") ||
      text(*parent) != original)
    return 8;
  SourceActionOptions options;
  options.round = 7;
  options.shapeDomain = {4, 4};
  options.fission = options.fusion = false;
  std::vector<NeighborhoodAction> actions;
  std::vector<std::string> diagnostics;
  if (failed(enumerateSourceActions(*parent, "pointwise", options, actions,
                                    diagnostics, error)))
    return 9;
  bool odd = false, large = false, area9 = false;
  for (const auto &action : actions) {
    area9 |= action.shapeRows == 3 && action.shapeCols == 3;
    for (const auto &primitive : action.primitives) {
      odd |= primitive.kind == "tile" && primitive.factor == 5;
      large |= primitive.kind == "tile" && primitive.factor == 9;
    }
  }
  if (!odd || !large || !area9)
    return 10;
  options.tiling = false;
  options.fission = true;
  actions.clear();
  if (failed(enumerateSourceActions(*fissionParent, "source_fission", options,
                                    actions, diagnostics, error)))
    return 11;
  bool split = false;
  for (const auto &action : actions)
    if (action.family == "fission") {
      split = succeeded(applySourceAction(*fissionParent, "source_fission",
                                          action, {}, {4, 4}, error));
      if (split)
        break;
    }
  if (!split)
    return 12;
  llvm::outs() << "public source actions, compound rollback, replay and target "
                  "extensions passed\n";
  return 0;
}
