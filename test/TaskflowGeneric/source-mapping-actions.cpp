// Native tile/residency choices must use the same source action/replay API.
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskTiling.h"
#include "Taskflow/TaskflowReplica.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!parent)
    return 3;
  SourceMappingActionOptions options;
  options.capabilities.identity = "source-policy-test-target";
  options.tilePageSlots = 16;
  SourceActionOptions search;
  search.round = 0;
  // This synthetic target has exactly one resource dimension choice. An
  // absent domain is not authority for even a default 1x1 placement.
  const NeighborhoodShapeDomain domain{1, 1};
  search.shapeDomain = domain;
  auto enumerate = makeSourceMappingActionEnumerator(options);
  auto materialize = makeSourceMappingActionMaterializer(options);
  std::string error;
  std::vector<NeighborhoodAction> actions;
  if (failed(enumerate(*parent, "pointwise", search, actions, error))) {
    llvm::errs() << error;
    return 4;
  }
  auto found = llvm::find_if(actions, [](const auto &action) {
    return action.family == "native-task-tile";
  });
  if (found == actions.end())
    return 5;
  NeighborhoodAction selected = *found;
  if (succeeded(applySourceAction(*parent, "pointwise", selected, {}, {}, error,
                                  materialize)))
    return 14; // No target geometry may authorize a canonical resource choice.
  auto tiled = applySourceAction(*parent, "pointwise", selected, {}, domain,
                                 error, materialize);
  if (failed(tiled) ||
      failed(checkSourceMappingActionBindings(*tiled->module, "pointwise",
                                              error)) ||
      failed(verifySourceActionReplay(*parent, *tiled->module, "pointwise",
                                      {selected}, {}, tiled->shapes, domain,
                                      error, materialize))) {
    llvm::errs() << error;
    return 6;
  }
  // Placement-only changes preserve ordinal policies and automatically
  // rebind an already authenticated source. The selected shape is real IR.
  NeighborhoodAction place;
  place.family = "shape";
  place.shapeTask = "Pointwise";
  place.shapeRows = place.shapeCols = 1;
  auto placed = applySourceAction(*tiled->module, "pointwise", place,
                                  tiled->shapes, domain, error);
  if (failed(placed) || failed(checkSourceMappingActionBindings(
                            *placed->module, "pointwise", error)))
    return 15;

  // Structural edits are not automatically granted a new source binding.
  // Replay the actual replica rewrite, then project the native tile policy
  // to ALL descendants before explicitly refreshing its binding.
  NeighborhoodAction replicate{"replica", "replica-for-binding"};
  replicate.primitives.push_back({"replica", "Pointwise", "", "", 0, 3, {}});
  auto expanded = applySourceAction(*tiled->module, "pointwise", replicate,
                                    tiled->shapes, domain, error);
  const std::vector<TaskflowReplicaAction> expansion{
      {"pointwise", "Pointwise", 0, 3}};
  if (failed(expanded) ||
      failed(verifyTaskflowReplicaReplay(*tiled->module, *expanded->module,
                                         expansion, error)) ||
      succeeded(checkSourceMappingActionBindings(*expanded->module, "pointwise",
                                                 error)))
    return 16;
  std::vector<TaskTileChoice> originalTiles, projectedTiles;
  if (!readTaskTileChoices(*tiled->module, 1, originalTiles, error) ||
      originalTiles.size() != 1)
    return 17;
  expanded->module->walk([&](taskflow::TaskflowTaskOp) {
    projectedTiles.push_back({projectedTiles.size(), originalTiles[0].sizes});
  });
  if (projectedTiles.size() != 3 ||
      !setTaskTileChoices(*expanded->module, 3, projectedTiles, error) ||
      failed(refreshSourceMappingActionBindings(
          *tiled->module, *expanded->module, "pointwise", error)) ||
      failed(checkSourceMappingActionBindings(*expanded->module, "pointwise",
                                              error)))
    return 18;
  auto staleOriginal = tiled->module->clone();
  staleOriginal.walk([&](taskflow::TaskflowTaskOp task) {
    task->setAttr("task_name", StringAttr::get(&context, "StaleOriginal"));
  });
  Attribute refreshed =
      expanded->module.get()->getAttr("orbit.source_mapping_binding");
  if (succeeded(refreshSourceMappingActionBindings(
          staleOriginal, *expanded->module, "pointwise", error)) ||
      expanded->module.get()->getAttr("orbit.source_mapping_binding") !=
          refreshed)
    return 19;
  staleOriginal.erase();
  auto unbound = parent->clone();
  if (failed(refreshSourceMappingActionBindings(*parent, unbound, "pointwise",
                                                error)) ||
      unbound->hasAttr("orbit.source_mapping_binding"))
    return 20;
  unbound.erase();
  std::vector<TaskTileChoice> entries;
  if (!readTaskTileChoices(*tiled->module, 1, entries, error) ||
      entries.size() != 1 || entries[0].sizes.size() != 2 ||
      parent.get()->hasAttr("orbit.task_tiles"))
    return 7;
  // A physically supported policy is not a proof of ordinal ownership after
  // a graph rewrite. The next materializer/capability check must reject drift.
  auto renamed = tiled->module->clone();
  renamed.walk([&](taskflow::TaskflowTaskOp task) {
    task->setAttr("task_name",
                  StringAttr::get(&context, "DifferentSourceTask"));
  });
  if (succeeded(
          checkSourceMappingActionBindings(renamed, "pointwise", error)) ||
      succeeded(applySourceAction(renamed, "pointwise", selected, {}, domain,
                                  error, materialize)))
    return 8;
  std::vector<NeighborhoodAction> staleMenu;
  if (failed(enumerate(renamed, "pointwise", search, staleMenu, error)) ||
      staleMenu.size() != 1 || staleMenu[0].family != "native-policy-reset")
    return 9;
  auto withdrawn = applySourceAction(renamed, "pointwise", staleMenu[0], {},
                                     domain, error, materialize);
  if (failed(withdrawn) ||
      withdrawn->module.get()->hasAttr("orbit.task_tiles") ||
      failed(checkSourceMappingActionBindings(*withdrawn->module, "pointwise",
                                              error)))
    return 10;
  renamed.erase();
  options.capabilities.identity = "different-target";
  auto otherTarget = makeSourceMappingActionMaterializer(options);
  if (succeeded(applySourceAction(*parent, "pointwise", selected, {}, domain,
                                  error, otherTarget)))
    return 11;
  bool mappingFound = false;
  for (const auto &action : actions)
    if (action.family == "native-mapping") {
      auto result = applySourceAction(*parent, "pointwise", action, {}, domain,
                                      error, materialize);
      if (failed(result))
        return 12;
      mappingFound = true;
    }
  if (!mappingFound)
    return 13;
  llvm::outs() << "source/native joint actions, named tile ownership, "
                  "withdrawal and replay passed\n";
  return 0;
}
