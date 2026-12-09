//===- SourceActions.cpp - Source action materialization and proposals
//-----===//
#include "Taskflow/SourceActions.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowFusion.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowTiling.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <set>

using namespace mlir;
using namespace mlir::taskflow;
namespace orbit::taskflow {
namespace {
func::FuncOp findFunction(ModuleOp module, StringRef name) {
  return dyn_cast_or_null<func::FuncOp>(
      SymbolTable::lookupSymbolIn(module, name));
}
LogicalResult applyPrimitive(ModuleOp trial, StringRef function,
                             const NeighborhoodPrimitive &primitive,
                             std::string &error,
                             const SourceActionExtension &extension) {
  StringRef kind = primitive.kind;
  if (kind == "noop" || kind == "identity")
    return success();
  if (kind == "placement") {
    auto selected = findFunction(trial, function);
    TaskflowTaskOp target;
    selected.walk([&](TaskflowTaskOp task) {
      if (task.getTaskName() == primitive.firstTask)
        target = task;
    });
    auto choice = dyn_cast_or_null<DictionaryAttr>(
        parseAttribute(primitive.mode, trial.getContext()));
    if (!target || !choice) {
      error = "placement action requires an existing task and typed choice";
      return failure();
    }
    target->setAttr("orbit.placement", choice);
    std::vector<MappingTaskPlacement> checked;
    return success(readTaskPlacementChoices(trial, function, checked, error));
  }
  if (kind == "fission")
    return materializeTaskflowFission(trial, function, primitive.firstTask,
                                      primitive.leftNodes, error);
  if (kind == "replica")
    return materializeTaskflowReplicas(
        trial,
        {function.str(), primitive.firstTask, primitive.axis, primitive.factor},
        error);
  if (kind == "tile" || kind == "tiling") {
    if (primitive.factor == 1)
      return success();
    return materializeTaskflowTiling(
        trial,
        {function.str(), primitive.firstTask, primitive.axis, primitive.factor},
        error);
  }
  if (kind == "fusion" || kind == "sibling-fusion") {
    auto mode = parseTaskflowFusionKind(
        kind == "sibling-fusion" ? "sibling" : primitive.mode);
    auto selected = findFunction(trial, function);
    if (!mode || !selected) {
      error = "source fusion requires an explicit supported mode and function";
      return failure();
    }
    return success(succeeded(materializeTaskflowFusion(
        selected, primitive.firstTask, primitive.secondTask, *mode, error)));
  }
  if (extension)
    return extension(trial, function, primitive, error);
  error = "unsupported source primitive requires a target extension: " +
          primitive.kind;
  return failure();
}
} // namespace

FailureOr<SourceActionResult> applySourceAction(
    ModuleOp source, StringRef function, const NeighborhoodAction &action,
    ArrayRef<NeighborhoodShape> shapes, NeighborhoodShapeDomain shapeDomain,
    std::string &error, const SourceActionExtension &extension) {
  error.clear();
  if (!source || !findFunction(source, function) || action.canonicalReset) {
    error = "source action requires a function and an explicit predecessor; "
            "canonical reset must be resolved by the search controller";
    return failure();
  }
  std::set<std::string> sourceNames, selectedNames;
  bool ambiguous = false;
  findFunction(source, function).walk([&](TaskflowTaskOp task) {
    ambiguous |= !sourceNames.insert(task.getTaskName().str()).second;
  });
  if (ambiguous) {
    error = "source action requires unique task names";
    return failure();
  }
  for (const auto &shape : shapes)
    if (!sourceNames.count(shape.task) ||
        !selectedNames.insert(shape.task).second || !shape.validMirror() ||
        !shapeDomain.contains(shape.dimensions())) {
      error = "source shape names must be known and unique with valid geometry";
      return failure();
    }
  ScopedDiagnosticHandler handler(source.getContext(), [&](Diagnostic &diag) {
    llvm::raw_string_ostream stream(error);
    diag.print(stream);
    return success();
  });
  if (failed(verify(source)))
    return failure();
  OwningOpRef<ModuleOp> trial = source.clone();
  std::vector<MappingTaskPlacement> placements;
  if (!readTaskPlacementChoices(*trial, function, placements, error))
    return failure();
  SmallVector<TaskflowTaskOp> originalTasks;
  findFunction(*trial, function).walk([&](TaskflowTaskOp task) {
    originalTasks.push_back(task);
  });
  bool imported = false;
  for (const auto &shape : shapes) {
    auto task = llvm::find_if(originalTasks, [&](TaskflowTaskOp task) {
      return task.getTaskName() == shape.task;
    });
    size_t index = static_cast<size_t>(task - originalTasks.begin());
    auto choice = llvm::find_if(placements, [&](const auto &placement) {
      return placement.task == index;
    });
    if (choice != placements.end()) {
      if (choice->resourceShape != shape.dimensions()) {
        error = "legacy shape mirror differs from source-owned placement";
        return failure();
      }
    } else if (!shape.axes.empty() || shape.rows != 1 || shape.cols != 1) {
      // Import legacy non-default choices once. Subsequent structural edits
      // carry the actual task attribute, rather than resetting derived names.
      placements.push_back({index, "", "", "", 1, shape.dimensions()});
      imported = true;
    }
  }
  if (imported && !setTaskPlacementChoices(*trial, function, placements, error))
    return failure();
  for (const auto &primitive : action.primitives)
    if (failed(applyPrimitive(*trial, function, primitive, error, extension)))
      return failure();
  auto selected = findFunction(*trial, function);
  if (!selected || failed(verify(*trial)))
    return failure();
  SourceActionResult result;
  std::set<std::string> names;
  bool valid = true;
  if (!readTaskPlacementChoices(*trial, function, placements, error))
    return failure();
  size_t taskIndex = 0;
  selected.walk([&](TaskflowTaskOp task) {
    std::string name = task.getTaskName().str();
    if (!names.insert(name).second) {
      error = "source action produced ambiguous task names";
      valid = false;
    }
    NeighborhoodShape shape{name, 1, 1};
    for (const auto &placement : placements)
      if (placement.task == taskIndex) {
        if (placement.resourceShape.size() != 2) {
          shape.axes = placement.resourceShape;
        } else {
          shape.rows = placement.resourceShape[0];
          shape.cols = placement.resourceShape[1];
        }
      }
    ++taskIndex;
    if (!shape.validMirror() || !shapeDomain.contains(shape.dimensions())) {
      error = "source-owned placement is outside target geometry";
      valid = false;
    }
    result.shapes.push_back(shape);
  });
  if (!valid)
    return failure();
  if (!action.shapeTask.empty()) {
    if (!shapeDomain.contains(action.shapeRows, action.shapeCols) ||
        !names.count(action.shapeTask)) {
      error =
          "source action shape is outside the target or its task is missing";
      return failure();
    }
    for (auto &shape : result.shapes)
      if (shape.task == action.shapeTask) {
        if (!shape.axes.empty()) {
          error = "legacy 2D shape action cannot replace an N-D placement; use "
                  "typed placement";
          return failure();
        }
        shape.rows = action.shapeRows;
        shape.cols = action.shapeCols;
      }
    auto index = static_cast<size_t>(llvm::find_if(result.shapes,
                                                   [&](const auto &shape) {
                                                     return shape.task ==
                                                            action.shapeTask;
                                                   }) -
                                     result.shapes.begin());
    auto choice = llvm::find_if(placements, [&](const auto &placement) {
      return placement.task == index;
    });
    if (choice == placements.end())
      placements.push_back(
          {index, "", "", "", 1, {action.shapeRows, action.shapeCols}});
    else
      choice->resourceShape = {action.shapeRows, action.shapeCols};
    if (!setTaskPlacementChoices(*trial, function, placements, error))
      return failure();
  }
  // A placement edit preserves actual task ordinals and numeric operations,
  // but its task attribute changes the source fingerprint. Only this narrowly
  // proved case may refresh an existing native-policy binding automatically.
  // Structural or backend extension primitives require their own authenticated
  // full policy projection; never bless them through this convenience path.
  bool onlyPlacement =
      llvm::all_of(action.primitives, [](const auto &primitive) {
        return primitive.kind == "placement" || primitive.kind == "noop" ||
               primitive.kind == "identity";
      });
  bool changesPlacement = imported || !action.shapeTask.empty() ||
                          llvm::any_of(action.primitives, [](const auto &p) {
                            return p.kind == "placement";
                          });
  if (onlyPlacement && changesPlacement &&
      failed(
          refreshSourceMappingActionBindings(source, *trial, function, error)))
    return failure();
  // Resource selections remain proposals until the target checks physical
  // realization. They cannot authorize source rewrites or prove placement.
  result.module = std::move(trial);
  return std::move(result);
}

LogicalResult verifySourceActionReplay(
    ModuleOp parent, ModuleOp candidate, StringRef function,
    ArrayRef<NeighborhoodAction> actions,
    ArrayRef<NeighborhoodShape> initialShapes,
    ArrayRef<NeighborhoodShape> candidateShapes,
    NeighborhoodShapeDomain shapeDomain, std::string &error,
    const SourceActionExtension &extension) {
  error.clear();
  if (!parent || !candidate || !findFunction(parent, function) ||
      !findFunction(candidate, function) || failed(verify(parent)) ||
      failed(verify(candidate))) {
    error = "source replay requires verified parent and candidate modules";
    return failure();
  }
  NeighborhoodAction identity{"identity", "identity"};
  auto initialized = applySourceAction(
      parent, function, identity, initialShapes, shapeDomain, error, extension);
  if (failed(initialized))
    return failure();
  OwningOpRef<ModuleOp> replay = std::move(initialized->module);
  std::vector<NeighborhoodShape> shapes = std::move(initialized->shapes);
  for (const auto &action : actions) {
    auto next = applySourceAction(*replay, function, action, shapes,
                                  shapeDomain, error, extension);
    if (failed(next))
      return failure();
    replay = std::move(next->module);
    shapes = std::move(next->shapes);
  }
  bool sameShapes = shapes.size() == candidateShapes.size();
  for (size_t i = 0; sameShapes && i < shapes.size(); ++i)
    sameShapes = shapes[i].task == candidateShapes[i].task &&
                 shapes[i].validMirror() && candidateShapes[i].validMirror() &&
                 shapes[i].dimensions() == candidateShapes[i].dimensions();
  if (!sameShapes || !OperationEquivalence::isEquivalentTo(
                         replay->getOperation(), candidate.getOperation(),
                         OperationEquivalence::Flags::IgnoreLocations)) {
    error =
        "candidate source or resource choices differ from exact action replay";
    return failure();
  }
  return success();
}

LogicalResult enumerateSourceActions(
    ModuleOp source, StringRef functionName, const SourceActionOptions &options,
    std::vector<NeighborhoodAction> &actions,
    std::vector<std::string> &diagnostics, std::string &error,
    const SourceActionEnumerationExtension &extension) {
  actions.clear();
  diagnostics.clear();
  error.clear();
  auto function = source ? findFunction(source, functionName) : func::FuncOp{};
  if (!function || failed(verify(source)) ||
      options.maxFissionActionsPerTask == 0) {
    error =
        "source action enumeration requires a verified function and cut budget";
    return failure();
  }
  ScopedDiagnosticHandler handler(source.getContext(),
                                  [&](Diagnostic &) { return success(); });
  SmallVector<TaskflowTaskOp> tasks;
  std::set<std::string> names;
  bool duplicate = false;
  function.walk([&](TaskflowTaskOp task) {
    duplicate |= !names.insert(task.getTaskName().str()).second;
    tasks.push_back(task);
  });
  if (duplicate) {
    error = "source action enumeration requires unique task names";
    return failure();
  }
  std::vector<NeighborhoodAction> generated;
  generated.push_back({"identity", "identity"});
  int64_t prefix = static_cast<int64_t>(options.round) + 2;
  for (TaskflowTaskOp task : tasks) {
    const std::string name = task.getTaskName().str();
    if (options.fission) {
      std::string diagnostic;
      auto cuts = enumerateTaskflowFissionPartitions(
          task, options.maxFissionActionsPerTask, diagnostic);
      if (!diagnostic.empty())
        diagnostics.push_back(name + ": " + diagnostic);
      if (succeeded(cuts))
        for (const auto &cut : *cuts) {
          NeighborhoodPrimitive primitive;
          primitive.kind = "fission";
          primitive.firstTask = name;
          primitive.leftNodes.assign(cut.begin(), cut.end());
          std::string label = "fission:" + name + ":left=";
          for (unsigned node : cut)
            label += std::to_string(node) + ",";
          generated.push_back({"fission", label, {primitive}});
        }
    }
    if (options.tiling || options.replica) {
      std::vector<TaskflowAxisAccess> axes;
      std::string diagnostic;
      if (failed(analyzeTaskflowPartitionAxes(task, axes, diagnostic)))
        diagnostics.push_back(name + ": " + diagnostic);
      for (const TaskflowAxisAccess &access : axes) {
        int64_t axis = access.axis;
        for (int64_t factor = 2;
             factor <= std::min(access.upper - access.lower, prefix); ++factor) {
          NeighborhoodPrimitive primitive;
          primitive.kind = "tile";
          primitive.firstTask = name;
          primitive.axis = axis;
          primitive.factor = factor;
          if (options.tiling)
            generated.push_back({"tiling",
                                 "tile:" + name +
                                     ":axis=" + std::to_string(axis) +
                                     ":factor=" + std::to_string(factor),
                                 {primitive}});
          if (options.replica && access.independentOutputs) {
            primitive.kind = "replica";
            generated.push_back({"replica",
                                 "replica:" + name +
                                     ":axis=" + std::to_string(axis) +
                                     ":count=" + std::to_string(factor),
                                 {primitive}});
          }
        }
      }
    }
    for (int64_t rows = 1; rows <= std::min(prefix, options.shapeDomain.rows);
         ++rows)
      for (int64_t cols = 1; cols <= std::min(prefix, options.shapeDomain.cols);
           ++cols)
        generated.push_back({"shape",
                             "shape:" + name + ":" + std::to_string(rows) +
                                 "x" + std::to_string(cols),
                             {},
                             name,
                             rows,
                             cols});
  }
  if (options.fusion)
    for (TaskflowTaskOp first : tasks)
      for (TaskflowTaskOp second : tasks) {
        if (first == second)
          continue;
        for (auto kind : {TaskflowFusionKind::ProducerConsumer,
                          TaskflowFusionKind::Sibling}) {
          std::string diagnostic;
          if (failed(checkTaskflowFusion(first, second, kind, diagnostic)))
            continue;
          NeighborhoodPrimitive primitive;
          primitive.kind = "fusion";
          primitive.firstTask = first.getTaskName().str();
          primitive.secondTask = second.getTaskName().str();
          primitive.mode = kind == TaskflowFusionKind::Sibling
                               ? "sibling"
                               : "producer-consumer";
          generated.push_back({"fusion",
                               "fusion:" + primitive.firstTask + ":" +
                                   primitive.secondTask + ":" + primitive.mode,
                               {primitive}});
        }
      }
  // Do not advertise a syntactic factor as an implemented source action.
  // The exact public materializers decide legality on private trial modules.
  for (auto &action : generated) {
    std::string diagnostic;
    if (succeeded(applySourceAction(source, functionName, action, {},
                                    options.shapeDomain, diagnostic)))
      actions.push_back(std::move(action));
    else
      diagnostics.push_back(action.label + ": " + diagnostic);
  }
  if (extension) {
    OwningOpRef<ModuleOp> extensionSource = source.clone();
    if (failed(
            extension(*extensionSource, functionName, options, actions, error)))
      return failure();
  }
  return success();
}
} // namespace orbit::taskflow
