//===- SourceMappingActions.cpp - Native policies in source action search
//---===//
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/Search.h"
#include "Taskflow/TaskTiling.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <set>

using namespace mlir;
namespace orbit::taskflow {
namespace {
constexpr llvm::StringLiteral kBinding = "orbit.source_mapping_binding";
constexpr llvm::StringLiteral kSchema =
    "orbit-taskflow-native-source-choice-v1";
std::string print(Attribute attribute) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  attribute.print(stream);
  return result;
}
bool normalize(ModuleOp source, llvm::StringRef function,
               OwningOpRef<ModuleOp> &normalized, GenericAnalysis &analysis,
               std::string &error) {
  TaskflowSourceNormalizationWitness witness;
  if (failed(normalizeTaskflowSource(source, normalized, witness, error)) ||
      !analyzeGenericProgram(*normalized, analysis, error))
    return false;
  if (analysis.function.getSymName() != function) {
    error = "native source action function differs from normalized analysis";
    return false;
  }
  return true;
}
DictionaryAttr sourceBinding(const GenericAnalysis &analysis) {
  auto function = analysis.function;
  Builder b(function.getContext());
  SmallVector<Attribute> tasks, storages;
  for (const auto &task : analysis.tasks)
    tasks.push_back(b.getStringAttr(task.id));
  for (const auto &storage : analysis.storages)
    storages.push_back(b.getStringAttr(storage.id));
  return b.getDictionaryAttr(
      {b.getNamedAttr("body", b.getStringAttr(analysis.bodyFingerprint)),
       b.getNamedAttr("function", b.getStringAttr(function.getSymName())),
       b.getNamedAttr("tasks", b.getArrayAttr(tasks)),
       b.getNamedAttr("storages", b.getArrayAttr(storages))});
}
DictionaryAttr envelope(const GenericAnalysis &analysis,
                        const SourceMappingActionOptions &options,
                        llvm::StringRef field, Attribute value) {
  auto function = analysis.function;
  Builder b(function.getContext());
  return b.getDictionaryAttr(
      {b.getNamedAttr("schema", b.getStringAttr(kSchema)),
       b.getNamedAttr("source", sourceBinding(analysis)),
       b.getNamedAttr("target", b.getStringAttr(options.capabilities.identity)),
       b.getNamedAttr(field, value)});
}
bool decode(const NeighborhoodPrimitive &primitive,
            const GenericAnalysis &analysis,
            const SourceMappingActionOptions &options, llvm::StringRef field,
            DictionaryAttr &payload, std::string &error) {
  auto function = analysis.function;
  payload = dyn_cast_or_null<DictionaryAttr>(
      parseAttribute(primitive.mode, function.getContext()));
  auto schema = payload ? payload.getAs<StringAttr>("schema") : StringAttr{};
  auto source =
      payload ? payload.getAs<DictionaryAttr>("source") : DictionaryAttr{};
  auto target = payload ? payload.getAs<StringAttr>("target") : StringAttr{};
  if (!payload || payload.size() != 4 || !schema ||
      schema.getValue() != kSchema || !source ||
      source != sourceBinding(analysis) || !target ||
      target.getValue() != options.capabilities.identity ||
      !payload.get(field)) {
    error = "native source action has stale source/target binding or malformed "
            "fields";
    return false;
  }
  return true;
}
bool hasNativeChoices(ModuleOp source) {
  return source->hasAttr("orbit.mapping") ||
         source->hasAttr("orbit.task_tiles");
}
} // namespace

LogicalResult checkSourceMappingActionBindings(ModuleOp source,
                                               llvm::StringRef function,
                                               std::string &error) {
  error.clear();
  Attribute raw = source->getAttr(kBinding);
  if (!hasNativeChoices(source) && !raw)
    return success();
  auto bound = dyn_cast_or_null<DictionaryAttr>(raw);
  OwningOpRef<ModuleOp> normalized;
  GenericAnalysis analysis;
  if (!bound || !normalize(source, function, normalized, analysis, error) ||
      bound != sourceBinding(analysis)) {
    if (error.empty())
      error = "native mapping/task tiles refer to a different source graph; "
              "withdraw and regenerate choices";
    return failure();
  }
  return success();
}

LogicalResult refreshSourceMappingActionBindings(ModuleOp original,
                                                 ModuleOp transformed,
                                                 llvm::StringRef function,
                                                 std::string &error) {
  error.clear();
  if (!original || !transformed ||
      original.getContext() != transformed.getContext()) {
    error = "source binding refresh requires two modules in one context";
    return failure();
  }
  if (!original->hasAttr(kBinding))
    return success();
  if (failed(checkSourceMappingActionBindings(original, function, error)))
    return failure();
  OwningOpRef<ModuleOp> normalized;
  GenericAnalysis analysis;
  if (!normalize(transformed, function, normalized, analysis, error))
    return failure();
  transformed->setAttr(kBinding, sourceBinding(analysis));
  return success();
}

SourceActionExtension
makeSourceMappingActionMaterializer(const SourceMappingActionOptions &options) {
  return [options](ModuleOp source, llvm::StringRef function,
                   const NeighborhoodPrimitive &primitive,
                   std::string &error) -> LogicalResult {
    error.clear();
    if (primitive.kind != "native-mapping" &&
        primitive.kind != "native-task-tile" &&
        primitive.kind != "native-policy-reset") {
      error = "unsupported native source mapping extension: " + primitive.kind;
      return failure();
    }
    OwningOpRef<ModuleOp> normalized;
    GenericAnalysis analysis;
    if (options.capabilities.identity.empty() ||
        !normalize(source, function, normalized, analysis, error)) {
      if (error.empty())
        error = "native source extension requires a target capability identity";
      return failure();
    }
    if (primitive.kind == "native-policy-reset") {
      // A withdrawal itself is source-bound; never silently drop choices when
      // a structural edit makes their ordinal interpretation stale.
      DictionaryAttr payload;
      if (primitive.firstTask != function ||
          !decode(primitive, analysis, options, "reset", payload, error) ||
          !isa<UnitAttr>(payload.get("reset")))
        return failure();
      source->removeAttr("orbit.mapping");
      source->removeAttr("orbit.task_tiles");
      source->removeAttr(kBinding);
      return success();
    }
    if (failed(checkSourceMappingActionBindings(source, function, error)))
      return failure();
    if (primitive.kind == "native-mapping") {
      DictionaryAttr payload;
      if (!options.mapping || primitive.firstTask != function ||
          !decode(primitive, analysis, options, "policy", payload, error))
        return failure();
      auto policy = dyn_cast<DictionaryAttr>(payload.get("policy"));
      if (!policy) {
        error = "native mapping action policy must be a dictionary";
        return failure();
      }
      normalized.get()->setAttr("orbit.mapping", policy);
      ProgramMappingChoice choice;
      if (!readNativeMappingChoice(*normalized, choice, error) ||
          !setNativeMappingChoice(*normalized, choice, error))
        return failure();
      // Canonicalization may also remove the module-wide tile default for a
      // whole-program realization. Copy the actual public policy effects.
      if (auto selected = normalized.get()->getAttr("orbit.mapping"))
        source->setAttr("orbit.mapping", selected);
      else
        source->removeAttr("orbit.mapping");
      if (!normalized.get()->hasAttr("orbit.air_tile_sizes"))
        source->removeAttr("orbit.air_tile_sizes");
    } else {
      DictionaryAttr payload;
      if (!options.taskTiling ||
          !decode(primitive, analysis, options, "sizes", payload, error))
        return failure();
      auto sizes = dyn_cast<DenseI64ArrayAttr>(payload.get("sizes"));
      auto found = llvm::find_if(analysis.tasks, [&](const auto &task) {
        return task.id == primitive.firstTask;
      });
      if (found == analysis.tasks.end() || !sizes ||
          sizes.size() != found->loops.size() || sizes.size() == 0) {
        error = "native task tile requires the exact named task and all its "
                "source axes";
        return failure();
      }
      size_t task = static_cast<size_t>(found - analysis.tasks.begin());
      std::vector<TaskTileChoice> choices;
      if (!readTaskTileChoices(source, analysis.tasks.size(), choices, error))
        return failure();
      auto old = llvm::find_if(
          choices, [&](const auto &choice) { return choice.task == task; });
      TaskTileChoice choice{task,
                            std::vector<int64_t>(sizes.asArrayRef().begin(),
                                                 sizes.asArrayRef().end())};
      if (old == choices.end())
        choices.push_back(std::move(choice));
      else
        *old = std::move(choice);
      if (!setTaskTileChoices(source, analysis.tasks.size(), choices, error))
        return failure();
    }
    if (hasNativeChoices(source))
      source->setAttr(kBinding, sourceBinding(analysis));
    else
      source->removeAttr(kBinding);
    return success();
  };
}

SourceActionEnumerationExtension
makeSourceMappingActionEnumerator(const SourceMappingActionOptions &options) {
  return [options](ModuleOp source, llvm::StringRef function,
                   const SourceActionOptions &search,
                   std::vector<NeighborhoodAction> &actions,
                   std::string &error) -> LogicalResult {
    error.clear();
    OwningOpRef<ModuleOp> normalized;
    GenericAnalysis analysis;
    if (options.capabilities.identity.empty() ||
        !normalize(source, function, normalized, analysis, error)) {
      if (error.empty())
        error = "native source proposals require a target capability identity";
      return failure();
    }
    Builder b(source.getContext());
    if (hasNativeChoices(source) || source->hasAttr(kBinding)) {
      NeighborhoodPrimitive reset;
      reset.kind = "native-policy-reset";
      reset.firstTask = function.str();
      reset.mode = print(envelope(analysis, options, "reset", b.getUnitAttr()));
      // A policy withdrawal alone may revisit an archived root and therefore
      // disappear under deduplication. Compose it with structural neighbors
      // so a good residency choice cannot trap the beam on that source graph.
      for (auto &action : actions)
        if (!action.shapeTask.empty() ||
            llvm::any_of(action.primitives, [](const auto &primitive) {
              return primitive.kind == "tile" || primitive.kind == "tiling" ||
                     primitive.kind == "fusion" ||
                     primitive.kind == "fission" ||
                     primitive.kind == "replica" ||
                     primitive.kind == "placement";
            })) {
          action.primitives.insert(action.primitives.begin(), reset);
          action.family = "withdraw-policy+" + action.family;
          action.label = "withdraw-policy+" + action.label;
        }
      actions.push_back(
          {"native-policy-reset", "native-policy-reset", {reset}});
    }
    // A stale imported policy can only be explicitly withdrawn. Regeneration
    // must not canonically retarget its old numeric task/storage ordinals.
    std::string bindingError;
    if (failed(
            checkSourceMappingActionBindings(source, function, bindingError)))
      return success();
    if (options.mapping) {
      auto choices = discoverGenericMappingChoices(
          analysis, options.maxResidencyProposals, options.maxResidencyGroups);
      for (const auto &choice : choices) {
        OwningOpRef<ModuleOp> trial = normalized->clone();
        if (!setNativeMappingChoice(*trial, choice, error))
          return failure();
        Attribute policy = trial.get()->getAttr("orbit.mapping");
        if (!policy)
          policy = b.getDictionaryAttr({});
        NeighborhoodPrimitive primitive;
        primitive.kind = "native-mapping";
        primitive.firstTask = function.str();
        primitive.mode = print(envelope(analysis, options, "policy", policy));
        std::string label =
            "native-mapping:" +
            staticFingerprint(llvm::json::Value(primitive.mode));
        actions.push_back({"native-mapping", std::move(label), {primitive}});
      }
    }
    if (options.taskTiling) {
      std::vector<TaskTileChoice> current;
      if (!readTaskTileChoices(source, analysis.tasks.size(), current, error))
        return failure();
      if (auto global = source->getAttrOfType<DenseI64ArrayAttr>(
              "orbit.air_tile_sizes")) {
        for (size_t task = 0; task < analysis.tasks.size(); ++task) {
          if (llvm::any_of(current, [&](const auto &entry) {
                return entry.task == task;
              }))
            continue;
          TaskTileChoice choice{task, {}};
          for (size_t axis = 0; axis < analysis.tasks[task].loops.size();
               ++axis) {
            const auto &loop = analysis.tasks[task].loops[axis];
            int64_t extent = (loop.upper - loop.lower - 1) / loop.step + 1;
            choice.sizes.push_back(
                axis < global.size() ? std::min(extent, global[axis]) : extent);
          }
          current.push_back(std::move(choice));
        }
      }
      for (const auto &candidate : generateNativeTaskTileActions(
               analysis, current, options.capabilities,
               uint64_t(search.round) + 1, options.tilePageSlots)) {
        const auto &choice = *candidate.taskTile;
        NeighborhoodPrimitive primitive;
        primitive.kind = "native-task-tile";
        primitive.firstTask = analysis.tasks[choice.task].id;
        primitive.mode = print(envelope(analysis, options, "sizes",
                                        b.getDenseI64ArrayAttr(choice.sizes)));
        actions.push_back({"native-task-tile",
                           candidate.name + ":" + primitive.firstTask,
                           {primitive}});
      }
    }
    return success();
  };
}
} // namespace orbit::taskflow
