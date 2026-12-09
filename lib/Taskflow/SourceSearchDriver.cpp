//===- SourceSearchDriver.cpp - Common source-search integration
//------------===//
#include "Taskflow/SourceSearchDriver.h"
#include "Taskflow/GenericMapping.h"
#include "Taskflow/Search.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/SourceSearch.h"
#include "Taskflow/TaskflowReplica.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <cmath>

using namespace mlir;
namespace orbit::taskflow {
namespace {
std::string moduleText(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return text;
}
std::string digest(llvm::StringRef bytes) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)),
                     true);
}
bool writeFile(llvm::StringRef path, llvm::StringRef text, std::string &error) {
  std::error_code ec;
  llvm::raw_fd_ostream stream(path, ec);
  if (ec) {
    error = ec.message();
    return false;
  }
  stream << text;
  stream.close();
  if (stream.has_error()) {
    error = stream.error().message();
    stream.clear_error();
    return false;
  }
  return true;
}
// Match the existing native search's conservative file binding. Referenced
// model/calibration bytes matter even when the JSON pathname is unchanged.
bool bindDependencies(const llvm::json::Value &value, std::string &binding,
                      std::string &error) {
  if (auto text = value.getAsString()) {
    if (llvm::sys::fs::is_regular_file(*text)) {
      auto bytes = llvm::MemoryBuffer::getFile(*text);
      if (!bytes) {
        error = "cannot bind source-search dependency: " + text->str();
        return false;
      }
      binding += text->str() + ":" + digest((*bytes)->getBuffer()) + "\n";
    }
  } else if (auto array = value.getAsArray()) {
    for (const auto &element : *array)
      if (!bindDependencies(element, binding, error))
        return false;
  } else if (auto object = value.getAsObject()) {
    for (const auto &entry : *object)
      if (!bindDependencies(entry.second, binding, error))
        return false;
  }
  return true;
}
} // namespace

bool tryRunSourceSearch(const SearchOptions &request, bool &handled,
                        std::string &error) {
  handled = false;
  if (request.targetConfigFile.empty())
    return true;
  auto bytes = llvm::MemoryBuffer::getFile(request.targetConfigFile);
  if (!bytes) {
    error = bytes.getError().message();
    return false;
  }
  auto parsed = llvm::json::parse((*bytes)->getBuffer());
  if (!parsed) {
    error = llvm::toString(parsed.takeError());
    return false;
  }
  auto *config = parsed->getAsObject();
  if (!config || !config->get("source_auto_candidates"))
    return true;
  handled = true;
  auto *automatic = config->getObject("source_auto_candidates");
  if (!automatic || request.nativeSourceMLIR.empty() ||
      request.backend != "air" || request.resume ||
      !request.checkpoint.empty() || request.outputDir.empty() ||
      request.maxRounds < 0 || request.maxCandidates < 1 ||
      request.beamWidth < 1 ||
      (!request.evaluator.empty() && request.evaluator != "native")) {
    error = "source_auto_candidates requires actual source, backend=air, "
            "positive candidate/beam budgets, native evaluator and a fresh "
            "output directory";
    return false;
  }
  // Other adapters must supply a shape-aware physical evaluator before this
  // path may claim their support. A generic AIR plan does not place a CGRA.
  for (const auto &entry : *automatic)
    if (entry.first != "function" && entry.first != "rows" &&
        entry.first != "cols" && entry.first != "max_fission_actions" &&
        entry.first != "tiling" && entry.first != "fusion" &&
        entry.first != "fission" && entry.first != "replica" &&
        entry.first != "wall_seconds" && entry.first != "mapping" &&
        entry.first != "task_tiling" && entry.first != "tile_page_slots" &&
        entry.first != "max_residency_proposals" &&
        entry.first != "max_residency_groups" &&
        entry.first != "max_candidate_expansions" &&
        entry.first != "max_data_choices_per_task_action") {
      error = "unknown source_auto_candidates field: " + entry.first.str();
      return false;
    }
  auto function = automatic->getString("function");
  const std::string functionName = function ? function->str() : "";
  SourceSearchOptions options;
  SourceMappingActionOptions mappingOptions;
  options.maxRounds = request.maxRounds;
  options.maxEvaluations = request.maxCandidates;
  options.beamWidth = request.beamWidth;
  options.actions.shapeDomain = {1, 1};
  auto integer = [&](llvm::StringRef key, int64_t &value) {
    if (!automatic->get(key))
      return true;
    auto number = automatic->getInteger(key);
    if (!number || *number < 1) {
      error =
          "source_auto_candidates." + key.str() + " must be a positive integer";
      return false;
    }
    value = *number;
    return true;
  };
  int64_t cuts = options.actions.maxFissionActionsPerTask;
  if (!function || function->empty() ||
      !integer("rows", options.actions.shapeDomain.rows) ||
      !integer("cols", options.actions.shapeDomain.cols) ||
      !integer("max_fission_actions", cuts)) {
    if (error.empty())
      error = "source_auto_candidates.function is required";
    return false;
  }
  options.actions.maxFissionActionsPerTask = cuts;
  int64_t expansions = options.maxCandidateExpansions;
  if (!integer("max_candidate_expansions", expansions))
    return false;
  options.maxCandidateExpansions = expansions;
  if (automatic->get("max_data_choices_per_task_action")) {
    auto count = automatic->getInteger("max_data_choices_per_task_action");
    if (!count || *count < 0) {
      error = "source_auto_candidates.max_data_choices_per_task_action must "
              "be a nonnegative integer";
      return false;
    }
    options.maxDataChoicesPerTaskAction = *count;
  }
  int64_t tileSlots = mappingOptions.tilePageSlots;
  int64_t mappingProposals = mappingOptions.maxResidencyProposals;
  int64_t mappingGroups = mappingOptions.maxResidencyGroups;
  if (!integer("tile_page_slots", tileSlots) ||
      !integer("max_residency_proposals", mappingProposals) ||
      !integer("max_residency_groups", mappingGroups))
    return false;
  mappingOptions.tilePageSlots = tileSlots;
  mappingOptions.maxResidencyProposals = mappingProposals;
  mappingOptions.maxResidencyGroups = mappingGroups;
  const std::array<std::pair<const char *, bool *>, 6> booleanFields{
      {{"tiling", &options.actions.tiling},
       {"fusion", &options.actions.fusion},
       {"fission", &options.actions.fission},
       {"replica", &options.actions.replica},
       {"mapping", &mappingOptions.mapping},
       {"task_tiling", &mappingOptions.taskTiling}}};
  for (const auto &entry : booleanFields) {
    if (!automatic->get(entry.first))
      continue;
    auto value = automatic->getBoolean(entry.first);
    if (!value) {
      error = std::string("source_auto_candidates.") + entry.first +
              " must be boolean";
      return false;
    }
    *entry.second = *value;
  }
  if (automatic->get("wall_seconds")) {
    auto seconds = automatic->getNumber("wall_seconds");
    if (!seconds || !std::isfinite(*seconds) || *seconds < 0) {
      error = "source_auto_candidates.wall_seconds must be finite and >=0";
      return false;
    }
    options.wallSeconds = *seconds;
  }
  if (llvm::sys::fs::exists(request.outputDir)) {
    error = "source search output directory must be new";
    return false;
  }
  DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, math::MathDialect, memref::MemRefDialect,
                  func::FuncDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  auto source = parseSourceString<ModuleOp>(request.nativeSourceMLIR, &context);
  if (!source) {
    error = "source search requires parseable Taskflow MLIR";
    return false;
  }
  const std::string configurationBytes = (*bytes)->getBuffer().str();
  const std::string sourceIdentity = digest(moduleText(*source));
  std::string dependencyBytes;
  if (!bindDependencies(*parsed, dependencyBytes, error))
    return false;
  auto compiler = llvm::MemoryBuffer::getFile(llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&tryRunSourceSearch)));
  if (!compiler) {
    error = "cannot bind source-search compiler bytes";
    return false;
  }
  SourceSearchBackend backend;
  backend.identity =
      "taskflow-generic-air-source-v1:" + digest((*compiler)->getBuffer());
  if (request.nativeEvaluator)
    backend.identity += ":" + request.nativeBackendIdentity;
  backend.capabilityIdentity = digest(configurationBytes + dependencyBytes);
  if (!getGenericTargetCapabilities(*parsed, mappingOptions.capabilities,
                                    error))
    return false;
  backend.materialize = makeSourceMappingActionMaterializer(mappingOptions);
  backend.enumerate = makeSourceMappingActionEnumerator(mappingOptions);
  backend.capability = [&](ModuleOp source,
                           llvm::ArrayRef<NeighborhoodShape> shapes,
                           std::string &reason) {
    if (failed(checkSourceMappingActionBindings(source, functionName, reason)))
      return false;
    // The target plugin must consume the source-owned placement and replica
    // contracts itself. Core cannot infer physical legality from shape area.
    if (request.nativeEvaluator)
      return true;
    if (hasTaskflowReplicaGroups(source)) {
      reason = "generic AIR adapter has no checked independent concurrent "
               "replica realization";
      return false;
    }
    for (const auto &shape : shapes)
      if (!shape.axes.empty() || shape.rows != 1 || shape.cols != 1) {
        reason = "generic AIR adapter has no checked multi-resource shape "
                 "realization; resource proposal remains unknown";
        return false;
      }
    return true;
  };
  // The proposal declaration is not an evaluator option. Keep its original
  // bytes in the binding, while passing only target/cost fields downstream.
  // Keep the receipt-bound configuration immutable. In particular, do not
  // erase then copy this DenseMap-backed JSON object: some supported LLVM
  // versions mishandle owned tombstone keys during a later object copy.
  llvm::json::Object evaluatorFields;
  for (const auto &entry : *config)
    if (entry.first != "source_auto_candidates")
      evaluatorFields[entry.first.str()] = entry.second;
  const llvm::json::Value evaluatorConfiguration(std::move(evaluatorFields));
  backend.evaluate = [&](ModuleOp source, ModuleOp normalized,
                         llvm::ArrayRef<NeighborhoodShape>,
                         const TaskflowSourceNormalizationWitness &) {
    ProgramSearchEvaluation observation;
    std::string reason;
    auto value =
        request.nativeEvaluator
            ? request.nativeEvaluator(moduleText(source),
                                      evaluatorConfiguration, "source", reason)
            : evaluateGenericMLIR(moduleText(normalized),
                                  evaluatorConfiguration, reason);
    auto *object = value.getAsObject();
    auto *plan = object ? object->getObject("best_plan") : nullptr;
    const auto status = object ? object->getString("status") : std::nullopt;
    observation.feasible =
        plan && (status == "passed" || status == "uncalibrated");
    // Unsupported mapping/numerics is absence of proof, not infeasibility.
    observation.feasibilityKnown = observation.feasible;
    observation.message = reason;
    if (object && object->getString("reason"))
      observation.message = object->getString("reason")->str();
    if (plan)
      if (auto cost = plan->getNumber("estimated_ms"))
        observation.costMs = *cost;
    observation.result = std::move(value);
    return observation;
  };
  SourceSearchResult result;
  if (failed(searchTaskflowSource(*source, functionName, {}, backend, options,
                                  result, error)))
    return false;
  // Rebinding catches changed, deleted or newly created referenced files.
  // Such a campaign cannot publish costs under its original cache identity.
  auto currentConfig = llvm::MemoryBuffer::getFile(request.targetConfigFile);
  auto sealedConfig = llvm::json::parse(configurationBytes);
  if (!sealedConfig) {
    error = llvm::toString(sealedConfig.takeError());
    return false;
  }
  std::string currentDependencies;
  if (!currentConfig || (*currentConfig)->getBuffer() != configurationBytes ||
      !bindDependencies(*sealedConfig, currentDependencies, error) ||
      currentDependencies != dependencyBytes) {
    error =
        "source-search configuration or dependencies changed during evaluation";
    return false;
  }
  auto parentPath = llvm::sys::path::parent_path(request.outputDir);
  if (!parentPath.empty())
    if (auto ec = llvm::sys::fs::create_directories(parentPath)) {
      error = ec.message();
      return false;
    }
  // Exclusive creation prevents a long-running search from overwriting a
  // directory that another campaign created after the initial check.
  if (auto ec = llvm::sys::fs::create_directory(request.outputDir, false)) {
    error = ec.message();
    return false;
  }
  result.report["source_fingerprint"] = sourceIdentity;
  result.report["target_fingerprint"] = backend.capabilityIdentity;
  result.report["physical_execution"] = false;
  result.report["cost_scope"] = request.nativeEvaluator
                                    ? "configured native full-graph evaluator"
                                    : "configured generic AIR cost provider";
  if (result.bestSource)
    result.report["best_normalization"] = llvm::json::Object{
        {"schema", result.bestNormalization.protocol},
        {"source_fingerprint", result.bestNormalization.sourceFingerprint},
        {"normalized_fingerprint",
         result.bestNormalization.normalizedFingerprint},
        {"normalized_tasks",
         static_cast<int64_t>(result.bestNormalization.normalizedTasks)},
        {"normalized_counters",
         static_cast<int64_t>(result.bestNormalization.normalizedCounters)},
        {"replay_verified", true}};
  const auto prefix = request.outputDir + "/";
  if (!writeFile(prefix + "source.mlir", request.nativeSourceMLIR, error) ||
      !writeFile(prefix + "target.json", configurationBytes, error))
    return false;
  if (result.bestSource) {
    auto replay = serializeSourceSearchReplay(
        functionName, backend.identity, backend.capabilityIdentity,
        result.bestActions, result.bestShapes);
    (*replay.getAsObject())["source_fingerprint"] = sourceIdentity;
    if (!writeFile(prefix + "best.source.mlir", moduleText(*result.bestSource),
                   error) ||
        !writeFile(prefix + "best.normalized.mlir",
                   moduleText(*result.bestNormalized), error) ||
        !writeFile(prefix + "replay.json",
                   llvm::formatv("{0:2}\n", replay).str(), error))
      return false;
  }
  return writeFile(
      prefix + "search.json",
      llvm::formatv("{0:2}\n", llvm::json::Value(std::move(result.report)))
          .str(),
      error);
}
} // namespace orbit::taskflow
