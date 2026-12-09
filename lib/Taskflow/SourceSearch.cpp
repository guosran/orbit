//===- SourceSearch.cpp - Public source action beam search ---------------===//
#include "Taskflow/SourceSearch.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
using namespace mlir;
namespace orbit::taskflow {
namespace {
std::string moduleBytes(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return text;
}
std::string digest(StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)),
                     true);
}
llvm::json::Array shapesJSON(ArrayRef<NeighborhoodShape> shapes) {
  llvm::json::Array rows;
  for (const auto &shape : shapes) {
    llvm::json::Object row{
        {"task", shape.task}, {"rows", shape.rows}, {"cols", shape.cols}};
    if (!shape.axes.empty()) {
      llvm::json::Array axes;
      for (int64_t extent : shape.axes)
        axes.push_back(extent);
      row["axes"] = std::move(axes);
    }
    rows.push_back(std::move(row));
  }
  return rows;
}
std::string candidateKey(ModuleOp module, ArrayRef<NeighborhoodShape> shapes,
                         const SourceSearchBackend &backend) {
  // Keep every semantic attribute. Removing only source rewrite witnesses
  // avoids evaluating identity actions repeatedly without erasing target facts.
  OwningOpRef<ModuleOp> canonical = module.clone();
  canonical->walk([&](Operation *op) {
    SmallVector<StringAttr> removed;
    for (auto attribute : op->getAttrs()) {
      StringRef name = attribute.getName().strref();
      if (name.starts_with("amoeba.fission.") ||
          name.starts_with("amoeba.tiling.") ||
          name.starts_with("amoeba.fusion."))
        removed.push_back(attribute.getName());
    }
    for (auto name : removed)
      op->removeAttr(name);
  });
  std::string text = moduleBytes(*canonical);
  auto ordered = std::vector<NeighborhoodShape>(shapes.begin(), shapes.end());
  std::sort(ordered.begin(), ordered.end(),
            [](const auto &a, const auto &b) { return a.task < b.task; });
  llvm::raw_string_ostream stream(text);
  // Length-prefixed identities prevent delimiter-dependent collisions.
  stream << '\n'
         << backend.identity.size() << ':' << backend.identity << '\n'
         << backend.capabilityIdentity.size() << ':'
         << backend.capabilityIdentity << '\n'
         << llvm::json::Value(shapesJSON(ordered));
  stream.flush();
  return digest(text);
}
// Round-robin families and their task scopes before applying a finite
// evaluation quota. The full menu remains available; ordering is not legality.
void fairProposals(std::vector<NeighborhoodAction> &actions, uint64_t round) {
  std::map<std::string, std::map<std::string, std::vector<NeighborhoodAction>>>
      groups;
  const size_t count = actions.size();
  for (auto &action : actions) {
    std::string scope = action.shapeTask;
    if (scope.empty() && !action.primitives.empty())
      scope = action.primitives.front().firstTask;
    groups[action.family][scope].push_back(std::move(action));
  }
  struct Queue {
    std::vector<std::vector<NeighborhoodAction>> scopes;
    std::vector<size_t> positions;
    size_t cursor = 0;
  };
  std::vector<Queue> families;
  for (auto &family : groups) {
    Queue queue;
    for (auto &scope : family.second)
      queue.scopes.push_back(std::move(scope.second));
    queue.positions.resize(queue.scopes.size());
    queue.cursor = round % queue.scopes.size();
    families.push_back(std::move(queue));
  }
  if (families.empty())
    return;
  std::rotate(families.begin(), families.begin() + round % families.size(),
              families.end());
  actions.clear();
  actions.reserve(count);
  while (actions.size() < count)
    for (auto &family : families)
      for (size_t tries = 0; tries < family.scopes.size(); ++tries) {
        size_t scope = family.cursor;
        family.cursor = (scope + 1) % family.scopes.size();
        if (family.positions[scope] < family.scopes[scope].size()) {
          actions.push_back(
              std::move(family.scopes[scope][family.positions[scope]++]));
          break;
        }
      }
}
struct State {
  OwningOpRef<ModuleOp> module;
  std::vector<NeighborhoodShape> shapes;
  std::vector<NeighborhoodAction> history;
  double cost = 0;
  bool scored = false;
  bool compound = false;
  std::string key;
};
State copyState(const State &state) {
  State copy;
  ModuleOp module = state.module.get();
  copy.module = module.clone();
  copy.shapes = state.shapes;
  copy.history = state.history;
  copy.cost = state.cost;
  copy.scored = state.scored;
  copy.compound = state.compound;
  copy.key = state.key;
  return copy;
}
bool taskChoice(const NeighborhoodAction &action) {
  return !action.shapeTask.empty() ||
         llvm::any_of(action.primitives, [](const auto &primitive) {
           return primitive.kind == "tile" || primitive.kind == "tiling" ||
                  primitive.kind == "replica" || primitive.kind == "placement" ||
                  primitive.kind == "native-task-tile" ||
                  primitive.kind == "fission" || primitive.kind == "fusion";
         });
}
} // namespace

llvm::json::Value serializeSourceSearchReplay(
    StringRef function, StringRef backendIdentity, StringRef capabilityIdentity,
    ArrayRef<NeighborhoodAction> actions, ArrayRef<NeighborhoodShape> shapes) {
  llvm::json::Array rows;
  for (const auto &action : actions) {
    llvm::json::Array primitives;
    for (const auto &primitive : action.primitives) {
      llvm::json::Array nodes;
      for (unsigned node : primitive.leftNodes)
        nodes.push_back(static_cast<int64_t>(node));
      primitives.push_back(
          llvm::json::Object{{"kind", primitive.kind},
                             {"first_task", primitive.firstTask},
                             {"second_task", primitive.secondTask},
                             {"mode", primitive.mode},
                             {"axis", primitive.axis},
                             {"factor", primitive.factor},
                             {"left_nodes", std::move(nodes)}});
    }
    rows.push_back(
        llvm::json::Object{{"family", action.family},
                           {"label", action.label},
                           {"primitives", std::move(primitives)},
                           {"shape_task", action.shapeTask},
                           {"shape_rows", action.shapeRows},
                           {"shape_cols", action.shapeCols},
                           {"canonical_reset", action.canonicalReset}});
  }
  return llvm::json::Object{
      {"schema", "orbit-taskflow-source-search-replay-v2"},
      {"function", function.str()},
      {"backend", backendIdentity.str()},
      {"capability", capabilityIdentity.str()},
      {"actions", std::move(rows)},
      {"shapes", shapesJSON(shapes)}};
}

LogicalResult parseSourceSearchReplay(const llvm::json::Value &record,
                                      std::string &function,
                                      std::string &backendIdentity,
                                      std::string &capabilityIdentity,
                                      std::vector<NeighborhoodAction> &actions,
                                      std::vector<NeighborhoodShape> &shapes,
                                      std::string &error) {
  error.clear();
  auto fail = [&] {
    error = "malformed source search replay record";
    return failure();
  };
  auto *root = record.getAsObject();
  if (!root || (root->size() != 6 && root->size() != 7) ||
      (root->getString("schema") != "orbit-taskflow-source-search-replay-v1" &&
       root->getString("schema") != "orbit-taskflow-source-search-replay-v2"))
    return fail();
  if (root->size() == 7) {
    auto binding = root->getString("source_fingerprint");
    if (!binding || binding->size() != 64 ||
        !llvm::all_of(*binding, [](char c) { return llvm::isHexDigit(c); }))
      return fail();
  }
  auto fn = root->getString("function"), backend = root->getString("backend"),
       capability = root->getString("capability");
  auto *rows = root->getArray("actions"), *resources = root->getArray("shapes");
  if (!fn || fn->empty() || !backend || backend->empty() || !capability ||
      capability->empty() || !rows || !resources)
    return fail();
  std::vector<NeighborhoodAction> parsedActions;
  std::vector<NeighborhoodShape> parsedShapes;
  for (const auto &value : *rows) {
    auto *row = value.getAsObject();
    if (!row || row->size() != 7)
      return fail();
    auto family = row->getString("family"), label = row->getString("label"),
         shapeTask = row->getString("shape_task");
    auto shapeRows = row->getInteger("shape_rows"),
         shapeCols = row->getInteger("shape_cols");
    auto reset = row->getBoolean("canonical_reset");
    auto *primitives = row->getArray("primitives");
    if (!family || !label || !shapeTask || !shapeRows || !shapeCols || !reset ||
        !primitives || *reset)
      return fail();
    NeighborhoodAction action;
    action.family = family->str();
    action.label = label->str();
    action.shapeTask = shapeTask->str();
    action.shapeRows = *shapeRows;
    action.shapeCols = *shapeCols;
    for (const auto &primitiveValue : *primitives) {
      auto *primitive = primitiveValue.getAsObject();
      if (!primitive || primitive->size() != 7)
        return fail();
      auto kind = primitive->getString("kind"),
           first = primitive->getString("first_task"),
           second = primitive->getString("second_task"),
           mode = primitive->getString("mode");
      auto axis = primitive->getInteger("axis"),
           factor = primitive->getInteger("factor");
      auto *nodes = primitive->getArray("left_nodes");
      if (!kind || kind->empty() || !first || !second || !mode || !axis ||
          !factor || !nodes)
        return fail();
      NeighborhoodPrimitive parsed;
      parsed.kind = kind->str();
      parsed.firstTask = first->str();
      parsed.secondTask = second->str();
      parsed.mode = mode->str();
      parsed.axis = *axis;
      parsed.factor = *factor;
      for (const auto &node : *nodes) {
        auto ordinal = node.getAsInteger();
        if (!ordinal || *ordinal < 0 ||
            static_cast<uint64_t>(*ordinal) >
                std::numeric_limits<unsigned>::max())
          return fail();
        parsed.leftNodes.push_back(*ordinal);
      }
      action.primitives.push_back(std::move(parsed));
    }
    parsedActions.push_back(std::move(action));
  }
  std::set<std::string> names;
  for (const auto &resource : *resources) {
    auto *row = resource.getAsObject();
    if (!row || (row->size() != 3 && row->size() != 4))
      return fail();
    auto task = row->getString("task");
    auto rows = row->getInteger("rows"), cols = row->getInteger("cols");
    if (!task || task->empty() || !rows || !cols || *rows <= 0 || *cols <= 0 ||
        !names.insert(task->str()).second)
      return fail();
    NeighborhoodShape shape{task->str(), *rows, *cols};
    if (row->size() == 4) {
      auto *axes = row->getArray("axes");
      if (!axes || axes->empty())
        return fail();
      for (const auto &extent : *axes) {
        auto integer = extent.getAsInteger();
        if (!integer || *integer <= 0)
          return fail();
        shape.axes.push_back(*integer);
      }
      if (!shape.validMirror())
        return fail();
    }
    parsedShapes.push_back(std::move(shape));
  }
  function = fn->str();
  backendIdentity = backend->str();
  capabilityIdentity = capability->str();
  actions = std::move(parsedActions);
  shapes = std::move(parsedShapes);
  return success();
}

LogicalResult searchTaskflowSource(ModuleOp parent, StringRef function,
                                   ArrayRef<NeighborhoodShape> initialShapes,
                                   const SourceSearchBackend &backend,
                                   const SourceSearchOptions &options,
                                   SourceSearchResult &result,
                                   std::string &error) {
  result = {};
  error.clear();
  using Clock = std::chrono::steady_clock;
  auto started = Clock::now();
  auto milliseconds = [](Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin)
        .count();
  };
  double enumerationMs = 0, materializationMs = 0, replayMs = 0,
         normalizationMs = 0, capabilityMs = 0, evaluationMs = 0;
  if (!parent || failed(verify(parent)) || backend.identity.empty() ||
      backend.capabilityIdentity.empty() || !backend.capability ||
      !backend.evaluate || !options.beamWidth ||
      !options.maxCandidateExpansions ||
      !(options.actions.shapeDomain.axes.empty()
            ? options.actions.shapeDomain.contains(1, 1)
            : options.actions.shapeDomain.contains(
                  options.actions.shapeDomain.axes)) ||
      !std::isfinite(options.wallSeconds) || options.wallSeconds < 0) {
    error = "source search requires verified source, backend "
            "capability/evaluator and beam";
    return failure();
  }
  NeighborhoodAction identity{"identity", "identity"};
  auto phaseStart = Clock::now();
  auto seed = applySourceAction(parent, function, identity, initialShapes,
                                options.actions.shapeDomain, error,
                                backend.materialize);
  materializationMs += milliseconds(phaseStart);
  if (failed(seed))
    return failure();
  if (!initialShapes.empty()) {
    if (initialShapes.size() != seed->shapes.size()) {
      error = "initial source shapes must cover each task exactly once";
      return failure();
    }
    std::set<std::string> names, sourceNames;
    for (const auto &shape : seed->shapes)
      sourceNames.insert(shape.task);
    for (const auto &shape : initialShapes)
      if (!sourceNames.count(shape.task) || !names.insert(shape.task).second ||
          !shape.validMirror() ||
          !options.actions.shapeDomain.contains(shape.dimensions())) {
        error = "initial source shape is duplicated or outside target geometry";
        return failure();
      }
  }
  const auto baseShapes = seed->shapes;
  std::vector<State> beam;
  std::set<std::string> decided;
  std::map<std::string, uint64_t> lastAttempt;
  llvm::json::Array records, diagnostics;
  uint64_t evaluations = 0, unknown = 0, rejected = 0, duplicates = 0,
           generated = 0, rounds = 0, compoundGenerated = 0,
           compoundEvaluations = 0, pinnedExpansions = 0;
  auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         started)
        .count();
  };
  std::string termination = "round-budget";
  // A completed materialization may use the final expansion slot and still
  // receive its evaluation. Time, cancellation and evaluator-call quotas must
  // instead be checked again between synchronous expensive phases.
  auto evaluationStopped = [&] {
    if (options.stopRequested && options.stopRequested()) {
      termination = "requested-stop";
      return true;
    }
    if (options.maxEvaluations && evaluations >= options.maxEvaluations) {
      termination = "evaluation-budget";
      return true;
    }
    if (options.wallSeconds && elapsed() >= options.wallSeconds) {
      termination = "wall-budget";
      return true;
    }
    return false;
  };
  auto stopped = [&] {
    if (evaluationStopped())
      return true;
    if (generated >= options.maxCandidateExpansions) {
      termination = "expansion-budget";
      return true;
    }
    return false;
  };
  auto evaluate = [&](State &state, uint64_t round) -> bool {
    if (evaluationStopped())
      return false;
    if (state.key.empty())
      state.key = candidateKey(*state.module, state.shapes, backend);
    if (decided.count(state.key) ||
        (lastAttempt.count(state.key) && lastAttempt[state.key] == round)) {
      ++duplicates;
      return false;
    }
    if (evaluationStopped())
      return false;
    lastAttempt[state.key] = round;
    auto begin = Clock::now();
    auto replayStatus = verifySourceActionReplay(
        parent, *state.module, function, state.history, baseShapes,
        state.shapes, options.actions.shapeDomain, error, backend.materialize);
    replayMs += milliseconds(begin);
    if (failed(replayStatus))
      return false;
    if (evaluationStopped())
      return false;
    llvm::json::Object record{
        {"key", state.key},
        {"round", static_cast<int64_t>(round)},
        {"actions", static_cast<int64_t>(state.history.size())},
        {"source_replay_verified", true},
        {"family",
         state.compound ? "task+data" :
         state.history.empty() ? "baseline" : state.history.back().family},
        {"action",
         state.compound
             ? state.history[state.history.size() - 2].label + "+" +
                   state.history.back().label
             : state.history.empty() ? "baseline" : state.history.back().label}};
    std::string reason;
    auto capabilitySource = moduleBytes(*state.module);
    begin = Clock::now();
    bool capable = backend.capability(*state.module, state.shapes, reason);
    capabilityMs += milliseconds(begin);
    if (capabilitySource != moduleBytes(*state.module)) {
      error = "source capability callback mutated a read-only candidate";
      return false;
    }
    if (!capable) {
      ++unknown;
      decided.insert(state.key); // Deterministic for this capability identity.
      record["status"] = "unsupported-capability";
      record["message"] = reason;
      records.push_back(std::move(record));
      return false;
    }
    if (evaluationStopped())
      return false;
    OwningOpRef<ModuleOp> normalized;
    TaskflowSourceNormalizationWitness witness;
    begin = Clock::now();
    bool normalizedOK = succeeded(
        normalizeTaskflowSource(*state.module, normalized, witness, reason));
    if (normalizedOK)
      normalizedOK = succeeded(verifyTaskflowSourceNormalization(
          *state.module, *normalized, witness, reason));
    normalizationMs += milliseconds(begin);
    if (!normalizedOK) {
      ++unknown;
      decided.insert(state.key); // Source/normalizer identity is unchanged.
      record["status"] = "unsupported-normalization";
      record["message"] = reason;
      records.push_back(std::move(record));
      return false;
    }
    if (evaluationStopped())
      return false;
    auto before = moduleBytes(*state.module);
    auto physicalBefore = moduleBytes(*normalized);
    if (evaluationStopped())
      return false;
    ++evaluations;
    begin = Clock::now();
    ProgramSearchEvaluation evaluation =
        backend.evaluate(*state.module, *normalized, state.shapes, witness);
    evaluationMs += milliseconds(begin);
    if (before != moduleBytes(*state.module) ||
        physicalBefore != moduleBytes(*normalized)) {
      error = "source evaluator mutated a read-only candidate";
      return false;
    }
    record["message"] = evaluation.message;
    record["evaluation"] = std::move(evaluation.result);
    if (!evaluation.feasibilityKnown) {
      ++unknown;
      record["status"] = "unknown";
      records.push_back(std::move(record));
      return false;
    }
    if (!evaluation.feasible) {
      ++rejected;
      decided.insert(state.key);
      record["status"] = "backend-rejected";
      records.push_back(std::move(record));
      return false;
    }
    if (!evaluation.costMs || !std::isfinite(*evaluation.costMs) ||
        *evaluation.costMs < 0) {
      ++unknown;
      record["status"] = "unpriced";
      records.push_back(std::move(record));
      return false;
    }
    state.cost = *evaluation.costMs;
    state.scored = true;
    decided.insert(state.key);
    record["status"] = "scored";
    record["cost_ms"] = state.cost;
    records.push_back(std::move(record));
    if (!result.bestCostMs || state.cost < *result.bestCostMs) {
      result.bestSource = state.module->clone();
      result.bestNormalized = normalized->clone();
      result.bestActions = state.history;
      result.bestShapes = state.shapes;
      result.bestNormalization = witness;
      result.bestCostMs = state.cost;
    }
    return true;
  };

  State baseline;
  baseline.module = std::move(seed->module);
  baseline.shapes = baseShapes;
  const bool baselineScored = evaluate(baseline, 0);
  State pinnedBaseline = copyState(baseline);
  if (baselineScored)
    beam.push_back(std::move(baseline));
  if (!error.empty())
    return failure();
  if (!options.seedActions.empty() && !stopped()) {
    State resumed;
    resumed.module = parent.clone();
    resumed.shapes = baseShapes;
    for (const auto &action : options.seedActions) {
      if (stopped())
        break;
      ++generated;
      auto begin = Clock::now();
      auto next = applySourceAction(*resumed.module, function, action,
                                    resumed.shapes, options.actions.shapeDomain,
                                    error, backend.materialize);
      materializationMs += milliseconds(begin);
      if (failed(next))
        return failure();
      resumed.module = std::move(next->module);
      resumed.shapes = std::move(next->shapes);
      resumed.history.push_back(action);
    }
    if (resumed.history.size() == options.seedActions.size() &&
        evaluate(resumed, 0))
      beam.push_back(std::move(resumed));
    if (!error.empty())
      return failure();
  }
  auto order = [](const State &a, const State &b) {
    return a.cost != b.cost ? a.cost < b.cost : a.key < b.key;
  };
  for (uint64_t round = 0;
       (!options.maxRounds || round < options.maxRounds) && !stopped();
       ++round) {
    ++rounds;
    std::vector<State> next;
    auto retain = [&](State &&state) {
      next.push_back(std::move(state));
      // Bound owned IR while exploring, not only after constructing an entire
      // neighborhood of a potentially large model.
      if (next.size() > options.beamWidth &&
          next.size() - options.beamWidth > options.beamWidth) {
        std::sort(next.begin(), next.end(), order);
        next.resize(options.beamWidth);
      }
    };
    // Keep the immutable original graph available for new round prefixes even
    // after a cheaper graph fills the beam. An unpriced original is a proposal
    // root only; it cannot become an incumbent or a scored survivor.
    if (llvm::none_of(beam, [&](const State &state) {
          return state.key == pinnedBaseline.key;
        }))
      beam.push_back(copyState(pinnedBaseline));
    for (auto &state : beam) {
      if (state.key == pinnedBaseline.key)
        ++pinnedExpansions;
      std::vector<NeighborhoodAction> actions;
      std::vector<std::string> notes;
      auto actionOptions = options.actions;
      actionOptions.round = static_cast<unsigned>(
          std::min<uint64_t>(round, std::numeric_limits<unsigned>::max()));
      auto begin = Clock::now();
      auto enumerated =
          enumerateSourceActions(*state.module, function, actionOptions,
                                 actions, notes, error, backend.enumerate);
      fairProposals(actions, round);
      enumerationMs += milliseconds(begin);
      if (failed(enumerated))
        return failure();
      for (const auto &note : notes)
        diagnostics.push_back(note);
      for (const auto &action : actions) {
        if (stopped())
          break;
        ++generated;
        std::string diagnostic;
        begin = Clock::now();
        auto materialized = applySourceAction(
            *state.module, function, action, state.shapes,
            options.actions.shapeDomain, diagnostic, backend.materialize);
        materializationMs += milliseconds(begin);
        if (failed(materialized)) {
          diagnostics.push_back(action.label + ": " + diagnostic);
          continue;
        }
        State candidate;
        candidate.module = std::move(materialized->module);
        candidate.shapes = std::move(materialized->shapes);
        candidate.history = state.history;
        candidate.history.push_back(action);
        candidate.key = candidateKey(*candidate.module, candidate.shapes, backend);
        // A task rewrite may be expensive or unsupported until a compatible
        // data-residency policy is installed. Enumerate on this actual new
        // graph before any standalone feasibility/cost-based pruning.
        std::vector<NeighborhoodAction> dataChoices;
        if (backend.enumerate && options.maxDataChoicesPerTaskAction &&
            taskChoice(action) && candidate.key != state.key &&
            !evaluationStopped()) {
          OwningOpRef<ModuleOp> proposalSource = candidate.module->clone();
          std::string dataError;
          begin = Clock::now();
          if (failed(backend.enumerate(*proposalSource, function, actionOptions,
                                       dataChoices, dataError))) {
            diagnostics.push_back(action.label + ": data choices: " + dataError);
            dataChoices.clear();
          }
          enumerationMs += milliseconds(begin);
          llvm::erase_if(dataChoices, [](const NeighborhoodAction &choice) {
            return choice.family != "native-mapping" ||
                   !choice.shapeTask.empty() || choice.canonicalReset;
          });
          fairProposals(dataChoices, round);
          if (!dataChoices.empty())
            std::rotate(dataChoices.begin(),
                        dataChoices.begin() + round % dataChoices.size(),
                        dataChoices.end());
          if (dataChoices.size() > options.maxDataChoicesPerTaskAction)
            dataChoices.resize(options.maxDataChoicesPerTaskAction);
        }
        if (evaluate(candidate, round + 1)) {
          if (dataChoices.empty())
            retain(std::move(candidate));
          else
            retain(copyState(candidate));
        }
        if (!error.empty())
          return failure();
        for (const auto &dataChoice : dataChoices) {
          if (stopped())
            break;
          ++generated;
          ++compoundGenerated;
          begin = Clock::now();
          auto combined = applySourceAction(
              *candidate.module, function, dataChoice, candidate.shapes,
              options.actions.shapeDomain, diagnostic, backend.materialize);
          materializationMs += milliseconds(begin);
          if (failed(combined)) {
            diagnostics.push_back(action.label + "+" + dataChoice.label +
                                  ": " + diagnostic);
            continue;
          }
          State complete;
          complete.module = std::move(combined->module);
          complete.shapes = std::move(combined->shapes);
          // Preserve action boundaries: legacy shape edits run after their
          // primitives, so flattening them into a single action would reorder
          // the data policy relative to its source binding.
          complete.history = candidate.history;
          complete.history.push_back(dataChoice);
          complete.compound = true;
          const uint64_t before = evaluations;
          if (evaluate(complete, round + 1))
            retain(std::move(complete));
          compoundEvaluations += evaluations - before;
          if (!error.empty())
            return failure();
        }
      }
      // Keep scored predecessors eligible; the baseline is pinned separately.
      if (state.scored && state.key != pinnedBaseline.key)
        retain(std::move(state));
      if (stopped())
        break;
    }
    std::sort(next.begin(), next.end(), order);
    std::set<std::string> kept;
    std::vector<State> survivors;
    for (auto &state : next)
      if (survivors.size() < options.beamWidth && kept.insert(state.key).second)
        survivors.push_back(std::move(state));
    beam = std::move(survivors);
  }
  result.report = llvm::json::Object{
      {"schema", "orbit-taskflow-source-search-v1"},
      {"backend", backend.identity},
      {"capability", backend.capabilityIdentity},
      {"source_fingerprint", digest(moduleBytes(parent))},
      {"termination", termination},
      {"complete_domain", false},
      {"global_optimality_claim", false},
      {"evaluation_scope", "complete-source-graph-and-data-policy"},
      {"pinned_baseline", true},
      {"baseline_expansions", static_cast<int64_t>(pinnedExpansions)},
      {"max_candidate_expansions",
       static_cast<int64_t>(options.maxCandidateExpansions)},
      {"compound_generated", static_cast<int64_t>(compoundGenerated)},
      {"compound_evaluations", static_cast<int64_t>(compoundEvaluations)},
      {"max_data_choices_per_task_action",
       static_cast<int64_t>(options.maxDataChoicesPerTaskAction)},
      {"task_action_scope",
       options.actions.fusion || options.actions.fission
           ? "replica-and-tiling-with-explicit-legacy-actions"
           : "replica-and-tiling"},
      {"deterministic_unsupported_cached", true},
      {"runtime_unknown_retry_policy", "at-most-once-per-round"},
      {"has_best", bool(result.bestCostMs)},
      {"rounds", static_cast<int64_t>(rounds)},
      {"generated", static_cast<int64_t>(generated)},
      {"evaluations", static_cast<int64_t>(evaluations)},
      {"unknown", static_cast<int64_t>(unknown)},
      {"backend_rejected", static_cast<int64_t>(rejected)},
      {"deduplicated", static_cast<int64_t>(duplicates)},
      {"elapsed_seconds", elapsed()},
      {"proposal_order", "round-robin-family-and-task; rotated-by-round"},
      {"phase_ms", llvm::json::Object{{"enumeration", enumerationMs},
                                      {"materialization", materializationMs},
                                      {"replay", replayMs},
                                      {"normalization", normalizationMs},
                                      {"capability", capabilityMs},
                                      {"evaluation", evaluationMs}}},
      {"observations", std::move(records)},
      {"diagnostics", std::move(diagnostics)},
      {"initial_shapes", shapesJSON(baseShapes)},
      {"replay", serializeSourceSearchReplay(
                     function, backend.identity, backend.capabilityIdentity,
                     result.bestActions, result.bestShapes)}};
  if (result.bestCostMs)
    result.report["best_cost_ms"] = *result.bestCostMs;
  return success();
}
} // namespace orbit::taskflow
