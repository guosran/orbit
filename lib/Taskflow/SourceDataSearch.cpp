#include "Taskflow/SourceDataSearch.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
std::string text(ModuleOp module) {
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  module.print(stream, OpPrintingFlags().printGenericOpForm());
  stream.flush();
  return bytes;
}
void canonical(const j::Value &value, llvm::raw_ostream &stream) {
  if (auto *object = value.getAsObject()) {
    std::vector<std::pair<std::string, const j::Value *>> fields;
    for (const auto &field : *object)
      fields.emplace_back(field.first.str(), &field.second);
    std::sort(fields.begin(), fields.end(), [](const auto &a, const auto &b) {
      return a.first < b.first;
    });
    stream << '{';
    bool first = true;
    for (const auto &field : fields) {
      if (!first) stream << ',';
      first = false;
      stream << j::Value(field.first) << ':';
      canonical(*field.second, stream);
    }
    stream << '}';
  } else if (auto *array = value.getAsArray()) {
    stream << '[';
    bool first = true;
    for (const auto &entry : *array) {
      if (!first) stream << ',';
      first = false;
      canonical(entry, stream);
    }
    stream << ']';
  } else {
    stream << value;
  }
}
j::Value domainJSON(const SourceDataSearchDomain &domain) {
  j::Array dimensions, constraints, activations;
  for (const auto &dimension : domain.space.dimensions) {
    j::Array choices;
    for (const auto &choice : dimension.choices)
      choices.push_back(j::Object{{"id", choice.id}, {"binding", choice.binding}});
    dimensions.push_back(j::Object{{"id", dimension.id}, {"scope", dimension.scope},
        {"status", dimension.status}, {"reason", dimension.reason},
        {"choices", std::move(choices)}});
  }
  for (const auto &constraint : domain.space.constraints) {
    j::Array axes, tuples;
    for (auto axis : constraint.dimensions) axes.push_back(int64_t(axis));
    for (const auto &tuple : constraint.allowedTuples) tuples.push_back(j::Array(tuple));
    constraints.push_back(j::Object{{"dimensions", std::move(axes)},
                                     {"allowed_tuples", std::move(tuples)}});
  }
  for (const auto &activation : domain.space.activations) {
    j::Array terms;
    for (const auto &term : activation.anyOf)
      terms.push_back(j::Object{{"dimension", int64_t(term.dimension)},
                                {"choices", j::Array(term.choices)}});
    activations.push_back(j::Object{{"dimension", int64_t(activation.dimension)},
                                    {"any_of", std::move(terms)}});
  }
  return j::Object{{"identity", domain.identity},
      {"source_fingerprint", domain.sourceFingerprint},
      {"normalized_fingerprint", domain.normalizedFingerprint},
      {"dimensions", std::move(dimensions)}, {"constraints", std::move(constraints)},
      {"activation_constraints", std::move(activations)}};
}
std::string fingerprint(const j::Value &value) {
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  canonical(value, stream);
  stream.flush();
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
}
bool bound(const SourceDataSearchDomain &domain,
           const TaskflowSourceNormalizationWitness &witness,
           std::string &error) {
  if (domain.identity.empty() || domain.sourceFingerprint != witness.sourceFingerprint ||
      domain.normalizedFingerprint != witness.normalizedFingerprint) {
    error = "data domain is not bound to this exact source and normalization";
    return false;
  }
  return true;
}
bool bindings(const SourceDataSearchDomain &domain,
              const std::vector<int64_t> &assignment, j::Array &out,
              std::string &error) {
  out.clear();
  if (assignment.size() != domain.space.dimensions.size()) {
    error = "data assignment does not cover the current source-bound domain";
    return false;
  }
  for (size_t d = 0; d < assignment.size(); ++d) {
    const auto &dimension = domain.space.dimensions[d];
    if (assignment[d] < 0 || uint64_t(assignment[d]) >= dimension.choices.size()) {
      error = "data assignment is outside its source-bound choice domain";
      return false;
    }
    const auto &choice = dimension.choices[assignment[d]];
    out.push_back(j::Object{{"dimension", dimension.id}, {"scope", dimension.scope},
        {"choice_index", assignment[d]}, {"choice", choice.id},
        {"binding", choice.binding}});
  }
  return true;
}
bool priced(const ProgramSearchEvaluation &evaluation) {
  return evaluation.feasibilityKnown && evaluation.feasible && evaluation.costMs &&
         std::isfinite(*evaluation.costMs) && *evaluation.costMs >= 0;
}
struct TableStats {
  uint64_t rawCells = 0, cells = 0, duplicateRows = 0, tautologies = 0;
  uint64_t rawActivationCells = 0;
  bool tablesWithinRawLimits = true, activationCountComplete = false;
  bool withinRawLimits = true;
};
// A valid in-range table with exactly product(domain sizes) unique rows is
// the whole Cartesian domain. Cardinality proves this without sampling or
// enumerating any missing rows. Malformed tables remain for ProgramSearch's
// normal validation; simplification never hides an invalid entry.
ProgramSearchSpace simplify(const ProgramSearchSpace &space,
                            const ProgramSearchOptions &options, bool enabled,
                            TableStats &stats) {
  for (const auto &table : space.constraints) {
    const uint64_t arity = table.dimensions.size();
    if (arity > uint64_t(options.maxTupleCells) ||
        (arity && table.allowedTuples.size() >
                      (uint64_t(options.maxTupleCells) - stats.rawCells) / arity)) {
      stats.withinRawLimits = false;
      stats.tablesWithinRawLimits = false;
      break;
    }
    stats.rawCells += arity * table.allowedTuples.size();
  }
  stats.cells = stats.rawCells;
  // Bound the original combined domain before allocating row sets or
  // deleting a tautology. Simplification must not launder an oversized raw
  // table+activation payload into a smaller admitted solver payload.
  if (stats.withinRawLimits) {
    const uint64_t available = uint64_t(options.maxTupleCells) - stats.rawCells;
    for (const auto &activation : space.activations) {
      if ((options.stopRequested && options.stopRequested()) ||
          stats.rawActivationCells >= available) {
        stats.withinRawLimits = false;
        return space;
      }
      ++stats.rawActivationCells;
      for (const auto &term : activation.anyOf) {
        if (options.stopRequested && options.stopRequested()) {
          stats.withinRawLimits = false;
          return space;
        }
        // Preserve invalid terms verbatim for ProgramSearch's fail-closed
        // validation, without scanning a zero-literal tail or building sets.
        if (term.choices.empty()) return space;
        if (term.choices.size() > available - stats.rawActivationCells) {
          stats.withinRawLimits = false;
          return space;
        }
        stats.rawActivationCells += term.choices.size();
      }
    }
    stats.activationCountComplete = true;
  }
  if (!enabled || !stats.withinRawLimits ||
      space.dimensions.size() > uint64_t(options.maxVariables) ||
      space.constraints.size() > uint64_t(options.maxConstraints) ||
      space.activations.size() > uint64_t(options.maxConstraints) - space.constraints.size())
    return space;
  ProgramSearchSpace result;
  result.dimensions = space.dimensions;
  result.activations = space.activations;
  stats.cells = 0;
  for (const auto &table : space.constraints) {
    bool valid = !table.dimensions.empty();
    std::set<size_t> axes;
    for (size_t axis : table.dimensions)
      if (axis >= space.dimensions.size() || !axes.insert(axis).second ||
          space.dimensions[axis].choices.empty()) valid = false;
    std::set<std::vector<int64_t>> rows;
    if (valid)
      for (const auto &row : table.allowedTuples) {
        if (row.size() != table.dimensions.size()) { valid = false; break; }
        for (size_t i = 0; i < row.size(); ++i)
          if (row[i] < 0 || uint64_t(row[i]) >=
                                space.dimensions[table.dimensions[i]].choices.size())
            valid = false;
        if (!valid) break;
        rows.insert(row);
      }
    if (!valid) {
      result.constraints.push_back(table);
      stats.cells += table.dimensions.size() * table.allowedTuples.size();
      continue;
    }
    stats.duplicateRows += table.allowedTuples.size() - rows.size();
    uint64_t product = 1;
    bool full = true;
    for (size_t axis : table.dimensions) {
      const auto count = space.dimensions[axis].choices.size();
      if (count > rows.size() / product) { full = false; break; }
      product *= count;
    }
    if (full && product == rows.size()) { ++stats.tautologies; continue; }
    auto &kept = result.constraints.emplace_back();
    kept.dimensions = table.dimensions;
    kept.allowedTuples.assign(rows.begin(), rows.end());
    stats.cells += kept.dimensions.size() * kept.allowedTuples.size();
  }
  return result;
}
j::Object structure(ModuleOp source, ModuleOp normalized,
                    const ProgramSearchSpace &space) {
  int64_t tasks = 0, operations = 0, loops = 0, choices = 0;
  source.walk([&](Operation *op) { tasks += op->getName().getStringRef() == "taskflow.task"; });
  normalized.walk([&](Operation *op) {
    ++operations;
    auto name = op->getName().getStringRef();
    loops += name == "scf.for" || name == "affine.for" || name == "taskflow.counter";
  });
  uint64_t product = 1;
  bool overflow = false;
  for (const auto &dimension : space.dimensions) {
    choices += dimension.choices.size();
    if (!overflow && dimension.choices.size() &&
        product > uint64_t(INT64_MAX) / dimension.choices.size()) overflow = true;
    if (!overflow) product *= dimension.choices.size();
  }
  return j::Object{{"source_tasks", tasks}, {"normalized_operations", operations},
      {"normalized_loops", loops}, {"data_dimensions", int64_t(space.dimensions.size())},
      {"local_data_choices", choices},
      {"assignment_cartesian_upper_bound", overflow ? j::Value(nullptr) : j::Value(int64_t(product))},
      {"assignment_upper_bound_overflow", overflow},
      {"assignment_upper_bound_ignores_compatibility", true}};
}
} // namespace

LogicalResult orbit::taskflow::searchTaskflowSourceData(
    ModuleOp parent, llvm::StringRef function,
    llvm::ArrayRef<NeighborhoodShape> initialShapes,
    const SourceDataSearchBackend &backend, const SourceDataSearchOptions &options,
    SourceDataSearchResult &out, std::string &error) {
  out = {};
  error.clear();
  if (!backend.buildDataSpace || !backend.evaluatePlan ||
      !options.maxEvaluations || options.maxEvaluations > uint64_t(INT64_MAX) ||
      !std::isfinite(options.wallSeconds) || options.wallSeconds <= 0 ||
      !std::isfinite(options.source.wallSeconds) || options.source.wallSeconds < 0 ||
      options.data.maxEvaluations <= 0 ||
      !std::isfinite(options.data.wallSeconds) || options.data.wallSeconds <= 0 ||
      options.data.maxVariables <= 0 || options.data.maxConstraints <= 0 ||
      options.data.maxTupleCells <= 0 || options.data.workers < 1 ||
      options.data.workers > 16 || options.data.seed < 0 ||
      (options.data.proposalPolicy != "coverage" && options.data.proposalPolicy != "adaptive-neighborhood" &&
       options.data.proposalPolicy != "multiscale-neighborhood") ||
      options.data.globalCoveragePeriod < 2 || options.data.globalCoveragePeriod > 1024 ||
      !std::isfinite(options.data.proposalSolveSeconds) || options.data.proposalSolveSeconds <= 0) {
    error = "source/data search requires bound domain/evaluator and finite positive budgets";
    return failure();
  }
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  const double campaignWall = options.source.wallSeconds > 0
      ? std::min(options.wallSeconds, options.source.wallSeconds) : options.wallSeconds;
  uint64_t evaluations = 0, graphs = 0, unknown = 0, unpriced = 0, rejected = 0;
  double domainMs = 0, simplificationMs = 0, dataSearchMs = 0, backendMs = 0;
  std::optional<double> bestCost;
  std::string fatalError, termination;
  bool cancellationObserved = false;
  j::Array trace, domains;
  auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
  auto remaining = [&] { return campaignWall - elapsed(); };
  auto stopped = [&] {
    if (!fatalError.empty()) { termination = "invalid-provider-contract"; return true; }
    if (cancellationObserved ||
        (options.stopRequested && options.stopRequested()) ||
        (options.source.stopRequested && options.source.stopRequested()) ||
        (options.data.stopRequested && options.data.stopRequested())) {
      cancellationObserved = true;
      termination = "requested-stop"; return true;
    }
    if (evaluations >= options.maxEvaluations) { termination = "evaluation-budget"; return true; }
    if (remaining() <= 0) { termination = "wall-budget"; return true; }
    return false;
  };
  auto composed = backend.base;
  composed.evaluate = [&](ModuleOp source, ModuleOp normalized,
                           llvm::ArrayRef<NeighborhoodShape> shapes,
                           const TaskflowSourceNormalizationWitness &witness) {
    ProgramSearchEvaluation unknownResult;
    unknownResult.feasibilityKnown = false;
    if (stopped()) {
      unknownResult.message = termination;
      return unknownResult;
    }
    const uint64_t graph = graphs++;
    const auto sourceBefore = text(source), normalizedBefore = text(normalized);
    SourceDataSearchDomain domain;
    std::string diagnostic;
    const auto buildStarted = Clock::now();
    auto built = backend.buildDataSpace(source, normalized, shapes, witness,
                                        domain, diagnostic);
    const auto graphDomainMs = std::chrono::duration<double, std::milli>(Clock::now() - buildStarted).count();
    domainMs += graphDomainMs;
    if (sourceBefore != text(source) || normalizedBefore != text(normalized)) {
      fatalError = "data domain provider mutated a read-only source/normalization";
      unknownResult.message = fatalError;
      return unknownResult;
    }
    if (failed(built)) {
      unknownResult.message = diagnostic;
      domains.push_back(j::Object{{"task_graph", int64_t(graph)},
          {"source_fingerprint", witness.sourceFingerprint},
          {"status", "unsupported-data-domain"}, {"message", diagnostic}});
      return unknownResult;
    }
    if (!bound(domain, witness, fatalError)) {
      unknownResult.message = fatalError;
      return unknownResult;
    }
    const auto domainFingerprint = fingerprint(domainJSON(domain));
    if (stopped()) { unknownResult.message = termination; return unknownResult; }
    auto innerOptions = options.data;
    innerOptions.maxEvaluations = std::min(innerOptions.maxEvaluations,
        int64_t(options.maxEvaluations - evaluations));
    innerOptions.wallSeconds = std::min(innerOptions.wallSeconds, remaining());
    const auto innerStarted = Clock::now();
    auto innerStopped = [&] {
      return stopped() || std::chrono::duration<double>(Clock::now() - innerStarted).count()
                                >= innerOptions.wallSeconds;
    };
    innerOptions.stopRequested = innerStopped;
    TableStats tableStats;
    const auto simplifyStarted = Clock::now();
    auto solverSpace = simplify(domain.space, innerOptions,
                                options.simplifyCompatibilityTables, tableStats);
    const auto graphSimplificationMs = std::chrono::duration<double, std::milli>(Clock::now() - simplifyStarted).count();
    simplificationMs += graphSimplificationMs;
    const auto graphEvaluationsStart = evaluations;
    const auto searchStarted = Clock::now();
    auto inner = searchProgramSpace(solverSpace,
        [&](const std::vector<int64_t> &assignment) {
      ProgramSearchEvaluation evaluation;
      evaluation.feasibilityKnown = false;
      if (innerStopped()) { evaluation.message = "inner/campaign quota or stop"; return evaluation; }
      j::Array selected;
      if (!bindings(domain, assignment, selected, fatalError)) {
        evaluation.message = fatalError;
        return evaluation;
      }
      if (sourceBefore != text(source) || normalizedBefore != text(normalized)) {
        fatalError = "source changed between source-bound data evaluations";
        evaluation.message = fatalError;
        return evaluation;
      }
      if (innerStopped()) { evaluation.message = "inner/campaign quota or stop"; return evaluation; }
      ++evaluations;
      const auto callbackStarted = Clock::now();
      evaluation = backend.evaluatePlan(source, normalized, shapes, witness,
                                         domain, assignment);
      backendMs += std::chrono::duration<double, std::milli>(Clock::now() - callbackStarted).count();
      if (sourceBefore != text(source) || normalizedBefore != text(normalized) ||
          fingerprint(domainJSON(domain)) != domainFingerprint) {
        fatalError = "full-plan evaluator mutated a read-only source/normalization/data domain";
        evaluation = {};
        evaluation.feasibilityKnown = false;
        evaluation.message = fatalError;
        return evaluation;
      }
      if (evaluation.costMs && (!std::isfinite(*evaluation.costMs) || *evaluation.costMs < 0)) {
        evaluation.costMs.reset();
        evaluation.message += "; invalid full-plan cost retained as unknown";
      }
      if (!evaluation.feasibilityKnown) ++unknown;
      else if (!evaluation.feasible) ++rejected;
      else if (!evaluation.costMs) ++unpriced;
      trace.push_back(j::Object{{"call", int64_t(evaluations)}, {"task_graph", int64_t(graph)},
          {"source_fingerprint", witness.sourceFingerprint},
          {"normalized_fingerprint", witness.normalizedFingerprint},
          {"data_domain_identity", domain.identity}, {"data_domain_fingerprint", domainFingerprint},
          {"assignment", j::Array(assignment)}, {"data_bindings", j::Array(selected)},
          {"feasibility_known", evaluation.feasibilityKnown}, {"feasible", evaluation.feasible},
          {"cost_ms", evaluation.costMs ? j::Value(*evaluation.costMs) : j::Value(nullptr)},
          {"message", evaluation.message}});
      if (priced(evaluation) && (!bestCost || *evaluation.costMs < *bestCost)) {
        bestCost = evaluation.costMs;
        out.bestDataDomainIdentity = domain.identity;
        out.bestDataDomainFingerprint = domainFingerprint;
        out.bestDataAssignment = assignment;
        out.bestDataBindings = selected;
        out.bestBackendResult = evaluation.result;
      }
      return evaluation;
    }, innerOptions);
    const auto graphSearchMs = std::chrono::duration<double, std::milli>(Clock::now() - searchStarted).count();
    dataSearchMs += graphSearchMs;
    domains.push_back(j::Object{{"task_graph", int64_t(graph)},
        {"source_fingerprint", witness.sourceFingerprint},
        {"normalized_fingerprint", witness.normalizedFingerprint},
        {"data_domain_identity", domain.identity}, {"data_domain_fingerprint", domainFingerprint},
        {"structure", structure(source, normalized, domain.space)},
        {"full_plan_evaluations", int64_t(evaluations - graphEvaluationsStart)},
        {"requested_data_evaluation_prefix", innerOptions.maxEvaluations},
        {"phase_ms", j::Object{{"domain_generation", graphDomainMs},
            {"compatibility_simplification", graphSimplificationMs}, {"data_search", graphSearchMs}}},
        {"compatibility_simplification", j::Object{
            {"enabled", options.simplifyCompatibilityTables}, {"semantics", "exact-domain-equivalence"},
            {"raw_table_payload_within_limit", tableStats.tablesWithinRawLimits},
            {"raw_combined_payload_within_limit", tableStats.withinRawLimits && tableStats.activationCountComplete},
            {"raw_tuple_cells", tableStats.tablesWithinRawLimits ? j::Value(int64_t(tableStats.rawCells)) : j::Value(nullptr)},
            {"raw_activation_literal_cells", tableStats.activationCountComplete ? j::Value(int64_t(tableStats.rawActivationCells)) : j::Value(nullptr)},
            {"solver_tuple_cells", tableStats.withinRawLimits ? j::Value(int64_t(tableStats.cells)) : j::Value(nullptr)},
            {"duplicate_rows_removed", int64_t(tableStats.duplicateRows)},
            {"tautological_tables_removed", int64_t(tableStats.tautologies)}}},
        {"data_search", j::Object(inner.report)}});
    if (!inner.hasBest) {
      unknownResult.message = "no checked feasible complete plan in bounded data search";
      unknownResult.result = j::Object{{"data_search", std::move(inner.report)}};
      return unknownResult;
    }
    auto evaluation = std::move(inner.bestEvaluation);
    evaluation.result = j::Object{{"schema", "orbit-source-data-plan-v1"},
        {"data_domain_identity", domain.identity}, {"data_domain_fingerprint", domainFingerprint},
        {"assignment", j::Array(inner.bestAssignment)},
        {"backend_result", std::move(evaluation.result)},
        {"data_search", std::move(inner.report)}};
    return evaluation;
  };
  auto outerOptions = options.source;
  outerOptions.maxDataChoicesPerTaskAction = 0;
  outerOptions.stopRequested = stopped;
  outerOptions.wallSeconds = campaignWall;
  if (failed(searchTaskflowSource(parent, function, initialShapes, composed,
                                  outerOptions, out.source, error)))
    return failure();
  if (!fatalError.empty()) { error = fatalError; return failure(); }
  stopped();
  if (termination.empty()) termination = out.source.report.getString("termination").value_or("bounded-search").str();
  if (out.source.bestCostMs != bestCost) {
    error = "selected task source and complete data-plan cost differ";
    return failure();
  }
  out.report = j::Object{{"schema", "orbit-taskflow-source-data-search-v1"},
      {"backend", backend.base.identity}, {"capability", backend.base.capabilityIdentity},
      {"termination", termination}, {"has_best", bool(bestCost)},
      {"global_optimality_claim", false}, {"complete_domain", false},
      {"evaluation_scope", "complete-authenticated-task-graph-and-data-assignment"},
      {"standalone_task_prepricing", false}, {"data_domain_regenerated_per_task_graph", true},
      {"initialization", j::Object{{"baseline", "caller-input-source-with-all-zero-data-assignment"},
          {"caller_input_preoptimized", "unknown"},
          {"seed_actions", int64_t(options.source.seedActions.size())},
          {"baseline_precedes_seed_actions", true}}},
      {"phase_ms", j::Object{{"domain_generation", domainMs},
          {"compatibility_simplification", simplificationMs},
          {"data_search_including_backend", dataSearchMs}, {"backend", backendMs}}},
      {"evaluations", int64_t(evaluations)}, {"task_graphs", int64_t(graphs)},
      {"unknown", int64_t(unknown)}, {"unpriced", int64_t(unpriced)}, {"rejected", int64_t(rejected)},
      {"max_evaluations", int64_t(options.maxEvaluations)},
      {"wall_seconds", campaignWall}, {"elapsed_seconds", elapsed()},
      {"callback_preemptible", false}, {"solver_preemptible", false},
      {"data_assignments", std::move(trace)}, {"task_data_domains", std::move(domains)},
      {"source_search", j::Object(out.source.report)}};
  if (bestCost) {
    out.report["best_cost_ms"] = *bestCost;
    out.report["source_fingerprint"] = out.source.bestNormalization.sourceFingerprint;
    out.report["normalized_fingerprint"] = out.source.bestNormalization.normalizedFingerprint;
    auto sourceReplay = serializeSourceSearchReplay(function, backend.base.identity,
        backend.base.capabilityIdentity, out.source.bestActions, out.source.bestShapes);
    if (auto original = out.source.report.getString("source_fingerprint"))
      (*sourceReplay.getAsObject())["source_fingerprint"] = original->str();
    out.report["replay"] = j::Object{
        {"source", std::move(sourceReplay)},
        {"data_domain_identity", out.bestDataDomainIdentity},
        {"data_domain_fingerprint", out.bestDataDomainFingerprint},
        {"source_fingerprint", out.source.bestNormalization.sourceFingerprint},
        {"normalized_fingerprint", out.source.bestNormalization.normalizedFingerprint},
        {"assignment", j::Array(out.bestDataAssignment)},
        {"data_bindings", j::Array(out.bestDataBindings)}};
  }
  const double finalElapsed = elapsed();
  out.report["elapsed_seconds"] = finalElapsed;
  out.report["returned_after_deadline"] = finalElapsed > campaignWall;
  out.report["deadline_overrun_seconds"] = std::max(0., finalElapsed - campaignWall);
  return success();
}

LogicalResult orbit::taskflow::verifySourceDataSearchReplay(
    ModuleOp parent, llvm::StringRef function,
    llvm::ArrayRef<NeighborhoodShape> initialShapes,
    const SourceDataSearchBackend &backend, const SourceDataSearchOptions &options,
    const SourceDataSearchResult &result, std::string &error) {
  error.clear();
  if (!result.source.bestSource || !result.source.bestNormalized ||
      !result.source.bestCostMs || !backend.buildDataSpace ||
      result.source.report.getString("backend") != backend.base.identity ||
      result.source.report.getString("capability") != backend.base.capabilityIdentity) {
    error = "source/data replay requires a selected plan and the same backend contract";
    return failure();
  }
  ModuleOp source = result.source.bestSource.get(), normalized = result.source.bestNormalized.get();
  if (failed(verifySourceActionReplay(parent, source, function, result.source.bestActions,
          initialShapes, result.source.bestShapes, options.source.actions.shapeDomain,
          error, backend.base.materialize)) ||
      failed(verifyTaskflowSourceNormalization(source, normalized,
          result.source.bestNormalization, error)))
    return failure();
  const auto before = text(source), physicalBefore = text(normalized);
  SourceDataSearchDomain domain;
  if (failed(backend.buildDataSpace(source, normalized, result.source.bestShapes,
          result.source.bestNormalization, domain, error)))
    return failure();
  if (before != text(source) || physicalBefore != text(normalized)) {
    error = "replay data provider mutated read-only source/normalization";
    return failure();
  }
  if (!bound(domain, result.source.bestNormalization, error))
    return failure();
  j::Array selected;
  if (domain.identity != result.bestDataDomainIdentity ||
      fingerprint(domainJSON(domain)) != result.bestDataDomainFingerprint ||
      !bindings(domain, result.bestDataAssignment, selected, error) ||
      fingerprint(j::Value(std::move(selected))) != fingerprint(j::Value(j::Array(result.bestDataBindings)))) {
    if (error.empty()) error = "selected data domain or bindings differ from exact regenerated replay";
    return failure();
  }
  return success();
}
