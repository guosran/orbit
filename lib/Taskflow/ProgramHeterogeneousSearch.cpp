#include "Taskflow/ProgramHeterogeneousSearch.h"
#include "Taskflow/ProgramTargetBinding.h"
#include "Taskflow/StructuredProgram.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
bool fail(std::string &error, const std::string &message) {
  error = "public heterogeneous search: " + message;
  return false;
}
j::Array numbers(const std::vector<size_t> &values) {
  j::Array a;
  for (auto v : values)
    a.push_back(int64_t(v));
  return a;
}
j::Value choiceJSON(const HeterogeneousMappingChoice &choice) {
  j::Array devices;
  for (auto &v : choice.taskDevices)
    devices.push_back(v);
  return j::Object{{"task_devices", std::move(devices)},
                   {"cuts", numbers(choice.cuts)}};
}
j::Value spaceJSON(const GenericAnalysis &source,
                   const ProgramSearchSpace &space) {
  j::Array dimensions, tables;
  for (auto &d : space.dimensions) {
    j::Array choices;
    for (auto &c : d.choices)
      choices.push_back(
          j::Object{{"id", c.id}, {"binding", j::Value(c.binding)}});
    dimensions.push_back(j::Object{{"id", d.id},
                                   {"scope", d.scope},
                                   {"status", d.status},
                                   {"reason", d.reason},
                                   {"choices", std::move(choices)}});
  }
  for (auto &t : space.constraints) {
    j::Array rows;
    for (auto &r : t.allowedTuples) {
      j::Array values;
      for (auto v : r)
        values.push_back(v);
      rows.push_back(std::move(values));
    }
    tables.push_back(j::Object{{"dimensions", numbers(t.dimensions)},
                               {"allowed_tuples", std::move(rows)}});
  }
  return j::Object{{"schema", "orbit.public-heterogeneous-space.v28"},
                   {"source_fingerprint", source.bodyFingerprint},
                   {"source_task_count", int64_t(source.tasks.size())},
                   {"dimensions", std::move(dimensions)},
                   {"constraints", std::move(tables)}};
}
bool decode(const GenericAnalysis &source, const ProgramSearchSpace &space,
            const std::vector<int64_t> &assignment,
            HeterogeneousMappingChoice &choice, std::string &error) {
  const size_t n = source.tasks.size();
  if (!n || n > SIZE_MAX / 2 || space.dimensions.size() != 2 * n - 1 ||
      assignment.size() != space.dimensions.size())
    return fail(
        error,
        "domain must contain exactly N device and N-1 boundary dimensions");
  choice = {};
  choice.taskDevices.resize(n);
  std::set<std::string> ids;
  for (size_t i = 0; i < space.dimensions.size(); ++i) {
    const auto &d = space.dimensions[i];
    bool device = i < n;
    size_t task = device ? i : i - n + 1;
    std::string expected =
        (device ? "device.task." : "boundary.before.") + std::to_string(task);
    if (d.id != expected || !ids.insert(d.id).second || d.choices.empty())
      return fail(error, "missing, aliased, reordered or empty dimension: " +
                             expected);
    if (assignment[i] < 0 || uint64_t(assignment[i]) >= d.choices.size())
      return fail(error, "choice index outside declared domain");
    std::set<std::string> values, choiceIDs;
    for (size_t c = 0; c < d.choices.size(); ++c) {
      const auto &value = d.choices[c];
      auto *binding = value.binding.getAsObject();
      if (!binding || binding->size() != 2 || value.id.empty() ||
          !choiceIDs.insert(value.id).second)
        return fail(error, "choice needs an exact typed binding and unique ID");
      std::string key;
      if (device) {
        auto index = binding->getInteger("task");
        auto v = binding->getString("device");
        if (!index || *index != int64_t(task) || !v ||
            (*v != "cpu" && *v != "npu"))
          return fail(error, "invalid source task/device binding");
        key = v->str();
        if (c == size_t(assignment[i]))
          choice.taskDevices[task] = key;
      } else {
        auto index = binding->getInteger("before_task");
        auto v = binding->getBoolean("cut");
        if (!index || *index != int64_t(task) || !v)
          return fail(error, "invalid source boundary binding");
        key = *v ? "cut" : "join";
        if (c == size_t(assignment[i]) && *v)
          choice.cuts.push_back(task);
      }
      if (!values.insert(key).second)
        return fail(error, "duplicate semantic choice in dimension");
    }
  }
  for (const auto &t : space.constraints) {
    if (t.dimensions.empty())
      return fail(error, "empty compatibility table scope");
    std::set<size_t> axes;
    for (auto a : t.dimensions)
      if (a >= assignment.size() || !axes.insert(a).second)
        return fail(error, "invalid or repeated compatibility table dimension");
    bool admitted = false;
    for (auto &row : t.allowedTuples) {
      if (row.size() != t.dimensions.size())
        return fail(error, "compatibility tuple arity mismatch");
      bool same = true;
      for (size_t k = 0; k < row.size(); ++k) {
        size_t a = t.dimensions[k];
        if (row[k] < 0 ||
            uint64_t(row[k]) >= space.dimensions[a].choices.size())
          return fail(error, "compatibility tuple value outside domain");
        same &= assignment[a] == row[k];
      }
      admitted |= same;
    }
    if (!admitted)
      return fail(error, "assignment excluded by static compatibility table");
  }
  return true;
}
} // namespace
bool orbit::taskflow::buildProgramHeterogeneousSearchSpace(
    const GenericAnalysis &source,
    const ProgramHeterogeneousSearchOptions &options, ProgramSearchSpace &space,
    std::string &error) {
  space = {};
  error.clear();
  size_t n = source.tasks.size();
  if (!source.function || source.bodyFingerprint.empty() || !n ||
      n > SIZE_MAX / 2)
    return fail(error, "nonempty analyzed source required");
  if (!options.taskDeviceChoices.empty() &&
      options.taskDeviceChoices.size() != n)
    return fail(error, "device domains need one row per source task");
  if (!options.boundaryChoices.empty() &&
      options.boundaryChoices.size() != n - 1)
    return fail(error, "boundary domains need one row per source boundary");
  if (options.search.maxVariables < 0 ||
      2 * n - 1 > uint64_t(options.search.maxVariables))
    return fail(error, "dimension count exceeds variable cap");
  int64_t selectors = 0;
  for (size_t t = 0; t < n; ++t) {
    auto values = options.taskDeviceChoices.empty()
                      ? std::vector<std::string>{"cpu", "npu"}
                      : options.taskDeviceChoices[t];
    if (values.empty() || values.size() > 2)
      return fail(error, "device choice row must contain cpu and/or npu");
    std::set<std::string> seen;
    ProgramSearchDimension d;
    d.id = "device.task." + std::to_string(t);
    d.scope = "original-source-task";
    d.status = values.size() > 1 ? "searched" : "fixed_by_domain";
    d.reason = "Existing CPU/NPU region adapter; capability/physical "
               "feasibility checked on complete assignment.";
    for (auto &v : values) {
      if ((v != "cpu" && v != "npu") || !seen.insert(v).second)
        return fail(error, "invalid or duplicate device choice");
      d.choices.push_back({v, j::Object{{"task", int64_t(t)}, {"device", v}}});
    }
    if (d.choices.size() > 1)
      selectors += d.choices.size();
    space.dimensions.push_back(std::move(d));
  }
  for (size_t t = 1; t < n; ++t) {
    auto values = options.boundaryChoices.empty()
                      ? std::vector<bool>{false, true}
                      : options.boundaryChoices[t - 1];
    if (values.empty() || values.size() > 2)
      return fail(error, "boundary choice row must contain join and/or cut");
    std::set<bool> seen;
    ProgramSearchDimension d;
    d.id = "boundary.before." + std::to_string(t);
    d.scope = "original-source-task-boundary";
    d.status = values.size() > 1 ? "searched" : "fixed_by_domain";
    d.reason = "Device changes always form a region; same-device cuts form "
               "separate calls.";
    for (bool v : values) {
      if (!seen.insert(v).second)
        return fail(error, "duplicate boundary choice");
      d.choices.push_back({v ? "cut" : "join",
                           j::Object{{"before_task", int64_t(t)}, {"cut", v}}});
    }
    if (d.choices.size() > 1)
      selectors += d.choices.size();
    space.dimensions.push_back(std::move(d));
  }
  if (selectors >
      options.search.maxVariables - int64_t(space.dimensions.size())) {
    space = {};
    return fail(error, "dimension selectors exceed variable cap");
  }
  return true;
}
std::string orbit::taskflow::programHeterogeneousSearchSpaceIdentity(
    const GenericAnalysis &source, const ProgramSearchSpace &space) {
  return staticFingerprint(spaceJSON(source, space));
}
bool orbit::taskflow::materializeProgramHeterogeneousAssignment(
    const GenericAnalysis &source, const ProgramSearchSpace &space,
    const std::vector<int64_t> &assignment, HeterogeneousMappingPlan &plan,
    std::string &error) {
  plan = {};
  HeterogeneousMappingChoice choice;
  if (!decode(source, space, assignment, choice, error))
    return false;
  return buildHeterogeneousMapping(source, choice, plan, error) &&
         checkHeterogeneousMapping(source, choice, plan, error);
}
ProgramSearchEvaluation orbit::taskflow::evaluateProgramHeterogeneousAssignment(
    const GenericAnalysis &source, const ProgramSearchSpace &space,
    const std::vector<int64_t> &assignment,
    const ProgramHeterogeneousEvaluator &evaluate) {
  ProgramSearchEvaluation out;
  HeterogeneousMappingPlan plan;
  std::string error;
  if (!evaluate) {
    out.feasibilityKnown = false;
    out.message = "missing complete heterogeneous cost/checker callback";
    return out;
  }
  if (!materializeProgramHeterogeneousAssignment(source, space, assignment,
                                                 plan, error)) {
    out.feasibilityKnown = false;
    out.message = error;
    out.result = j::Object{
        {"status", "unsupported-existing-region-adapter"},
        {"source_fingerprint", source.bodyFingerprint},
        {"space_id", programHeterogeneousSearchSpaceIdentity(source, space)},
        {"reason", error},
        {"physical_infeasibility_proved", false}};
    return out;
  }
  out = evaluate(plan);
  auto payload = std::move(out.result);
  out.result = j::Object{
      {"cost_evaluation", std::move(payload)},
      {"heterogeneous",
       j::Object{
           {"schema", "orbit.public-heterogeneous-candidate.v28"},
           {"source_fingerprint", source.bodyFingerprint},
           {"space_id", programHeterogeneousSearchSpaceIdentity(source, space)},
           {"choice", choiceJSON(plan.choice)},
           {"graph_id", programGraphIdentity(plan.graph)},
           {"program_graph", serializeProgramGraph(plan.graph)},
           {"physical_realization_checked", false}}}};
  if (out.sourceMLIR.empty()) {
    llvm::raw_string_ostream stream(out.sourceMLIR);
    source.function->getParentOfType<mlir::ModuleOp>().print(stream);
  }
  return out;
}
ProgramSearchResult orbit::taskflow::searchProgramHeterogeneous(
    const GenericAnalysis &source,
    const ProgramHeterogeneousEvaluator &evaluate,
    const ProgramHeterogeneousSearchOptions &options) {
  if (!std::isfinite(options.search.wallSeconds) ||
      options.search.wallSeconds <= 0)
    return searchProgramSpace({}, ProgramSearchEvaluator{}, options.search);
  auto start = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
  };
  ProgramSearchSpace space;
  std::string error;
  if (!buildProgramHeterogeneousSearchSpace(source, options, space, error)) {
    ProgramSearchResult r;
    r.status = ConstraintSearchStatus::InvalidInput;
    r.report = j::Object{{"status", "INVALID_INPUT"},
                         {"reason", error},
                         {"has_best", false},
                         {"total_ms", elapsed()},
                         {"finite_domain_optimality_proved", false}};
    return r;
  }
  double buildMs = elapsed();
  auto budget = options.search;
  if (std::isfinite(budget.wallSeconds))
    budget.wallSeconds =
        std::max(0.000001, budget.wallSeconds - buildMs / 1000.0);
  auto result = searchProgramSpace(
      space,
      [&](const std::vector<int64_t> &a) {
        return evaluateProgramHeterogeneousAssignment(source, space, a,
                                                      evaluate);
      },
      budget);
  auto &report = result.report;
  report["schema"] = "orbit.public-heterogeneous-search.v28";
  report["space_id"] = programHeterogeneousSearchSpaceIdentity(source, space);
  report["domain"] = spaceJSON(source, space);
  report["source_fingerprint"] = source.bodyFingerprint;
  report["domain_build_ms"] = buildMs;
  report["total_ms"] = elapsed();
  report["wall_seconds"] = std::isfinite(options.search.wallSeconds)
                               ? j::Value(options.search.wallSeconds)
                               : j::Value(nullptr);
  report["scope"] =
      "Joint finite per-source-task CPU/NPU placement and call boundaries "
      "using existing HeterogeneousMapping; full evaluator cost, no "
      "complete-plan prepricing or hardware optimum claim.";
  report["adapter"] = "public-heterogeneous-regions";
  report["capability_scope"] =
      "Existing static identity-layout host f32 ABI, one source writer per "
      "storage, no inout alias region ABI; complete child implementation "
      "feasibility belongs to caller evaluator.";
  report["cost_provider"] =
      "caller-supplied complete checked region graph evaluator";
  report["unsupported_mapping_is_unknown"] = true;
  report["physical_realization_checked"] = false;
  report["best_mlir_is_complete_execution_plan"] = false;
  if (std::isfinite(options.search.wallSeconds) &&
      options.search.wallSeconds >= 0) {
    double extra = std::max(0.0, elapsed() - options.search.wallSeconds * 1000);
    report["wall_budget_overshoot_ms"] = extra;
    report["wall_budget_exceeded"] = extra > 0;
  }
  return result;
}

namespace {
bool validateDomainSearchProblem(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem, std::string &error) {
  if (!validateMemoryArchitecture(target, error))
    return false;
  if (problem.taskCandidates.empty())
    return fail(error, "taskCandidates must not be empty");
  for (size_t i = 0; i < problem.taskCandidates.size(); ++i) {
    if (problem.taskCandidates[i].empty())
      return fail(error, "task " + std::to_string(i) + " has no candidates");
  }
  const size_t n = problem.taskCandidates.size();
  for (size_t e = 0; e < problem.edges.size(); ++e) {
    const auto &edge = problem.edges[e];
    if (edge.producerTask >= n || edge.consumerTask >= n ||
        edge.producerTask >= edge.consumerTask)
      return fail(error, "edge " + std::to_string(e) +
                             " must form a forward topological DAG");
  }
  return true;
}

// Compute the deduplicated list of link IDs considered for an edge.
std::vector<std::string>
collectEdgeLinkChoices(const StaticConfig &target,
                       const HeterogeneousDomainEdgeCandidate &edge) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  if (!edge.candidateLinkIds.empty()) {
    for (const auto &lid : edge.candidateLinkIds)
      if (seen.insert(lid).second)
        out.push_back(lid);
    return out;
  }
  // Auto-discover: "" (same-memory or multi-hop fallback) + all declared links.
  out.push_back("");
  seen.insert("");
  for (const auto &tr : target.links)
    if (seen.insert(tr.id).second)
      out.push_back(tr.id);
  return out;
}

bool linkMatchesEndpoints(const StaticConfig &target,
                          const HeterogeneousDomainEdgeCandidate &edge,
                          const std::string &fromMem, const std::string &toMem,
                          const std::string &linkId, bool autoDiscovered,
                          bool &dmaRejected) {
  dmaRejected = false;
  std::string err;
  if (linkId.empty()) {
    if (fromMem == toMem)
      return true;
    // In auto-discovered mode, only use "" for multi-hop paths when no single
    // direct explicit link connects fromMem -> toMem (avoids duplicate plans).
    if (autoDiscovered) {
      for (const auto &tr : target.links) {
        if (tr.source == fromMem && tr.target == toMem) {
          if (checkLinkDmaCapability(tr, edge.dims, edge.maxStrideBytes,
                                     edge.payloadBytes, err))
            return false;
        }
      }
    }
    std::vector<std::string> path;
    if (!findMemoryPath(target, fromMem, toMem, path, err))
      return false;
    for (const auto &hop : path) {
      auto link = programLink(target, hop);
      if (!link || !checkLinkDmaCapability(*link, edge.dims,
                                           edge.maxStrideBytes,
                                           edge.payloadBytes, err)) {
        dmaRejected = true;
        return false;
      }
    }
    return true;
  }
  auto link = programLink(target, linkId);
  if (!link)
    return false;
  if (link->source != fromMem || link->target != toMem)
    return false;
  if (!checkLinkDmaCapability(*link, edge.dims, edge.maxStrideBytes,
                              edge.payloadBytes, err)) {
    dmaRejected = true;
    return false;
  }
  return true;
}

int64_t totalSpatialUsage(const std::map<std::string, int64_t> &used) {
  int64_t sum = 0;
  for (const auto &kv : used)
    sum += kv.second;
  return sum;
}
} // namespace

bool orbit::taskflow::buildHeterogeneousDomainSearchSpace(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchOptions &options, ProgramSearchSpace &space,
    std::string &error) {
  space = {};
  if (!validateDomainSearchProblem(target, problem, error))
    return false;
  const size_t n = problem.taskCandidates.size();
  const size_t m = problem.edges.size();

  for (size_t i = 0; i < n; ++i) {
    ProgramSearchDimension dim;
    dim.id = "domain.task." + std::to_string(i);
    dim.scope = "task." + std::to_string(i);
    dim.status = "active";
    dim.reason = "N-domain candidate placement";
    for (size_t k = 0; k < problem.taskCandidates[i].size(); ++k) {
      const auto &cand = problem.taskCandidates[i][k];
      std::string cid = cand.candidateId.empty()
                            ? (cand.spec.domain + "." + std::to_string(k))
                            : cand.candidateId;
      dim.choices.push_back(
          {cid, j::Object{{"task", int64_t(i)},
                          {"candidate", cid},
                          {"domain", cand.spec.domain},
                          {"resource", cand.spec.resource},
                          {"memory", cand.spec.memory}}});
    }
    space.dimensions.push_back(std::move(dim));
  }

  for (size_t e = 0; e < m; ++e) {
    const auto &edge = problem.edges[e];
    auto linkChoices = collectEdgeLinkChoices(target, edge);
    const bool autoDiscovered = edge.candidateLinkIds.empty();

    ProgramSearchDimension dim;
    dim.id = "link.edge." + std::to_string(e);
    dim.scope = "edge." + std::to_string(e);
    dim.status = "active";
    dim.reason = "Edge transfer link selection";
    for (const auto &lid : linkChoices) {
      std::string cid = lid.empty() ? "auto_or_local" : lid;
      dim.choices.push_back(
          {cid, j::Object{{"edge", int64_t(e)},
                          {"producer", int64_t(edge.producerTask)},
                          {"consumer", int64_t(edge.consumerTask)},
                          {"link_id", lid}}});
    }
    space.dimensions.push_back(std::move(dim));

    // Local compatibility table coupling (producerTask, consumerTask, edgeLink).
    ProgramSearchConstraint table;
    table.dimensions = {edge.producerTask, edge.consumerTask, n + e};
    for (size_t p = 0; p < problem.taskCandidates[edge.producerTask].size();
         ++p) {
      const auto &pMem = problem.taskCandidates[edge.producerTask][p].spec.memory;
      for (size_t c = 0; c < problem.taskCandidates[edge.consumerTask].size();
           ++c) {
        const auto &cMem =
            problem.taskCandidates[edge.consumerTask][c].spec.memory;
        for (size_t l = 0; l < linkChoices.size(); ++l) {
          bool dmaRejected = false;
          if (linkMatchesEndpoints(target, edge, pMem, cMem, linkChoices[l],
                                   autoDiscovered, dmaRejected)) {
            table.allowedTuples.push_back(
                {int64_t(p), int64_t(c), int64_t(l)});
          }
        }
      }
    }
    space.constraints.push_back(std::move(table));
  }

  if (options.searchChainingPolicy) {
    ProgramSearchDimension dim;
    dim.id = "policy.chain_streaming";
    dim.scope = "policy";
    dim.status = "active";
    dim.reason = "Streaming region submission chaining";
    dim.choices.push_back({"no_chain", j::Object{{"chain_streaming", false}}});
    dim.choices.push_back({"chain", j::Object{{"chain_streaming", true}}});
    space.dimensions.push_back(std::move(dim));
  }
  return true;
}

HeterogeneousDomainSearchResult orbit::taskflow::searchHeterogeneousDomainMapping(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchOptions &options) {
  HeterogeneousDomainSearchResult out;
  auto start = std::chrono::steady_clock::now();
  auto timedOut = [&]() {
    if (!std::isfinite(options.wallSeconds) || options.wallSeconds <= 0.0)
      return false;
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    return sec >= options.wallSeconds;
  };

  std::string err;
  if (!validateDomainSearchProblem(target, problem, err)) {
    out.message = err;
    return out;
  }

  const size_t n = problem.taskCandidates.size();
  const size_t m = problem.edges.size();

  // Precompute spatial-static resource capacities & transitive sharedResources.
  std::map<std::string, int64_t> spatialCap;
  std::map<std::string, std::map<std::string, int64_t>> sharedMap;
  for (const auto &r : target.resources) {
    if (r.allocationMode == "spatial_static")
      spatialCap[r.id] = r.capacity;
    sharedMap[r.id] = r.sharedResources;
  }
  auto expandSpatial = [&](const std::map<std::string, int64_t> &demands,
                           std::map<std::string, int64_t> &delta) {
    // Match ProgramTargetBinding.cpp: within a single demand set, transitive
    // shared-resource implications take max (not sum) so DFS never falsely prunes.
    std::map<std::string, int64_t> local;
    for (const auto &kv : demands) {
      std::vector<std::pair<std::string, int64_t>> stack{{kv.first, kv.second}};
      std::set<std::string> visited;
      while (!stack.empty()) {
        auto [cur, units] = stack.back();
        stack.pop_back();
        if (!visited.insert(cur).second)
          continue;
        if (spatialCap.count(cur)) {
          auto itL = local.find(cur);
          if (itL == local.end() || itL->second < units)
            local[cur] = units;
        }
        auto it = sharedMap.find(cur);
        if (it != sharedMap.end())
          for (const auto &sh : it->second)
            stack.push_back({sh.first, units * sh.second});
      }
    }
    for (const auto &kv : local)
      delta[kv.first] += kv.second;
  };

  // Pre-index edges by their consumerTask so we can prune as soon as both
  // endpoints are assigned.
  std::vector<std::vector<size_t>> edgesClosingAtTask(n);
  std::vector<std::vector<std::string>> edgeLinkPool(m);
  for (size_t e = 0; e < m; ++e) {
    edgesClosingAtTask[problem.edges[e].consumerTask].push_back(e);
    edgeLinkPool[e] = collectEdgeLinkChoices(target, problem.edges[e]);
  }

  std::vector<bool> chainingModes;
  if (options.searchChainingPolicy)
    chainingModes = {false, true};
  else
    chainingModes = {options.allowStreamingChaining};

  // Sort each task's candidates by ascending computeMs so the solver finds
  // strong incumbents early for branch-and-bound pruning.
  std::vector<std::vector<size_t>> candOrder(n);
  for (size_t i = 0; i < n; ++i) {
    candOrder[i].resize(problem.taskCandidates[i].size());
    for (size_t k = 0; k < candOrder[i].size(); ++k)
      candOrder[i][k] = k;
    std::sort(candOrder[i].begin(), candOrder[i].end(), [&](size_t a, size_t b) {
      return problem.taskCandidates[i][a].spec.computeMs <
             problem.taskCandidates[i][b].spec.computeMs;
    });
  }

  std::vector<size_t> chosenTaskIdx(n, 0);
  std::vector<std::string> chosenEdgeLink(m);
  std::map<std::string, int64_t> runningSpatial;
  std::map<std::string, int> activeLinkRefCount;
  bool hitBudget = false;
  double runningMaxTaskMs = 0.0;

  auto canAddSpatial = [&](const std::map<std::string, int64_t> &delta) {
    for (const auto &kv : delta) {
      auto it = spatialCap.find(kv.first);
      if (it != spatialCap.end()) {
        int64_t cur = runningSpatial.count(kv.first) ? runningSpatial[kv.first]
                                                     : 0;
        if (cur + kv.second > it->second)
          return false;
      }
    }
    return true;
  };
  auto applySpatial = [&](const std::map<std::string, int64_t> &delta,
                          int sign) {
    for (const auto &kv : delta)
      runningSpatial[kv.first] += sign * kv.second;
  };

  auto evaluateComplete = [&]() {
    for (bool chain : chainingModes) {
      if (out.evaluatedCount >= options.maxEvaluations || timedOut()) {
        hitBudget = true;
        return;
      }
      HeterogeneousDomainMappingChoice choice;
      choice.tasks.reserve(n);
      for (size_t i = 0; i < n; ++i)
        choice.tasks.push_back(problem.taskCandidates[i][chosenTaskIdx[i]].spec);
      choice.edges.reserve(m);
      for (size_t e = 0; e < m; ++e) {
        const auto &ec = problem.edges[e];
        choice.edges.push_back({ec.producerTask, ec.consumerTask,
                                chosenEdgeLink[e], ec.payloadBytes, ec.dims,
                                ec.maxStrideBytes, ec.streamTiles});
      }
      choice.chainStreamingRegions = chain;
      choice.hostDomain = problem.hostDomain;
      choice.submissionLatencyMs = problem.submissionLatencyMs;

      HeterogeneousDomainMappingResult evalRes;
      std::string evalErr;
      ++out.evaluatedCount;
      if (!evaluateHeterogeneousDomainMapping(target, choice, evalRes,
                                              evalErr)) {
        ++out.infeasibleCount;
        continue;
      }
      ++out.feasibleCount;
      bool better = false;
      if (!out.found) {
        better = true;
      } else if (evalRes.makespanMs + 1e-9 < out.bestEvaluation.makespanMs) {
        better = true;
      } else if (std::abs(evalRes.makespanMs - out.bestEvaluation.makespanMs) <=
                 1e-9) {
        if (evalRes.submissionCount < out.bestEvaluation.submissionCount)
          better = true;
        else if (evalRes.submissionCount ==
                     out.bestEvaluation.submissionCount &&
                 totalSpatialUsage(evalRes.usedSpatialResources) <
                     totalSpatialUsage(
                         out.bestEvaluation.usedSpatialResources))
          better = true;
      }
      if (better) {
        out.found = true;
        out.bestChoice = std::move(choice);
        out.bestEvaluation = std::move(evalRes);
        out.bestTaskCandidateIds.clear();
        for (size_t i = 0; i < n; ++i) {
          const auto &c = problem.taskCandidates[i][chosenTaskIdx[i]];
          out.bestTaskCandidateIds.push_back(
              c.candidateId.empty() ? c.spec.domain : c.candidateId);
        }
        out.bestEdgeLinkIds = chosenEdgeLink;
      }
    }
  };

  size_t dfsNodesVisited = 0;
  std::function<void(size_t)> dfsEdges = [&](size_t e) {
    if (hitBudget) {
      return;
    }
    if ((++dfsNodesVisited & 1023u) == 0u && timedOut()) {
      hitBudget = true;
      return;
    }
    if (e == m) {
      evaluateComplete();
      return;
    }
    const auto &ec = problem.edges[e];
    const auto &pMem =
        problem.taskCandidates[ec.producerTask][chosenTaskIdx[ec.producerTask]]
            .spec.memory;
    const auto &cMem =
        problem.taskCandidates[ec.consumerTask][chosenTaskIdx[ec.consumerTask]]
            .spec.memory;
    const bool autoDiscovered = ec.candidateLinkIds.empty();

    for (const auto &lid : edgeLinkPool[e]) {
      if (hitBudget)
        return;
      bool dmaRejected = false;
      if (!linkMatchesEndpoints(target, ec, pMem, cMem, lid, autoDiscovered,
                                dmaRejected)) {
        if (dmaRejected)
          ++out.prunedDmaCount;
        else
          ++out.prunedEndpointCount;
        continue;
      }
      // Account for active link spatial-static demands (deduplicated per linkId
      // across edges, matching evaluateHeterogeneousDomainMapping).
      std::map<std::string, int64_t> linkDelta;
      std::vector<std::string> resolvedLinks;
      if (!lid.empty()) {
        resolvedLinks.push_back(lid);
      } else if (pMem != cMem) {
        std::string perr;
        findMemoryPath(target, pMem, cMem, resolvedLinks, perr);
      }
      for (const auto &rl : resolvedLinks) {
        auto link = programLink(target, rl);
        if (link && !link->staticResourceDemands.empty() &&
            activeLinkRefCount[rl] == 0) {
          expandSpatial(link->staticResourceDemands, linkDelta);
        }
      }
      if (!canAddSpatial(linkDelta)) {
        ++out.prunedSpatialCount;
        continue;
      }
      applySpatial(linkDelta, +1);
      for (const auto &rl : resolvedLinks)
        activeLinkRefCount[rl] += 1;
      chosenEdgeLink[e] = lid;

      dfsEdges(e + 1);

      for (const auto &rl : resolvedLinks)
        activeLinkRefCount[rl] -= 1;
      applySpatial(linkDelta, -1);
    }
  };

  std::function<void(size_t)> dfsTasks = [&](size_t i) {
    if (hitBudget) {
      return;
    }
    if ((++dfsNodesVisited & 1023u) == 0u && timedOut()) {
      hitBudget = true;
      return;
    }
    if (i == n) {
      dfsEdges(0);
      return;
    }
    for (size_t k : candOrder[i]) {
      if (hitBudget)
        return;
      const auto &cand = problem.taskCandidates[i][k];
      // Exact optimistic lower bound: makespan >= max individual task computeMs.
      // Use strict '>' so equal-makespan candidates can still win on tie-breakers
      // (fewer submissions / lower spatial usage).
      double nextMaxTask = std::max(runningMaxTaskMs, cand.spec.computeMs);
      if (out.found && nextMaxTask > out.bestEvaluation.makespanMs + 1e-9)
        continue;
      std::map<std::string, int64_t> taskDelta;
      expandSpatial(cand.spec.staticResourceDemands, taskDelta);
      if (!canAddSpatial(taskDelta)) {
        ++out.prunedSpatialCount;
        continue;
      }
      applySpatial(taskDelta, +1);
      chosenTaskIdx[i] = k;
      double prevMaxTask = runningMaxTaskMs;
      runningMaxTaskMs = nextMaxTask;

      // Early feasibility check on any edges whose endpoints are both assigned.
      bool edgesViable = true;
      for (size_t e : edgesClosingAtTask[i]) {
        const auto &ec = problem.edges[e];
        const auto &pMem =
            problem
                .taskCandidates[ec.producerTask][chosenTaskIdx[ec.producerTask]]
                .spec.memory;
        const auto &cMem = cand.spec.memory;
        const bool autoDiscovered = ec.candidateLinkIds.empty();
        bool anyLink = false;
        bool sawDmaReject = false;
        for (const auto &lid : edgeLinkPool[e]) {
          bool dmaRej = false;
          if (linkMatchesEndpoints(target, ec, pMem, cMem, lid, autoDiscovered,
                                   dmaRej)) {
            anyLink = true;
            break;
          }
          if (dmaRej)
            sawDmaReject = true;
        }
        if (!anyLink) {
          if (sawDmaReject)
            ++out.prunedDmaCount;
          else
            ++out.prunedEndpointCount;
          edgesViable = false;
          break;
        }
      }

      if (edgesViable)
        dfsTasks(i + 1);

      runningMaxTaskMs = prevMaxTask;
      applySpatial(taskDelta, -1);
    }
  };

  dfsTasks(0);
  out.exhaustive = !hitBudget;
  if (!out.found)
    out.message = hitBudget
                      ? "no feasible mapping found before search budget limit"
                      : "no feasible N-domain mapping satisfies hardware "
                        "constraints";
  return out;
}

bool orbit::taskflow::parseHeterogeneousDomainSearchProblem(
    const llvm::json::Value &input, HeterogeneousDomainSearchProblem &problem,
    std::string &error, const StaticConfig *target) {
  problem = {};
  // Extract architecture-driven hardware parameters from target config.
  int64_t archArrayCols = 0, archArrayRows = 0;
  int64_t archMaxCores = 0, archMaxInPlios = 0;
  int64_t archDdrChannels = 1, archPortsPerAxi = 8;
  double archDdrGBs = 0.0, archDdrContention = 0.0;
  double archPlioGBs = 0.0, archMemtileGBs = 0.0;
  int64_t archMaxBroadcastPm = 1, archMaxMemtileFanout = 1;
  double archCascadeLatMs = 0.0001;
  double archMemtileBcastLatMs = 0.0005;
  bool archMemtileSupportsRelayout = true;
  int64_t archMemtileRepeatMax = 0;
  double archClockMHz = 1000.0;
  std::string archComputeResId = "aie_ml_cores";
  std::string archInPlioResId = "aie_in_plio_128b";
  std::string archPlioPortsResId = "aie_plio_ports";
  if (target) {
    if (target->clockFreqMHz > 0.0)
      archClockMHz = target->clockFreqMHz;
    if (target->arrayCols > 0)
      archArrayCols = target->arrayCols;
    if (target->arrayRows > 0)
      archArrayRows = target->arrayRows;
    for (const auto &d : target->domains) {
      if (d.kind == "spatial_array") {
        if (auto it = d.coordinates.find("cols"); it != d.coordinates.end() && it->second > 0)
          archArrayCols = it->second;
        if (auto it = d.coordinates.find("rows"); it != d.coordinates.end() && it->second > 0)
          archArrayRows = it->second;
      }
    }
    for (const auto &r : target->resources) {
      if ((r.id == "aie_ml_cores" ||
           (r.kind == "compute" && r.domain == "aie.array")) &&
          r.capacity > 0) {
        archMaxCores = r.capacity;
        archComputeResId = r.id;
      }
      if (r.id == "aie_in_plio_128b" && r.capacity > 0) {
        archMaxInPlios = r.capacity;
        archInPlioResId = r.id;
      }
      if (r.id == "aie_plio_ports" && r.capacity > 0)
        archPlioPortsResId = r.id;
    }
    for (const auto &m : target->memories) {
      double derivedGBs = m.bandwidthBytesPerMs / 1e6;
      if (derivedGBs <= 0.0 && m.numBanks > 0 && m.bankWidthBytes > 0 &&
          m.accessCycles > 0) {
        int64_t ports = std::max<int64_t>(1, m.readPorts + m.writePorts);
        derivedGBs = (archClockMHz * double(m.numBanks) *
                      double(m.bankWidthBytes) * double(ports)) /
                     (double(m.accessCycles) * 1000.0);
      }
      if (m.kind.find("ddr") != std::string::npos ||
          m.kind.find("lpddr") != std::string::npos ||
          m.kind.find("dram") != std::string::npos ||
          m.kind.find("hbm") != std::string::npos) {
        if (m.physicalChannels > 0)
          archDdrChannels = m.physicalChannels;
        if (derivedGBs > 0.0)
          archDdrGBs = derivedGBs;
        if (m.contentionPenaltyPerExtraPort > 0.0)
          archDdrContention = m.contentionPenaltyPerExtraPort;
      }
      if (m.kind.find("memtile") != std::string::npos && derivedGBs > 0.0) {
        archMemtileGBs = derivedGBs;
      }
    }
    for (const auto &l : target->links) {
      if (l.id == "pl_to_aie_plio" || l.commMode == "broadcast") {
        if (l.id == "pl_to_aie_plio") {
          if (l.bandwidthBytesPerMs > 0.0)
            archPlioGBs = l.bandwidthBytesPerMs / 1e6;
          if (l.commMode == "broadcast" && l.maxFanout > 0)
            archMaxBroadcastPm = l.maxFanout;
          if (l.portsPerChannel > 0)
            archPortsPerAxi = l.portsPerChannel;
        }
      }
      if (l.id == "memtile_to_l1_broadcast" && l.commMode == "broadcast" &&
          l.maxFanout > 0) {
        archMaxMemtileFanout = l.maxFanout;
        archMemtileBcastLatMs = l.latencyMs;
        archMemtileSupportsRelayout = l.supportsInFlightRelayout;
        archMemtileRepeatMax = l.repeatCountMax;
      }
      if (l.commMode == "cascade" && l.latencyMs > 0.0) {
        archCascadeLatMs = l.latencyMs;
      }
    }
  }
  // Safe non-zero fallbacks only when no target file provided a field.
  if (archArrayCols <= 0) archArrayCols = 4;
  if (archArrayRows <= 0) archArrayRows = 4;
  if (archMaxCores <= 0) archMaxCores = archArrayCols * archArrayRows;
  if (archMaxInPlios <= 0) archMaxInPlios = archArrayCols * 2;
  if (archDdrGBs <= 0.0) archDdrGBs = 25.0;
  if (archPlioGBs <= 0.0) archPlioGBs = 4.0;
  if (archMemtileGBs <= 0.0) archMemtileGBs = 32.0;
  auto *obj = input.getAsObject();
  if (!obj)
    return fail(error, "problem JSON must be an object");
  if (auto hd = obj->getString("host_domain"))
    problem.hostDomain = hd->str();
  if (auto sub = obj->getNumber("submission_latency_ms")) {
    if (!std::isfinite(*sub) || *sub < 0.0)
      return fail(error, "submission_latency_ms must be non-negative finite");
    problem.submissionLatencyMs = *sub;
  }
  auto *tasksArr = obj->getArray("tasks");
  if (!tasksArr || tasksArr->empty())
    return fail(error, "tasks must be a non-empty array");

  std::map<std::string, size_t> taskIdToIdx;
  for (size_t i = 0; i < tasksArr->size(); ++i) {
    auto *tobj = (*tasksArr)[i].getAsObject();
    if (!tobj)
      return fail(error, "task entry must be an object");
    auto tid = tobj->getString("id");
    if (!tid || tid->empty())
      return fail(error, "task entry requires non-empty id");
    if (!taskIdToIdx.emplace(tid->str(), i).second)
      return fail(error, "duplicate task id: " + tid->str());
    std::vector<HeterogeneousDomainTaskCandidate> row;
    if (auto *cands = tobj->getArray("candidates")) {
      for (const auto &cv : *cands) {
        auto *cobj = cv.getAsObject();
        if (!cobj)
          return fail(error, "candidate must be an object");
        HeterogeneousDomainTaskCandidate c;
        if (auto cid = cobj->getString("candidate_id"))
          c.candidateId = cid->str();
        c.spec.id = tid->str();
        auto dom = cobj->getString("domain");
        auto res = cobj->getString("resource");
        auto mem = cobj->getString("memory");
        auto ms = cobj->getNumber("compute_ms");
        if (!dom || !res || !mem || !ms || !std::isfinite(*ms) || *ms < 0.0)
          return fail(error,
                      "candidate on task " + tid->str() +
                          " requires domain, resource, memory, compute_ms");
        c.spec.domain = dom->str();
        c.spec.resource = res->str();
        c.spec.memory = mem->str();
        c.spec.computeMs = *ms;
        if (auto *dem = cobj->getObject("static_resource_demands")) {
          for (const auto &kv : *dem) {
            auto val = kv.second.getAsInteger();
            if (!val || *val <= 0)
              return fail(error, "static_resource_demands values must be > 0");
            c.spec.staticResourceDemands[kv.first.str()] = *val;
          }
        }
        row.push_back(std::move(c));
      }
    }

    // Optional fine-grained AIE-ML 2D core-grid auto-candidate expansion:
    // Automatically enumerates legal (K_cascade x N_parallel) GEMM topologies
    // or multi-core vector splits from operator shapes & Roofline hardware
    // parameters, then prunes strictly Pareto-dominated candidates.
    if (auto *aieAuto = tobj->getObject("aie_2d_auto")) {
      auto kind = aieAuto->getString("op_kind");
      auto res = aieAuto->getString("resource");
      auto mem = aieAuto->getString("memory");
      std::string dom = "aie.array";
      if (auto d = aieAuto->getString("domain"))
        dom = d->str();
      if (!kind || !res || !mem)
        return fail(error, "aie_2d_auto on task " + tid->str() +
                               " requires op_kind, resource, memory");
      std::vector<HeterogeneousDomainTaskCandidate> generated;
      if (*kind == "gemm") {
        int64_t M = aieAuto->getInteger("M").value_or(1);
        int64_t K = aieAuto->getInteger("K").value_or(2048);
        int64_t N = aieAuto->getInteger("N").value_or(2048);
        int64_t baseM = aieAuto->getInteger("base_m_tile").value_or(32);
        int64_t baseK = aieAuto->getInteger("base_k_tile").value_or(64);
        int64_t baseN = aieAuto->getInteger("base_n_tile").value_or(32);
        int64_t maxRows = aieAuto->getInteger("max_rows").value_or(archArrayRows);
        int64_t maxCols = aieAuto->getInteger("max_cols").value_or(archArrayCols);
        if (M <= 0 || K <= 0 || N <= 0 || baseM <= 0 || baseK <= 0 ||
            baseN <= 0 || maxRows <= 0 || maxCols <= 0) {
          return fail(error, "aie_2d_auto GEMM dimensions/tiles must be positive on task " +
                                 tid->str());
        }
        double coreGflops =
            aieAuto->getNumber("core_sustained_gflops")
                .value_or(archClockMHz * 0.128);
        double plioGBs = aieAuto->getNumber("plio_gbs").value_or(archPlioGBs);
        double ddrGBs = aieAuto->getNumber("ddr_bw_gbs").value_or(archDdrGBs);
        double elemBytes = aieAuto->getNumber("elem_bytes").value_or(2.0);
        double wgtBits = aieAuto->getNumber("weight_bits_per_elem")
                             .value_or(elemBytes * 8.0);
        double wgtBytes = aieAuto->getNumber("weight_bytes")
                              .value_or(double(K) * double(N) * wgtBits / 8.0);
        std::vector<int64_t> kcList = {1, 2, 4, 8};
        std::vector<int64_t> npList = {1, 2, 4, 6, 8, 12, 16};
        std::vector<int64_t> pmList;
        for (int64_t p = 1; p <= archMaxBroadcastPm; ++p)
          pmList.push_back(p);
        std::vector<int64_t> fanoutList = {1};
        for (int64_t f = 2; f <= archMaxMemtileFanout; f *= 2)
          fanoutList.push_back(f);
        double launchBaseMs =
            aieAuto->getNumber("xrt_launch_ms")
                .value_or(problem.submissionLatencyMs > 0.0
                              ? problem.submissionLatencyMs * 0.2
                              : 0.046);
        int64_t ddrChannels =
            aieAuto->getInteger("ddr_channels").value_or(archDdrChannels);
        int64_t maxInPlios =
            aieAuto->getInteger("max_in_plio_128b").value_or(archMaxInPlios);
        int64_t maxCores =
            aieAuto->getInteger("max_aie_cores").value_or(archMaxCores);
        if (ddrChannels <= 0 || maxInPlios <= 0 || maxCores <= 0 ||
            !std::isfinite(coreGflops) || coreGflops <= 0.0 ||
            !std::isfinite(plioGBs) || plioGBs <= 0.0 ||
            !std::isfinite(ddrGBs) || ddrGBs <= 0.0 ||
            !std::isfinite(elemBytes) || elemBytes <= 0.0 ||
            !std::isfinite(wgtBits) || wgtBits <= 0.0 ||
            !std::isfinite(wgtBytes) || wgtBytes < 0.0 ||
            !std::isfinite(launchBaseMs) || launchBaseMs < 0.0) {
          return fail(error, "invalid aie_2d_auto GEMM cost/channel parameters on task " +
                                 tid->str());
        }
        if (auto *arr = aieAuto->getArray("k_cascade_choices")) {
          kcList.clear();
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              kcList.push_back(*x);
        }
        if (auto *arr = aieAuto->getArray("n_parallel_choices")) {
          npList.clear();
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              npList.push_back(*x);
        }
        if (auto *arr = aieAuto->getArray("m_broadcast_choices")) {
          pmList.clear();
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              pmList.push_back(*x);
        }
        if (auto *arr = aieAuto->getArray("memtile_fanout_choices")) {
          fanoutList.clear();
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              fanoutList.push_back(*x);
        }
        std::vector<int64_t> mTileChoices;
        if (auto *arr = aieAuto->getArray("m_tile_choices")) {
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              mTileChoices.push_back(*x);
        }
        if (mTileChoices.empty()) {
          if (M <= 4 && !aieAuto->getInteger("base_m_tile")) {
            mTileChoices = {4, 32};
          } else if (M <= 4 && baseM == 32) {
            mTileChoices = {4, 32};
          } else {
            mTileChoices = {baseM};
          }
        }
        for (int64_t curBaseM : mTileChoices) {
        int64_t mTiles = (M + curBaseM - 1) / curBaseM;
        for (int64_t pm : pmList) {
          // Weight broadcast along M-rows is only useful when M has >= pm tiles.
          if (pm > 1 && mTiles < pm)
            continue;
          int64_t mEff = ((mTiles + pm - 1) / pm) * pm * curBaseM;
          for (int64_t kc : kcList) {
            if (kc > maxRows)
              continue;
            int64_t kSuper = kc * baseK;
            int64_t kEff = ((K + kSuper - 1) / kSuper) * kSuper;
            for (int64_t np : npList) {
              // 2D floorplan check on VEK280 38x8 array:
              // stack pm groups vertically if pm*kc <= maxRows, else horizontally.
              bool stackVert = (pm * kc <= maxRows);
              int64_t usedCols = stackVert ? np : (pm * np);
              if (usedCols > maxCols)
                continue;
              int64_t cores = pm * kc * np;
              if (cores > maxCores)
                continue;
              int64_t nBlock = np * baseN;
              int64_t nEff = ((N + nBlock - 1) / nBlock) * nBlock;
              for (int64_t fanout : fanoutList) {
                if (fanout > 1 && (np % fanout != 0))
                  continue;
                // Exact VEK280 physical 128-bit incoming PLIO accounting:
                //   - Weight streams broadcast across all pm M-groups (0 extra PLIOs!)
                //   - MemTile 1-to-F fanout divides weight PLIOs by fanout
                //   - Activation streams: pm * kc (128-bit)
                int64_t wgtPlios = (kc * np) / fanout;
                int64_t actPlios = pm * kc;
                int64_t inPlios = actPlios + wgtPlios;
                if (inPlios > maxInPlios)
                  continue;
                int64_t outPlios = pm * np;
                int64_t totalPlios = inPlios + outPlios;

                if (fanout > 1 && archMemtileRepeatMax > 0 &&
                    (nEff / nBlock) > archMemtileRepeatMax)
                  continue;
                double flops = 2.0 * double(mEff) * double(kEff) * double(nEff);
                double tCompute = flops / (double(cores) * coreGflops * 1e6);
                // Weight PLIOs are broadcast to all pm M-groups simultaneously:
                double tPlio = (double(kEff) * double(nEff) * elemBytes) /
                               (double(wgtPlios) * plioGBs * 1e6);
                // Multi-channel off-chip memory bandwidth with contention model
                // driven by target memory's physicalChannels & contentionPenalty:
                int64_t wgtAxiPorts =
                    std::max<int64_t>(1, (wgtPlios + archPortsPerAxi - 1) /
                                             archPortsPerAxi);
                double portScale = std::min(1.0, double(wgtAxiPorts) / double(ddrChannels));
                double contention =
                    (wgtAxiPorts > ddrChannels)
                        ? std::max(0.2, 1.0 - archDdrContention *
                                                  double(wgtAxiPorts - ddrChannels) /
                                                  double(ddrChannels))
                        : 1.0;
                double effDdrGBs =
                    std::max(ddrGBs * 0.2, ddrGBs * (0.45 + 0.55 * portScale) * contention);
                double tDdr = wgtBytes / (effDdrGBs * 1e6);
                // Architecture-driven cascade drain + MemTile fanout + sub-grid launch overhead:
                double mPadRatio = double(curBaseM) / double(std::max<int64_t>(1, baseM));
                double relayoutPenalty =
                    (fanout > 1 && !archMemtileSupportsRelayout) ? 0.01 * double(fanout) : 0.0;
                double tOverhead = (archCascadeLatMs * double(kc) * mPadRatio) +
                                   (fanout > 1 ? archMemtileBcastLatMs * double(fanout) : 0.0) +
                                   relayoutPenalty +
                                   ((M <= 4 && curBaseM > 4) ? 0.035 * double(curBaseM - M) / 31.0 : 0.0);
                int64_t numSubGrids =
                    std::max<int64_t>(1, (wgtAxiPorts + ddrChannels - 1) / ddrChannels);
                double tLaunch = launchBaseMs * double(numSubGrids);
                double ms = std::max({tCompute, tPlio, tDdr}) + tOverhead + tLaunch;

                HeterogeneousDomainTaskCandidate c;
                c.candidateId = tid->str() + "_aie_pm" + std::to_string(pm) +
                                "_" + std::to_string(kc) + "x" +
                                std::to_string(np) + "_f" +
                                std::to_string(fanout) +
                                (curBaseM == 4 ? "_m4_" : "_") +
                                std::to_string(cores) + "c";
                c.spec.id = tid->str();
                c.spec.domain = dom;
                c.spec.resource = res->str();
                c.spec.memory = mem->str();
                c.spec.computeMs = ms;
                c.spec.staticResourceDemands = {
                    {archComputeResId, cores},
                    {archInPlioResId, inPlios},
                    {archPlioPortsResId, totalPlios}};
                generated.push_back(std::move(c));
              }
            }
          }
        }
        } // end for (int64_t curBaseM : mTileChoices)
      } else if (*kind == "vector") {
        double singleCoreMs =
            aieAuto->getNumber("single_core_ms").value_or(0.5);
        int64_t payloadBytes = aieAuto->getInteger("payload_bytes").value_or(0);
        double memtileGBs =
            aieAuto->getNumber("memtile_bw_gbs").value_or(archMemtileGBs);
        int64_t maxUnits = aieAuto->getInteger("max_parallel_units").value_or(32);
        std::vector<int64_t> coreChoices = {1, 2, 4, 8, 12, 16, 24, 32};
        if (auto *arr = aieAuto->getArray("core_choices")) {
          coreChoices.clear();
          for (const auto &v : *arr)
            if (auto x = v.getAsInteger(); x && *x > 0)
              coreChoices.push_back(*x);
        }
        int64_t inGmioPerCore =
            aieAuto->getInteger("num_inputs").value_or(2);
        int64_t outGmioPerCore =
            aieAuto->getInteger("num_outputs").value_or(1);
        if (!std::isfinite(singleCoreMs) || singleCoreMs < 0.0 ||
            payloadBytes < 0 || !std::isfinite(memtileGBs) || memtileGBs < 0.0 ||
            maxUnits <= 0 || inGmioPerCore < 0 || outGmioPerCore < 0) {
          return fail(error, "invalid aie_2d_auto vector parameters on task " +
                                 tid->str());
        }
        int64_t archMaxInGmio = 0, archMaxOutGmio = 0;
        int64_t archVecMemtileFanout = 1;
        double gmioRoundtripLatMs = 0.0, gmioRoundtripBwBpMs = 0.0;
        double gmioPerGroupSyncMs = 0.0;
        if (target) {
          for (const auto &r : target->resources) {
            if (r.id == "aie_in_gmio_channels" && r.capacity > 0)
              archMaxInGmio = r.capacity;
            if (r.id == "aie_out_gmio_channels" && r.capacity > 0)
              archMaxOutGmio = r.capacity;
          }
          for (const auto &l : target->links) {
            if (l.id == "memtile_to_l1_broadcast" &&
                l.commMode == "broadcast" && l.maxFanout > 1) {
              archVecMemtileFanout = std::max(archVecMemtileFanout, l.maxFanout);
            }
            if (l.id == "ps_to_aie_gmio_hostpack") {
              gmioRoundtripLatMs = l.latencyMs;
              gmioRoundtripBwBpMs = l.bandwidthBytesPerMs;
              gmioPerGroupSyncMs = l.initiationIntervalMs;
            }
          }
        }
        double tGmioRoundtrip = gmioRoundtripLatMs;
        if (payloadBytes > 0 && gmioRoundtripBwBpMs > 0.0)
          tGmioRoundtrip += double(payloadBytes) / gmioRoundtripBwBpMs;
        std::vector<int64_t> vecFanoutChoices = {1};
        for (int64_t f = 2; f <= archVecMemtileFanout; f *= 2)
          vecFanoutChoices.push_back(f);
        for (int64_t cores : coreChoices) {
          if (cores > maxUnits)
            continue;
          for (int64_t fanout : vecFanoutChoices) {
            if (fanout > 1 && (cores < fanout || cores % fanout != 0))
              continue;
            // MemTile 1-to-F broadcast/scatter shares 1 Shim GMIO across F cores
            int64_t gmioGroups = cores / fanout;
            int64_t inGmio = gmioGroups * inGmioPerCore;
            int64_t outGmio = gmioGroups * outGmioPerCore;
            if (archMaxInGmio > 0 && inGmio > archMaxInGmio)
              continue;
            if (archMaxOutGmio > 0 && outGmio > archMaxOutGmio)
              continue;
            double tComp = singleCoreMs / double(cores);
            // MemTile fanout shares GMIO bandwidth across F cores (small staging overhead)
            double effMemtileGBs =
                (fanout > 1) ? (memtileGBs / std::sqrt(double(fanout))) : memtileGBs;
            double tMem = (payloadBytes > 0 && effMemtileGBs > 0.0)
                              ? (double(payloadBytes) / (effMemtileGBs * 1e6))
                              : 0.0;
            // Per-GMIO-group host sync overhead (measured on VEK280: fewer GMIO groups via
            // MemTile 1-to-4 broadcast cuts host xrtSyncBOAIENB/WaitGMIO overhead by 2x!).
            double tSync = 0.001 * std::log2(double(cores) + 1.0) +
                           (fanout > 1 ? 0.003 * double(fanout - 1) : 0.0) +
                           double(gmioGroups) * gmioPerGroupSyncMs;
            HeterogeneousDomainTaskCandidate c;
            c.candidateId = tid->str() + "_aie_" + std::to_string(cores) + "c" +
                            (fanout > 1 ? ("_f" + std::to_string(fanout)) : "");
            c.spec.id = tid->str();
            c.spec.domain = dom;
            c.spec.resource = res->str();
            c.spec.memory = mem->str();
            c.spec.computeMs = std::max(tComp, tMem) + tSync + tGmioRoundtrip;
            // Pure AIE-ML compute connected via GMIO/MemTile: 0 PLIO, 0 PL LUT,
            // constrained by exact Shim GMIO channel budget from architecture file!
            c.spec.staticResourceDemands = {{archComputeResId, cores}};
            if (archMaxInGmio > 0)
              c.spec.staticResourceDemands["aie_in_gmio_channels"] = inGmio;
            if (archMaxOutGmio > 0)
              c.spec.staticResourceDemands["aie_out_gmio_channels"] = outGmio;
            generated.push_back(std::move(c));
          }
        }
      } else {
        return fail(error, "unknown aie_2d_auto op_kind: " + kind->str());
      }

      // Exact Pareto-dominance pruning on generated AIE candidates:
      // discard candidate A if another candidate B has <= computeMs and <=
      // demand on every spatial_static resource (with at least one strict <).
      auto dominates = [](const HeterogeneousDomainTaskCandidate &b,
                          const HeterogeneousDomainTaskCandidate &a) {
        if (b.spec.computeMs > a.spec.computeMs + 1e-9)
          return false;
        bool strict = b.spec.computeMs + 1e-9 < a.spec.computeMs;
        for (const auto &kv : b.spec.staticResourceDemands) {
          auto it = a.spec.staticResourceDemands.find(kv.first);
          int64_t aVal = (it == a.spec.staticResourceDemands.end()) ? 0 : it->second;
          if (kv.second > aVal)
            return false;
          if (kv.second < aVal)
            strict = true;
        }
        for (const auto &kv : a.spec.staticResourceDemands) {
          if (!b.spec.staticResourceDemands.count(kv.first) && kv.second > 0)
            strict = true;
        }
        return strict;
      };
      std::vector<bool> keep(generated.size(), true);
      for (size_t gi = 0; gi < generated.size(); ++gi) {
        for (size_t gj = 0; gj < generated.size(); ++gj) {
          if (gi != gj && dominates(generated[gj], generated[gi])) {
            keep[gi] = false;
            break;
          }
        }
      }
      for (size_t gi = 0; gi < generated.size(); ++gi) {
        if (keep[gi])
          row.push_back(std::move(generated[gi]));
      }
    }

    if (row.empty())
      return fail(error, "task " + tid->str() + " has no candidates");
    std::stable_sort(
        row.begin(), row.end(),
        [](const HeterogeneousDomainTaskCandidate &a,
           const HeterogeneousDomainTaskCandidate &b) {
          return a.spec.computeMs < b.spec.computeMs;
        });
    problem.taskCandidates.push_back(std::move(row));
  }

  if (auto *edgesArr = obj->getArray("edges")) {
    for (const auto &ev : *edgesArr) {
      auto *eobj = ev.getAsObject();
      if (!eobj)
        return fail(error, "edge entry must be an object");
      HeterogeneousDomainEdgeCandidate e;
      auto parseEndpoint = [&](const char *key, size_t &outIdx) -> bool {
        if (auto s = eobj->getString(key)) {
          auto it = taskIdToIdx.find(s->str());
          if (it == taskIdToIdx.end())
            return fail(error, std::string("unknown task id in edge ") + key +
                                   ": " + s->str());
          outIdx = it->second;
          return true;
        }
        if (auto idx = eobj->getInteger(key)) {
          if (*idx < 0 || size_t(*idx) >= problem.taskCandidates.size())
            return fail(error, std::string("out-of-range task index in edge ") +
                                   key);
          outIdx = size_t(*idx);
          return true;
        }
        return fail(error, std::string("edge requires ") + key);
      };
      if (!parseEndpoint("producer", e.producerTask) ||
          !parseEndpoint("consumer", e.consumerTask))
        return false;
      if (auto b = eobj->getInteger("payload_bytes"))
        e.payloadBytes = *b;
      if (auto d = eobj->getInteger("dims"))
        e.dims = *d;
      if (auto st = eobj->getInteger("max_stride_bytes"))
        e.maxStrideBytes = *st;
      if (auto tl = eobj->getInteger("stream_tiles"))
        e.streamTiles = *tl;
      if (auto *lids = eobj->getArray("candidate_links")) {
        for (const auto &lv : *lids) {
          auto s = lv.getAsString();
          if (!s)
            return fail(error, "candidate_links entries must be strings");
          e.candidateLinkIds.push_back(s->str());
        }
      }
      problem.edges.push_back(std::move(e));
    }
  }
  return true;
}

llvm::json::Value orbit::taskflow::serializeHeterogeneousDomainSearchResult(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchResult &result) {
  j::Object root{
      {"schema", "orbit.heterogeneous-domain-search.v1"},
      {"found", result.found},
      {"exhaustive", result.exhaustive},
      {"stats",
       j::Object{{"evaluated_count", result.evaluatedCount},
                 {"feasible_count", result.feasibleCount},
                 {"infeasible_count", result.infeasibleCount},
                 {"pruned_spatial_count", result.prunedSpatialCount},
                 {"pruned_dma_count", result.prunedDmaCount},
                 {"pruned_endpoint_count", result.prunedEndpointCount}}},
  };
  if (!result.message.empty())
    root["message"] = result.message;
  if (!result.found)
    return j::Value(std::move(root));

  std::map<std::string, int64_t> capByRes;
  for (const auto &r : target.resources)
    capByRes[r.id] = r.capacity;

  j::Array tasks;
  for (size_t i = 0; i < result.bestChoice.tasks.size(); ++i) {
    const auto &t = result.bestChoice.tasks[i];
    j::Object obj{
        {"id", t.id},
        {"candidate_id", i < result.bestTaskCandidateIds.size()
                             ? result.bestTaskCandidateIds[i]
                             : t.domain},
        {"domain", t.domain},
        {"resource", t.resource},
        {"memory", t.memory},
        {"compute_ms", t.computeMs},
        {"start_ms", i < result.bestEvaluation.taskStartMs.size()
                         ? result.bestEvaluation.taskStartMs[i]
                         : 0.0},
        {"end_ms", i < result.bestEvaluation.taskEndMs.size()
                       ? result.bestEvaluation.taskEndMs[i]
                       : 0.0},
    };
    tasks.push_back(std::move(obj));
  }

  j::Array edges;
  for (size_t e = 0; e < result.bestChoice.edges.size(); ++e) {
    const auto &ed = result.bestChoice.edges[e];
    edges.push_back(j::Object{
        {"producer", result.bestChoice.tasks[ed.producerTask].id},
        {"consumer", result.bestChoice.tasks[ed.consumerTask].id},
        {"link_id", ed.linkId.empty() ? "auto_or_local" : ed.linkId},
        {"payload_bytes", ed.payloadBytes},
    });
  }

  j::Array slices;
  for (const auto &s : result.bestEvaluation.slices) {
    slices.push_back(j::Object{{"begin_task", int64_t(s.beginTask)},
                               {"end_task", int64_t(s.endTask)},
                               {"domain", s.device}});
  }

  j::Object spatial;
  for (const auto &kv : result.bestEvaluation.usedSpatialResources) {
    int64_t cap = capByRes.count(kv.first) ? capByRes[kv.first] : 0;
    double pct = cap > 0 ? (100.0 * double(kv.second) / double(cap)) : 0.0;
    spatial[kv.first] = j::Object{
        {"used", kv.second}, {"capacity", cap}, {"utilization_pct", pct}};
  }

  root["best_plan"] = j::Object{
      {"makespan_ms", result.bestEvaluation.makespanMs},
      {"compute_ms", result.bestEvaluation.computeMs},
      {"transfer_ms", result.bestEvaluation.transferMs},
      {"submission_ms", result.bestEvaluation.submissionMs},
      {"submission_count", result.bestEvaluation.submissionCount},
      {"chain_streaming_regions", result.bestChoice.chainStreamingRegions},
      {"tasks", std::move(tasks)},
      {"edges", std::move(edges)},
      {"slices", std::move(slices)},
      {"used_spatial_resources", std::move(spatial)},
  };
  return j::Value(std::move(root));
}
