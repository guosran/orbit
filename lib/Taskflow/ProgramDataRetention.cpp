#include "Taskflow/ProgramDataRetention.h"
#include "Taskflow/GenericAnalysis.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
bool fail(std::string &error, const std::string &message) {
  error = "data retention: " + message;
  return false;
}
bool contains(const ProgramDataRetentionChoice &rule, const MappingRegion &r) {
  if (rule.storage != r.storage) return false;
  if (rule.offsets.empty()) return true;
  if (rule.offsets.size() != r.offsets.size()) return false;
  for (size_t d = 0; d < r.offsets.size(); ++d)
    if (r.offsets[d] < rule.offsets[d] ||
        __int128(r.offsets[d]) + r.sizes[d] > __int128(rule.offsets[d]) + rule.sizes[d])
      return false;
  return true;
}
bool overlaps(const ProgramDataRetentionChoice &a, const MappingRegion &b) {
  if (a.storage != b.storage) return false;
  if (a.offsets.empty()) return true;
  for (size_t d = 0; d < b.offsets.size(); ++d)
    if (__int128(a.offsets[d]) + a.sizes[d] <= b.offsets[d] ||
        __int128(b.offsets[d]) + b.sizes[d] <= a.offsets[d]) return false;
  return true;
}
}
ProgramDataPolicy orbit::taskflow::programRegionDataPolicy(
    ProgramDataPolicy fallback, llvm::ArrayRef<ProgramDataRetentionChoice> rules,
    const MappingRegion &region, llvm::StringRef memory) {
  for (const auto &rule : rules)
    if ((rule.memory.empty() || rule.memory == memory) && contains(rule, region))
      return rule.policy;
  return fallback;
}
bool orbit::taskflow::validateProgramDataRetention(
    const GenericAnalysis &source, llvm::ArrayRef<MappingRegion> regions,
    llvm::ArrayRef<StaticMemory> memories,
    llvm::ArrayRef<ProgramDataRetentionChoice> rules, std::string &error) {
  for (const auto &r : rules) {
    if (r.storage >= source.storages.size() ||
        (r.policy != ProgramDataPolicy::PhaseLocal && r.policy != ProgramDataPolicy::RetainAcrossUsers))
      return fail(error, "invalid source storage or policy");
    if (!r.memory.empty() && std::none_of(memories.begin(), memories.end(),
           [&](const auto &m) { return m.id == r.memory; }))
      return fail(error, "unknown physical memory");
    const auto &shape = source.storages[r.storage].shape;
    if (r.offsets.empty() != r.sizes.empty() ||
        (!r.offsets.empty() && (r.offsets.size() != shape.size() || r.sizes.size() != shape.size())))
      return fail(error, "selector coordinate rank mismatch");
    for (size_t d = 0; d < r.offsets.size(); ++d)
      if (r.offsets[d] < 0 || r.sizes[d] <= 0 ||
          __int128(r.offsets[d]) + r.sizes[d] > shape[d])
        return fail(error, "selector exceeds logical source bounds");
    bool matched = false;
    for (const auto &region : regions) {
      // Callers may invoke this before the graph's ordinary region checker.
      if (region.storage >= source.storages.size() ||
          region.offsets.size() != source.storages[region.storage].shape.size() ||
          region.sizes.size() != region.offsets.size())
        return fail(error, "invalid source region shape");
      if (overlaps(r, region)) {
        if (!contains(r, region))
          return fail(error, "selector cuts an existing region atom; partition source first");
        matched = true;
      }
    }
    if (!matched) return fail(error, "selector matches no existing region atom");
  }
  for (size_t a = 0; a < rules.size(); ++a)
    for (size_t b = a + 1; b < rules.size(); ++b) {
      const auto &x = rules[a], &y = rules[b];
      if (x.storage != y.storage || (!x.memory.empty() && !y.memory.empty() && x.memory != y.memory)) continue;
      MappingRegion region{y.storage, y.offsets, y.sizes};
      if (region.offsets.empty()) {
        region.sizes = source.storages[y.storage].shape;
        region.offsets.assign(region.sizes.size(), 0);
      }
      if (overlaps(x, region)) return fail(error, "overlapping retention selectors are ambiguous");
    }
  return true;
}
j::Value orbit::taskflow::serializeProgramDataRetention(llvm::ArrayRef<ProgramDataRetentionChoice> rules) {
  j::Array result;
  for (const auto &r : rules) {
    j::Array offsets, sizes;
    for (auto v : r.offsets) offsets.push_back(v);
    for (auto v : r.sizes) sizes.push_back(v);
    result.push_back(j::Object{{"storage", int64_t(r.storage)}, {"memory", r.memory},
      {"offsets", std::move(offsets)}, {"sizes", std::move(sizes)},
      {"policy", programDataPolicyName(r.policy).str()}});
  }
  return result;
}
bool orbit::taskflow::parseProgramDataRetention(const j::Value &value,
    std::vector<ProgramDataRetentionChoice> &out, std::string &error) {
  out.clear();
  auto *array = value.getAsArray();
  if (!array) return fail(error, "retention_choices must be an array");
  std::vector<ProgramDataRetentionChoice> parsed;
  for (const auto &entry : *array) {
    auto *object = entry.getAsObject();
    if (!object) return fail(error, "retention selector must be an object");
    for (const auto &field : *object)
      if (field.first != "storage" && field.first != "memory" && field.first != "offsets" && field.first != "sizes" && field.first != "policy")
        return fail(error, "unknown retention selector field");
    auto storage = object->getInteger("storage");
    auto memory = object->getString("memory"), policy = object->getString("policy");
    if (!storage || *storage < 0 || !memory || !policy) return fail(error, "selector needs storage/memory/policy");
    ProgramDataRetentionChoice rule;
    rule.storage = size_t(*storage); rule.memory = memory->str();
    if (!parseProgramDataPolicy(*policy, rule.policy, error)) return false;
    for (auto pair : {std::make_pair("offsets", &rule.offsets), std::make_pair("sizes", &rule.sizes)}) {
      auto *values = object->getArray(pair.first);
      if (!values) return fail(error, "selector needs integer offsets/sizes arrays");
      for (const auto &v : *values) {
        auto n = v.getAsInteger();
        if (!n) return fail(error, "invalid retention coordinate");
        pair.second->push_back(*n);
      }
    }
    parsed.push_back(std::move(rule));
  }
  out = std::move(parsed);
  return true;
}

namespace {
std::string reuseTargetIdentity(const StaticConfig &target) {
  j::Object inputs, outputs;
  for (const auto &entry : target.assumptions.initialLocations)
    inputs[entry.first] = entry.second;
  for (const auto &entry : target.assumptions.outputLocations)
    outputs[entry.first] = entry.second;
  return staticFingerprint(j::Object{
      {"architecture", serializeMemoryArchitecture(target)},
      {"initial_locations", std::move(inputs)},
      {"output_locations", std::move(outputs)}});
}
std::string reuseOrganizationIdentity(const ProgramDataOrganizationChoice &choice) {
  j::Array placements;
  for (const auto &p : choice.placements) {
    j::Array shape;
    for (int64_t extent : p.resourceShape) shape.push_back(extent);
    placements.push_back(j::Object{{"task", int64_t(p.task)},
        {"resource", p.resource}, {"memory", p.memory},
        {"implementation", p.implementation}, {"resource_count", p.resourceCount},
        {"resource_shape", std::move(shape)}});
  }
  return staticFingerprint(j::Object{
      {"policy", programDataPolicyName(choice.policy).str()},
      {"retention", serializeProgramDataRetention(choice.retentionChoices)},
      {"placements", std::move(placements)},
      {"partition_exact_regions", choice.partitionExactRegions}});
}
} // namespace

bool orbit::taskflow::buildProgramDataReuseDomain(
    const ProgramGraph &reference, const StaticConfig &target,
    const ProgramDataOrganizationChoice &baseline, ProgramDataReuseDomain &domain,
    std::string &error, const ProgramSearchOptions &options,
    const ProgramRegionSearchOptions &regionOptions) {
  domain = {};
  error.clear();
  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count(); };
  auto invalid = [&](const std::string &why) {
    domain.status = ConstraintSearchStatus::InvalidInput;
    error = why;
  };
  if (options.maxVariables < 0 || options.maxTupleCells < 0 ||
      options.maxEvaluations <= 0 || !std::isfinite(options.wallSeconds) || options.wallSeconds <= 0 ||
      !std::isfinite(regionOptions.wallSeconds) || regionOptions.wallSeconds <= 0) {
    invalid("invalid reuse search budget"); return false;
  }
  const double wall = std::min(options.wallSeconds, regionOptions.wallSeconds);
  auto stopped = [&] {
    const bool cancelled = regionOptions.stopRequested && regionOptions.stopRequested();
    if (!cancelled && elapsed() < wall) return false;
    domain.status = ConstraintSearchStatus::Unknown;
    error = cancelled ? "stop-requested" : "wall-budget";
    return true;
  };
  auto modelLimit = [&](const char *why) {
    domain.status = ConstraintSearchStatus::ModelLimit;
    error = why;
  };
  // Bound selector expansion/checking as well as the eventual binary domain.
  // maxTupleCells also caps selector-region/pair comparisons in this adapter.
  auto selectorWork = [&](size_t count) {
    return __int128(count) * (reference.regions.size() + __int128(count));
  };
  if (selectorWork(baseline.retentionChoices.size()) + selectorWork(reference.retentionChoices.size()) > options.maxTupleCells) {
    modelLimit("retention selector validation budget exceeded"); return false;
  }
  if (stopped()) return false;
  if (!checkProgramGraph(reference, error) || reference.operatorSource ||
      baseline.placements.size() != reference.source.tasks.size() ||
      !validateProgramDataRetention(reference.source, reference.regions, target.memories,
                                    baseline.retentionChoices, error)) {
    invalid(error.empty() ? "reuse search requires native source-bound placement" : error);
    return false;
  }
  // The whole-task adapter supplies both an independent source checker and a
  // complete schedule. Native invocation graphs need their backend evaluator:
  // a dependency-order witness alone is not a millisecond objective, nor does
  // it authorize SRAM to survive a device reconfiguration.
  if (!reference.executionGroups.empty() || reference.executionRegions.size() != 1 ||
      reference.executionRegions.front().submissionCount != 0) {
    invalid("selective reuse search requires the whole-task host schedule; native invocation graphs use their backend residency evaluator");
    return false;
  }
  auto referenceChoice = baseline;
  referenceChoice.policy = reference.dataPolicy;
  referenceChoice.retentionChoices = reference.retentionChoices;
  referenceChoice.placements = reference.placements;
  referenceChoice.computeEstimates = reference.computeEstimates;
  referenceChoice.clockMHz = reference.clockMHz;
  referenceChoice.semanticDependenciesOnly = reference.schedule.policy == "dependency-order-witness";
  if (!checkProgramDataOrganization(reference.source, target, referenceChoice, reference, error)) {
    invalid(error);
    return false;
  }
  if (stopped()) return false;
  std::map<size_t, std::string> placementMemories;
  for (const auto &p : baseline.placements)
    if (p.task >= reference.source.tasks.size() || !placementMemories.emplace(p.task, p.memory).second) {
      invalid("invalid or duplicate task placement"); return false;
    }
  // Regions are the existing exact source partition, never guessed rectangles.
  std::map<std::pair<size_t, std::string>, std::set<size_t>> versionConsumers;
  std::set<std::pair<size_t, std::string>> importCandidates;
  for (size_t e = 0; e < reference.events.size(); ++e) {
    if (stopped()) return false;
    if (reference.events[e].kind == "compute")
      for (auto copy : reference.events[e].reads) {
        const auto version = reference.copies[copy].version;
        const auto memory = placementMemories.at(reference.events[e].task);
        const auto key = std::make_pair(version, memory);
        versionConsumers[key].insert(e);
        const auto &value = reference.copies[copy];
        if (reference.allocations[value.allocation].memory != memory ||
            (value.createdBy >= 0 && reference.events[value.createdBy].kind == "transfer"))
          importCandidates.insert(key);
      }
  }
  std::set<std::pair<size_t, std::string>> reusedRegions;
  for (const auto &entry : versionConsumers)
    if (entry.second.size() >= 2 && importCandidates.count(entry.first))
      reusedRegions.emplace(reference.versions[entry.first.first].region, entry.first.second);
  // Expand baseline selectors into nonoverlapping atoms, preserving all choices.
  auto &canonical = domain.canonicalBaseline;
  uint64_t expansionWork = 0;
  for (const auto &rule : baseline.retentionChoices)
    for (const auto &region : reference.regions) {
      if (stopped()) return false;
      if (contains(rule, region))
        for (const auto &memory : target.memories) {
          if (++expansionWork > uint64_t(options.maxTupleCells)) {
            modelLimit("retention selector expansion budget exceeded"); return false;
          }
          if (rule.memory.empty() || rule.memory == memory.id) {
            if (canonical.size() >= uint64_t(options.maxVariables)) {
              modelLimit("expanded retention selector count budget exceeded"); return false;
            }
            canonical.push_back({region.storage, memory.id, region.offsets, region.sizes, rule.policy});
          }
        }
    }
  auto &space = domain.space;
  for (const auto &entry : reusedRegions) {
    if (space.dimensions.size() >= size_t(options.maxVariables / 2)) {
      modelLimit("retention candidate alternative budget exceeded");
      return false;
    }
    const auto &region = reference.regions[entry.first];
    auto policy = programRegionDataPolicy(baseline.policy, baseline.retentionChoices, region, entry.second);
    ProgramDataRetentionChoice rule{region.storage, entry.second, region.offsets, region.sizes, policy};
    domain.decisions.push_back(rule);
    ProgramSearchDimension dimension;
    dimension.id = "reuse-region-" + std::to_string(entry.first) + "-" + entry.second;
    dimension.scope = reference.bodyFingerprint;
    dimension.status = "source-bound-data-residency";
    dimension.choices.push_back({"baseline", serializeProgramDataRetention({rule})});
    rule.policy = policy == ProgramDataPolicy::PhaseLocal ? ProgramDataPolicy::RetainAcrossUsers : ProgramDataPolicy::PhaseLocal;
    dimension.choices.push_back({"toggle-retention", serializeProgramDataRetention({rule})});
    space.dimensions.push_back(std::move(dimension));
  }
  if (selectorWork(canonical.size() + domain.decisions.size()) > options.maxTupleCells) {
    modelLimit("expanded retention selector validation budget exceeded"); return false;
  }
  if (stopped()) return false;
  domain.sourceGraphIdentity = programGraphIdentity(reference);
  domain.targetIdentity = reuseTargetIdentity(target);
  domain.organizationIdentity = reuseOrganizationIdentity(baseline);
  domain.status = ConstraintSearchStatus::Feasible;
  return true;
}

bool orbit::taskflow::applyProgramDataReuseAssignment(
    const ProgramDataReuseDomain &domain, const ProgramGraph &reference,
    const StaticConfig &target, llvm::ArrayRef<int64_t> assignment,
    ProgramDataOrganizationChoice &choice, std::string &error) {
  error.clear();
  if (domain.status != ConstraintSearchStatus::Feasible ||
      domain.sourceGraphIdentity.empty() || domain.targetIdentity.empty() ||
      programGraphIdentity(reference) != domain.sourceGraphIdentity ||
      reuseTargetIdentity(target) != domain.targetIdentity ||
      reuseOrganizationIdentity(choice) != domain.organizationIdentity)
    return fail(error, "stale source graph, target or organization reuse domain");
  if (assignment.size() != domain.decisions.size() ||
      assignment.size() != domain.space.dimensions.size())
    return fail(error, "reuse assignment dimension mismatch");
  auto candidate = choice;
  candidate.retentionChoices = domain.canonicalBaseline;
  for (size_t i = 0; i < assignment.size(); ++i) {
    if (assignment[i] != 0 && assignment[i] != 1)
      return fail(error, "reuse assignment choice must be baseline or toggle");
    auto rule = domain.decisions[i];
    if (assignment[i])
      rule.policy = rule.policy == ProgramDataPolicy::PhaseLocal
                        ? ProgramDataPolicy::RetainAcrossUsers
                        : ProgramDataPolicy::PhaseLocal;
    auto found = std::find_if(candidate.retentionChoices.begin(),
        candidate.retentionChoices.end(), [&](const auto &r) {
          return r.storage == rule.storage && r.memory == rule.memory &&
                 r.offsets == rule.offsets && r.sizes == rule.sizes;
        });
    if (found == candidate.retentionChoices.end())
      candidate.retentionChoices.push_back(std::move(rule));
    else
      *found = std::move(rule);
  }
  if (!checkProgramGraph(reference, error))
    return false;
  if (reference.operatorSource || !reference.executionGroups.empty() ||
      reference.executionRegions.size() != 1 ||
      reference.executionRegions.front().submissionCount != 0)
    return fail(error, "reuse domain requires its checked whole-task source graph");
  if (!validateProgramDataRetention(reference.source, reference.regions,
          target.memories, candidate.retentionChoices, error))
    return false;
  choice = std::move(candidate);
  return true;
}

ProgramSearchEvaluation orbit::taskflow::evaluateProgramDataReuseAssignment(
    const ProgramDataReuseDomain &domain, const ProgramGraph &reference,
    const StaticConfig &target, llvm::ArrayRef<int64_t> assignment,
    const ProgramDataOrganizationChoice &composedOrganization,
    ProgramGraph *materialized) {
  ProgramSearchEvaluation evaluation;
  auto choice = composedOrganization;
  if (!applyProgramDataReuseAssignment(domain, reference, target, assignment,
                                       choice, evaluation.message))
    return evaluation;
  ProgramGraph graph;
  if (!planProgramDataOrganization(reference.source, target, choice, graph,
                                    evaluation.message) ||
      !checkProgramDataOrganization(reference.source, target, choice, graph,
                                     evaluation.message) ||
      !checkProgramGraph(graph, evaluation.message))
    return evaluation;
  evaluation.feasible = true;
  evaluation.costMs = graph.estimatedMakespanMs;
  evaluation.result = serializeProgramGraph(graph);
  if (!evaluation.costMs)
    evaluation.message = "complete graph is feasible; full schedule timing is unknown";
  if (materialized) *materialized = std::move(graph);
  return evaluation;
}

ProgramDataReuseSearchResult orbit::taskflow::searchProgramDataReuse(
    const ProgramGraph &reference, const StaticConfig &target,
    const ProgramDataOrganizationChoice &baseline, const ProgramSearchOptions &options,
    const ProgramRegionSearchOptions &regionOptions) {
  ProgramDataReuseSearchResult result;
  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count(); };
  std::string error;
  ProgramDataReuseDomain domain;
  if (!buildProgramDataReuseDomain(reference, target, baseline, domain, error,
                                   options, regionOptions)) {
    result.search.status = domain.status;
    result.search.report["reason"] = error;
    result.search.report["finite_domain_optimality_proved"] = false;
    if (domain.status == ConstraintSearchStatus::Unknown)
      result.search.report["termination"] = error;
    result.search.report["elapsed_seconds"] = elapsed();
    return result;
  }
  result.decisions = domain.decisions;
  bool haveGraph = false;
  std::optional<double> bestCost;
  auto evaluator = [&](const std::vector<int64_t> &assignment) {
    ProgramGraph graph;
    auto evaluation = evaluateProgramDataReuseAssignment(
        domain, reference, target, assignment, baseline, &graph);
    if (evaluation.feasible &&
        (!haveGraph || (evaluation.costMs && (!bestCost || *evaluation.costMs < *bestCost)))) {
      result.graph = std::move(graph);
      bestCost = evaluation.costMs;
      haveGraph = true;
    }
    return evaluation;
  };
  auto remainingOptions = options;
  const double preparationSeconds = elapsed();
  const double wall = std::min(options.wallSeconds, regionOptions.wallSeconds);
  remainingOptions.wallSeconds = wall - preparationSeconds;
  if (remainingOptions.wallSeconds <= 0) {
    result.search.status = ConstraintSearchStatus::Unknown;
    result.search.report["termination"] = "wall-budget";
    return result;
  }
  result.search = searchProgramSpaceRegions(domain.space, evaluator, remainingOptions, regionOptions);
  result.search.report["preparation_seconds"] = preparationSeconds;
  result.search.report["total_seconds"] = elapsed();
  result.search.report["data_reuse_model"] = "existing source atoms; retained copy vs per-phase import; complete whole-task schedule";
  result.search.report["task_graph_rewritten"] = false;
  return result;
}
