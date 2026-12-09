#include "Taskflow/ProgramRegionSearch.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <list>
#include <map>
#include <numeric>
#include <set>

using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
bool priced(const ProgramSearchEvaluation &e) {
  return e.feasibilityKnown && e.feasible && e.costMs &&
         std::isfinite(*e.costMs) && *e.costMs >= 0;
}
bool exactCover(const ProgramRegionDomain &d, const std::vector<size_t> &s) {
  std::vector<bool> covered(d.atoms.size());
  for (auto a : s) {
    if (a >= d.alternatives.size())
      return false;
    for (auto atom : d.alternatives[a].atoms) {
      if (covered[atom])
        return false;
      covered[atom] = true;
    }
  }
  return std::all_of(covered.begin(), covered.end(), [](bool x) { return x; });
}
} // namespace

ProgramRegionSearchResult orbit::taskflow::searchProgramRegions(
    const ProgramRegionDomain &domain, const ProgramRegionEvaluator &evaluate,
    const ProgramRegionSearchOptions &options) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  ProgramRegionSearchResult result;
  uint64_t calls = 0, expanded = 0, windows = 0, truncated = 0, oversized = 0,
           hits = 0, evictions = 0, unknown = 0, unpriced = 0, rejected = 0,
           improvements = 0, rounds = 0, incumbentGeneration = 0;
  size_t cacheUsed = 0, cachePeak = 0;
  std::string termination = "round-budget";
  std::string lastUnknown, lastRejected;
  auto elapsed = [&] {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  auto finish = [&]() {
    result.report =
        j::Object{{"algorithm", "orbit-region-memo"},
                  {"status", constraintSearchStatusName(result.status)},
                  {"domain_identity", domain.identity},
                  {"termination", termination},
                  {"has_best", result.hasBest},
                  {"evaluations", int64_t(calls)},
                  {"expanded_partial_states", int64_t(expanded)},
                  {"windows", int64_t(windows)},
                  {"truncated_windows", int64_t(truncated)},
                  {"oversized_seed_windows", int64_t(oversized)},
                  {"rounds", int64_t(rounds)},
                  {"improvements", int64_t(improvements)},
                  {"cache_hits", int64_t(hits)},
                  {"cache_evictions", int64_t(evictions)},
                  {"cache_accounted_peak_bytes", int64_t(cachePeak)},
                  {"cache_accounting",
                   "selection keys plus conservative entry allowance; excludes "
                   "immutable domain and pinned evidence"},
                  {"unknown_feasibility_evaluations", int64_t(unknown)},
                  {"unknown_cost_evaluations", int64_t(unpriced)},
                  {"infeasible_evaluations", int64_t(rejected)},
                  {"last_unknown_message", lastUnknown},
                  {"last_rejection_message", lastRejected},
                  {"finite_domain_exhausted", false},
                  {"finite_domain_optimality_proved", false},
                  {"complete_plan_prepricing", false},
                  {"heuristic_window_selection", true},
                  {"dominance_pruning", false},
                  {"evaluation_scope", "complete-program-reference"},
                  {"callback_preemptible", false},
                  {"elapsed_seconds", elapsed()}};
    result.report["returned_after_deadline"] = elapsed() >= options.wallSeconds;
    return std::move(result);
  };
  auto invalid = [&](const char *why) {
    result.status = ConstraintSearchStatus::InvalidInput;
    termination = why;
    return finish();
  };
  if (!evaluate || domain.identity.empty() || !options.maxWindowAtoms ||
      options.maxWindowAtoms > 64 || !options.maxStatesPerWindow ||
      !options.maxExpandedStates || !options.maxEvaluations ||
      !std::isfinite(options.wallSeconds) || options.wallSeconds <= 0 ||
      options.maxRounds > INT64_MAX || options.maxEvaluations > INT64_MAX ||
      options.maxExpandedStates > INT64_MAX || options.cacheBytes > INT64_MAX)
    return invalid("invalid-options-or-domain-identity");
  std::set<std::string> ids;
  for (const auto &a : domain.atoms)
    if (a.empty() || !ids.insert(a).second)
      return invalid("invalid-atom-identity");
  ids.clear();
  std::vector<std::vector<size_t>> alternatives(domain.atoms.size()),
      neighbors(domain.atoms.size());
  for (size_t i = 0; i < domain.alternatives.size(); ++i) {
    const auto &a = domain.alternatives[i];
    if (a.id.empty() || !ids.insert(a.id).second || a.atoms.empty())
      return invalid("invalid-alternative-identity");
    if (a.priorityHint &&
        (!std::isfinite(*a.priorityHint) || *a.priorityHint < 0))
      return invalid("invalid-analytical-priority-hint");
    std::set<size_t> unique;
    for (auto atom : a.atoms) {
      if (atom >= domain.atoms.size() || !unique.insert(atom).second)
        return invalid("invalid-alternative-coverage");
      alternatives[atom].push_back(i);
    }
  }
  for (auto edge : domain.adjacency) {
    if (edge.first >= domain.atoms.size() || edge.second >= domain.atoms.size())
      return invalid("invalid-adjacency");
    neighbors[edge.first].push_back(edge.second);
    neighbors[edge.second].push_back(edge.first);
  }
  if (!exactCover(domain, domain.baseline))
    return invalid("baseline-is-not-an-exact-cover");
  for (const auto &cover : domain.compoundCovers) {
    std::set<size_t> members;
    if (cover.empty())
      return invalid("empty-compound-cover");
    for (size_t index : cover) {
      if (index >= domain.alternatives.size())
        return invalid("compound-cover-index-outside-domain");
      for (size_t atom : domain.alternatives[index].atoms)
        if (!members.insert(atom).second)
          return invalid("overlapping-compound-cover");
    }
  }
  // Alternate estimate-guided rounds with rotating enumeration. Hints do not
  // prune alternatives; finite budgets can still leave choices unexplored.
  auto orderedAlternatives = alternatives;
  for (auto &menu : orderedAlternatives)
    std::stable_sort(menu.begin(), menu.end(), [&](size_t a, size_t b) {
      auto x = domain.alternatives[a].priorityHint;
      auto y = domain.alternatives[b].priorityHint;
      if (x.has_value() != y.has_value())
        return x.has_value();
      return x && *x < *y;
    });
  auto stopped = [&] {
    if (options.stopRequested && options.stopRequested())
      termination = "requested-stop";
    else if (elapsed() >= options.wallSeconds)
      termination = "wall-budget";
    else if (calls >= options.maxEvaluations)
      termination = "evaluation-budget";
    else if (expanded >= options.maxExpandedStates)
      termination = "expansion-budget";
    else
      return false;
    return true;
  };
  // Cache contains only exact selection identities, never partial-state prices.
  // Unknown observations are retriable and cannot become negative cache hits.
  struct Cached {
    std::vector<size_t> key;
    size_t bytes;
  };
  std::list<Cached> lru;
  std::map<std::vector<size_t>, std::list<Cached>::iterator> cache;
  auto observe = [&](std::vector<size_t> selection) {
    std::sort(selection.begin(), selection.end());
    auto found = cache.find(selection);
    if (found != cache.end()) {
      ++hits;
      lru.splice(lru.begin(), lru, found->second);
      return;
    }
    if (stopped())
      return;
    ++calls;
    auto e = evaluate(selection);
    if (e.costMs && (!std::isfinite(*e.costMs) || *e.costMs < 0)) {
      e.costMs.reset();
      e.message = "evaluator returned an invalid cost; retained as unpriced";
    }
    if (!e.feasibilityKnown) {
      ++unknown;
      lastUnknown = e.message.substr(0, 2048);
    } else if (!e.feasible) {
      ++rejected;
      lastRejected = e.message.substr(0, 2048);
    } else if (!priced(e)) {
      ++unpriced;
      lastUnknown = e.message.substr(0, 2048);
    }
    const bool reusable = e.feasibilityKnown && (!e.feasible || priced(e));
    // A feasible but unpriced baseline is still a checked fallback. A finite
    // priced candidate always takes precedence over an unpriced fallback.
    if (e.feasibilityKnown && e.feasible &&
        (!result.hasBest ||
         (priced(e) && (!priced(result.evaluation) ||
                        *e.costMs < *result.evaluation.costMs)))) {
      if (result.hasBest)
        ++improvements;
      result.hasBest = true;
      ++incumbentGeneration;
      result.selected = selection;
      result.evaluation = std::move(e);
      result.status = ConstraintSearchStatus::Feasible;
    }
    const size_t bytes = 256 + 2 * selection.size() * sizeof(size_t);
    if (reusable && bytes <= options.cacheBytes) {
      while (cacheUsed > options.cacheBytes - bytes) {
        cacheUsed -= lru.back().bytes;
        cache.erase(lru.back().key);
        lru.pop_back();
        ++evictions;
      }
      lru.push_front({selection, bytes});
      cache.emplace(std::move(selection), lru.begin());
      cacheUsed += bytes;
      cachePeak = std::max(cachePeak, cacheUsed);
    }
  };
  observe(domain.baseline);
  uint64_t compoundEvaluations = 0, compoundBoundarySkips = 0;
  for (const auto &cover : domain.compoundCovers) {
    if (stopped())
      break;
    const auto &incumbent = result.hasBest ? result.selected : domain.baseline;
    std::set<size_t> members;
    for (size_t index : cover)
      members.insert(domain.alternatives[index].atoms.begin(),
                     domain.alternatives[index].atoms.end());
    auto selection = cover;
    bool compatible = true;
    for (size_t index : incumbent) {
      const auto &atoms = domain.alternatives[index].atoms;
      size_t overlap = 0;
      for (size_t atom : atoms)
        overlap += members.count(atom);
      if (!overlap)
        selection.push_back(index);
      else if (overlap != atoms.size()) {
        compatible = false;
        break;
      }
    }
    if (!compatible) {
      ++compoundBoundarySkips;
      continue;
    }
    const auto before = calls;
    observe(std::move(selection));
    compoundEvaluations += calls - before;
  }
  // Keep a structural root when the baseline is unknown or unsupported. It
  // never acquires a fictitious score, but a legal fusion can make it feasible.
  auto root = domain.baseline;
  std::sort(root.begin(), root.end());
  uint64_t rootGeneration = UINT64_MAX;
  std::vector<size_t> owner(domain.atoms.size());
  for (uint64_t round = 0; round < options.maxRounds && !stopped(); ++round) {
    ++rounds;
    const auto &roundAlternatives =
        round % 2 ? alternatives : orderedAlternatives;
    const uint64_t rotation = round % 2 ? round : 0;
    const size_t width =
        round + 1 == options.maxRounds
            ? options.maxWindowAtoms
            : std::min(options.maxWindowAtoms,
                       size_t(1) << std::min<uint64_t>(round, 6));
    for (size_t seedOffset = 0; seedOffset < domain.atoms.size() && !stopped();
         ++seedOffset) {
      if (rootGeneration != incumbentGeneration) {
        if (result.hasBest)
          root = result.selected;
        for (auto a : root)
          for (auto atom : domain.alternatives[a].atoms)
            owner[atom] = a;
        rootGeneration = incumbentGeneration;
      }
      const size_t seed = (seedOffset + round) % domain.atoms.size();
      std::set<size_t> inside;
      std::vector<size_t> queue;
      auto include = [&](const std::vector<size_t> &atoms) {
        std::set<size_t> added;
        for (auto atom : atoms)
          for (auto member : domain.alternatives[owner[atom]].atoms)
            if (!inside.count(member))
              added.insert(member);
        if (inside.size() + added.size() > width)
          return false;
        for (auto atom : added) {
          inside.insert(atom);
          queue.push_back(atom);
        }
        return true;
      };
      if (!include({seed})) {
        ++oversized;
        continue;
      }
      // Overlapping alternative covers reopen initial partition boundaries.
      // Rotate menus so finite windows do not always prefer the same cover.
      for (size_t q = 0;
           q < queue.size() && inside.size() < width && !stopped(); ++q) {
        auto atom = queue[q];
        const auto &menu = roundAlternatives[atom];
        for (size_t k = 0; k < menu.size() && !stopped(); ++k)
          include(
              domain.alternatives[menu[(k + rotation) % menu.size()]].atoms);
        for (auto neighbor : neighbors[atom]) {
          if (stopped())
            break;
          include({neighbor});
        }
      }
      ++windows;
      std::vector<size_t> atoms(inside.begin(), inside.end()), outside, chosen;
      bool outsideBuilt = false;
      std::set<size_t> covered;
      uint64_t localStates = 0;
      bool localTruncated = false;
      std::function<void()> visit = [&] {
        if (stopped())
          return;
        if (localStates >= options.maxStatesPerWindow) {
          localTruncated = true;
          return;
        }
        ++localStates;
        ++expanded;
        auto next = std::find_if(atoms.begin(), atoms.end(),
                                 [&](size_t a) { return !covered.count(a); });
        if (next == atoms.end()) {
          if (!outsideBuilt) {
            for (auto a : root)
              if (!inside.count(domain.alternatives[a].atoms.front()))
                outside.push_back(a);
            outsideBuilt = true;
          }
          auto selection = outside;
          selection.insert(selection.end(), chosen.begin(), chosen.end());
          observe(std::move(selection));
          return;
        }
        const auto &menu = roundAlternatives[*next];
        for (size_t k = 0; k < menu.size(); ++k) {
          if (stopped() || localTruncated)
            break;
          auto index = menu[(k + rotation) % menu.size()];
          const auto &a = domain.alternatives[index];
          if (!std::all_of(a.atoms.begin(), a.atoms.end(), [&](size_t atom) {
                return inside.count(atom) && !covered.count(atom);
              }))
            continue;
          covered.insert(a.atoms.begin(), a.atoms.end());
          chosen.push_back(index);
          visit();
          chosen.pop_back();
          for (auto atom : a.atoms)
            covered.erase(atom);
        }
      };
      visit();
      truncated += localTruncated;
    }
  }
  stopped();
  auto completed = finish();
  completed.report["compound_cover_evaluations"] = int64_t(compoundEvaluations);
  completed.report["compound_boundary_skips"] = int64_t(compoundBoundarySkips);
  return completed;
}

ProgramSearchResult orbit::taskflow::searchProgramSpaceRegions(
    const ProgramSearchSpace &space, const ProgramSearchEvaluator &evaluate,
    const ProgramSearchOptions &budget,
    const ProgramRegionSearchOptions &regionOptions) {
  ProgramSearchResult bad;
  bad.status = ConstraintSearchStatus::InvalidInput;
  bad.report =
      j::Object{{"algorithm", "orbit-region-memo"},
                {"reason", "invalid public domain or resource limits"}};
  if (!space.activations.empty()) {
    bad.report["reason"] = "Activation constraints require joint program search";
    return bad;
  }
  if (!evaluate || budget.maxVariables < 0 || budget.maxConstraints < 0 ||
      budget.maxTupleCells < 0 || budget.maxEvaluations <= 0 ||
      !std::isfinite(budget.wallSeconds) || budget.wallSeconds <= 0 ||
      space.dimensions.size() > uint64_t(budget.maxVariables) ||
      space.constraints.size() > uint64_t(budget.maxConstraints))
    return bad;
  ProgramRegionDomain domain;
  domain.identity = "invocation-local-public-domain";
  std::vector<std::pair<size_t, size_t>> decoding;
  size_t cells = 0;
  for (size_t d = 0; d < space.dimensions.size(); ++d) {
    const auto &dimension = space.dimensions[d];
    if (dimension.choices.empty())
      return bad;
    domain.atoms.push_back(dimension.id);
    domain.baseline.push_back(domain.alternatives.size());
    std::set<std::string> ids;
    for (size_t c = 0; c < dimension.choices.size(); ++c) {
      const auto &id = dimension.choices[c].id;
      if (id.empty() || !ids.insert(id).second ||
          domain.alternatives.size() >= uint64_t(budget.maxVariables))
        return bad;
      domain.alternatives.push_back({std::to_string(d) + ":" + id, {d}});
      decoding.emplace_back(d, c);
    }
    if (d)
      domain.adjacency.emplace_back(d - 1, d);
  }
  for (const auto &constraint : space.constraints) {
    std::set<size_t> seen;
    if (constraint.dimensions.empty())
      return bad;
    for (auto d : constraint.dimensions) {
      if (d >= domain.atoms.size() || !seen.insert(d).second)
        return bad;
      domain.adjacency.emplace_back(constraint.dimensions.front(), d);
    }
    for (const auto &row : constraint.allowedTuples) {
      if (row.size() != constraint.dimensions.size() ||
          row.size() > uint64_t(budget.maxTupleCells) - cells)
        return bad;
      cells += row.size();
      for (size_t i = 0; i < row.size(); ++i)
        if (row[i] < 0 ||
            uint64_t(row[i]) >=
                space.dimensions[constraint.dimensions[i]].choices.size())
          return bad;
    }
  }
  auto decode = [&](const std::vector<size_t> &selected) {
    std::vector<int64_t> assignment(space.dimensions.size());
    for (auto index : selected)
      assignment[decoding[index].first] = decoding[index].second;
    return assignment;
  };
  uint64_t incompatible = 0;
  auto options = regionOptions;
  options.wallSeconds = std::min(options.wallSeconds, budget.wallSeconds);
  options.maxEvaluations =
      std::min(options.maxEvaluations, uint64_t(budget.maxEvaluations));
  auto r = searchProgramRegions(
      domain,
      [&](const std::vector<size_t> &s) {
        auto assignment = decode(s);
        for (const auto &constraint : space.constraints) {
          bool admitted = false;
          for (const auto &row : constraint.allowedTuples) {
            bool matches = true;
            for (size_t i = 0; i < row.size(); ++i)
              matches &= assignment[constraint.dimensions[i]] == row[i];
            admitted |= matches;
          }
          if (!admitted) {
            ++incompatible;
            return ProgramSearchEvaluation{};
          }
        }
        return evaluate(assignment);
      },
      options);
  ProgramSearchResult result;
  result.status = r.status;
  result.hasBest = r.hasBest;
  if (r.hasBest)
    result.bestAssignment = decode(r.selected);
  result.bestEvaluation = std::move(r.evaluation);
  result.report = std::move(r.report);
  result.report["compatibility_rejections"] = int64_t(incompatible);
  result.report["full_evaluator_calls"] =
      *result.report.getInteger("evaluations") - int64_t(incompatible);
  return result;
}

bool orbit::taskflow::parseProgramRegionSearchOptions(
    const j::Value &value, ProgramRegionSearchOptions &options,
    std::string &error) {
  auto *object = value.getAsObject();
  if (!object) {
    error = "region search options must be an object";
    return false;
  }
  auto parsed = options;
  for (const auto &entry : *object) {
    auto key = entry.first;
    if (key == "wall_seconds") {
      auto v = entry.second.getAsNumber();
      if (!v || !std::isfinite(*v) || *v <= 0) {
        error = "wall_seconds must be finite and positive";
        return false;
      }
      parsed.wallSeconds = *v;
      continue;
    }
    auto v = entry.second.getAsInteger();
    if (!v || *v < 0) {
      error = "region search limit must be a nonnegative integer: " + key.str();
      return false;
    }
    if (key == "max_rounds")
      parsed.maxRounds = *v;
    else if (key == "max_evaluations" && *v > 0)
      parsed.maxEvaluations = *v;
    else if (key == "max_expanded_states" && *v > 0)
      parsed.maxExpandedStates = *v;
    else if (key == "max_states_per_window" && *v > 0)
      parsed.maxStatesPerWindow = *v;
    else if (key == "max_window_atoms" && *v > 0 && *v <= 64)
      parsed.maxWindowAtoms = *v;
    else if (key == "cache_bytes")
      parsed.cacheBytes = *v;
    else {
      error = "unknown or invalid region search limit: " + key.str();
      return false;
    }
  }
  options = std::move(parsed);
  return true;
}
