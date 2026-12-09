#include "Taskflow/ProgramSearch.h"
#include <iostream>
#include <set>
#include <limits>
using namespace orbit::taskflow;

int main() {
  ProgramSearchSpace space;
  for (int i = 0; i < 3; ++i) {
    ProgramSearchDimension d;
    d.id = "decision-" + std::to_string(i);
    d.scope = i == 0 ? "task" : "data";
    for (int c = 0; c < 3; ++c)
      d.choices.push_back({std::to_string(c), c});
    space.dimensions.push_back(std::move(d));
  }
  // A legal change needs two coordinates at once. A neighborhood preference
  // must never become a one-coordinate feasibility restriction.
  space.constraints.push_back({{0, 1}, {{0, 0}, {1, 1}, {2, 2}}});
  for (auto policy : {"coverage", "adaptive-neighborhood", "multiscale-neighborhood"}) {
    std::set<std::vector<int64_t>> seen;
    ProgramSearchOptions options;
    options.proposalPolicy = policy;
    options.maxEvaluations = 32;
    options.proposalSolveSeconds = .5;
    auto run = searchProgramSpace(space, [&](const auto &a) {
      if ((seen.empty() && a != std::vector<int64_t>{0, 0, 0}) || !seen.insert(a).second)
        std::exit(2);
      ProgramSearchEvaluation e;
      e.feasible = true;
      e.costMs = a == std::vector<int64_t>{1, 1, 2} ? 1. : 100.;
      return e;
    }, options);
    if (run.status == ConstraintSearchStatus::Unavailable) return 0;
    if (run.status != ConstraintSearchStatus::Optimal || seen.size() != 9 ||
        run.bestAssignment != std::vector<int64_t>{1, 1, 2}) return 3;
    bool local = false, global = false, block = false;
    for (auto &v : *run.report.getArray("solve_trace")) {
      auto purpose = v.getAsObject()->getString("purpose");
      local |= purpose == "incumbent-neighborhood with coverage tie-break";
      global |= purpose == "choice coverage";
      block |= purpose == "incumbent-scope-block with coverage tie-break";
      if (v.getAsObject()->getNumber("time_limit_seconds").value_or(2) > .5) return 7;
    }
    if (!global || (options.proposalPolicy == "adaptive-neighborhood" && !local)) return 4;
    if (options.proposalPolicy == "multiscale-neighborhood" && (!local || !block)) return 11;
  }
  ProgramSearchOptions options;
  options.proposalPolicy = "adaptive-neighborhood";
  options.maxEvaluations = 2;
  auto bounded = searchProgramSpace(space, [](const auto &a) {
    ProgramSearchEvaluation e;
    e.feasible = true; e.costMs = 100.; return e;
  }, options);
  if (*bounded.report.getBoolean("finite_domain_exhausted") ||
      *bounded.report.getBoolean("finite_domain_optimality_proved")) return 5;
  int calls = 0;
  options.globalCoveragePeriod = 1;
  auto invalid = searchProgramSpace(space, [&](const auto &) {
    ++calls; return ProgramSearchEvaluation{};
  }, options);
  if (calls || invalid.status != ConstraintSearchStatus::InvalidInput) return 6;
  options.globalCoveragePeriod = 3;
  for (double cap : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    options.proposalSolveSeconds = cap;
    auto rejected = searchProgramSpace(space, [&](const auto &) {
      ++calls; return ProgramSearchEvaluation{};
    }, options);
    if (calls || rejected.status != ConstraintSearchStatus::InvalidInput) return 8;
  }
  // A tiny proposal cap can leave no solver assignment. It must retain the
  // checked baseline without claiming infeasibility/exhaustion/optimality.
  options.proposalSolveSeconds = 1e-9;
  auto capped = searchProgramSpace(space, [](const auto &) {
    ProgramSearchEvaluation e; e.feasible = true; e.costMs = 10.; return e;
  }, options);
  if (!capped.hasBest || *capped.report.getBoolean("finite_domain_exhausted") ||
      *capped.report.getBoolean("finite_domain_optimality_proved")) return 9;
  bool fallback = false;
  for (auto &v : *capped.report.getArray("solve_trace"))
    fallback |= v.getAsObject()->getString("purpose") == "proposal timeout satisfiability fallback";
  if (!fallback) return 10;
  std::cout << "proposal policies preserve baseline, coupled legal moves, exact exhaustion and budget boundaries PASS\n";
  return 0;
}
