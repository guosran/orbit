#include "Taskflow/ProgramMapping.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

using namespace orbit::taskflow;
namespace {
bool reject(std::string &error, llvm::StringRef message) {
  error = ("program invocation sequence: " + message).str();
  return false;
}
std::optional<size_t> storageIndex(const ProgramGraph &graph,
                                   llvm::StringRef name) {
  for (size_t i = 0; i < graph.source.storages.size(); ++i)
    if (graph.source.storages[i].id == name)
      return i;
  return std::nullopt;
}
// Select the final boundary copy for every exact logical cell. Initial states
// remain one storage identity even if its final version was computed in place.
bool stateCopies(const ProgramGraph &graph, size_t storage, bool initial,
                 llvm::StringRef memory, std::vector<size_t> &out,
                 std::string &error) {
  out.clear();
  for (size_t region = 0; region < graph.regions.size(); ++region) {
    if (graph.regions[region].storage != storage)
      continue;
    int64_t latest = -2;
    for (const auto &version : graph.versions)
      if (version.region == region)
        latest = std::max(latest, version.producer);
    std::optional<size_t> found;
    for (size_t i = 0; i < graph.copies.size(); ++i) {
      const auto &copy = graph.copies[i];
      const auto &version = graph.versions[copy.version];
      if (version.region != region ||
          (!memory.empty() &&
           graph.allocations[copy.allocation].memory != memory))
        continue;
      bool boundary = initial ? copy.createdBy == -1
                              : version.producer == latest &&
                                    copy.releasedAfter == graph.events.size();
      if (!boundary)
        continue;
      if (found)
        return reject(error, "state boundary has ambiguous physical copies");
      found = i;
    }
    if (!found)
      return reject(error, "state boundary lacks a live copy of every cell");
    out.push_back(*found);
  }
  return !out.empty() || reject(error, "state storage has no cells");
}
bool derive(const ProgramInvocationSequence &sequence,
            std::vector<ProgramStateHandoff> &handoffs,
            std::map<std::string, int64_t> &peak,
            std::optional<double> &duration, std::string &error) {
  const auto &range = sequence.range;
  if (range.step <= 0 || range.lower < 0 || range.upper <= range.lower)
    return reject(error,
                  "runtime range must be nonempty, nonnegative and finite");
  uint64_t count = uint64_t(range.upper - range.lower - 1) / range.step + 1;
  if (count != sequence.steps.size())
    return reject(error, "runtime invocation coverage is incomplete");
  std::set<std::string> names, inputs, outputs;
  for (const auto &state : sequence.states)
    if (state.id.empty() || state.inputStorage.empty() ||
        state.outputStorage.empty() || state.memory.empty() ||
        !names.insert(state.id).second ||
        !inputs.insert(state.inputStorage).second ||
        !outputs.insert(state.outputStorage).second)
      return reject(
          error, "persistent state needs unique named input/output bindings");
  handoffs.clear();
  peak.clear();
  duration = 0;
  std::vector<std::vector<size_t>> finalCopies(sequence.states.size());
  std::string target;
  // Allocation equivalence across adjacent invocations authenticates physical
  // aliasing. No invocation may acquire two formerly distinct live allocations
  // as one buffer merely because their source shapes happen to match.
  std::map<std::pair<size_t, size_t>, std::string> allocationKeys;
  for (size_t invocation = 0; invocation < sequence.steps.size();
       ++invocation) {
    const auto &step = sequence.steps[invocation];
    if (step.iteration != range.lower + int64_t(invocation) * range.step ||
        !checkProgramGraph(step.graph, error))
      return reject(
          error,
          "invocation does not implement its runtime-bound source graph: " +
              error);
    const auto &graph = step.graph;
    StaticConfig architecture;
    architecture.domains = graph.domains;
    architecture.memories = graph.memories;
    architecture.resources = graph.resources;
    architecture.links = graph.links;
    auto actualTarget =
        graph.targetIdentity + ":" +
        staticFingerprint(serializeMemoryArchitecture(architecture));
    if (!invocation)
      target = actualTarget;
    else if (target != actualTarget)
      return reject(error,
                    "persistent calls must use one actual target architecture");
    auto graphCost = summarizeProgramGraphCost(graph);
    auto *actualPeak = graphCost.getAsObject()->getObject("peak_memory_bytes");
    if (!actualPeak)
      return reject(error, "checked graph has no derived allocation capacity");
    for (const auto &[memory, value] : *actualPeak) {
      auto bytes = value.getAsInteger();
      if (!bytes || *bytes < 0)
        return reject(error, "allocation lifetime sweep has unknown capacity");
      peak[memory.str()] = std::max(peak[memory.str()], *bytes);
    }
    bool hasLaunch = std::any_of(
        graph.executionRegions.begin(), graph.executionRegions.end(),
        [](const auto &r) { return r.submissionCount != 0; });
    if (duration && graph.schedule.estimatedMakespanMs && !hasLaunch) {
      double sum = *duration + *graph.schedule.estimatedMakespanMs;
      if (!std::isfinite(sum))
        return reject(error, "call schedule duration overflows");
      duration = sum;
    } else
      duration.reset();
    for (size_t stateIndex = 0; stateIndex < sequence.states.size();
         ++stateIndex) {
      const auto &state = sequence.states[stateIndex];
      auto input = storageIndex(graph, state.inputStorage);
      auto output = storageIndex(graph, state.outputStorage);
      if (!input || !output ||
          !isInputStorageRole(graph.source.storages[*input].role) ||
          !isOutputStorageRole(graph.source.storages[*output].role))
        return reject(error, "state binding is not a real source input/output");
      const auto &in = graph.source.storages[*input];
      const auto &out = graph.source.storages[*output];
      if (in.shape != out.shape || in.dtype != out.dtype)
        return reject(error, "persistent input/output shape or dtype differs");
      std::vector<size_t> initial, final;
      // The first call's seed can be in host memory. Its checked graph must
      // perform any real import needed to establish the retained final copy.
      if (!stateCopies(graph, *input, true, invocation ? state.memory : "",
                       initial, error) ||
          !stateCopies(graph, *output, false, state.memory, final, error))
        return false;
      if (invocation) {
        const auto &previous = sequence.steps[invocation - 1].graph;
        for (size_t current : initial) {
          const auto &copy = graph.copies[current];
          const auto &region =
              graph.regions[graph.versions[copy.version].region];
          bool covered = false;
          for (size_t source : finalCopies[stateIndex]) {
            const auto &oldCopy = previous.copies[source];
            const auto &oldRegion =
                previous.regions[previous.versions[oldCopy.version].region];
            if (oldRegion.sizes.size() != region.sizes.size())
              return reject(error, "persistent region rank changes");
            MappingRegion overlap;
            overlap.storage = region.storage;
            bool empty = false;
            for (size_t axis = 0; axis < region.sizes.size(); ++axis) {
              int64_t lower =
                  std::max(region.offsets[axis], oldRegion.offsets[axis]);
              int64_t upper =
                  std::min(region.offsets[axis] + region.sizes[axis],
                           oldRegion.offsets[axis] + oldRegion.sizes[axis]);
              if (upper <= lower) {
                empty = true;
                break;
              }
              overlap.offsets.push_back(lower);
              overlap.sizes.push_back(upper - lower);
            }
            if (empty)
              continue;
            covered = true;
            const auto &before = previous.allocations[oldCopy.allocation];
            const auto &after = graph.allocations[copy.allocation];
            if (before.memory != after.memory || before.bytes != after.bytes ||
                before.addressing != after.addressing ||
                before.spatialOwner != after.spatialOwner)
              return reject(error, "retained physical allocation ABI differs");
            // Differently partitioned cells can only alias a complete backing
            // allocation. A reusable tile slot is not a persistent full BO.
            if ((oldRegion.offsets != region.offsets ||
                 oldRegion.sizes != region.sizes) &&
                before.addressing != "region-addressed")
              return reject(
                  error,
                  "repartitioned state requires region-addressed backing");
            const auto &previousStorage =
                previous.source.storages[oldRegion.storage];
            if (previousStorage.dtype != in.dtype ||
                previousStorage.shape != in.shape)
              return reject(error, "cross-call state type changes");
            auto from = std::make_pair(invocation - 1, oldCopy.allocation);
            auto to = std::make_pair(invocation, copy.allocation);
            auto found = allocationKeys.find(from);
            std::string key = found == allocationKeys.end()
                                  ? "state-allocation-" +
                                        std::to_string(from.first) + "-" +
                                        std::to_string(from.second)
                                  : found->second;
            allocationKeys[from] = key;
            auto existing = allocationKeys.find(to);
            if (existing != allocationKeys.end() && existing->second != key)
              return reject(error,
                            "persistent handoff aliases distinct allocations");
            for (const auto &[binding, assigned] : allocationKeys)
              if (binding.first == invocation && binding.second != to.second &&
                  assigned == key)
                return reject(error,
                              "handoff merges distinct buffers within a call");
            allocationKeys[to] = key;
            handoffs.push_back({stateIndex, invocation - 1, invocation, source,
                                current, key, std::move(overlap)});
          }
          // Both checked graphs partition the entire same-shaped storage, so
          // nonempty intersections cover this cell without gaps or duplicates.
          if (!covered)
            return reject(error, "persistent cells have no predecessor");
        }
      }
      finalCopies[stateIndex] = std::move(final);
    }
  }
  return true;
}
} // namespace
bool orbit::taskflow::buildProgramInvocationSequence(
    const ProgramInvocationRange &range,
    llvm::ArrayRef<ProgramPersistentState> states,
    const ProgramInvocationProvider &provider, ProgramInvocationSequence &out,
    std::string &error) {
  out = {};
  if (!provider || range.step <= 0 || range.lower < 0 ||
      range.upper <= range.lower)
    return reject(error, "invalid runtime iteration provider/range");
  uint64_t count = uint64_t(range.upper - range.lower - 1) / range.step + 1;
  if (count > range.materializationBudget)
    return reject(error, "materialization budget exhausted; runtime range is "
                         "not expanded/validated, not proved infeasible");
  if (count > std::vector<ProgramInvocationStep>().max_size())
    return reject(error,
                  "runtime expansion exceeds addressable vector storage");
  ProgramInvocationSequence candidate;
  candidate.range = range;
  candidate.states.assign(states.begin(), states.end());
  for (uint64_t index = 0; index < count; ++index) {
    ProgramInvocationStep step;
    step.iteration = range.lower + int64_t(index) * range.step;
    if (!provider(step.iteration, step.graph, error))
      return false;
    candidate.steps.push_back(std::move(step));
  }
  if (!derive(candidate, candidate.handoffs, candidate.peakMemoryBytes,
              candidate.estimatedMakespanMs, error))
    return false;
  out = std::move(candidate);
  return true;
}
bool orbit::taskflow::checkProgramInvocationSequence(
    const ProgramInvocationSequence &sequence, std::string &error) {
  std::vector<ProgramStateHandoff> expected;
  std::map<std::string, int64_t> peak;
  std::optional<double> duration;
  if (!derive(sequence, expected, peak, duration, error))
    return false;
  if (expected.size() != sequence.handoffs.size() ||
      peak != sequence.peakMemoryBytes ||
      duration != sequence.estimatedMakespanMs)
    return reject(error, "state/capacity/call-schedule witness differs");
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto &a = expected[i], &b = sequence.handoffs[i];
    if (std::tie(a.state, a.producerInvocation, a.consumerInvocation,
                 a.producerCopy, a.consumerCopy, a.allocationKey) !=
            std::tie(b.state, b.producerInvocation, b.consumerInvocation,
                     b.producerCopy, b.consumerCopy, b.allocationKey) ||
        a.region.storage != b.region.storage ||
        a.region.offsets != b.region.offsets ||
        a.region.sizes != b.region.sizes)
      return reject(error,
                    "cross-call state/version/allocation binding differs");
  }
  return true;
}
bool orbit::taskflow::executeProgramInvocationSequence(
    const ProgramInvocationSequence &sequence,
    const ProgramInvocationExecutor &executor, std::string &error) {
  if (!executor || !checkProgramInvocationSequence(sequence, error))
    return reject(error,
                  "execution needs an adapter and checked invocation graph");
  for (size_t i = 0; i < sequence.steps.size(); ++i) {
    std::vector<ProgramStateHandoff> incoming;
    for (const auto &edge : sequence.handoffs)
      if (edge.consumerInvocation == i)
        incoming.push_back(edge);
    const auto &step = sequence.steps[i];
    if (!executor(i, step.iteration, step.graph, incoming, error))
      return false;
  }
  return true;
}
llvm::json::Value orbit::taskflow::serializeProgramInvocationSequence(
    const ProgramInvocationSequence &sequence) {
  llvm::json::Array states, steps, edges;
  for (const auto &state : sequence.states)
    states.push_back(llvm::json::Object{{"id", state.id},
                                        {"input_storage", state.inputStorage},
                                        {"output_storage", state.outputStorage},
                                        {"memory", state.memory}});
  for (const auto &step : sequence.steps)
    steps.push_back(
        llvm::json::Object{{"iteration", step.iteration},
                           {"graph", serializeProgramGraph(step.graph)}});
  for (const auto &edge : sequence.handoffs)
    edges.push_back(llvm::json::Object{
        {"state", int64_t(edge.state)},
        {"producer_invocation", int64_t(edge.producerInvocation)},
        {"consumer_invocation", int64_t(edge.consumerInvocation)},
        {"producer_copy", int64_t(edge.producerCopy)},
        {"consumer_copy", int64_t(edge.consumerCopy)},
        {"allocation_key", edge.allocationKey},
        {"region_storage", int64_t(edge.region.storage)},
        {"region_offsets",
         [&] {
           llvm::json::Array a;
           for (auto v : edge.region.offsets)
             a.push_back(v);
           return a;
         }()},
        {"region_sizes",
         [&] {
           llvm::json::Array a;
           for (auto v : edge.region.sizes)
             a.push_back(v);
           return a;
         }()},
        {"kind", "retain-allocation-no-copy"}});
  llvm::json::Object peak;
  for (const auto &[memory, bytes] : sequence.peakMemoryBytes)
    peak[memory] = bytes;
  return llvm::json::Object{
      {"schema", "orbit.program-invocation-sequence.v1"},
      {"lower", sequence.range.lower},
      {"upper", sequence.range.upper},
      {"step", sequence.range.step},
      {"states", std::move(states)},
      {"invocations", std::move(steps)},
      {"state_handoffs", std::move(edges)},
      {"peak_memory_bytes", std::move(peak)},
      {"call_order", "serial-runtime-iteration; consume each checked graph's "
                     "events and launch boundaries"},
      {"estimated_makespan_ms",
       sequence.estimatedMakespanMs
           ? llvm::json::Value(*sequence.estimatedMakespanMs)
           : llvm::json::Value(nullptr)}};
}
