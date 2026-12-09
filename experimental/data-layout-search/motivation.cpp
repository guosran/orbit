// Conditional planner experiment using archived FFN timing parameters.
// This does not execute a device or establish a new kernel capability.
#include "Taskflow/DataLayoutSearch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <string>
using namespace orbit::taskflow;
namespace j = llvm::json;
int main() {
  PhysicalLayout dense, packed;
  std::string error;
  if (!PhysicalLayout::rowMajor({4096,14336}, dense, error) ||
      !PhysicalLayout::createFactored({4096,14336}, {{4096},{56,4,64}},
                                      {2,1,0,3}, packed, error)) {
    llvm::errs() << error << '\n';
    return 1;
  }
  const uint64_t pairBytes = 224ULL * 1024 * 1024;
  DataLayoutChoice baseline;
  baseline.id = "row-major";
  baseline.layout = dense;
  baseline.setupMs = 0;
  baseline.perInvocationMs = 23.51709075;
  baseline.consumerSupported = true;
  baseline.consumerContractId = "archived-ffn-profile-conditional-pair-model";
  auto prepared = baseline;
  prepared.id = "packed";
  prepared.layout = packed;
  prepared.persistentBytes = pairBytes;
  prepared.setupMs = 38.586208; // Maximum archived copy-only packing sample.
  prepared.perInvocationMs = 18.4757285;
  DataLayoutChoiceGroup group;
  group.id = "gate-and-up-weight-pair";
  group.sourceVersionKey = "archived-fixed-ffn-inputs:unchanged-version";
  group.immutableSource = true;
  group.choices = {baseline, prepared};
  j::Array rows;
  for (bool includeHash : {false, true})
    for (bool extraSpace : {false, true})
      for (uint64_t calls = 1; calls <= 64; ++calls) {
        group.choices[1].setupMs = includeHash ? 141.102944 : 38.586208;
        DataLayoutSearchOptions options;
        options.invocations = calls;
        options.baselinePersistentBytes = pairBytes;
        options.capacityBytes = extraSpace ? pairBytes * 2 : pairBytes;
        options.costScope = DataLayoutCostScope::ExplicitlySerial;
        auto result = searchDataLayouts({group}, options);
        if (!result.finiteDomainOptimum || !result.rankedIncumbent || !result.baseline) {
          llvm::errs() << result.message << '\n';
          return 1;
        }
        const auto &best = *result.rankedIncumbent;
        const double setup = *group.choices[1].setupMs;
        const bool oraclePacked = extraSpace &&
            setup + calls * *prepared.perInvocationMs < calls * *baseline.perInvocationMs;
        if (best.assignment.choiceIndices[0] != size_t(oraclePacked)) {
          llvm::errs() << "search disagrees with independently computed two-choice oracle\n";
          return 1;
        }
        rows.push_back(j::Object{
            {"invocations", int64_t(calls)}, {"include_hash", includeHash},
            {"extra_copy_space", extraSpace}, {"capacity_bytes", int64_t(*options.capacityBytes)},
            {"setup_ms", setup}, {"selected", best.assignment.choiceIds[0]},
            {"scenario_ms", *best.evaluation.costMs},
            {"baseline_ms", *result.baseline->evaluation.costMs},
            {"evaluated", int64_t(result.statistics.evaluated)},
            {"infeasible", int64_t(result.statistics.knownInfeasible)},
            {"search_wall_ms", result.statistics.elapsedMs},
            {"finite_domain_optimum", result.finiteDomainOptimum}});
      }
  j::Value result = j::Object{
      {"schema", "orbit.data-layout-planner-motivation.v1"},
      {"evidence", "actual C++ planner; archived measurement parameters; no new device run"},
      {"source", "docs/evidence/orbit-sda-data-motivation-20261201/results.json"},
      {"boundary", "conditional serial model; other setup equal; immutable inputs; retained original plus extra packed pair; no differential upload/download or concurrent requests"},
      {"rows", std::move(rows)}};
  llvm::outs() << result << '\n';
}
