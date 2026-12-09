#ifndef ORBIT_TASKFLOW_ACCESS_PATTERN_LAYOUT_H
#define ORBIT_TASKFLOW_ACCESS_PATTERN_LAYOUT_H
#include "Taskflow/PhysicalLayout.h"
#include <cstdint>
#include <string>
#include <vector>
namespace orbit::taskflow {
// Lexicographic DMA/address walk, last axis fastest. Addresses count elements
// of the original dense row-major tensor. Strides are nonnegative; zero is a
// repeated read. No padding, masks, or hardware descriptor support is implied.
struct AccessPatternWalk {
  uint64_t offset = 0;
  std::vector<uint64_t> sizes, strides;
};
struct AccessPatternMappedWalk {
  uint64_t offset = 0;
  std::vector<uint64_t> strides;
  uint64_t elements = 0;
  // Exact metrics for the complete ordered address stream, including resets
  // of inner walk axes. They are locality hints, never a makespan/cost model.
  uint64_t contiguousRuns = 0, longestContiguousRun = 0;
  bool symbolicallyProved = false;
};
struct AccessPatternLayoutCandidate {
  PhysicalLayout layout;
  std::vector<size_t> axisOrder;
  std::vector<AccessPatternMappedWalk> walks;
};
struct AccessPatternLayoutOptions {
  uint64_t maxPermutations = 4096, maxCandidates = 256;
  // Global allowance for complete-walk enumeration when the symbolic proof is
  // insufficient. Exhausting it makes coverage incomplete, never proves an
  // unvisited layout unsupported. Symbolic proofs consume no point allowance.
  uint64_t maxProofPoints = 1000000;
  size_t maxFactoredAxes = 12;
};
struct AccessPatternLayoutResult {
  std::vector<std::vector<uint64_t>> dimensionFactors;
  // Index zero is always the exact row-major baseline. Other legal candidates
  // are ordered by total contiguous-run count, then axis order.
  std::vector<AccessPatternLayoutCandidate> candidates;
  uint64_t permutationsExamined = 0, proofPoints = 0;
  uint64_t rejectedNonAffine = 0, unknownProof = 0;
  bool complete = false;
  std::vector<std::string> diagnostics;
};
// Infer exact mixed-radix factors from the supplied consumer accesses, then
// search a bounded permutation domain. Each varying source walk axis must act
// within one logical dimension without carry into another dimension. Inferred
// boundaries {1, step, step*size, extent} must form a divisibility chain.
// Every emitted mapped DMA is proved over its ENTIRE walk, symbolically or by
// complete bounded enumeration. Failure means invalid/unsupported source
// access decomposition; incomplete permutation/proof budgets return success
// with complete=false and the checked baseline. No FFN shape is special-cased.
bool generateAccessPatternLayouts(
    const std::vector<uint64_t> &logicalShape,
    const std::vector<AccessPatternWalk> &walks,
    const AccessPatternLayoutOptions &options, AccessPatternLayoutResult &out,
    std::string &error);
} // namespace orbit::taskflow
#endif
