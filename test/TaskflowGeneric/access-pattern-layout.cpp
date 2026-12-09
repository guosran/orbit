#include "Taskflow/AccessPatternLayout.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
using namespace orbit::taskflow;
namespace {
bool oracle(const std::vector<uint64_t> &shape,
            const std::vector<AccessPatternWalk> &walks,
            const AccessPatternLayoutResult &result) {
  std::vector<uint64_t> logicalStrides(shape.size(), 1);
  for (size_t d = shape.size(); d > 1; --d)
    logicalStrides[d - 2] = logicalStrides[d - 1] * shape[d - 1];
  for (const auto &candidate : result.candidates)
    for (size_t w = 0; w < walks.size(); ++w) {
      const auto &walk = walks[w];
      const auto &mapped = candidate.walks[w];
      uint64_t points = 1;
      for (auto size : walk.sizes)
        points *= size;
      uint64_t previous = 0, runs = 0, longest = 0, current = 0;
      for (uint64_t point = 0; point < points; ++point) {
        uint64_t remainder = point, original = walk.offset;
        uint64_t expected = mapped.offset;
        for (size_t a = walk.sizes.size(); a > 0; --a) {
          uint64_t index = remainder % walk.sizes[a - 1];
          remainder /= walk.sizes[a - 1];
          original += index * walk.strides[a - 1];
          expected += index * mapped.strides[a - 1];
        }
        std::vector<uint64_t> at(shape.size());
        for (size_t d = 0; d < shape.size(); ++d)
          at[d] = original / logicalStrides[d] % shape[d];
        uint64_t actual;
        std::string error;
        if (!candidate.layout.logicalToPhysical(at, actual, error) ||
            actual != expected)
          return false;
        if (!point || actual != previous + 1) {
          ++runs;
          current = 1;
        } else {
          ++current;
        }
        longest = std::max(longest, current);
        previous = actual;
      }
      if (mapped.elements != points || mapped.contiguousRuns != runs ||
          mapped.longestContiguousRun != longest)
        return false;
    }
  return true;
}
// Independently test EVERY permutation's actual address function. This checks
// candidate-set completeness as well as the soundness of emitted DMA strides.
bool domainOracle(const std::vector<uint64_t> &shape,
                  const std::vector<AccessPatternWalk> &walks,
                  const AccessPatternLayoutResult &result) {
  std::set<std::vector<size_t>> expected, emitted;
  for (const auto &candidate : result.candidates)
    emitted.insert(candidate.axisOrder);
  std::vector<size_t> order;
  for (const auto &factors : result.dimensionFactors)
    for (auto unused : factors) {
      (void)unused;
      order.push_back(order.size());
    }
  auto position = [&](const PhysicalLayout &layout, uint64_t address) {
    std::vector<uint64_t> at(shape.size());
    for (size_t d = shape.size(); d > 0; --d) {
      at[d - 1] = address % shape[d - 1];
      address /= shape[d - 1];
    }
    uint64_t physical = 0;
    std::string error;
    if (!layout.logicalToPhysical(at, physical, error))
      std::abort();
    return physical;
  };
  do {
    PhysicalLayout layout;
    std::string error;
    if (!PhysicalLayout::createFactored(shape, result.dimensionFactors, order,
                                        layout, error))
      return false;
    bool affine = true;
    for (const auto &walk : walks) {
      uint64_t base = position(layout, walk.offset), points = 1;
      std::vector<uint64_t> steps;
      for (size_t a = 0; a < walk.sizes.size(); ++a) {
        points *= walk.sizes[a];
        uint64_t next = walk.sizes[a] == 1 ? base :
            position(layout, walk.offset + walk.strides[a]);
        if (next < base) {
          affine = false;
          break;
        }
        steps.push_back(next - base);
      }
      if (!affine)
        break;
      for (uint64_t p = 0; p < points; ++p) {
        uint64_t rest = p, original = walk.offset, wanted = base;
        for (size_t a = walk.sizes.size(); a > 0; --a) {
          uint64_t index = rest % walk.sizes[a - 1];
          rest /= walk.sizes[a - 1];
          original += index * walk.strides[a - 1];
          wanted += index * steps[a - 1];
        }
        if (position(layout, original) != wanted) {
          affine = false;
          break;
        }
      }
      if (!affine)
        break;
    }
    if (affine)
      expected.insert(order);
  } while (std::next_permutation(order.begin(), order.end()));
  return emitted == expected;
}
} // namespace
int main() {
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else
      std::cerr << "FAIL: " << label << '\n';
    return condition;
  };
  bool ok = true;
  std::string error;
  AccessPatternLayoutOptions options;
  AccessPatternLayoutResult result;
  std::vector<AccessPatternWalk> ffn;
  for (uint64_t offset : {0, 64, 128, 192})
    ffn.push_back({offset, {56, 64, 64, 64}, {256, 917504, 14336, 1}});
  ok &= require(generateAccessPatternLayouts({4096, 14336}, ffn, options,
                                             result, error),
                "consumer-derived FFN domain constructs without a shape special case");
  ok &= require(result.dimensionFactors ==
                    std::vector<std::vector<uint64_t>>{{64, 64}, {56, 4, 64}} &&
                    result.permutationsExamined == 120 && result.complete &&
                    result.candidates.size() == 120 && !result.proofPoints &&
                    result.candidates.front().layout.isRowMajor(),
                "exact factor chain and all 120 permutations are symbolically proved");
  auto packed = std::find_if(result.candidates.begin(), result.candidates.end(),
                             [](const auto &candidate) {
    return candidate.axisOrder == std::vector<size_t>{3, 2, 0, 1, 4};
  });
  ok &= require(packed != result.candidates.end(),
                "known packed addressing emerges from the general permutation domain");
  if (packed != result.candidates.end())
    for (size_t w = 0; w < ffn.size(); ++w) {
      const auto &mapped = packed->walks[w];
      ok &= require(mapped.offset == w * 56ULL * 4096 * 64 &&
                        mapped.strides == std::vector<uint64_t>{262144, 4096, 64, 1} &&
                        mapped.symbolicallyProved && mapped.contiguousRuns == 1 &&
                        mapped.longestContiguousRun == 56ULL * 4096 * 64,
                    "FFN generated descriptor and full repeat-stream continuity match exactly");
    }
  // Non-FFN shapes, offsets, independent split axes, broadcast and size-one
  // dimensions are all checked pointwise against the actual layout map.
  const std::vector<std::pair<std::vector<uint64_t>, std::vector<AccessPatternWalk>>>
      small = {
          {{6, 12}, {{0, {3, 2, 3, 4}, {24, 12, 4, 1}}}},
          {{6, 10}, {{1, {3, 5}, {20, 2}}, {0, {3, 2}, {20, 1}}}},
          {{2, 3, 4}, {{0, {2, 3, 4}, {12, 4, 1}}}},
          {{1, 8}, {{0, {2, 4}, {0, 1}}, {2, {1}, {999}}}},
          {{12}, {{2, {2, 2}, {6, 1}}}},
          // The full walk crosses inferred factor boundaries. Reversed digit
          // layouts cannot express it as one affine DMA and must be rejected.
          {{8}, {{0, {8}, {1}}, {0, {4, 2}, {2, 1}}}},
          {{12}, {{0, {12}, {1}}, {0, {3, 4}, {4, 1}}}},
          {{2, 4}, {{0, {2, 2}, {4, 1}}, {0, {2, 4}, {4, 1}}}},
      };
  for (const auto &example : small) {
    bool generated = generateAccessPatternLayouts(example.first, example.second,
                                                  options, result, error);
    if (!generated)
      std::cerr << error << '\n';
    ok &= require(generated && result.complete &&
                      oracle(example.first, example.second, result) &&
                      domainOracle(example.first, example.second, result),
                  "irregular small domain agrees with complete pointwise address/run oracle");
  }
  ok &= require(result.rejectedNonAffine > 0,
                "complete-walk check rejects nonaffine split-digit DMA");
  auto unknownOptions = options;
  unknownOptions.maxProofPoints = 0;
  const std::vector<uint64_t> unknownShape{8};
  const std::vector<AccessPatternWalk> unknownWalks{{0, {8}, {1}},
                                                  {0, {4, 2}, {2, 1}}};
  ok &= require(generateAccessPatternLayouts(unknownShape, unknownWalks,
                                             unknownOptions, result, error) &&
                    !result.complete && result.unknownProof &&
                    !result.rejectedNonAffine && result.candidates.size() == 1 &&
                    result.candidates.front().layout.isRowMajor(),
                "insufficient complete proof budget leaves alternatives unknown and baseline pinned");
  auto bounded = options;
  bounded.maxPermutations = 3;
  ok &= require(generateAccessPatternLayouts({4096, 14336}, ffn, bounded,
                                             result, error) &&
                    !result.complete && result.permutationsExamined == 3 &&
                    result.candidates.front().layout.isRowMajor(),
                "permutation budget is explicit and preserves baseline");
  bounded = options;
  bounded.maxCandidates = 2;
  ok &= require(generateAccessPatternLayouts({4096, 14336}, ffn, bounded,
                                             result, error) &&
                    !result.complete && result.candidates.size() == 2 &&
                    result.candidates.front().layout.isRowMajor(),
                "candidate budget is explicit and preserves baseline");
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  const std::vector<std::pair<std::vector<uint64_t>, std::vector<AccessPatternWalk>>>
      invalid = {
          {{2, 8}, {{7, {2}, {1}}}}, // Row carry, despite flat in-bounds addresses.
          {{2, 8}, {{15, {2}, {1}}}},
          {{2, 8}, {{0, {2}, {9}}}}, // A stride across two logical dimensions.
          {{10}, {{0, {3}, {3}}}},   // Boundaries 1,3,9,10 do not divide.
          {{12}, {{0, {2}, {2}}, {0, {2}, {3}}}},
          {{max, 2}, {{0, {1}, {0}}}},
          {{8}, {{0, {max, 2}, {0, 0}}}},
          {{8}, {{0, {2}, {max}}}},
          {{8}, {{8, {1}, {0}}}},
          {{8}, {{0, {0}, {1}}}},
          {{8}, {{0, {2}, {}}}},
          {{0}, {{0, {1}, {0}}}},
      };
  for (const auto &example : invalid)
    ok &= require(!generateAccessPatternLayouts(example.first, example.second,
                                                options, result, error) &&
                      !error.empty(),
                  "invalid carry, bounds, overflow, rank or radix chain rejects");
  bounded = options;
  bounded.maxFactoredAxes = 2;
  ok &= require(!generateAccessPatternLayouts({4096, 14336}, ffn, bounded,
                                               result, error),
                "factored-axis construction has a declared bound");
  std::cout << "consumer-access layout checks: " << checks << '\n';
  return ok ? 0 : 1;
}
