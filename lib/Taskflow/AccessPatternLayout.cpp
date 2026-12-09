#include "Taskflow/AccessPatternLayout.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <set>
using namespace orbit::taskflow;
namespace {
using Wide = unsigned __int128;
constexpr uint64_t limit = std::numeric_limits<uint64_t>::max();
struct WalkFacts {
  std::vector<uint64_t> base, steps;
  std::vector<size_t> dimensions;
  uint64_t points = 1;
};
bool reject(std::string &error, const std::string &reason) {
  error = "access-pattern layout: " + reason;
  return false;
}
std::vector<uint64_t> coordinates(uint64_t address,
                                  const std::vector<uint64_t> &shape,
                                  const std::vector<uint64_t> &strides) {
  std::vector<uint64_t> result(shape.size());
  for (size_t d = 0; d < shape.size(); ++d)
    result[d] = address / strides[d] % shape[d];
  return result;
}
// Consecutive physical axes can be combined only when they represent adjacent
// logical mixed-radix digits in their original order. Such a block is exactly
// weight * ((logicalCoordinate / radix) % extent).
struct Block {
  size_t dimension;
  uint64_t radix, extent, weight;
};
std::vector<Block> blocks(const PhysicalLayout &layout,
                          const std::vector<size_t> &axisDimensions,
                          const std::vector<uint64_t> &radices) {
  const auto &order = layout.physicalAxisOrder();
  const auto &shape = layout.physicalShape();
  std::vector<uint64_t> weights(order.size(), 1);
  for (size_t p = order.size(); p > 1; --p)
    weights[p - 2] = weights[p - 1] * shape[p - 1];
  std::vector<Block> result;
  for (size_t p = 0; p < order.size();) {
    size_t end = p;
    uint64_t extent = shape[p];
    while (end + 1 < order.size() && order[end + 1] == order[end] + 1 &&
           axisDimensions[order[end + 1]] == axisDimensions[order[p]])
      extent *= shape[++end];
    result.push_back({axisDimensions[order[p]], radices[order[end]], extent,
                      weights[end]});
    p = end + 1;
  }
  return result;
}
bool symbolic(const PhysicalLayout &layout, const std::vector<Block> &parts,
              const AccessPatternWalk &walk, const WalkFacts &facts,
              AccessPatternMappedWalk &mapped, std::string &error) {
  if (!layout.logicalToPhysical(facts.base, mapped.offset, error))
    return false;
  mapped.strides.assign(walk.sizes.size(), 0);
  for (const auto &block : parts) {
    const uint64_t end = block.radix * block.extent;
    Wide lower = facts.base[block.dimension] % block.radix;
    Wide digit = facts.base[block.dimension] / block.radix % block.extent;
    for (size_t a = 0; a < walk.sizes.size(); ++a) {
      if (walk.sizes[a] == 1 || facts.dimensions[a] != block.dimension ||
          !facts.steps[a])
        continue;
      uint64_t step = facts.steps[a];
      if (step < block.radix) {
        lower += Wide(step) * (walk.sizes[a] - 1);
      } else if (step < end) {
        // The inferred divisibility chain guarantees exact digit steps.
        if (step % block.radix)
          return false;
        uint64_t increment = step / block.radix;
        digit += Wide(increment) * (walk.sizes[a] - 1);
        Wide stride = Wide(mapped.strides[a]) + Wide(increment) * block.weight;
        if (stride > limit)
          return false;
        mapped.strides[a] = uint64_t(stride);
      } else if (step % end) {
        return false;
      }
    }
    // No omitted lower digit may carry into the block, and no changing digit
    // in the block may wrap out. Therefore every physical contribution is
    // affine over the full Cartesian domain, not just its corners.
    if (lower >= block.radix || digit >= block.extent)
      return false;
  }
  mapped.symbolicallyProved = true;
  return true;
}
enum class Proof { Affine, NonAffine, Unknown };
Proof enumerateProof(const PhysicalLayout &layout, const AccessPatternWalk &walk,
                     const WalkFacts &facts,
                     const std::vector<uint64_t> &logicalStrides,
                     const AccessPatternLayoutOptions &options,
                     AccessPatternLayoutResult &result,
                     AccessPatternMappedWalk &mapped, std::string &error) {
  if (facts.points > options.maxProofPoints - result.proofPoints)
    return Proof::Unknown;
  if (!layout.logicalToPhysical(facts.base, mapped.offset, error))
    return Proof::NonAffine;
  mapped.strides.assign(walk.sizes.size(), 0);
  for (size_t a = 0; a < walk.sizes.size(); ++a) {
    if (walk.sizes[a] == 1 || !walk.strides[a])
      continue;
    auto at = facts.base;
    at[facts.dimensions[a]] += facts.steps[a];
    uint64_t next;
    if (!layout.logicalToPhysical(at, next, error) || next < mapped.offset)
      return Proof::NonAffine;
    mapped.strides[a] = next - mapped.offset;
  }
  for (uint64_t point = 0; point < facts.points; ++point) {
    uint64_t remainder = point;
    Wide original = walk.offset, expected = mapped.offset;
    for (size_t a = walk.sizes.size(); a > 0; --a) {
      uint64_t index = remainder % walk.sizes[a - 1];
      remainder /= walk.sizes[a - 1];
      original += Wide(index) * walk.strides[a - 1];
      expected += Wide(index) * mapped.strides[a - 1];
    }
    ++result.proofPoints;
    uint64_t actual;
    if (original > limit || expected > limit ||
        !layout.logicalToPhysical(
            coordinates(uint64_t(original), layout.logicalShape(), logicalStrides),
            actual, error) || actual != uint64_t(expected))
      return Proof::NonAffine;
  }
  return Proof::Affine;
}
// Compose complete inner streams rather than enumerating them. Joining the
// suffix of one repetition to the prefix of the next is legal exactly when
// their physical address difference is one. All arithmetic fits in the already
// checked walk point count, except the address difference, computed in Wide.
void runMetrics(const AccessPatternWalk &walk, AccessPatternMappedWalk &mapped) {
  uint64_t total = 1, runs = 1, prefix = 1, suffix = 1, longest = 1;
  Wide innerLast = 0;
  for (size_t a = walk.sizes.size(); a > 0; --a) {
    uint64_t count = walk.sizes[a - 1];
    if (count == 1)
      continue;
    bool joins = Wide(mapped.strides[a - 1]) == innerLast + 1;
    if (joins) {
      if (runs == 1) {
        prefix = suffix = longest = total * count;
        runs = 1;
      } else {
        longest = std::max(longest, suffix + prefix);
        runs = runs * count - (count - 1);
      }
    } else {
      runs *= count;
    }
    total *= count;
    innerLast += Wide(count - 1) * mapped.strides[a - 1];
  }
  mapped.elements = total;
  mapped.contiguousRuns = runs;
  mapped.longestContiguousRun = longest;
}
} // namespace

bool orbit::taskflow::generateAccessPatternLayouts(
    const std::vector<uint64_t> &shape,
    const std::vector<AccessPatternWalk> &walks,
    const AccessPatternLayoutOptions &options, AccessPatternLayoutResult &out,
    std::string &error) {
  out = {};
  error.clear();
  if (shape.empty() || walks.empty() || !options.maxPermutations ||
      !options.maxCandidates || !options.maxFactoredAxes)
    return reject(error, "nonempty shape/walks and positive domain budgets required");
  std::vector<uint64_t> logicalStrides(shape.size(), 1);
  uint64_t elements = 1;
  for (size_t d = shape.size(); d > 0; --d) {
    if (!shape[d - 1] || elements > limit / shape[d - 1])
      return reject(error, "logical shape is empty or its element count overflows");
    logicalStrides[d - 1] = elements;
    elements *= shape[d - 1];
  }
  std::vector<std::set<uint64_t>> boundaries(shape.size());
  for (size_t d = 0; d < shape.size(); ++d)
    boundaries[d] = {1, shape[d]};
  std::vector<WalkFacts> facts;
  for (const auto &walk : walks) {
    if (walk.sizes.size() != walk.strides.size() || walk.offset >= elements)
      return reject(error, "walk rank mismatch or offset outside logical tensor");
    WalkFacts f;
    f.base = coordinates(walk.offset, shape, logicalStrides);
    f.dimensions.assign(walk.sizes.size(), size_t(-1));
    f.steps.assign(walk.sizes.size(), 0);
    std::vector<Wide> maximum(f.base.begin(), f.base.end());
    for (size_t a = 0; a < walk.sizes.size(); ++a) {
      uint64_t count = walk.sizes[a];
      if (!count || f.points > limit / count)
        return reject(error, "walk is empty or its point count overflows");
      f.points *= count;
      if (count == 1 || !walk.strides[a])
        continue;
      size_t dimension = shape.size();
      uint64_t step = 0;
      for (size_t d = 0; d < shape.size(); ++d)
        if (walk.strides[a] % logicalStrides[d] == 0) {
          uint64_t q = walk.strides[a] / logicalStrides[d];
          if (q > 0 && q < shape[d]) {
            dimension = d;
            step = q;
            break;
          }
        }
      if (dimension == shape.size())
        return reject(error, "varying walk axis is not a step in one logical dimension");
      if (Wide(step) * count > shape[dimension])
        return reject(error, "walk axis radix boundary exceeds logical dimension");
      f.dimensions[a] = dimension;
      f.steps[a] = step;
      maximum[dimension] += Wide(step) * (count - 1);
      boundaries[dimension].insert(step);
      boundaries[dimension].insert(step * count);
    }
    for (size_t d = 0; d < shape.size(); ++d)
      if (maximum[d] >= shape[d])
        return reject(error, "walk crosses a logical dimension boundary or tensor bounds");
    facts.push_back(std::move(f));
  }
  std::vector<size_t> axisDimensions;
  std::vector<uint64_t> radices;
  for (size_t d = 0; d < shape.size(); ++d) {
    std::vector<uint64_t> chain(boundaries[d].begin(), boundaries[d].end());
    for (size_t i = 1; i < chain.size(); ++i)
      if (chain[i] % chain[i - 1])
        return reject(error, "consumer radix boundaries do not form an exact divisibility chain");
    std::vector<uint64_t> factors;
    for (size_t i = chain.size(); i > 1; --i) {
      factors.push_back(chain[i - 1] / chain[i - 2]);
      radices.push_back(chain[i - 2]);
      axisDimensions.push_back(d);
    }
    // Preserve a neutral axis for a size-one logical dimension.
    if (factors.empty()) {
      factors.push_back(1);
      radices.push_back(1);
      axisDimensions.push_back(d);
    }
    out.dimensionFactors.push_back(std::move(factors));
  }
  if (axisDimensions.size() > options.maxFactoredAxes)
    return reject(error, "factored axis count exceeds the declared domain budget");
  std::vector<size_t> order(axisDimensions.size());
  std::iota(order.begin(), order.end(), 0);
  bool truncated = false;
  do {
    if (out.permutationsExamined >= options.maxPermutations ||
        out.candidates.size() >= options.maxCandidates) {
      truncated = true;
      break;
    }
    ++out.permutationsExamined;
    AccessPatternLayoutCandidate candidate;
    candidate.axisOrder = order;
    if (!PhysicalLayout::createFactored(shape, out.dimensionFactors, order,
                                        candidate.layout, error))
      return false;
    auto parts = blocks(candidate.layout, axisDimensions, radices);
    bool supported = true;
    for (size_t w = 0; w < walks.size(); ++w) {
      AccessPatternMappedWalk mapped;
      if (!symbolic(candidate.layout, parts, walks[w], facts[w], mapped, error)) {
        error.clear();
        auto proof = enumerateProof(candidate.layout, walks[w], facts[w],
                                     logicalStrides, options, out, mapped, error);
        error.clear();
        if (proof != Proof::Affine) {
          if (proof == Proof::Unknown)
            ++out.unknownProof;
          else
            ++out.rejectedNonAffine;
          supported = false;
          break;
        }
      }
      runMetrics(walks[w], mapped);
      candidate.walks.push_back(std::move(mapped));
    }
    if (supported)
      out.candidates.push_back(std::move(candidate));
  } while (std::next_permutation(order.begin(), order.end()));
  if (out.candidates.empty() || !out.candidates.front().layout.isRowMajor())
    return reject(error, "internal proof failure on row-major baseline");
  auto runSum = [](const AccessPatternLayoutCandidate &candidate) {
    Wide sum = 0;
    for (const auto &walk : candidate.walks)
      sum += walk.contiguousRuns;
    return sum;
  };
  std::stable_sort(out.candidates.begin() + 1, out.candidates.end(),
                   [&](const auto &a, const auto &b) {
                     auto x = runSum(a), y = runSum(b);
                     return x != y ? x < y : a.axisOrder < b.axisOrder;
                   });
  out.complete = !truncated && !out.unknownProof;
  if (truncated)
    out.diagnostics.push_back("permutation/candidate budget truncated the declared domain");
  if (out.unknownProof)
    out.diagnostics.push_back("complete-walk proof budget exhausted; omitted layouts remain unknown");
  return true;
}
