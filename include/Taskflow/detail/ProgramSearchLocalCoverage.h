#ifndef ORBIT_TASKFLOW_DETAIL_PROGRAMSEARCHLOCALCOVERAGE_H
#define ORBIT_TASKFLOW_DETAIL_PROGRAMSEARCHLOCALCOVERAGE_H

#include <cstdint>
#include <limits>
#include <optional>

namespace orbit::taskflow::detail {
// Shared checked arithmetic for the optional proposal objective, not a cost
// model or public search option. Kept small so boundary tests need no large model.
inline constexpr uint64_t localCoverageMagnitudeLimit =
    static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
struct LocalCoverageWeights {
  uint64_t exposure, hamming;
};
inline std::optional<LocalCoverageWeights>
pricedLocalWeights(uint64_t dimensions, uint64_t pricedRows, uint64_t rankBound) {
  using Wide = unsigned __int128;
  if (rankBound > localCoverageMagnitudeLimit) return std::nullopt;
  const Wide exposureBound = Wide(dimensions) * pricedRows;
  if (exposureBound > localCoverageMagnitudeLimit) return std::nullopt;
  const Wide exposureWeight = Wide(rankBound) + 1;
  // Checked operands above are <= INT64_MAX/4; this product fits Wide.
  const Wide hammingWeight = (exposureBound + 1) * exposureWeight;
  if (hammingWeight > localCoverageMagnitudeLimit) return std::nullopt;
  return LocalCoverageWeights{static_cast<uint64_t>(exposureWeight),
                              static_cast<uint64_t>(hammingWeight)};
}
inline std::optional<int64_t>
pricedLocalCoefficient(bool distant, uint64_t exposure, uint64_t rank,
                       LocalCoverageWeights weights, uint64_t &magnitude) {
  using Wide = unsigned __int128;
  if (exposure > localCoverageMagnitudeLimit || rank > localCoverageMagnitudeLimit ||
      weights.exposure > localCoverageMagnitudeLimit ||
      weights.hamming > localCoverageMagnitudeLimit ||
      magnitude > localCoverageMagnitudeLimit) return std::nullopt;
  const Wide coefficient = Wide(distant) * weights.hamming +
                           Wide(exposure) * weights.exposure + rank;
  if (coefficient > localCoverageMagnitudeLimit ||
      Wide(magnitude) + coefficient > localCoverageMagnitudeLimit)
    return std::nullopt;
  magnitude += static_cast<uint64_t>(coefficient);
  return static_cast<int64_t>(coefficient);
}
} // namespace orbit::taskflow::detail
#endif
