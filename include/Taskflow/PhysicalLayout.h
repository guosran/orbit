#ifndef ORBIT_TASKFLOW_PHYSICAL_LAYOUT_H
#define ORBIT_TASKFLOW_PHYSICAL_LAYOUT_H

#include "Taskflow/LinearLayout.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace orbit::taskflow {

// Dense, bijective integer factorizations or F2-linear layouts. No padding,
// masks, strides, replication or backend lowering is implied. In create(), a
// logical dimension d splits into
// canonical axes 2*d (outer) and 2*d+1 (inner). physicalAxisOrder lists those
// canonical axes from slowest to fastest. Even size-one axes must occur once.
// createFactored generalizes this to any exact factorization per dimension; its
// canonical axis IDs concatenate each dimension's factors in logical order.
class PhysicalLayout {
public:
  // The default value is invalid; factories leave out invalid on failure.
  PhysicalLayout() = default;
  PhysicalLayout(const PhysicalLayout &) = default;
  PhysicalLayout &operator=(const PhysicalLayout &) = default;
  PhysicalLayout(PhysicalLayout &&other) noexcept;
  PhysicalLayout &operator=(PhysicalLayout &&other) noexcept;
  static bool create(const std::vector<uint64_t> &logicalShape,
                     const std::vector<uint64_t> &innerFactors,
                     const std::vector<size_t> &physicalAxisOrder,
                     PhysicalLayout &out, std::string &error);
  static bool createFactored(
      const std::vector<uint64_t> &logicalShape,
      const std::vector<std::vector<uint64_t>> &dimensionFactors,
      const std::vector<size_t> &physicalAxisOrder, PhysicalLayout &out,
      std::string &error);
  static bool rowMajor(const std::vector<uint64_t> &logicalShape,
                       PhysicalLayout &out, std::string &error);
  // Input coordinates describe physical storage, output coordinates describe
  // logical tensor indices. Only bijections are valid dense physical layouts.
  static bool fromLinearLayout(const LinearLayout &layout, PhysicalLayout &out,
                               std::string &error);

  bool valid() const { return elements != 0; }
  uint64_t elementCount() const { return elements; }
  const std::vector<uint64_t> &logicalShape() const { return shape; }
  // Populated only by create()/rowMajor(); integer-layout users can also use
  // dimensionFactors(). Factor/axis-order getters are empty for linear layouts;
  // inspect linearLayout() for their map instead.
  const std::vector<uint64_t> &innerFactors() const { return factors; }
  const std::vector<std::vector<uint64_t>> &dimensionFactors() const {
    return factoredDimensions;
  }
  const std::vector<std::vector<uint64_t>> &axisFactors() const {
    return factoredDimensions;
  }
  const std::vector<size_t> &physicalAxisOrder() const { return order; }
  const std::vector<uint64_t> &physicalShape() const { return expandedShape; }
  bool isLinearLayout() const { return valid() && bitLayout.valid(); }
  const LinearLayout *linearLayout() const {
    return isLinearLayout() ? &bitLayout : nullptr;
  }
  // True iff logical row-major iteration has physical offsets 0, 1, ... .
  bool isRowMajor() const;

  // Offsets count elements, not bytes. Failure clears the output.
  bool logicalToPhysical(const std::vector<uint64_t> &logicalCoordinates,
                         uint64_t &physicalOffset, std::string &error) const;
  bool physicalToLogical(uint64_t physicalOffset,
                         std::vector<uint64_t> &logicalCoordinates,
                         std::string &error) const;

private:
  std::vector<uint64_t> shape, factors, expandedShape;
  std::vector<std::vector<uint64_t>> factoredDimensions;
  std::vector<uint64_t> canonicalShape, axisDivisors;
  std::vector<size_t> order, axisDimensions;
  LinearLayout bitLayout, inverseBitLayout;
  uint64_t elements = 0;
};

// Copies complete element bit patterns between layouts of the same logical
// shape. Capacity arguments are bytes; too-small buffers and byte-count overflow
// are rejected before writes. Partial/full aliasing is safe. On reported failure
// destination bytes are unchanged. These are host transforms, not DMA contracts.
bool transformPhysicalLayoutBytes(
    const PhysicalLayout &sourceLayout, const PhysicalLayout &destinationLayout,
    size_t elementBytes, const void *source, size_t sourceCapacity,
    void *destination, size_t destinationCapacity, std::string &error);
bool packPhysicalLayoutBytes(const PhysicalLayout &destinationLayout,
                             size_t elementBytes, const void *rowMajorSource,
                             size_t sourceCapacity, void *destination,
                             size_t destinationCapacity, std::string &error);
bool unpackPhysicalLayoutBytes(const PhysicalLayout &sourceLayout,
                               size_t elementBytes, const void *source,
                               size_t sourceCapacity, void *rowMajorDestination,
                               size_t destinationCapacity, std::string &error);

struct PhysicalContiguousRun {
  // Ordinal within lexicographic logical-region iteration (last dimension fast).
  uint64_t logicalBegin = 0;
  uint64_t physicalBegin = 0;
  uint64_t elements = 0;
};
enum class PhysicalRunAnalysisStatus { Complete, BudgetExhausted };
struct PhysicalRunAnalysis {
  PhysicalRunAnalysisStatus status = PhysicalRunAnalysisStatus::Complete;
  uint64_t totalElements = 0;
  uint64_t elementsVisited = 0;
  // On BudgetExhausted these describe only the visited prefix; the final run
  // may continue in the unvisited suffix. No infeasibility claim is made.
  std::vector<PhysicalContiguousRun> runs;
};

// Enumerates at most enumerationBudget logical points of a rectangular region.
// A run means consecutive increasing physical addresses in logical iteration
// order, not a sorted/coalesced descriptor estimate. Empty regions are valid.
// true includes BudgetExhausted; false means malformed input (out is cleared).
bool analyzePhysicalLayoutRuns(const PhysicalLayout &layout,
                               const std::vector<uint64_t> &offsets,
                               const std::vector<uint64_t> &extents,
                               uint64_t enumerationBudget,
                               PhysicalRunAnalysis &out, std::string &error);

} // namespace orbit::taskflow
#endif
