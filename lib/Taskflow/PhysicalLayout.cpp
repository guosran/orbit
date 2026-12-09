#include "Taskflow/PhysicalLayout.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace orbit::taskflow {
namespace {
bool fail(std::string &error, const char *message) {
  error = message;
  return false;
}
bool multiply(uint64_t a, uint64_t b, uint64_t &result) {
  if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b)
    return false;
  result = a * b;
  return true;
}
void advance(std::vector<uint64_t> &coordinates,
             const std::vector<uint64_t> &offsets,
             const std::vector<uint64_t> &extents) {
  for (size_t d = coordinates.size(); d-- > 0;) {
    // Compare relative coordinates: offset+extent can equal UINT64_MAX,
    // and incrementing a final coordinate must not wrap first.
    if (coordinates[d] - offsets[d] < extents[d] - 1) {
      ++coordinates[d];
      return;
    }
    coordinates[d] = offsets[d];
  }
}
} // namespace

PhysicalLayout::PhysicalLayout(PhysicalLayout &&other) noexcept {
  *this = std::move(other);
}

PhysicalLayout &PhysicalLayout::operator=(PhysicalLayout &&other) noexcept {
  if (this != &other) {
    shape = std::move(other.shape);
    factors = std::move(other.factors);
    expandedShape = std::move(other.expandedShape);
    factoredDimensions = std::move(other.factoredDimensions);
    canonicalShape = std::move(other.canonicalShape);
    axisDivisors = std::move(other.axisDivisors);
    order = std::move(other.order);
    axisDimensions = std::move(other.axisDimensions);
    bitLayout = std::move(other.bitLayout);
    inverseBitLayout = std::move(other.inverseBitLayout);
    elements = std::exchange(other.elements, 0);
  }
  return *this;
}

bool PhysicalLayout::create(const std::vector<uint64_t> &logicalShape,
                            const std::vector<uint64_t> &innerFactors,
                            const std::vector<size_t> &physicalAxisOrder,
                            PhysicalLayout &out, std::string &error) {
  const auto shapeCopy = logicalShape;
  const auto factorCopy = innerFactors;
  const auto orderCopy = physicalAxisOrder;
  out = PhysicalLayout();
  error.clear();
  const size_t rank = shapeCopy.size();
  if (rank == 0 || rank > std::numeric_limits<size_t>::max() / 2)
    return fail(error, "layout requires a nonempty finite rank");
  if (factorCopy.size() != rank || orderCopy.size() != 2 * rank)
    return fail(error, "layout factor or physical-axis rank mismatch");
  std::vector<std::vector<uint64_t>> dimensionFactors;
  for (size_t d = 0; d < rank; ++d) {
    if (!shapeCopy[d] || !factorCopy[d])
      return fail(error, "layout dimensions and inner factors must be positive");
    if (shapeCopy[d] % factorCopy[d])
      return fail(error, "inner factor must divide its logical dimension exactly");
    dimensionFactors.push_back({shapeCopy[d] / factorCopy[d], factorCopy[d]});
  }
  if (!createFactored(shapeCopy, dimensionFactors, orderCopy, out, error))
    return false;
  out.factors = factorCopy;
  return true;
}

bool PhysicalLayout::createFactored(
    const std::vector<uint64_t> &logicalShape,
    const std::vector<std::vector<uint64_t>> &dimensionFactors,
    const std::vector<size_t> &physicalAxisOrder, PhysicalLayout &out,
    std::string &error) {
  // Copy inputs before clearing out: callers may pass out's getters.
  PhysicalLayout candidate;
  candidate.shape = logicalShape;
  candidate.factoredDimensions = dimensionFactors;
  candidate.order = physicalAxisOrder;
  out = PhysicalLayout();
  error.clear();
  const size_t rank = candidate.shape.size();
  if (!rank || candidate.factoredDimensions.size() != rank)
    return fail(error, "factored layout requires matching nonempty logical rank");
  candidate.elements = 1;
  for (size_t d = 0; d < rank; ++d) {
    const auto &factors = candidate.factoredDimensions[d];
    if (!candidate.shape[d] || factors.empty())
      return fail(error, "dimensions and their factor lists must be nonempty");
    uint64_t product = 1;
    for (uint64_t factor : factors) {
      if (!factor || !multiply(product, factor, product))
        return fail(error, "dimension factor is zero or its product overflows");
    }
    if (product != candidate.shape[d])
      return fail(error, "dimension factors must multiply to the logical extent");
    if (!multiply(candidate.elements, candidate.shape[d], candidate.elements))
      return fail(error, "layout element count overflows uint64_t");
    uint64_t divisor = candidate.shape[d];
    for (uint64_t factor : factors) {
      divisor /= factor;
      candidate.canonicalShape.push_back(factor);
      candidate.axisDivisors.push_back(divisor);
      candidate.axisDimensions.push_back(d);
    }
  }
  const size_t axes = candidate.canonicalShape.size();
  if (candidate.order.size() != axes)
    return fail(error, "physical-axis rank differs from the factor count");
  std::vector<bool> seen(axes, false);
  for (size_t axis : candidate.order) {
    if (axis >= axes || seen[axis])
      return fail(error, "physical-axis order must be a complete permutation");
    seen[axis] = true;
    candidate.expandedShape.push_back(candidate.canonicalShape[axis]);
  }
  out = std::move(candidate);
  return true;
}

bool PhysicalLayout::rowMajor(const std::vector<uint64_t> &logicalShape,
                              PhysicalLayout &out, std::string &error) {
  const size_t rank = logicalShape.size();
  if (rank > std::numeric_limits<size_t>::max() / 2) {
    out = PhysicalLayout();
    return fail(error, "layout rank overflows physical-axis count");
  }
  std::vector<size_t> order(2 * rank);
  for (size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  return create(logicalShape, std::vector<uint64_t>(rank, 1), order, out, error);
}

bool PhysicalLayout::fromLinearLayout(const LinearLayout &layout,
                                      PhysicalLayout &out, std::string &error) {
  PhysicalLayout candidate;
  candidate.bitLayout = layout;
  out = PhysicalLayout();
  error.clear();
  if (!candidate.bitLayout.isBijective())
    return fail(error, "dense physical layout requires a bijective linear map");
  if (!candidate.bitLayout.inverse(candidate.inverseBitLayout, error))
    return false;
  candidate.shape = candidate.bitLayout.outputShape();
  candidate.expandedShape = candidate.bitLayout.inputShape();
  candidate.elements = uint64_t(1) << candidate.bitLayout.inputBits();
  out = std::move(candidate);
  return true;
}

bool PhysicalLayout::isRowMajor() const {
  if (!valid())
    return false;
  if (isLinearLayout()) {
    for (size_t bit = 0; bit < bitLayout.inputBits(); ++bit)
      if (bitLayout.bases()[bit] != (uint64_t(1) << bit))
        return false;
    return true;
  }
  // Split axes in canonical order reproduce logical row-major. Unit axes can
  // occur anywhere without changing the map.
  size_t previous = 0;
  bool first = true;
  for (size_t i = 0; i < order.size(); ++i) {
    if (expandedShape[i] == 1)
      continue;
    if (!first && order[i] < previous)
      return false;
    previous = order[i];
    first = false;
  }
  return true;
}

bool PhysicalLayout::logicalToPhysical(
    const std::vector<uint64_t> &logicalCoordinates, uint64_t &physicalOffset,
    std::string &error) const {
  physicalOffset = 0;
  error.clear();
  if (!valid())
    return fail(error, "invalid physical layout");
  if (logicalCoordinates.size() != shape.size())
    return fail(error, "logical-coordinate rank mismatch");
  for (size_t d = 0; d < shape.size(); ++d)
    if (logicalCoordinates[d] >= shape[d])
      return fail(error, "logical coordinate is out of bounds");
  if (isLinearLayout()) {
    uint64_t logical = 0;
    for (size_t d = 0; d < shape.size(); ++d)
      logical = logical * shape[d] + logicalCoordinates[d];
    return inverseBitLayout.applyFlat(logical, physicalOffset, error);
  }
  for (size_t i = 0; i < order.size(); ++i) {
    const size_t axis = order[i], d = axisDimensions[axis];
    const uint64_t coordinate =
        (logicalCoordinates[d] / axisDivisors[axis]) % canonicalShape[axis];
    // Validation proves every prefix fits within the checked element count.
    physicalOffset = physicalOffset * expandedShape[i] + coordinate;
  }
  return true;
}

bool PhysicalLayout::physicalToLogical(
    uint64_t physicalOffset, std::vector<uint64_t> &logicalCoordinates,
    std::string &error) const {
  logicalCoordinates.clear();
  error.clear();
  if (!valid())
    return fail(error, "invalid physical layout");
  if (physicalOffset >= elements)
    return fail(error, "physical offset is out of bounds");
  if (isLinearLayout()) {
    uint64_t logical = 0;
    if (!bitLayout.applyFlat(physicalOffset, logical, error))
      return false;
    logicalCoordinates.assign(shape.size(), 0);
    for (size_t d = shape.size(); d-- > 0;) {
      logicalCoordinates[d] = logical % shape[d];
      logical /= shape[d];
    }
    return true;
  }
  logicalCoordinates.assign(shape.size(), 0);
  for (size_t i = order.size(); i-- > 0;) {
    const size_t axis = order[i], d = axisDimensions[axis];
    const uint64_t coordinate = physicalOffset % expandedShape[i];
    physicalOffset /= expandedShape[i];
    logicalCoordinates[d] += coordinate * axisDivisors[axis];
  }
  return true;
}

bool transformPhysicalLayoutBytes(
    const PhysicalLayout &sourceLayout, const PhysicalLayout &destinationLayout,
    size_t elementBytes, const void *source, size_t sourceCapacity,
    void *destination, size_t destinationCapacity, std::string &error) {
  error.clear();
  if (!sourceLayout.valid() || !destinationLayout.valid())
    return fail(error, "byte transform requires valid layouts");
  if (sourceLayout.logicalShape() != destinationLayout.logicalShape())
    return fail(error, "byte transform requires identical logical shapes");
  if (!elementBytes || sourceLayout.elementCount() >
                           std::numeric_limits<size_t>::max() / elementBytes)
    return fail(error, "element size is zero or tensor byte count overflows size_t");
  const size_t bytes = static_cast<size_t>(sourceLayout.elementCount()) * elementBytes;
  if (sourceCapacity < bytes || destinationCapacity < bytes)
    return fail(error, "source or destination byte capacity is insufficient");
  if (!source || !destination)
    return fail(error, "source and destination pointers must be nonnull");
  if (!sourceLayout.isLinearLayout() && !destinationLayout.isLinearLayout() &&
      sourceLayout.physicalAxisOrder() == destinationLayout.physicalAxisOrder() &&
      sourceLayout.dimensionFactors() == destinationLayout.dimensionFactors()) {
    std::memmove(destination, source, bytes);
    return true;
  }
#if defined(__cpp_exceptions)
  try {
#endif
    // Stage the complete destination before writing: arbitrary partial aliasing
    // cannot overwrite an unread source element, and allocation failure is atomic.
    std::vector<unsigned char> staged(bytes);
    const auto *input = static_cast<const unsigned char *>(source);
    std::vector<uint64_t> coordinates;
    for (uint64_t offset = 0; offset < sourceLayout.elementCount(); ++offset) {
      uint64_t target = 0;
      if (!sourceLayout.physicalToLogical(offset, coordinates, error) ||
          !destinationLayout.logicalToPhysical(coordinates, target, error))
        return false;
      std::memcpy(staged.data() + static_cast<size_t>(target) * elementBytes,
                  input + static_cast<size_t>(offset) * elementBytes, elementBytes);
    }
    std::memcpy(destination, staged.data(), bytes);
#if defined(__cpp_exceptions)
  } catch (const std::bad_alloc &) {
    return fail(error, "unable to allocate temporary byte-transform storage");
  } catch (const std::length_error &) {
    return fail(error, "temporary byte-transform storage exceeds vector capacity");
  }
#endif
  return true;
}

bool packPhysicalLayoutBytes(const PhysicalLayout &destinationLayout,
                             size_t elementBytes, const void *rowMajorSource,
                             size_t sourceCapacity, void *destination,
                             size_t destinationCapacity, std::string &error) {
  PhysicalLayout rowMajor;
  if (!PhysicalLayout::rowMajor(destinationLayout.logicalShape(), rowMajor, error))
    return false;
  return transformPhysicalLayoutBytes(rowMajor, destinationLayout, elementBytes,
                                      rowMajorSource, sourceCapacity, destination,
                                      destinationCapacity, error);
}

bool unpackPhysicalLayoutBytes(const PhysicalLayout &sourceLayout,
                               size_t elementBytes, const void *source,
                               size_t sourceCapacity, void *rowMajorDestination,
                               size_t destinationCapacity, std::string &error) {
  PhysicalLayout rowMajor;
  if (!PhysicalLayout::rowMajor(sourceLayout.logicalShape(), rowMajor, error))
    return false;
  return transformPhysicalLayoutBytes(sourceLayout, rowMajor, elementBytes,
                                      source, sourceCapacity, rowMajorDestination,
                                      destinationCapacity, error);
}

bool analyzePhysicalLayoutRuns(const PhysicalLayout &layout,
                               const std::vector<uint64_t> &offsets,
                               const std::vector<uint64_t> &extents,
                               uint64_t enumerationBudget,
                               PhysicalRunAnalysis &out, std::string &error) {
  out = PhysicalRunAnalysis();
  error.clear();
  if (!layout.valid())
    return fail(error, "run analysis requires a valid layout");
  if (offsets.size() != layout.logicalShape().size() ||
      extents.size() != offsets.size())
    return fail(error, "run-analysis region rank mismatch");
  uint64_t count = 1;
  for (size_t d = 0; d < offsets.size(); ++d) {
    if (offsets[d] > layout.logicalShape()[d] ||
        extents[d] > layout.logicalShape()[d] - offsets[d])
      return fail(error, "run-analysis region is out of bounds");
    // Every region dimension is bounded by its logical dimension; the complete
    // layout count was checked, so every prefix product also fits.
    count *= extents[d];
  }
  PhysicalRunAnalysis result;
  result.totalElements = count;
  const uint64_t visited = std::min(count, enumerationBudget);
  result.status = visited == count ? PhysicalRunAnalysisStatus::Complete
                                  : PhysicalRunAnalysisStatus::BudgetExhausted;
  std::vector<uint64_t> coordinates = offsets;
  for (uint64_t ordinal = 0; ordinal < visited; ++ordinal) {
    uint64_t physical = 0;
    if (!layout.logicalToPhysical(coordinates, physical, error))
      return false;
    if (!result.runs.empty() &&
        result.runs.back().physicalBegin + result.runs.back().elements == physical)
      ++result.runs.back().elements;
    else
      result.runs.push_back({ordinal, physical, 1});
    advance(coordinates, offsets, extents);
  }
  result.elementsVisited = visited;
  out = std::move(result);
  return true;
}

} // namespace orbit::taskflow
