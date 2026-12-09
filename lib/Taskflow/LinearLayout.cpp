#include "Taskflow/LinearLayout.h"

#include <utility>

namespace orbit::taskflow {
namespace {
bool fail(std::string &error, const char *message) {
  error = message;
  return false;
}
bool shapeBits(const std::vector<uint64_t> &shape, size_t &bits) {
  bits = 0;
  if (shape.empty())
    return false;
  for (uint64_t extent : shape) {
    if (!extent || (extent & (extent - 1)))
      return false;
    for (; extent > 1; extent >>= 1)
      if (++bits > 63)
        return false;
  }
  return true;
}
bool flatten(const std::vector<uint64_t> &coordinates,
             const std::vector<uint64_t> &shape, uint64_t &flat,
             std::string &error) {
  flat = 0;
  if (coordinates.size() != shape.size())
    return fail(error, "linear-layout coordinate rank mismatch");
  for (size_t d = 0; d < shape.size(); ++d) {
    if (coordinates[d] >= shape[d])
      return fail(error, "linear-layout coordinate is out of bounds");
    flat = flat * shape[d] + coordinates[d];
  }
  return true;
}
std::vector<uint64_t> unflatten(uint64_t flat,
                                const std::vector<uint64_t> &shape) {
  std::vector<uint64_t> coordinates(shape.size());
  for (size_t d = shape.size(); d-- > 0;) {
    coordinates[d] = flat % shape[d];
    flat /= shape[d];
  }
  return coordinates;
}
} // namespace

LinearLayout::LinearLayout(LinearLayout &&other) noexcept {
  *this = std::move(other);
}

LinearLayout &LinearLayout::operator=(LinearLayout &&other) noexcept {
  if (this != &other) {
    inputs = std::move(other.inputs);
    outputs = std::move(other.outputs);
    columns = std::move(other.columns);
    pivots = std::move(other.pivots);
    witnesses = std::move(other.witnesses);
    kernel = std::move(other.kernel);
    inBits = std::exchange(other.inBits, 0);
    outBits = std::exchange(other.outBits, 0);
    matrixRank = std::exchange(other.matrixRank, 0);
    initialized = std::exchange(other.initialized, false);
  }
  return *this;
}

bool LinearLayout::create(const std::vector<uint64_t> &inputShape,
                          const std::vector<uint64_t> &outputShape,
                          const std::vector<uint64_t> &bases, LinearLayout &out,
                          std::string &error) {
  LinearLayout candidate;
  candidate.inputs = inputShape;
  candidate.outputs = outputShape;
  candidate.columns = bases;
  out = LinearLayout();
  error.clear();
  if (!shapeBits(candidate.inputs, candidate.inBits) ||
      !shapeBits(candidate.outputs, candidate.outBits))
    return fail(error, "linear-layout shapes require powers of two and at most 63 bits");
  if (candidate.columns.size() != candidate.inBits)
    return fail(error, "linear-layout basis count differs from input bit count");
  candidate.pivots.assign(candidate.outBits, 0);
  candidate.witnesses.assign(candidate.outBits, 0);
  for (size_t i = 0; i < candidate.inBits; ++i) {
    uint64_t value = candidate.columns[i], witness = uint64_t(1) << i;
    if (value >= (uint64_t(1) << candidate.outBits))
      return fail(error, "linear-layout basis contains an out-of-bounds output bit");
    for (size_t bit = candidate.outBits; bit-- > 0;) {
      if (!(value & (uint64_t(1) << bit)))
        continue;
      if (candidate.pivots[bit]) {
        value ^= candidate.pivots[bit];
        witness ^= candidate.witnesses[bit];
      } else {
        candidate.pivots[bit] = value;
        candidate.witnesses[bit] = witness;
        ++candidate.matrixRank;
        break;
      }
    }
    if (!value)
      candidate.kernel.push_back(witness);
  }
  candidate.initialized = true;
  out = std::move(candidate);
  return true;
}

bool LinearLayout::applyFlat(uint64_t input, uint64_t &output,
                             std::string &error) const {
  output = 0;
  error.clear();
  if (!valid())
    return fail(error, "invalid linear layout");
  if (input >= (uint64_t(1) << inBits))
    return fail(error, "linear-layout input is out of bounds");
  for (size_t bit = 0; bit < inBits; ++bit)
    if (input & (uint64_t(1) << bit))
      output ^= columns[bit];
  return true;
}

bool LinearLayout::apply(const std::vector<uint64_t> &input,
                         std::vector<uint64_t> &output,
                         std::string &error) const {
  const auto coordinates = input; // Input may alias output.
  output.clear();
  error.clear();
  if (!valid())
    return fail(error, "invalid linear layout");
  uint64_t flat = 0, mapped = 0;
  if (!flatten(coordinates, inputs, flat, error) ||
      !applyFlat(flat, mapped, error))
    return false;
  output = unflatten(mapped, outputs);
  return true;
}

bool LinearLayout::solveFlat(uint64_t output, uint64_t &representative,
                             std::vector<uint64_t> &kernelBasis,
                             std::string &error) const {
  representative = 0;
  kernelBasis.clear();
  error.clear();
  if (!valid())
    return fail(error, "invalid linear layout");
  if (output >= (uint64_t(1) << outBits))
    return fail(error, "linear-layout output is out of bounds");
  uint64_t solution = 0;
  for (size_t bit = outBits; bit-- > 0;) {
    if (!(output & (uint64_t(1) << bit)))
      continue;
    if (!pivots[bit])
      return fail(error, "linear-layout output has no preimage");
    output ^= pivots[bit];
    solution ^= witnesses[bit];
  }
  representative = solution;
  kernelBasis = kernel;
  return true;
}

bool LinearLayout::solve(const std::vector<uint64_t> &output,
                         std::vector<uint64_t> &representative,
                         std::vector<uint64_t> &kernelBasis,
                         std::string &error) const {
  const auto coordinates = output;
  representative.clear();
  kernelBasis.clear();
  error.clear();
  if (!valid())
    return fail(error, "invalid linear layout");
  uint64_t flat = 0, solved = 0;
  if (!flatten(coordinates, outputs, flat, error) ||
      !solveFlat(flat, solved, kernelBasis, error))
    return false;
  representative = unflatten(solved, inputs);
  return true;
}

bool LinearLayout::compose(const LinearLayout &after, LinearLayout &out,
                           std::string &error) const {
  // Compute before assigning: out may alias either input map.
  const auto inputShape = inputs;
  const auto outputShape = after.outputs;
  std::vector<uint64_t> composed;
  error.clear();
  if (!valid() || !after.valid() || outputs != after.inputs) {
    out = LinearLayout();
    return fail(error, "linear-layout composition requires valid matching intermediate shapes");
  }
  for (uint64_t column : columns) {
    uint64_t mapped = 0;
    if (!after.applyFlat(column, mapped, error)) {
      out = LinearLayout();
      return false;
    }
    composed.push_back(mapped);
  }
  return create(inputShape, outputShape, composed, out, error);
}

bool LinearLayout::inverse(LinearLayout &out, std::string &error) const {
  const auto inputShape = outputs, outputShape = inputs;
  std::vector<uint64_t> inverseColumns, ignoredKernel;
  error.clear();
  if (!isBijective()) {
    out = LinearLayout();
    return fail(error, "linear-layout inverse requires a bijection");
  }
  for (size_t bit = 0; bit < outBits; ++bit) {
    uint64_t column = 0;
    if (!solveFlat(uint64_t(1) << bit, column, ignoredKernel, error)) {
      out = LinearLayout();
      return false;
    }
    inverseColumns.push_back(column);
  }
  return create(inputShape, outputShape, inverseColumns, out, error);
}

} // namespace orbit::taskflow
