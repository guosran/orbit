#ifndef ORBIT_TASKFLOW_LINEAR_LAYOUT_H
#define ORBIT_TASKFLOW_LINEAR_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace orbit::taskflow {

// A finite F2-linear map from physical coordinates to logical coordinates.
// Shapes are nonempty lists of powers of two, with at most 63 bits per side.
// Coordinates flatten in row-major order (last dimension occupies low bits).
// bases()[i] is the packed output of input 1<<i; apply uses XOR, not addition.
// Replication and missing outputs are permitted here. Dense byte-storage users
// must separately require bijectivity (as PhysicalLayout does).
class LinearLayout {
public:
  LinearLayout() = default;
  LinearLayout(const LinearLayout &) = default;
  LinearLayout &operator=(const LinearLayout &) = default;
  LinearLayout(LinearLayout &&other) noexcept;
  LinearLayout &operator=(LinearLayout &&other) noexcept;
  static bool create(const std::vector<uint64_t> &inputShape,
                     const std::vector<uint64_t> &outputShape,
                     const std::vector<uint64_t> &bases, LinearLayout &out,
                     std::string &error);
  bool valid() const { return initialized; }
  const std::vector<uint64_t> &inputShape() const { return inputs; }
  const std::vector<uint64_t> &outputShape() const { return outputs; }
  const std::vector<uint64_t> &bases() const { return columns; }
  size_t inputBits() const { return inBits; }
  size_t outputBits() const { return outBits; }
  size_t rank() const { return matrixRank; }
  bool isInjective() const { return valid() && rank() == inputBits(); }
  bool isSurjective() const { return valid() && rank() == outputBits(); }
  bool isBijective() const { return isInjective() && isSurjective(); }
  bool applyFlat(uint64_t input, uint64_t &output, std::string &error) const;
  bool apply(const std::vector<uint64_t> &input,
             std::vector<uint64_t> &output, std::string &error) const;

  // A solution is representative XOR any subset of kernelBasis. Kernel vectors
  // are packed input coordinates, and are independent; no alternatives are
  // silently discarded. An output outside the image fails and clears outputs.
  bool solveFlat(uint64_t output, uint64_t &representative,
                 std::vector<uint64_t> &kernelBasis, std::string &error) const;
  bool solve(const std::vector<uint64_t> &output,
             std::vector<uint64_t> &representative,
             std::vector<uint64_t> &kernelBasis, std::string &error) const;
  // out(input) = after(this(input)); intermediate shapes must match exactly.
  bool compose(const LinearLayout &after, LinearLayout &out,
               std::string &error) const;
  // Defined only for bijective maps; replication never acquires a fake inverse.
  bool inverse(LinearLayout &out, std::string &error) const;

private:
  std::vector<uint64_t> inputs, outputs, columns;
  // Column elimination caches an image basis and its input witnesses. The
  // pivot index is an output bit; dependent columns produce kernel witnesses.
  std::vector<uint64_t> pivots, witnesses, kernel;
  size_t inBits = 0, outBits = 0, matrixRank = 0;
  bool initialized = false;
};

} // namespace orbit::taskflow
#endif
