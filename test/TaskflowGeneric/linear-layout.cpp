#include "Taskflow/LinearLayout.h"

#include <algorithm>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace orbit::taskflow;
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::cerr << "line " << __LINE__ << ": " << #condition << " (" << error    \
                << ")\n";                                                      \
      return 1;                                                                \
    }                                                                          \
  } while (false)

int main() {
  std::string error;
  LinearLayout swizzle;
  CHECK(LinearLayout::create({4, 4}, {4, 4}, {1, 2, 5, 10}, swizzle, error));
  CHECK(swizzle.valid() && swizzle.rank() == 4 && swizzle.isBijective());
  for (uint64_t row = 0; row < 4; ++row)
    for (uint64_t column = 0; column < 4; ++column) {
      std::vector<uint64_t> mapped;
      CHECK(swizzle.apply({row, column}, mapped, error));
      CHECK(mapped == std::vector<uint64_t>({row, column ^ row}));
      std::vector<uint64_t> kernel, restored;
      CHECK(swizzle.solve(mapped, restored, kernel, error));
      CHECK(restored == std::vector<uint64_t>({row, column}) && kernel.empty());
    }

  // All 512 3-bit->3-bit matrices, plus rectangular matrices. Brute-force image
  // and preimage sets independently check rank, missing outputs, replication,
  // and that the solver's kernel describes every solution exactly once.
  size_t mapsChecked = 0;
  for (size_t inputBits = 0; inputBits <= 3; ++inputBits)
    for (size_t outputBits = 0; outputBits <= 3; ++outputBits) {
      const uint64_t inputCount = uint64_t(1) << inputBits;
      const uint64_t outputCount = uint64_t(1) << outputBits;
      const uint64_t matrices = uint64_t(1) << (inputBits * outputBits);
      for (uint64_t matrix = 0; matrix < matrices; ++matrix) {
        std::vector<uint64_t> bases;
        for (size_t bit = 0; bit < inputBits; ++bit)
          bases.push_back((matrix >> (bit * outputBits)) & (outputCount - 1));
        LinearLayout layout;
        CHECK(LinearLayout::create({inputCount}, {outputCount}, bases, layout, error));
        std::vector<std::set<uint64_t>> preimages(outputCount);
        for (uint64_t input = 0; input < inputCount; ++input) {
          uint64_t expected = 0, actual = 99;
          for (size_t bit = 0; bit < inputBits; ++bit)
            if ((input >> bit) & 1)
              for (size_t outputBit = 0; outputBit < outputBits; ++outputBit)
                if ((matrix >> (bit * outputBits + outputBit)) & 1)
                  expected ^= uint64_t(1) << outputBit;
          CHECK(layout.applyFlat(input, actual, error) && actual == expected);
          preimages[expected].insert(input);
        }
        size_t imageSize = 0;
        for (uint64_t output = 0; output < outputCount; ++output) {
          uint64_t representative = 99;
          std::vector<uint64_t> kernel{99};
          const bool solved = layout.solveFlat(output, representative, kernel, error);
          CHECK(solved == !preimages[output].empty());
          if (!solved) {
            CHECK(representative == 0 && kernel.empty() && !error.empty());
            continue;
          }
          ++imageSize;
          CHECK(kernel.size() == inputBits - layout.rank());
          std::set<uint64_t> described;
          for (uint64_t subset = 0; subset < (uint64_t(1) << kernel.size()); ++subset) {
            uint64_t input = representative;
            for (size_t bit = 0; bit < kernel.size(); ++bit)
              if ((subset >> bit) & 1)
                input ^= kernel[bit];
            CHECK(described.insert(input).second);
          }
          CHECK(described == preimages[output]);
        }
        CHECK(imageSize == (uint64_t(1) << layout.rank()));
        CHECK(layout.isSurjective() == (imageSize == outputCount));
        CHECK(layout.isInjective() == (imageSize == inputCount));
        LinearLayout inverse;
        CHECK(layout.inverse(inverse, error) == layout.isBijective());
        if (layout.isBijective())
          for (uint64_t input = 0; input < inputCount; ++input) {
            uint64_t output = 0, restored = 99;
            CHECK(layout.applyFlat(input, output, error));
            CHECK(inverse.applyFlat(output, restored, error) && restored == input);
          }
        ++mapsChecked;
      }
    }

  LinearLayout rotate, shear, composed;
  CHECK(LinearLayout::create({8}, {8}, {2, 4, 1}, rotate, error));
  CHECK(LinearLayout::create({8}, {8}, {1, 3, 4}, shear, error));
  CHECK(rotate.compose(shear, composed, error));
  for (uint64_t input = 0; input < 8; ++input) {
    uint64_t intermediate = 0, expected = 0, actual = 0;
    CHECK(rotate.applyFlat(input, intermediate, error));
    CHECK(shear.applyFlat(intermediate, expected, error));
    CHECK(composed.applyFlat(input, actual, error) && actual == expected);
  }
  CHECK(rotate.compose(shear, rotate, error)); // out aliases this
  CHECK(rotate.bases() == composed.bases());
  CHECK(shear.inverse(shear, error)); // out aliases this
  CHECK(LinearLayout::create({2, 4}, {8}, {1, 2, 4}, composed, error));
  CHECK(!shear.compose(composed, composed, error) && !composed.valid());

  LinearLayout replicated;
  CHECK(LinearLayout::create({4, 2}, {4}, {0, 1, 2}, replicated, error));
  CHECK(replicated.isSurjective() && !replicated.isInjective());
  std::vector<uint64_t> coordinates{3}, kernel;
  CHECK(replicated.solve(coordinates, coordinates, kernel, error));
  CHECK(coordinates == std::vector<uint64_t>({3, 0}) && kernel == std::vector<uint64_t>({1}));
  CHECK(replicated.apply(coordinates, coordinates, error));
  CHECK(coordinates == std::vector<uint64_t>({3}));

  LinearLayout large;
  std::vector<uint64_t> identityBases;
  for (size_t bit = 0; bit < 63; ++bit)
    identityBases.push_back(uint64_t(1) << bit);
  const uint64_t limit = uint64_t(1) << 63;
  CHECK(LinearLayout::create({limit}, {limit}, identityBases, large, error));
  uint64_t value = 0;
  CHECK(large.applyFlat(limit - 1, value, error) && value == limit - 1);
  CHECK(large.solveFlat(limit - 1, value, kernel, error) && value == limit - 1 && kernel.empty());
  CHECK(!large.applyFlat(limit, value, error) && value == 0);
  CHECK(!large.solveFlat(limit, value, kernel, error) && value == 0 && kernel.empty());
  CHECK(LinearLayout::create(large.inputShape(), large.outputShape(), large.bases(), large, error));
  LinearLayout moved(std::move(large));
  CHECK(!large.valid() && moved.valid());
  CHECK(!large.applyFlat(0, value, error));
  large = std::move(moved);
  CHECK(large.valid() && !moved.valid());

  LinearLayout invalid;
  CHECK(!LinearLayout::create({}, {1}, {}, invalid, error));
  CHECK(!LinearLayout::create({0}, {1}, {}, invalid, error));
  CHECK(!LinearLayout::create({3}, {1}, {}, invalid, error));
  CHECK(!LinearLayout::create({1}, {3}, {}, invalid, error));
  CHECK(!LinearLayout::create({limit, 2}, {1}, {}, invalid, error));
  CHECK(!LinearLayout::create({1}, {limit, 2}, {}, invalid, error));
  CHECK(!LinearLayout::create({2}, {2}, {}, invalid, error));
  CHECK(!LinearLayout::create({2}, {2}, {2}, invalid, error));
  CHECK(!LinearLayout::create({2}, {1}, {1}, invalid, error));
  CHECK(!invalid.valid());
  CHECK(!invalid.apply({0}, coordinates, error) && coordinates.empty());
  CHECK(!replicated.apply({4, 0}, coordinates, error) && coordinates.empty());
  CHECK(!replicated.apply({0}, coordinates, error));
  CHECK(!replicated.solve({4}, coordinates, kernel, error));
  CHECK(!replicated.solve({}, coordinates, kernel, error));
  CHECK(!replicated.inverse(invalid, error) && !invalid.valid());
  CHECK(LinearLayout::create({1, 1}, {1}, {}, invalid, error));
  CHECK(invalid.isBijective() && invalid.rank() == 0);
  CHECK(invalid.apply({0, 0}, coordinates, error) && coordinates == std::vector<uint64_t>({0}));
  std::cout << "linear layout: " << mapsChecked
            << " exhaustive F2 maps, complete preimage oracles, XOR swizzle, "
               "composition, inversion, bounds and aliasing PASS\n";
}
