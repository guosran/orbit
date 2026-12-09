#include "Taskflow/PhysicalLayout.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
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
  PhysicalLayout identity, packed;
  // Exact integer form of the measured FFN [K,J,C,N] -> [C,J,K,N] map.
  // Preserve the original [K,J*C*N] source matrix shape exactly.
  CHECK(PhysicalLayout::rowMajor({4096, 14336}, identity, error));
  CHECK(PhysicalLayout::createFactored({4096, 14336}, {{4096}, {56, 4, 64}},
                                       {2, 1, 0, 3}, packed, error));
  CHECK(identity.isRowMajor() && !packed.isRowMajor());
  CHECK(packed.elementCount() == 4096ULL * 56 * 256);
  CHECK(packed.physicalShape() ==
        std::vector<uint64_t>({4, 56, 4096, 64}));
  for (uint64_t k : {0ULL, 1024ULL, 4095ULL})
    for (uint64_t j : {0ULL, 13ULL, 55ULL})
      for (uint64_t c = 0; c < 4; ++c)
        for (uint64_t n : {0ULL, 7ULL, 63ULL}) {
          const std::vector<uint64_t> coordinates{k, 256 * j + 64 * c + n};
          uint64_t original = 0, offset = 0;
          CHECK(identity.logicalToPhysical(coordinates, original, error));
          CHECK(original == k * 14336 + j * 256 + c * 64 + n);
          CHECK(packed.logicalToPhysical(coordinates, offset, error));
          CHECK(offset == ((c * 56 + j) * 4096 + k) * 64 + n);
          std::vector<uint64_t> restored;
          CHECK(packed.physicalToLogical(offset, restored, error));
          CHECK(restored == coordinates);
        }

  PhysicalRunAnalysis originalRuns, packedRuns;
  CHECK(analyzePhysicalLayoutRuns(identity, {1024, 13 * 256 + 128}, {512, 64},
                                  32768, originalRuns, error));
  CHECK(analyzePhysicalLayoutRuns(packed, {1024, 13 * 256 + 128}, {512, 64},
                                  32768, packedRuns, error));
  CHECK(originalRuns.status == PhysicalRunAnalysisStatus::Complete &&
        originalRuns.runs.size() == 512 && originalRuns.elementsVisited == 32768);
  CHECK(packedRuns.runs.size() == 1 && packedRuns.runs[0].elements == 32768);
  // These are address-contiguity runs, not DMA descriptor/launch counts.
  CHECK(analyzePhysicalLayoutRuns(identity, {1024, 13 * 256 + 128}, {512, 64},
                                  65, originalRuns, error));
  CHECK(originalRuns.status == PhysicalRunAnalysisStatus::BudgetExhausted &&
        originalRuns.totalElements == 32768 && originalRuns.elementsVisited == 65 &&
        originalRuns.runs.size() == 2 && originalRuns.runs[1].logicalBegin == 64 &&
        originalRuns.runs[1].elements == 1);
  CHECK(analyzePhysicalLayoutRuns(identity, {0, 0}, {1, 1}, 0,
                                  originalRuns, error));
  CHECK(originalRuns.status == PhysicalRunAnalysisStatus::BudgetExhausted &&
        originalRuns.runs.empty() && originalRuns.elementsVisited == 0);
  CHECK(analyzePhysicalLayoutRuns(identity, {4096, 14336}, {0, 0}, 0,
                                  originalRuns, error));
  CHECK(originalRuns.status == PhysicalRunAnalysisStatus::Complete &&
        originalRuns.totalElements == 0);
  CHECK(!analyzePhysicalLayoutRuns(identity, {0, 14337}, {1, 0}, 10,
                                   originalRuns, error));
  CHECK(originalRuns.runs.empty() && !error.empty());
  CHECK(!analyzePhysicalLayoutRuns(identity, {0}, {1}, 10, originalRuns, error));

  // Exhaustively check all 720 physical-axis permutations with non-power-of-two
  // dimensions, size-one axes, and a genuine split. Also independently verify
  // the isRowMajor predicate from the complete sequence of logical addresses.
  std::vector<size_t> permutation{0, 1, 2, 3, 4, 5};
  do {
    PhysicalLayout layout;
    CHECK(PhysicalLayout::create({2, 3, 4}, {1, 3, 2}, permutation, layout, error));
    std::vector<bool> seen(24, false);
    bool rowMajor = true;
    uint64_t ordinal = 0;
    for (uint64_t a = 0; a < 2; ++a)
      for (uint64_t b = 0; b < 3; ++b)
        for (uint64_t c = 0; c < 4; ++c) {
          uint64_t offset = 0;
          CHECK(layout.logicalToPhysical({a, b, c}, offset, error));
          CHECK(offset < 24 && !seen[offset]);
          seen[offset] = true;
          rowMajor &= offset == ordinal++;
          std::vector<uint64_t> restored;
          CHECK(layout.physicalToLogical(offset, restored, error));
          CHECK(restored == std::vector<uint64_t>({a, b, c}));
        }
    CHECK(layout.isRowMajor() == rowMajor);
  } while (std::next_permutation(permutation.begin(), permutation.end()));

  // A smaller exact FFN oracle checks every packed element independently of the
  // inverse implementation, then verifies a complete matrix product roundtrip.
  CHECK(PhysicalLayout::createFactored({16, 32}, {{16}, {4, 4, 2}},
                                       {2, 1, 0, 3}, packed, error));
  std::vector<int32_t> weights(16 * 32), buffer(weights.size()), restored(weights.size());
  for (size_t i = 0; i < weights.size(); ++i)
    weights[i] = static_cast<int32_t>(i) - 256;
  CHECK(packPhysicalLayoutBytes(packed, sizeof(int32_t), weights.data(),
                                 weights.size() * sizeof(int32_t), buffer.data(),
                                 buffer.size() * sizeof(int32_t), error));
  for (size_t k = 0; k < 16; ++k)
    for (size_t j = 0; j < 4; ++j)
      for (size_t c = 0; c < 4; ++c)
        for (size_t n = 0; n < 2; ++n)
          CHECK(buffer[((c * 4 + j) * 16 + k) * 2 + n] ==
                weights[k * 32 + j * 8 + c * 2 + n]);
  CHECK(unpackPhysicalLayoutBytes(packed, sizeof(int32_t), buffer.data(),
                                   buffer.size() * sizeof(int32_t), restored.data(),
                                   restored.size() * sizeof(int32_t), error));
  CHECK(restored == weights);
  for (size_t row = 0; row < 3; ++row)
    for (size_t column = 0; column < 32; ++column) {
      int64_t expected = 0, actual = 0;
      for (size_t k = 0; k < 16; ++k) {
        const int64_t x = static_cast<int64_t>(row * 16 + k) - 19;
        expected += x * weights[k * 32 + column];
        actual += x * restored[k * 32 + column];
      }
      CHECK(actual == expected);
    }

  // Arbitrary three-byte element patterns and partially overlapping buffers.
  std::vector<unsigned char> bytes(weights.size() * 3);
  for (size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<unsigned char>((i * 103 + 17) % 256);
  std::vector<unsigned char> alias(bytes.size() + 7, 0xA5), output(bytes.size());
  std::copy(bytes.begin(), bytes.end(), alias.begin());
  CHECK(packPhysicalLayoutBytes(packed, 3, alias.data(), bytes.size(),
                                 alias.data() + 7, bytes.size(), error));
  CHECK(unpackPhysicalLayoutBytes(packed, 3, alias.data() + 7, bytes.size(),
                                   output.data(), output.size(), error));
  CHECK(output == bytes);
  CHECK(packPhysicalLayoutBytes(packed, 3, bytes.data(), bytes.size(),
                                 bytes.data(), bytes.size(), error));
  CHECK(unpackPhysicalLayoutBytes(packed, 3, bytes.data(), bytes.size(),
                                   bytes.data(), bytes.size(), error));
  CHECK(output == bytes);
  const auto unchanged = output;
  CHECK(!packPhysicalLayoutBytes(packed, 3, bytes.data(), bytes.size() - 1,
                                  output.data(), output.size(), error));
  CHECK(output == unchanged);
  CHECK(!packPhysicalLayoutBytes(packed, 3, bytes.data(), bytes.size(),
                                  output.data(), output.size() - 1, error));
  CHECK(output == unchanged);
  CHECK(!packPhysicalLayoutBytes(packed, 0, bytes.data(), bytes.size(),
                                  output.data(), output.size(), error));
  CHECK(!packPhysicalLayoutBytes(packed, 3, nullptr, bytes.size(),
                                  output.data(), output.size(), error));
  // Identity uses memmove and must also support overlap.
  CHECK(PhysicalLayout::rowMajor({4}, identity, error));
  std::vector<unsigned char> small{1, 2, 3, 4, 5};
  CHECK(transformPhysicalLayoutBytes(identity, identity, 1, small.data(), 4,
                                      small.data() + 1, 4, error));
  CHECK(small == std::vector<unsigned char>({1, 1, 2, 3, 4}));
  CHECK(!transformPhysicalLayoutBytes(identity, packed, 1, small.data(), 4,
                                       output.data(), output.size(), error));

  PhysicalLayout invalid;
  const uint64_t maximum = std::numeric_limits<uint64_t>::max();
  CHECK(!PhysicalLayout::rowMajor({}, invalid, error));
  CHECK(!PhysicalLayout::rowMajor({0, 4}, invalid, error));
  CHECK(!PhysicalLayout::rowMajor({maximum, 2}, invalid, error));
  CHECK(!PhysicalLayout::create({7}, {2}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::create({8}, {0}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::create({8}, {}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::create({8}, {2}, {0}, invalid, error));
  CHECK(!PhysicalLayout::create({8}, {2}, {1, 1}, invalid, error));
  CHECK(!PhysicalLayout::create({8}, {2}, {0, 2}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{}}, {}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {}, {}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{2, 3}}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{0, 8}}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{maximum, 2}}, {0, 1}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{2, 2, 2}}, {0, 0, 2}, invalid, error));
  CHECK(!PhysicalLayout::createFactored({8}, {{2, 2, 2}}, {0, 1}, invalid, error));
  CHECK(!invalid.valid() && !error.empty());
  uint64_t offset = 99;
  CHECK(!invalid.logicalToPhysical({0}, offset, error) && offset == 0);
  CHECK(!identity.logicalToPhysical({4}, offset, error));
  CHECK(!identity.logicalToPhysical({}, offset, error));
  std::vector<uint64_t> coordinates{99};
  CHECK(!identity.physicalToLogical(4, coordinates, error) && coordinates.empty());
  CHECK(!invalid.physicalToLogical(0, coordinates, error));
  CHECK(!packPhysicalLayoutBytes(invalid, 1, small.data(), small.size(),
                                  output.data(), output.size(), error));
  CHECK(PhysicalLayout::rowMajor({7}, identity, error)); // odd unsplit is valid
  CHECK(PhysicalLayout::create({9}, {3}, {0, 1}, identity, error));
  CHECK(identity.isRowMajor()); // non-power-of-two exact splitting is valid
  CHECK(PhysicalLayout::rowMajor({maximum}, identity, error));
  CHECK(identity.logicalToPhysical({maximum - 1}, offset, error));
  CHECK(offset == maximum - 1);
  CHECK(identity.physicalToLogical(maximum - 1, coordinates, error));
  CHECK(coordinates == std::vector<uint64_t>({maximum - 1}));
  CHECK(analyzePhysicalLayoutRuns(identity, {maximum - 2}, {2}, 2, originalRuns, error));
  CHECK(originalRuns.runs.size() == 1 && originalRuns.runs[0].elements == 2);
  CHECK(!analyzePhysicalLayoutRuns(identity, {maximum - 2}, {3}, 2, originalRuns, error));
  CHECK(!packPhysicalLayoutBytes(identity, 2, small.data(), small.size(),
                                  output.data(), output.size(), error));
  // Factories support referencing the previous output's shape/factors/order.
  CHECK(PhysicalLayout::rowMajor({3, 4}, identity, error));
  CHECK(PhysicalLayout::create(identity.logicalShape(), identity.innerFactors(),
                               identity.physicalAxisOrder(), identity, error));
  CHECK(identity.elementCount() == 12);
  CHECK(PhysicalLayout::rowMajor(identity.logicalShape(), identity, error));
  CHECK(identity.elementCount() == 12);
  CHECK(PhysicalLayout::createFactored(identity.logicalShape(), identity.axisFactors(),
                                       identity.physicalAxisOrder(), identity, error));
  CHECK(identity.elementCount() == 12);

  PhysicalLayout moved(std::move(identity));
  CHECK(!identity.valid() && moved.valid());
  CHECK(!identity.logicalToPhysical({}, offset, error));
  identity = std::move(moved);
  CHECK(identity.valid() && !moved.valid());

  // A genuine XOR swizzle cannot be expressed by splitting/permuting integer
  // axes: physical (row,col) contains logical (row,col XOR row).
  LinearLayout bitMap;
  CHECK(LinearLayout::create({4, 4}, {4, 4}, {1, 2, 5, 10}, bitMap, error));
  PhysicalLayout swizzled;
  CHECK(PhysicalLayout::fromLinearLayout(bitMap, swizzled, error));
  CHECK(swizzled.isLinearLayout() && swizzled.linearLayout());
  CHECK(!identity.isLinearLayout() && !identity.linearLayout());
  CHECK(swizzled.logicalShape() == std::vector<uint64_t>({4, 4}));
  CHECK(swizzled.physicalShape() == std::vector<uint64_t>({4, 4}));
  CHECK(!swizzled.isRowMajor() && swizzled.elementCount() == 16);
  for (uint64_t row = 0; row < 4; ++row)
    for (uint64_t column = 0; column < 4; ++column) {
      CHECK(swizzled.logicalToPhysical({row, column}, offset, error));
      CHECK(offset == row * 4 + (column ^ row));
      CHECK(swizzled.physicalToLogical(row * 4 + column, coordinates, error));
      CHECK(coordinates == std::vector<uint64_t>({row, column ^ row}));
    }
  std::vector<uint32_t> rowBytes(16), swizzledBytes(16), roundtrip(16);
  std::iota(rowBytes.begin(), rowBytes.end(), 123);
  CHECK(packPhysicalLayoutBytes(swizzled, sizeof(uint32_t), rowBytes.data(),
                                 rowBytes.size() * sizeof(uint32_t), swizzledBytes.data(),
                                 swizzledBytes.size() * sizeof(uint32_t), error));
  for (size_t row = 0; row < 4; ++row)
    for (size_t column = 0; column < 4; ++column)
      CHECK(swizzledBytes[row * 4 + column] == rowBytes[row * 4 + (column ^ row)]);
  CHECK(unpackPhysicalLayoutBytes(swizzled, sizeof(uint32_t), swizzledBytes.data(),
                                   swizzledBytes.size() * sizeof(uint32_t), roundtrip.data(),
                                   roundtrip.size() * sizeof(uint32_t), error));
  CHECK(roundtrip == rowBytes);
  CHECK(analyzePhysicalLayoutRuns(swizzled, {0, 0}, {4, 4}, 16, packedRuns, error));
  CHECK(packedRuns.status == PhysicalRunAnalysisStatus::Complete && packedRuns.runs.size() == 11);
  const std::vector<uint64_t> expectedBegins{0, 5, 4, 7, 6, 10, 8, 15, 14, 13, 12};
  const std::vector<uint64_t> expectedLengths{4, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1};
  for (size_t i = 0; i < expectedBegins.size(); ++i)
    CHECK(packedRuns.runs[i].physicalBegin == expectedBegins[i] &&
          packedRuns.runs[i].elements == expectedLengths[i]);
  CHECK(analyzePhysicalLayoutRuns(swizzled, {0, 0}, {4, 4}, 7, packedRuns, error));
  CHECK(packedRuns.status == PhysicalRunAnalysisStatus::BudgetExhausted &&
        packedRuns.elementsVisited == 7 && packedRuns.runs.size() == 4);

  // Two bit variants have empty integer-factor metadata; that is insufficient
  // to declare equal storage and take the byte-transform memmove fast path.
  CHECK(LinearLayout::create({16}, {4, 4}, {1, 2, 4, 8}, bitMap, error));
  PhysicalLayout bitIdentity;
  CHECK(PhysicalLayout::fromLinearLayout(bitMap, bitIdentity, error));
  CHECK(bitIdentity.isRowMajor());
  std::fill(roundtrip.begin(), roundtrip.end(), 0);
  CHECK(transformPhysicalLayoutBytes(swizzled, bitIdentity, sizeof(uint32_t),
                                      swizzledBytes.data(), swizzledBytes.size() * sizeof(uint32_t),
                                      roundtrip.data(), roundtrip.size() * sizeof(uint32_t), error));
  CHECK(roundtrip == rowBytes);
  // In-place packing uses the same bitwise map and preserves full element bits.
  CHECK(packPhysicalLayoutBytes(swizzled, sizeof(uint32_t), rowBytes.data(),
                                 rowBytes.size() * sizeof(uint32_t), rowBytes.data(),
                                 rowBytes.size() * sizeof(uint32_t), error));
  CHECK(rowBytes == swizzledBytes);
  CHECK(!swizzled.logicalToPhysical({4, 0}, offset, error) && offset == 0);
  CHECK(!swizzled.physicalToLogical(16, coordinates, error) && coordinates.empty());
  CHECK(PhysicalLayout::fromLinearLayout(*swizzled.linearLayout(), swizzled, error));
  PhysicalLayout bitMoved(std::move(swizzled));
  CHECK(!swizzled.valid() && !swizzled.isLinearLayout() && bitMoved.isLinearLayout());
  CHECK(bitMoved.logicalToPhysical({3, 2}, offset, error) && offset == 13);
  CHECK(LinearLayout::create({8}, {4}, {1, 2, 0}, bitMap, error));
  CHECK(!PhysicalLayout::fromLinearLayout(bitMap, invalid, error) && !invalid.valid());
  CHECK(LinearLayout::create({4}, {8}, {1, 2}, bitMap, error));
  CHECK(!PhysicalLayout::fromLinearLayout(bitMap, invalid, error));
  CHECK(LinearLayout::create({4}, {4}, {1, 1}, bitMap, error));
  CHECK(!PhysicalLayout::fromLinearLayout(bitMap, invalid, error));
  CHECK(!PhysicalLayout::fromLinearLayout(LinearLayout(), invalid, error));

  std::cout << "physical layout: FFN exact addresses and 512-to-1 runs, 720 "
               "permutations, XOR swizzle byte and run oracle, matmul roundtrip, aliasing, overflow, "
               "malformed inputs and bounded enumeration PASS\n";
}
