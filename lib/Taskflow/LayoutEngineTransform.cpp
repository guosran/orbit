#include "Taskflow/LayoutEngine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

namespace orbit::taskflow {
namespace {
using Wide = unsigned __int128;
constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
bool fail(std::string &error, const std::string &message) {
  error = message;
  return false;
}
bool safeMulU64(uint64_t a, uint64_t b, uint64_t &out) {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > kMaxU64 / b) {
    return false;
  }
  out = a * b;
  return true;
}
bool isPowerOfTwo(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }
uint32_t log2Exact(uint64_t v) {
  uint32_t p = 0;
  while ((uint64_t(1) << p) < v) {
    ++p;
  }
  return p;
}
bool integerLayoutToF2Bases(const PhysicalLayout &layout,
                            std::vector<uint64_t> &bases,
                            size_t &totalBits) {
  bases.clear();
  totalBits = 0;
  if (!layout.valid() || layout.isLinearLayout())
  {
    return false;
  }
  const auto &shape = layout.logicalShape();
  std::vector<size_t> dimBitOffset(shape.size(), 0);
  size_t bitCursor = 0;
  for (size_t d = shape.size(); d-- > 0;) {
    if (!isPowerOfTwo(shape[d]))
    {
      return false;
    }
    dimBitOffset[d] = bitCursor;
    bitCursor += log2Exact(shape[d]);
    if (bitCursor > 63)
    {
      return false;
    }
  }
  totalBits = bitCursor;
  bases.assign(totalBits, 0);

  // Build canonical axis metadata (dimension, bit-shift within dimension, bit-width).
  const auto &dimFactors = layout.dimensionFactors();
  std::vector<size_t> axisDim;
  std::vector<size_t> axisLogicalShift;
  std::vector<size_t> axisBitWidth;
  for (size_t d = 0; d < shape.size(); ++d) {
    uint64_t divisor = shape[d];
    for (uint64_t f : dimFactors[d]) {
      if (!isPowerOfTwo(f))
      {
        return false;
      }
      divisor /= f;
      axisDim.push_back(d);
      axisLogicalShift.push_back(dimBitOffset[d] + log2Exact(divisor));
      axisBitWidth.push_back(log2Exact(f));
    }
  }
  const auto &order = layout.physicalAxisOrder();
  size_t physBit = 0;
  for (size_t p = order.size(); p-- > 0;) {
    size_t ax = order[p];
    size_t w = axisBitWidth[ax];
    size_t lShift = axisLogicalShift[ax];
    for (size_t b = 0; b < w; ++b) {
      bases[physBit++] = uint64_t(1) << (lShift + b);
    }
  }
  return physBit == totalBits;
}

struct AxisSpan {
  size_t dim = 0;
  uint64_t radix = 1;
  uint64_t extent = 1;
};

// Extract the canonical (unit-stripped, adjacent-merged) physical axis list
// for an integer PhysicalLayout.
std::vector<AxisSpan> canonicalAxisSpans(const PhysicalLayout &layout) {
  const auto &shape = layout.logicalShape();
  const auto &dimFactors = layout.dimensionFactors();
  std::vector<size_t> axisDim;
  std::vector<uint64_t> axisRadix;
  std::vector<uint64_t> axisExtent;
  for (size_t d = 0; d < shape.size(); ++d) {
    uint64_t divisor = shape[d];
    for (uint64_t f : dimFactors[d]) {
      divisor /= f;
      axisDim.push_back(d);
      axisRadix.push_back(divisor);
      axisExtent.push_back(f);
    }
  }
  std::vector<AxisSpan> spans;
  for (size_t ax : layout.physicalAxisOrder()) {
    if (axisExtent[ax] == 1)
    {
      continue;
    }
    AxisSpan cur{axisDim[ax], axisRadix[ax], axisExtent[ax]};
    if (!spans.empty() && spans.back().dim == cur.dim &&
        spans.back().radix == cur.radix * cur.extent) {
      spans.back().radix = cur.radix;
      spans.back().extent *= cur.extent;
    } else {
      spans.push_back(cur);
    }
  }
  return spans;
}

// Check whether two byte ranges [a, a+len) and [b, b+len) overlap.
bool byteRangesOverlap(const void *a, const void *b, size_t len) {
  if (len == 0)
  {
    return false;
  }
  auto sourceAddress = reinterpret_cast<uintptr_t>(a);
  auto destinationAddress = reinterpret_cast<uintptr_t>(b);
  return (sourceAddress < destinationAddress)
             ? (destinationAddress - sourceAddress < len)
             : (sourceAddress - destinationAddress < len);
}

} // namespace

bool canonicalizePhysicalLayout(const PhysicalLayout &layout,
                                PhysicalLayout &out, std::string &error) {
  out = PhysicalLayout();
  error.clear();
  if (!layout.valid())
    return fail(error, "cannot canonicalize invalid layout");
  if (layout.isLinearLayout()) {
    out = layout;
    return true;
  }

  const auto &shape = layout.logicalShape();
  auto spans = canonicalAxisSpans(layout);
  // Group spans per logical dimension sorted from highest radix (outermost) to
  // lowest radix (innermost).
  std::vector<std::vector<AxisSpan>> perDim(shape.size());
  for (const auto &sp : spans)
    perDim[sp.dim].push_back(sp);

  std::vector<std::vector<uint64_t>> newFactors(shape.size());
  // Map (dim, radix) -> canonical axis ID.
  std::vector<AxisSpan> canonicalList;
  for (size_t d = 0; d < shape.size(); ++d) {
    auto &vec = perDim[d];
    std::sort(vec.begin(), vec.end(),
              [](const AxisSpan &a, const AxisSpan &b) {
                return a.radix > b.radix;
              });
    if (vec.empty()) {
      newFactors[d] = {1};
      canonicalList.push_back({d, 1, 1});
    } else {
      for (const auto &sp : vec) {
        newFactors[d].push_back(sp.extent);
        canonicalList.push_back(sp);
      }
    }
  }

  // Reconstruct physical axis order (preserving unit dims at the front in dim
  // order, followed by non-unit spans in their exact physical order).
  std::vector<size_t> newOrder;
  newOrder.reserve(canonicalList.size());
  for (size_t id = 0; id < canonicalList.size(); ++id) {
    if (canonicalList[id].extent == 1)
      newOrder.push_back(id);
  }
  for (const auto &sp : spans) {
    for (size_t id = 0; id < canonicalList.size(); ++id) {
      if (canonicalList[id].extent > 1 && canonicalList[id].dim == sp.dim &&
          canonicalList[id].radix == sp.radix) {
        newOrder.push_back(id);
        break;
      }
    }
  }
  return PhysicalLayout::createFactored(shape, newFactors, newOrder, out,
                                        error);
}

bool arePhysicalLayoutsEquivalent(const PhysicalLayout &lhs,
                                  const PhysicalLayout &rhs) {
  if (!lhs.valid() || !rhs.valid())
    return false;
  if (lhs.logicalShape() != rhs.logicalShape())
    return false;
  if (!lhs.isLinearLayout() && !rhs.isLinearLayout()) {
    auto a = canonicalAxisSpans(lhs);
    auto b = canonicalAxisSpans(rhs);
    if (a.size() != b.size())
      return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].dim != b[i].dim || a[i].radix != b[i].radix ||
          a[i].extent != b[i].extent)
        return false;
    }
    return true;
  }
  // At least one is a LinearLayout: compare exact F2 basis columns.
  std::vector<uint64_t> lb, rb;
  size_t lBits = 0, rBits = 0;
  if (lhs.isLinearLayout()) {
    lb = lhs.linearLayout()->bases();
    lBits = lhs.linearLayout()->inputBits();
  } else if (!integerLayoutToF2Bases(lhs, lb, lBits)) {
    return false;
  }
  if (rhs.isLinearLayout()) {
    rb = rhs.linearLayout()->bases();
    rBits = rhs.linearLayout()->inputBits();
  } else if (!integerLayoutToF2Bases(rhs, rb, rBits)) {
    return false;
  }
  return lBits == rBits && lb == rb;
}

bool analyzeWalkBankConflicts(const PhysicalLayout &layout,
                              const AccessPatternWalk &logicalWalk,
                              uint32_t elementBytes, uint32_t numBanks,
                              uint32_t bankWidthBytes, uint32_t vectorLanes,
                              uint64_t maxSampleVectors,
                              BankConflictReport &out, std::string &error) {
  out = {};
  error.clear();
  if (!layout.valid() || elementBytes == 0 || numBanks == 0 ||
      bankWidthBytes == 0 || vectorLanes == 0 || maxSampleVectors == 0)
    return fail(error, "invalid bank-conflict analysis parameters");
  if (logicalWalk.sizes.empty() ||
      logicalWalk.sizes.size() != logicalWalk.strides.size())
    return fail(error, "invalid walk for bank-conflict analysis");

  const auto &shape = layout.logicalShape();
  std::vector<uint64_t> logicalStrides(shape.size(), 1);
  uint64_t totalTensorElems = 1;
  for (size_t d = shape.size(); d-- > 0;) {
    logicalStrides[d] = totalTensorElems;
    if (!safeMulU64(totalTensorElems, shape[d], totalTensorElems))
      return fail(error, "tensor size overflow");
  }

  uint64_t walkPoints = 1;
  for (uint64_t s : logicalWalk.sizes) {
    if (s == 0 || !safeMulU64(walkPoints, s, walkPoints))
      return fail(error, "walk point count overflow or zero");
  }
  uint64_t numVectors = walkPoints / vectorLanes;
  if (numVectors == 0) {
    numVectors = 1;
    vectorLanes = static_cast<uint32_t>(walkPoints);
  }
  uint64_t sampled = std::min(numVectors, maxSampleVectors);

  std::vector<uint64_t> coords(shape.size(), 0);
  std::vector<uint64_t> bankCounts(numBanks, 0);
  uint64_t maxBankLoad = 0;
  uint64_t sumMaxLoad = 0;

  for (uint64_t v = 0; v < sampled; ++v) {
    std::fill(bankCounts.begin(), bankCounts.end(), 0);
    for (uint32_t lane = 0; lane < vectorLanes; ++lane) {
      uint64_t pt = v * vectorLanes + lane;
      uint64_t rem = pt;
      Wide flatLogical = logicalWalk.offset;
      for (size_t a = logicalWalk.sizes.size(); a-- > 0;) {
        uint64_t idx = rem % logicalWalk.sizes[a];
        rem /= logicalWalk.sizes[a];
        flatLogical += Wide(idx) * logicalWalk.strides[a];
      }
      if (flatLogical >= totalTensorElems)
        return fail(error, "walk address escapes logical tensor bounds");
      uint64_t flat = static_cast<uint64_t>(flatLogical);
      for (size_t d = 0; d < shape.size(); ++d)
        coords[d] = (flat / logicalStrides[d]) % shape[d];

      uint64_t physOff = 0;
      if (!layout.logicalToPhysical(coords, physOff, error))
        return false;
      uint64_t bank = ((physOff * elementBytes) / bankWidthBytes) % numBanks;
      ++bankCounts[bank];
    }
    uint64_t peak = *std::max_element(bankCounts.begin(), bankCounts.end());
    maxBankLoad = std::max(maxBankLoad, peak);
    sumMaxLoad += peak;
  }

  out.numBanks = numBanks;
  out.bankWidthBytes = bankWidthBytes;
  out.vectorLanes = vectorLanes;
  out.totalVectorAccesses = sampled;
  out.maxBankLoadPerVector = maxBankLoad;
  out.averageConflictFactor =
      sampled > 0 ? static_cast<double>(sumMaxLoad) / sampled : 1.0;
  uint64_t idealPerBank = (vectorLanes + numBanks - 1) / numBanks;
  out.conflictFree = (maxBankLoad <= idealPerBank);
  return true;
}

bool synthesizeXorBankSwizzleLayout(uint64_t rows, uint64_t cols,
                                    uint32_t numBanks,
                                    uint32_t bankWidthElements,
                                    PhysicalLayout &out, std::string &error) {
  out = PhysicalLayout();
  error.clear();
  if (!isPowerOfTwo(rows) || !isPowerOfTwo(cols) || !isPowerOfTwo(numBanks) ||
      !isPowerOfTwo(bankWidthElements))
    return fail(error,
                "XOR swizzle requires power-of-two rows, cols, banks, and bankWidthElements");
  const uint32_t rowBits = log2Exact(rows);
  const uint32_t colBits = log2Exact(cols);
  const uint32_t bankBits = log2Exact(numBanks);
  const uint32_t elemBits = log2Exact(bankWidthElements);
  const uint32_t totalBits = rowBits + colBits;
  if (totalBits > 63)
    return fail(error, "tile bit count exceeds 63-bit LinearLayout limit");

  // Physical flat coordinate = (phys_row << colBits) | phys_col.
  // Swizzle bank bits of column with low bits of row:
  //   logical_row = phys_row
  //   logical_col = phys_col XOR ((phys_row & ((1 << swizzleBits) - 1)) << elemBits)
  // This is an involution (self-inverse bijection!) so both row-major and
  // column-major accesses distribute uniformly across banks!
  uint32_t swizzleBits = 0;
  if (colBits > elemBits) {
    swizzleBits = std::min({bankBits, rowBits, colBits - elemBits});
  }

  std::vector<uint64_t> bases(totalBits, 0);
  // Column bits occupy [0, colBits), row bits occupy [colBits, colBits+rowBits).
  for (uint32_t b = 0; b < colBits; ++b)
    bases[b] = uint64_t(1) << b;
  for (uint32_t b = 0; b < rowBits; ++b) {
    uint64_t outMask = uint64_t(1) << (colBits + b);
    if (b < swizzleBits)
      outMask |= uint64_t(1) << (elemBits + b);
    bases[colBits + b] = outMask;
  }

  LinearLayout linear;
  if (!LinearLayout::create({rows, cols}, {rows, cols}, bases, linear, error))
    return false;
  return PhysicalLayout::fromLinearLayout(linear, out, error);
}

// ============================================================================
// CompiledLayoutTransform: fast zero-division/modulo host byte-repacking engine
// ============================================================================

bool CompiledLayoutTransform::compile(const PhysicalLayout &sourceLayout,
                                      const PhysicalLayout &destinationLayout,
                                      size_t elementBytes,
                                      CompiledLayoutTransform &out,
                                      std::string &error) {
  out = CompiledLayoutTransform();
  error.clear();
  if (!sourceLayout.valid() || !destinationLayout.valid())
    return fail(error, "CompiledLayoutTransform requires valid layouts");
  if (sourceLayout.logicalShape() != destinationLayout.logicalShape())
    return fail(error, "CompiledLayoutTransform requires identical logical shapes");
  if (elementBytes == 0 ||
      sourceLayout.elementCount() >
          std::numeric_limits<size_t>::max() / elementBytes)
    return fail(error, "invalid elementBytes or tensor byte count overflow");

  CompiledLayoutTransform plan;
  plan.srcLayout_ = sourceLayout;
  plan.dstLayout_ = destinationLayout;
  plan.elementBytes_ = elementBytes;
  plan.totalBytes_ = static_cast<size_t>(sourceLayout.elementCount()) * elementBytes;

  if (arePhysicalLayoutsEquivalent(sourceLayout, destinationLayout)) {
    plan.identity_ = true;
    plan.innerContiguousBytes_ = plan.totalBytes_;
    plan.outerCount_ = 1;
    out = std::move(plan);
    return true;
  }

  // Attempt fast common-refinement stride compilation for integer layouts.
  if (!sourceLayout.isLinearLayout() && !destinationLayout.isLinearLayout()) {
    const auto &shape = sourceLayout.logicalShape();
    const size_t rank = shape.size();

    // Helper: compute byte stride and radix for each physical axis of an
    // integer PhysicalLayout.
    struct PhysAxisInfo {
      size_t dim;
      uint64_t radix;
      uint64_t extent;
      size_t byteStride;
    };
    auto extractPhysInfo = [&](const PhysicalLayout &l) {
      const auto &df = l.dimensionFactors();
      std::vector<size_t> axDim;
      std::vector<uint64_t> axRadix, axExtent;
      for (size_t d = 0; d < rank; ++d) {
        uint64_t div = shape[d];
        for (uint64_t f : df[d]) {
          div /= f;
          axDim.push_back(d);
          axRadix.push_back(div);
          axExtent.push_back(f);
        }
      }
      const auto &ord = l.physicalAxisOrder();
      std::vector<PhysAxisInfo> info(ord.size());
      size_t stride = elementBytes;
      for (size_t p = ord.size(); p-- > 0;) {
        size_t ax = ord[p];
        info[p] = {axDim[ax], axRadix[ax], axExtent[ax], stride};
        stride *= static_cast<size_t>(axExtent[ax]);
      }
      return info;
    };

    auto srcInfo = extractPhysInfo(sourceLayout);
    auto dstInfo = extractPhysInfo(destinationLayout);

    // Build common boundary union per logical dimension.
    std::vector<std::vector<uint64_t>> chains(rank);
    bool refinedOk = true;
    for (size_t d = 0; d < rank && refinedOk; ++d) {
      std::set<uint64_t> bounds = {1, shape[d]};
      for (const auto &a : srcInfo)
        if (a.dim == d && a.extent > 1) {
          bounds.insert(a.radix);
          bounds.insert(a.radix * a.extent);
        }
      for (const auto &a : dstInfo)
        if (a.dim == d && a.extent > 1) {
          bounds.insert(a.radix);
          bounds.insert(a.radix * a.extent);
        }
      chains[d].assign(bounds.begin(), bounds.end());
      for (size_t i = 1; i < chains[d].size(); ++i) {
        if (chains[d][i] % chains[d][i - 1] != 0) {
          refinedOk = false;
          break;
        }
      }
    }

    if (refinedOk) {
      // Emit refined sub-axes in destination physical order (slowest to fastest)
      // so writes to destination BO are sequential and cache/WC-friendly.
      struct RefinedAxis {
        uint64_t extent;
        size_t srcByteStride;
        size_t dstByteStride;
      };
      std::vector<RefinedAxis> refined;

      auto findStride = [](const std::vector<PhysAxisInfo> &info, size_t dim,
                           uint64_t subRadix, size_t &outStride) -> bool {
        for (const auto &a : info) {
          if (a.dim != dim || a.extent <= 1)
            continue;
          uint64_t hi = a.radix * a.extent;
          if (subRadix >= a.radix && subRadix < hi) {
            outStride = a.byteStride * static_cast<size_t>(subRadix / a.radix);
            return true;
          }
        }
        return false;
      };

      for (const auto &da : dstInfo) {
        if (da.extent <= 1)
          continue;
        uint64_t lo = da.radix;
        uint64_t hi = da.radix * da.extent;
        // Collect all sub-intervals in chains[da.dim] inside [lo, hi],
        // from highest radix to lowest (matching dst physical order).
        const auto &ch = chains[da.dim];
        for (size_t i = ch.size(); i-- > 1;) {
          uint64_t rLo = ch[i - 1];
          uint64_t rHi = ch[i];
          if (rLo >= lo && rHi <= hi) {
            size_t sSt = 0, dSt = 0;
            if (!findStride(srcInfo, da.dim, rLo, sSt) ||
                !findStride(dstInfo, da.dim, rLo, dSt)) {
              refinedOk = false;
              break;
            }
            refined.push_back({rHi / rLo, sSt, dSt});
          }
        }
        if (!refinedOk)
          break;
      }

      if (refinedOk) {
        // Step 1: Coalesce trailing axes where both src and dst are unit-contiguous
        // into a single innerContiguousBytes_ memcpy span.
        size_t innerBytes = elementBytes;
        while (!refined.empty() && refined.back().srcByteStride == innerBytes &&
               refined.back().dstByteStride == innerBytes) {
          innerBytes *= static_cast<size_t>(refined.back().extent);
          refined.pop_back();
        }
        plan.innerContiguousBytes_ = innerBytes;

        // Step 2: Coalesce any adjacent outer axes that are affine-contiguous in
        // BOTH source and destination simultaneously.
        std::vector<RefinedAxis> merged;
        for (const auto &ax : refined) {
          if (!merged.empty() &&
              merged.back().srcByteStride ==
                  ax.extent * ax.srcByteStride &&
              merged.back().dstByteStride ==
                  ax.extent * ax.dstByteStride) {
            merged.back().extent *= ax.extent;
            merged.back().srcByteStride = ax.srcByteStride;
            merged.back().dstByteStride = ax.dstByteStride;
          } else {
            merged.push_back(ax);
          }
        }

        uint64_t outerCount = 1;
        for (const auto &ax : merged) {
          plan.outerExtents_.push_back(ax.extent);
          plan.srcByteStrides_.push_back(ax.srcByteStride);
          plan.dstByteStrides_.push_back(ax.dstByteStride);
          outerCount *= ax.extent;
        }
        plan.outerCount_ = outerCount;
        plan.linearFallback_ = false;
        out = std::move(plan);
        return true;
      }
    }
  }

  // Fallback for LinearLayout (F2 XOR swizzle) or non-chain integer pairs:
  // still zero-staging on non-overlapping pointers and multi-threaded.
  plan.linearFallback_ = true;
  plan.innerContiguousBytes_ = elementBytes;
  plan.outerCount_ = sourceLayout.elementCount();
  out = std::move(plan);
  return true;
}

bool CompiledLayoutTransform::execute(const void *source, size_t sourceCapacity,
                                      void *destination,
                                      size_t destinationCapacity,
                                      std::string &error,
                                      unsigned numThreads) const {
  error.clear();
  if (!valid())
    return fail(error, "cannot execute uncompiled layout transform");
  if (!source || !destination)
    return fail(error, "source and destination pointers must be nonnull");
  if (sourceCapacity < totalBytes_ || destinationCapacity < totalBytes_)
    return fail(error, "source or destination buffer capacity is insufficient");

  if (identity_) {
    std::memmove(destination, source, totalBytes_);
    return true;
  }

  // Zero temporary buffer when [source, source+totalBytes) and
  // [destination, destination+totalBytes) do not overlap (direct-to-BO path).
  const bool overlaps = byteRangesOverlap(source, destination, totalBytes_);
  std::vector<unsigned char> staging;
  unsigned char *dstBytes = static_cast<unsigned char *>(destination);
  const unsigned char *srcBytes = static_cast<const unsigned char *>(source);
  if (overlaps) {
    staging.resize(totalBytes_);
    dstBytes = staging.data();
  }

  unsigned threads = numThreads;
  if (threads == 0) {
    constexpr size_t kParallelThresholdBytes = 1 << 20; // 1 MiB
    if (totalBytes_ >= kParallelThresholdBytes && outerCount_ >= 64) {
      unsigned hw = std::thread::hardware_concurrency();
      threads = std::max(1u, std::min(hw == 0 ? 1u : hw, 8u));
    } else {
      threads = 1;
    }
  }
  threads = std::max(1u, std::min<unsigned>(
                             threads, static_cast<unsigned>(std::min<uint64_t>(
                                          outerCount_, 64))));

  if (!linearFallback_) {
    const size_t rank = outerExtents_.size();
    const size_t blockBytes = innerContiguousBytes_;

    auto runChunk = [&](uint64_t beginIter, uint64_t endIter) {
      if (beginIter >= endIter)
        return;
      if (rank == 0) {
        std::memcpy(dstBytes, srcBytes, blockBytes);
        return;
      }
      // Specialize rank == 1 and rank == 2 hot loops for peak bandwidth.
      if (rank == 1) {
        const size_t s0 = srcByteStrides_[0], d0 = dstByteStrides_[0];
        const unsigned char *sp = srcBytes + beginIter * s0;
        unsigned char *dp = dstBytes + beginIter * d0;
        for (uint64_t i = beginIter; i < endIter; ++i, sp += s0, dp += d0)
          std::memcpy(dp, sp, blockBytes);
        return;
      }
      if (rank == 2) {
        const uint64_t e1 = outerExtents_[1];
        const size_t s0 = srcByteStrides_[0], s1 = srcByteStrides_[1];
        const size_t d0 = dstByteStrides_[0], d1 = dstByteStrides_[1];
        uint64_t i0 = beginIter / e1;
        uint64_t i1 = beginIter % e1;
        uint64_t rem = endIter - beginIter;
        while (rem > 0) {
          uint64_t steps = std::min(rem, e1 - i1);
          const unsigned char *sp = srcBytes + i0 * s0 + i1 * s1;
          unsigned char *dp = dstBytes + i0 * d0 + i1 * d1;
          for (uint64_t k = 0; k < steps; ++k, sp += s1, dp += d1)
            std::memcpy(dp, sp, blockBytes);
          rem -= steps;
          i1 = 0;
          ++i0;
        }
        return;
      }

      // General N-D zero-division odometer loop over outerExtents_[0..rank-1).
      std::vector<uint64_t> idx(rank, 0);
      uint64_t tmp = beginIter;
      size_t srcOff = 0, dstOff = 0;
      for (size_t d = rank; d-- > 0;) {
        idx[d] = tmp % outerExtents_[d];
        tmp /= outerExtents_[d];
        srcOff += idx[d] * srcByteStrides_[d];
        dstOff += idx[d] * dstByteStrides_[d];
      }

      const uint64_t innerExt = outerExtents_[rank - 1];
      const size_t innerS = srcByteStrides_[rank - 1];
      const size_t innerD = dstByteStrides_[rank - 1];
      uint64_t rem = endIter - beginIter;
      while (rem > 0) {
        uint64_t runLen = std::min(rem, innerExt - idx[rank - 1]);
        const unsigned char *sp = srcBytes + srcOff;
        unsigned char *dp = dstBytes + dstOff;
        for (uint64_t k = 0; k < runLen; ++k, sp += innerS, dp += innerD)
          std::memcpy(dp, sp, blockBytes);
        rem -= runLen;
        if (rem == 0)
          break;
        // Advance outer odometer from rank - 2 upward.
        srcOff -= idx[rank - 1] * innerS;
        dstOff -= idx[rank - 1] * innerD;
        idx[rank - 1] = 0;
        for (size_t d = rank - 1; d-- > 0;) {
          ++idx[d];
          srcOff += srcByteStrides_[d];
          dstOff += dstByteStrides_[d];
          if (idx[d] < outerExtents_[d])
            break;
          srcOff -= idx[d] * srcByteStrides_[d];
          dstOff -= idx[d] * dstByteStrides_[d];
          idx[d] = 0;
        }
      }
    };

    if (threads == 1) {
      runChunk(0, outerCount_);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(threads);
      uint64_t baseChunk = outerCount_ / threads;
      uint64_t extra = outerCount_ % threads;
      uint64_t cur = 0;
      for (unsigned t = 0; t < threads; ++t) {
        uint64_t len = baseChunk + (t < extra ? 1 : 0);
        uint64_t end = cur + len;
        pool.emplace_back(runChunk, cur, end);
        cur = end;
      }
      for (auto &th : pool)
        th.join();
    }
  } else {
    // Fast LinearLayout / general fallback without per-element heap allocations.
    const uint64_t n = srcLayout_.elementCount();
    const size_t eb = elementBytes_;
    const bool fastBothLinear =
        srcLayout_.isLinearLayout() && dstLayout_.isLinearLayout();
    LinearLayout dstInv;
    if (fastBothLinear) {
      if (!dstLayout_.linearLayout()->inverse(dstInv, error))
        return false;
    }

    std::atomic<bool> failed{false};
    std::mutex errMu;
    std::string firstErr;
    auto runLinearChunk = [&](uint64_t begin, uint64_t end) {
      std::vector<uint64_t> coords;
      std::string localErr;
      for (uint64_t off = begin; off < end; ++off) {
        if (failed.load(std::memory_order_relaxed)) {
          return;
        }
        uint64_t target = 0;
        bool ok = false;
        if (fastBothLinear) {
          uint64_t logicalFlat = 0;
          ok = srcLayout_.linearLayout()->applyFlat(off, logicalFlat, localErr) &&
               dstInv.applyFlat(logicalFlat, target, localErr);
        } else {
          ok = srcLayout_.physicalToLogical(off, coords, localErr) &&
               dstLayout_.logicalToPhysical(coords, target, localErr);
        }
        if (!ok) {
          if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lock(errMu);
            firstErr = localErr.empty() ? "layout coordinate mapping failed" : localErr;
          }
          return;
        }
        std::memcpy(dstBytes + static_cast<size_t>(target) * eb,
                    srcBytes + static_cast<size_t>(off) * eb, eb);
      }
    };

    if (threads == 1) {
      runLinearChunk(0, n);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(threads);
      uint64_t baseChunk = n / threads;
      uint64_t extra = n % threads;
      uint64_t cur = 0;
      for (unsigned t = 0; t < threads; ++t) {
        uint64_t len = baseChunk + (t < extra ? 1 : 0);
        uint64_t end = cur + len;
        pool.emplace_back(runLinearChunk, cur, end);
        cur = end;
      }
      for (auto &th : pool) {
        th.join();
      }
    }
    if (failed.load(std::memory_order_acquire)) {
      error = firstErr;
      return false;
    }
  }

  if (overlaps)
    std::memcpy(destination, staging.data(), totalBytes_);
  return true;
}

// ============================================================================
// End-to-End Hardware-Aware Multi-Phase Layout Planning Engine
// ============================================================================

} // namespace orbit::taskflow
