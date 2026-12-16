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
  if (b != 0 && a > kMaxU64 / b)
  {
    return false;
  }
  out = a * b;
  return true;
}

bool isPowerOfTwo(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }

uint32_t log2Exact(uint64_t v) {
  uint32_t bits = 0;
  while (v > 1) {
    v >>= 1;
    ++bits;
  }
  return bits;
}

void computeWalkRunMetrics(const AccessPatternWalk &walk, uint64_t &totalElems,
                           uint64_t &runs, uint64_t &longest) {
  uint64_t total = 1, curRuns = 1, prefix = 1, suffix = 1, curLongest = 1;
  Wide innerLast = 0;
  for (size_t a = walk.sizes.size(); a > 0; --a) {
    uint64_t count = walk.sizes[a - 1];
    if (count <= 1)
      continue;
    uint64_t stride = walk.strides[a - 1];
    bool joins = Wide(stride) == innerLast + 1;
    if (joins) {
      if (curRuns == 1) {
        prefix = suffix = curLongest = total * count;
        curRuns = 1;
      } else {
        curLongest = std::max(curLongest, suffix + prefix);
        curRuns = curRuns * count - (count - 1);
      }
    } else {
      curRuns *= count;
    }
    total *= count;
    innerLast += Wide(count - 1) * stride;
  }
  totalElems = total;
  runs = curRuns;
  longest = curLongest;
}

// Convert a power-of-two integer PhysicalLayout into its exact F2 basis columns
// (physical flat bit -> logical flat bit mask), matching LinearLayout.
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

std::string escapeJson(const std::string &s) {
  std::ostringstream oss;
  for (char c : s) {
    switch (c) {
    case '"':
      oss << "\\\"";
      break;
    case '\\':
      oss << "\\\\";
      break;
    case '\n':
      oss << "\\n";
      break;
    case '\r':
      oss << "\\r";
      break;
    case '\t':
      oss << "\\t";
      break;
    default:
      oss << c;
      break;
    }
  }
  return oss.str();
}

} // namespace

const char *dmaTileKindName(DmaTileKind kind) {
  switch (kind) {
  case DmaTileKind::ShimNOC:
    return "shim_noc";
  case DmaTileKind::MemTile:
    return "mem_tile";
  case DmaTileKind::CoreTile:
    return "core_tile";
  }
  return "unknown";
}

const char *layoutMaterializationPolicyName(LayoutMaterializationPolicy policy) {
  switch (policy) {
  case LayoutMaterializationPolicy::Original:
    return "original";
  case LayoutMaterializationPolicy::DirectPackPerCall:
    return "direct_pack_per_call";
  case LayoutMaterializationPolicy::PersistentPacked:
    return "persistent_packed";
  }
  return "unknown";
}

const DmaBdHardwareLimits &TargetLayoutSpec::limitsFor(DmaTileKind kind) const {
  switch (kind) {
  case DmaTileKind::ShimNOC:
    return shimBd;
  case DmaTileKind::MemTile:
    return memTileBd;
  case DmaTileKind::CoreTile:
    return coreTileBd;
  }
  return shimBd;
}

TargetLayoutSpec TargetLayoutSpec::vek280() {
  TargetLayoutSpec s;
  s.name = "vek280_xcve2802_aie_ml";
  s.columns = 38;
  s.totalRows = 11;
  s.memTileRows = 2;
  s.coreRows = 8;
  // Exact ShimNOC columns from upstream MLIR-AIE VE2802TargetModel.
  s.shimNocColumns = {2, 3, 6, 7, 14, 15, 22, 23, 30, 31, 34, 35};
  s.coreL1Bytes = 65536;
  s.coreBanks = 4;
  s.coreVectorBusBytes = 32;
  s.coreVectorAlignBytes = 32;
  s.memTileL2Bytes = 524288;
  s.memTileBanks = 8;

  // Exact AIE2 BD register widths from AIETargetModel.cpp.
  s.shimBd = {3, 4, 16, 10, 20, 6, 32, 4, 256};
  s.memTileBd = {3, 4, 24, 10, 17, 6, 17, 4, 256}; // 24 per channel parity
  s.coreTileBd = {3, 4, 16, 8, 13, 6, 14, 4, 32};

  // VEK280 LPDDR5 / NoC advisory defaults (user/board calibration overrides).
  s.ddrBandwidthGBs = 40.0;
  s.hostPackBandwidthGBs = 12.0;
  s.bdSetupUs = 0.8;
  s.burstEfficiencyFloor = 0.25;
  return s;
}

TargetLayoutSpec TargetLayoutSpec::npu1() {
  TargetLayoutSpec s;
  s.name = "npu1_phoenix_aie2";
  s.columns = 4;
  s.totalRows = 6;
  s.memTileRows = 1;
  s.coreRows = 4;
  s.shimNocColumns = {0, 1, 2, 3};
  s.coreL1Bytes = 65536;
  s.coreBanks = 4;
  s.coreVectorBusBytes = 32;
  s.coreVectorAlignBytes = 32;
  s.memTileL2Bytes = 524288;
  s.memTileBanks = 8;

  s.shimBd = {3, 4, 16, 10, 20, 6, 32, 4, 256};
  s.memTileBd = {3, 4, 24, 10, 17, 6, 17, 4, 256};
  s.coreTileBd = {3, 4, 16, 8, 13, 6, 14, 4, 32};

  s.ddrBandwidthGBs = 25.0;
  s.hostPackBandwidthGBs = 14.0;
  s.bdSetupUs = 1.0;
  s.burstEfficiencyFloor = 0.25;
  return s;
}

TargetLayoutSpec TargetLayoutSpec::npu2() {
  TargetLayoutSpec s;
  s.name = "npu2_strix_aie2p";
  s.columns = 8;
  s.totalRows = 6;
  s.memTileRows = 1;
  s.coreRows = 4;
  s.shimNocColumns = {0, 1, 2, 3, 4, 5, 6, 7};
  s.coreL1Bytes = 65536;
  s.coreBanks = 4;
  s.coreVectorBusBytes = 32;
  s.coreVectorAlignBytes = 64; // 512-bit vector align on AIE2P
  s.memTileL2Bytes = 524288;
  s.memTileBanks = 8;

  s.shimBd = {3, 4, 16, 10, 20, 6, 32, 4, 512};
  s.memTileBd = {3, 4, 24, 10, 17, 6, 17, 4, 512};
  s.coreTileBd = {3, 4, 16, 8, 13, 6, 14, 4, 64};

  s.ddrBandwidthGBs = 35.0;
  s.hostPackBandwidthGBs = 16.0;
  s.bdSetupUs = 0.9;
  s.burstEfficiencyFloor = 0.25;
  return s;
}

bool TargetLayoutSpec::fromJsonFile(const std::string &path,
                                    TargetLayoutSpec &out,
                                    std::string &error) {
  std::ifstream ifs(path);
  if (!ifs) {
    error = "Failed to open target architecture JSON: " + path;
    return false;
  }
  std::string text((std::istreambuf_iterator<char>(ifs)),
                   std::istreambuf_iterator<char>());
  size_t firstNonWs = text.find_first_not_of(" \t\r\n");
  size_t lastNonWs = text.find_last_not_of(" \t\r\n");
  if (firstNonWs == std::string::npos || text[firstNonWs] != '{' ||
      text[lastNonWs] != '}') {
    error = "Malformed target architecture JSON (expected JSON object): " + path;
    return false;
  }

  auto findNum = [&](const std::string &key, double &val) -> bool {
    std::string pat = "\"" + key + "\"";
    size_t pos = text.find(pat);
    if (pos == std::string::npos)
    {
      return false;
    }
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos)
    {
      return false;
    }
    ++pos;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n')) {
      ++pos;
    }
    char *endPtr = nullptr;
    double parsed = std::strtod(text.c_str() + pos, &endPtr);
    if (endPtr == text.c_str() + pos)
    {
      return false;
    }
    val = parsed;
    return true;
  };
  auto findStr = [&](const std::string &key, std::string &val) -> bool {
    std::string pat = "\"" + key + "\"";
    size_t pos = text.find(pat);
    if (pos == std::string::npos)
    {
      return false;
    }
    pos = text.find(':', pos + pat.size());
    if (pos == std::string::npos)
    {
      return false;
    }
    size_t q1 = text.find('"', pos + 1);
    if (q1 == std::string::npos)
    {
      return false;
    }
    size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos)
    {
      return false;
    }
    val = text.substr(q1 + 1, q2 - q1 - 1);
    return true;
  };

  out = TargetLayoutSpec::npu1();
  std::string name;
  if (findStr("name", name) && !name.empty())
  {
    out.name = name;
  } else {
    out.name = path;
  }

  double cols = 0, rows = 0;
  if (!findNum("array_cols", cols) || !std::isfinite(cols) || cols <= 0 ||
      cols > 1024.0 || !findNum("array_rows", rows) || !std::isfinite(rows) ||
      rows <= 0 || rows > 1024.0) {
    error = "Target architecture JSON missing valid array_cols/array_rows (1..1024): " +
            path;
    return false;
  }
  out.columns = static_cast<uint32_t>(cols);
  out.coreRows = static_cast<uint32_t>(rows);
  out.memTileRows = (out.columns >= 16) ? 2u : 1u;
  out.totalRows = 1u + out.memTileRows + out.coreRows;
  out.shimNocColumns.clear();
  for (uint32_t c = 0; c < out.columns; ++c)
    out.shimNocColumns.push_back(c);

  double bwBpMs = 0;
  if (findNum("bandwidth_bytes_per_ms", bwBpMs) && bwBpMs > 0)
    out.ddrBandwidthGBs = bwBpMs / 1e6;
  double maxDims = 0;
  if (findNum("max_dims", maxDims) && maxDims >= 2) {
    out.shimBd.maxTotalDims = static_cast<uint32_t>(maxDims);
    out.shimBd.maxInnerDims = std::max<uint32_t>(1u, out.shimBd.maxTotalDims - 1u);
  }
  double maxStride = 0;
  if (findNum("max_stride_bytes", maxStride) && maxStride > 0) {
    uint64_t words = static_cast<uint64_t>(maxStride) / 4ULL;
    uint32_t bits = 0;
    while ((uint64_t(1) << bits) < words && bits < 32)
      ++bits;
    if (bits > 0)
      out.shimBd.stepBits = bits;
  }
  return true;
}

AccessPatternWalk foldAffineWalk(const AccessPatternWalk &walk) {
  AccessPatternWalk folded;
  folded.offset = walk.offset;
  if (walk.sizes.size() != walk.strides.size() || walk.sizes.empty())
    return folded;

  // Step 1: Drop unit dimensions (size == 1).
  std::vector<uint64_t> sizes, strides;
  for (size_t i = 0; i < walk.sizes.size(); ++i) {
    if (walk.sizes[i] == 1)
      continue;
    sizes.push_back(walk.sizes[i]);
    strides.push_back(walk.strides[i]);
  }
  if (sizes.empty()) {
    folded.sizes = {1};
    folded.strides = {0};
    return folded;
  }

  // Step 2: Merge adjacent axes where outer stride == inner_size * inner_stride
  // (exact stream equality) or both strides are zero (pure scalar repeat).
  std::vector<uint64_t> outSizes, outStrides;
  outSizes.push_back(sizes[0]);
  outStrides.push_back(strides[0]);
  for (size_t i = 1; i < sizes.size(); ++i) {
    uint64_t prevSize = outSizes.back();
    uint64_t prevStride = outStrides.back();
    uint64_t curSize = sizes[i];
    uint64_t curStride = strides[i];

    bool canMergeZero = (prevStride == 0 && curStride == 0);
    bool canMergeContig =
        (curStride > 0 && Wide(prevStride) == Wide(curSize) * curStride);
    uint64_t mergedSize = 0;
    if ((canMergeZero || canMergeContig) &&
        safeMulU64(prevSize, curSize, mergedSize)) {
      outSizes.back() = mergedSize;
      outStrides.back() = curStride;
    } else {
      outSizes.push_back(curSize);
      outStrides.push_back(curStride);
    }
  }
  folded.sizes = std::move(outSizes);
  folded.strides = std::move(outStrides);
  return folded;
}

DmaBdCheckResult checkDmaWalkHardware(const AccessPatternWalk &physicalWalk,
                                      uint32_t elementBytes,
                                      DmaTileKind tileKind,
                                      const TargetLayoutSpec &target) {
  DmaBdCheckResult res;
  const auto &lim = target.limitsFor(tileKind);
  if (elementBytes == 0 || physicalWalk.sizes.empty() ||
      physicalWalk.sizes.size() != physicalWalk.strides.size()) {
    res.failureReason = "invalid walk rank or zero elementBytes";
    return res;
  }
  for (uint64_t s : physicalWalk.sizes) {
    if (s == 0) {
      res.failureReason = "walk contains zero extent";
      return res;
    }
  }

  AccessPatternWalk folded = foldAffineWalk(physicalWalk);
  res.foldedOffsetElements = folded.offset;
  res.foldedSizes = folded.sizes;
  res.foldedStrides = folded.strides;
  computeWalkRunMetrics(folded, res.totalElements, res.contiguousRuns,
                        res.longestContiguousRunElements);

  if (Wide(res.totalElements) * elementBytes > kMaxU64) {
    res.failureReason = "total transfer byte count overflows uint64_t";
    return res;
  }
  res.totalBytes = res.totalElements * elementBytes;

  // Effective burst size is bounded by the longest contiguous run in bytes and
  // the tile's hardware max burst length.
  uint64_t runBytes = res.longestContiguousRunElements * elementBytes;
  res.effectiveBurstBytes =
      std::min<uint64_t>(std::max<uint64_t>(runBytes, elementBytes),
                         lim.maxBurstBytes);

  // Alignment check (AIE2 DMA operates in 32-bit / 4-byte word granularity).
  const uint32_t align = lim.addressAlignBytes;
  if ((Wide(folded.offset) * elementBytes) % align != 0) {
    res.failureReason =
        "buffer offset is not " + std::to_string(align) + "-byte aligned";
    return res;
  }

  // Convert folded walk into 32-bit word dimensions:
  // Innermost contiguous axis (stride == 1) packs elements into 32-bit words.
  size_t dims = folded.sizes.size();
  std::vector<uint64_t> wordSizes(dims, 0);
  std::vector<uint64_t> wordStrides(dims, 0);

  if (elementBytes < align) {
    if (align % elementBytes != 0) {
      res.failureReason = "element size does not evenly divide 4-byte DMA word";
      return res;
    }
    const uint32_t elemsPerWord = align / elementBytes;
    // Innermost axis must be unit-stride and a multiple of elemsPerWord.
    if (folded.strides.back() != 1) {
      if (folded.sizes.back() == 1 && folded.strides.back() == 0) {
        res.failureReason =
            "single sub-word element transfer is not 4-byte aligned";
        return res;
      }
      res.failureReason =
          "innermost stride != 1 on sub-32bit element cannot encode in 32-bit word DMA";
      return res;
    }
    if (folded.sizes.back() % elemsPerWord != 0) {
      res.failureReason =
          "innermost contiguous extent is not a multiple of 4-byte DMA word";
      return res;
    }
    wordSizes.back() = folded.sizes.back() / elemsPerWord;
    wordStrides.back() = 1;
    for (size_t i = 0; i + 1 < dims; ++i) {
      wordSizes[i] = folded.sizes[i];
      if (folded.strides[i] % elemsPerWord != 0) {
        res.failureReason = "dimension " + std::to_string(i) +
                            " stride (" + std::to_string(folded.strides[i]) +
                            " elems) is not 4-byte aligned";
        return res;
      }
      wordStrides[i] = folded.strides[i] / elemsPerWord;
    }
  } else {
    if (elementBytes % align != 0) {
      res.failureReason = "element size is not a multiple of 4-byte DMA word";
      return res;
    }
    const uint32_t wordsPerElem = elementBytes / align;
    for (size_t i = 0; i < dims; ++i) {
      wordSizes[i] = folded.sizes[i];
      if (!safeMulU64(folded.strides[i], wordsPerElem, wordStrides[i])) {
        res.failureReason = "word stride overflows uint64_t";
        return res;
      }
    }
    // If innermost is contiguous elements, convert to words so d0_stride == 1.
    // Otherwise for strided multi-word elements, append an explicit inner word dim.
    if (wordsPerElem > 1) {
      if (folded.strides.back() == 1) {
        if (!safeMulU64(wordSizes.back(), wordsPerElem, wordSizes.back())) {
          res.failureReason = "word extent overflows uint64_t";
          return res;
        }
        wordStrides.back() = 1;
      } else {
        wordSizes.push_back(wordsPerElem);
        wordStrides.push_back(1);
        dims = wordSizes.size();
      }
    }
  }

  // Helper to check if a suffix [startIdx .. dims) fits in a single hardware BD.
  auto checkSingleBdSuffix = [&](size_t startIdx, std::string &why) -> bool {
    const size_t rem = dims - startIdx;
    if (rem > lim.maxTotalDims) {
      why = "folded walk has " + std::to_string(rem) +
            " dims, exceeding hardware limit " +
            std::to_string(lim.maxTotalDims);
      return false;
    }
    // Check buffer length of inner dimensions (all dims except optional 4th
    // outer iteration dim).
    size_t innerBegin = startIdx;
    if (rem == lim.maxTotalDims) {
      uint64_t iterSz = wordSizes[startIdx];
      uint64_t iterSt = wordStrides[startIdx];
      if (iterSz > lim.maxIterSize()) {
        why = "iteration_size " + std::to_string(iterSz) +
              " exceeds hardware limit " + std::to_string(lim.maxIterSize());
        return false;
      }
      if (iterSt > lim.maxStepWords()) {
        why = "iteration_stride " + std::to_string(iterSt) +
              " words exceeds hardware " + std::to_string(lim.stepBits) +
              "-bit limit " + std::to_string(lim.maxStepWords());
        return false;
      }
      innerBegin = startIdx + 1;
    }

    Wide innerWords = 1;
    for (size_t i = innerBegin; i < dims; ++i)
      innerWords *= wordSizes[i];
    if (innerWords > lim.maxBufferLenWords()) {
      why = "BD buffer_length " + std::to_string(uint64_t(innerWords)) +
            " words exceeds hardware limit " +
            std::to_string(lim.maxBufferLenWords());
      return false;
    }

    // Innermost dims from right (d0, d1, d2).
    // Note: The outermost inner dim's extent is carried by buffer_length, so
    // only dims strictly below it require d0_size/d1_size wrap encoding!
    const size_t innerDims = dims - innerBegin;
    for (size_t k = 0; k < innerDims; ++k) {
      size_t idx = dims - 1 - k;
      uint64_t st = wordStrides[idx];
      uint64_t sz = wordSizes[idx];
      if (st > lim.maxStepWords()) {
        why = "d" + std::to_string(k) + "_stride " + std::to_string(st) +
              " words exceeds hardware " + std::to_string(lim.stepBits) +
              "-bit limit " + std::to_string(lim.maxStepWords());
        return false;
      }
      if (k + 1 < innerDims && sz > lim.maxWrapWords()) {
        why = "d" + std::to_string(k) + "_wrap " + std::to_string(sz) +
              " exceeds hardware " + std::to_string(lim.wrapBits) +
              "-bit limit " + std::to_string(lim.maxWrapWords());
        return false;
      }
    }
    return true;
  };

  std::string singleWhy;
  if (checkSingleBdSuffix(0, singleWhy)) {
    res.legal = true;
    res.fitsSingleBd = true;
    res.requiredBds = 1;
    return res;
  }

  // Does not fit in a single BD; check if unrolling outermost dimension(s)
  // produces a bounded multi-BD split within the tile's BD pool.
  res.failureReason = singleWhy;
  res.fitsSingleBd = false;
  uint64_t splitBds = 1;
  for (size_t startIdx = 1; startIdx < dims; ++startIdx) {
    if (!safeMulU64(splitBds, wordSizes[startIdx - 1], splitBds)) {
      res.requiredBds = 0;
      res.legal = false;
      return res;
    }
    std::string suffixWhy;
    if (checkSingleBdSuffix(startIdx, suffixWhy)) {
      res.requiredBds = splitBds;
      res.legal = (splitBds <= lim.numBds);
      if (!res.legal) {
        res.failureReason =
            singleWhy + " (multi-BD unroll needs " + std::to_string(splitBds) +
            " BDs > tile limit " + std::to_string(lim.numBds) + ")";
      }
      return res;
    }
  }
  res.legal = false;
  res.requiredBds = 0;
  return res;
}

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

bool planTensorLayouts(const std::vector<uint64_t> &logicalShape,
                       uint32_t elementBytes,
                       const std::vector<LayoutConsumerPhase> &phases,
                       const TargetLayoutSpec &target,
                       const LayoutEngineOptions &options,
                       LayoutEnginePlanResult &out, std::string &error) {
  out = {};
  error.clear();
  if (logicalShape.empty() || elementBytes == 0 || phases.empty())
    return fail(error, "layout engine requires nonempty shape, positive elementBytes, and >=1 consumer phase");

  uint64_t elemCount = 1;
  for (uint64_t d : logicalShape) {
    if (d == 0 || !safeMulU64(elemCount, d, elemCount))
      return fail(error, "logical shape empty or overflows uint64_t");
  }
  uint64_t tensorBytes = 0;
  if (!safeMulU64(elemCount, elementBytes, tensorBytes))
    return fail(error, "tensor byte size overflows uint64_t");

  // Flatten all walks across all consumer phases while recording phase ranges.
  std::vector<AccessPatternWalk> allWalks;
  std::vector<std::pair<size_t, size_t>> phaseRanges;
  uint64_t totalInvocations = 0;
  for (const auto &phase : phases) {
    if (phase.walks.empty() || phase.invocations == 0)
      return fail(error, "consumer phase '" + phase.name +
                             "' must have >=1 walk and >=1 invocation");
    size_t begin = allWalks.size();
    for (const auto &w : phase.walks)
      allWalks.push_back(w);
    phaseRanges.emplace_back(begin, allWalks.size());
    if (totalInvocations > kMaxU64 - phase.invocations)
      return fail(error, "total invocation count overflows uint64_t");
    totalInvocations += phase.invocations;
  }

  AccessPatternLayoutResult proposals;
  if (!generateAccessPatternLayouts(logicalShape, allWalks,
                                    options.proposalOptions, proposals, error))
    return false;

  out.targetName = target.name;
  out.logicalShape = logicalShape;
  out.elementBytes = elementBytes;
  out.tensorBytes = tensorBytes;
  out.inferredDimensionFactors = proposals.dimensionFactors;
  out.proposalDomainComplete = proposals.complete;
  out.candidatesExamined = proposals.candidates.size();
  out.diagnostics = proposals.diagnostics;

  const double packBW = options.measuredPackBandwidthGBs > 0.0
                            ? options.measuredPackBandwidthGBs
                            : target.hostPackBandwidthGBs;
  const double packOnceMs =
      (packBW > 0.0) ? (static_cast<double>(tensorBytes) / (packBW * 1e6)) : 0.0;
  const double ddrBW = std::max(target.ddrBandwidthGBs, 1e-6);

  // Evaluate each proposed layout against every consumer phase and hardware BD
  // limits.
  std::vector<LayoutCandidatePlan> evaluated;
  evaluated.reserve(proposals.candidates.size());

  for (size_t idx = 0; idx < proposals.candidates.size(); ++idx) {
    const auto &cand = proposals.candidates[idx];
    LayoutCandidatePlan plan;
    plan.id = (idx == 0) ? "baseline-row-major"
                         : ("layout-cand-" + std::to_string(idx));
    plan.layout = cand.layout;
    plan.dimensionFactors = proposals.dimensionFactors;
    plan.axisOrder = cand.axisOrder;
    plan.isRowMajor = cand.layout.isRowMajor();
    plan.allPhasesAffine = true;
    plan.allPhasesHardwareLegal = true;
    plan.allPhasesFitSingleBd = true;

    double totalHorizonDmaMs = 0.0;
    for (size_t p = 0; p < phases.size(); ++p) {
      const auto &phase = phases[p];
      const auto [wBegin, wEnd] = phaseRanges[p];
      PhaseLayoutEvaluation pe;
      pe.phaseName = phase.name;
      pe.dmaTile = phase.dmaTile;
      pe.invocations = phase.invocations;
      pe.allWalksAffine = true;
      pe.allWalksHardwareLegal = true;
      pe.allWalksFitSingleBd = true;
      pe.minEffectiveBurstBytes = kMaxU64;

      const auto &tileLim = target.limitsFor(phase.dmaTile);
      double phasePerCallDmaMs = 0.0;

      for (size_t w = wBegin; w < wEnd; ++w) {
        const auto &mapped = cand.walks[w];
        pe.mappedWalks.push_back(mapped);
        AccessPatternWalk physWalk;
        physWalk.offset = mapped.offset;
        physWalk.sizes = allWalks[w].sizes;
        physWalk.strides = mapped.strides;

        DmaBdCheckResult bd = checkDmaWalkHardware(physWalk, elementBytes,
                                                   phase.dmaTile, target);
        bool walkOk = options.allowMultiBdSplit ? bd.legal : bd.fitsSingleBd;
        if (!walkOk) {
          pe.allWalksHardwareLegal = false;
          if (pe.firstFailureReason.empty())
            pe.firstFailureReason = bd.failureReason;
        }
        if (!bd.fitsSingleBd)
          pe.allWalksFitSingleBd = false;
        pe.totalRequiredBds += bd.requiredBds;
        pe.totalContiguousRuns += bd.contiguousRuns;
        pe.minEffectiveBurstBytes =
            std::min(pe.minEffectiveBurstBytes, bd.effectiveBurstBytes);

        // Hardware-grounded advisory DMA time model:
        // Effective bandwidth degrades when contiguous run < maxBurstBytes, plus
        // per-BD setup overhead.
        double burstFrac =
            tileLim.maxBurstBytes > 0
                ? std::min(1.0, static_cast<double>(bd.effectiveBurstBytes) /
                                    tileLim.maxBurstBytes)
                : 1.0;
        double eff = target.burstEfficiencyFloor +
                     (1.0 - target.burstEfficiencyFloor) * burstFrac;
        double transferMs =
            static_cast<double>(bd.totalBytes) / (ddrBW * eff * 1e6);
        double bdCount = static_cast<double>(std::max<uint64_t>(bd.requiredBds, 1));
        double bdSetupMs = (bdCount * target.bdSetupUs) * 1e-3;
        phasePerCallDmaMs += transferMs + bdSetupMs;
        pe.bdChecks.push_back(std::move(bd));
      }
      if (pe.minEffectiveBurstBytes == kMaxU64)
        pe.minEffectiveBurstBytes = 0;

      pe.estimatedPerCallDmaMs = phasePerCallDmaMs;
      totalHorizonDmaMs += phasePerCallDmaMs * static_cast<double>(phase.invocations);
      plan.totalContiguousRuns += pe.totalContiguousRuns;
      plan.totalRequiredBds += pe.totalRequiredBds;
      if (!pe.allWalksHardwareLegal)
        plan.allPhasesHardwareLegal = false;
      if (!pe.allWalksFitSingleBd)
        plan.allPhasesFitSingleBd = false;
      plan.phases.push_back(std::move(pe));
    }

    plan.estimatedTotalDmaMs = totalHorizonDmaMs;
    plan.estimatedPackOnceMs = plan.isRowMajor ? 0.0 : packOnceMs;
    plan.estimatedDirectPackPerCallMs = plan.isRowMajor ? 0.0 : packOnceMs;

    if (idx == 0) {
      out.baselineHardwareLegal = plan.allPhasesHardwareLegal;
      for (const auto &pe : plan.phases) {
        if (!pe.firstFailureReason.empty()) {
          out.baselineFailureReason = pe.phaseName + ": " + pe.firstFailureReason;
          break;
        }
      }
    }

    if (!plan.allPhasesHardwareLegal) {
      ++out.candidatesHardwareRejected;
      plan.recommendedPolicy = plan.isRowMajor
                                   ? LayoutMaterializationPolicy::Original
                                   : LayoutMaterializationPolicy::PersistentPacked;
      plan.estimatedTotalHorizonMs = std::numeric_limits<double>::infinity();
      plan.summary = "hardware-illegal";
      evaluated.push_back(std::move(plan));
      continue;
    }

    // Choose best materialization policy under capacity and invocation horizon.
    if (plan.isRowMajor) {
      plan.recommendedPolicy = LayoutMaterializationPolicy::Original;
      plan.persistentExtraBytes = 0;
      plan.estimatedTotalHorizonMs = totalHorizonDmaMs;
      plan.summary = "original row-major (zero pack, zero extra RAM)";
    } else {
      bool canPersist = options.immutableTensor && options.allowPersistentPacked &&
                        (!options.extraMemoryBudgetBytes.has_value() ||
                         tensorBytes <= *options.extraMemoryBudgetBytes);
      bool canDirect = options.allowDirectPackPerCall;

      double persistCost = canPersist
                               ? (packOnceMs + totalHorizonDmaMs)
                               : std::numeric_limits<double>::infinity();
      double directCost =
          canDirect ? (packOnceMs * static_cast<double>(totalInvocations) +
                       totalHorizonDmaMs)
                    : std::numeric_limits<double>::infinity();

      if (canPersist && persistCost <= directCost) {
        plan.recommendedPolicy = LayoutMaterializationPolicy::PersistentPacked;
        plan.persistentExtraBytes = tensorBytes;
        plan.estimatedTotalHorizonMs = persistCost;
        plan.summary = "persistent packed BO (pack once, reused across " +
                       std::to_string(totalInvocations) + " calls)";
      } else if (canDirect) {
        plan.recommendedPolicy = LayoutMaterializationPolicy::DirectPackPerCall;
        plan.persistentExtraBytes = 0;
        plan.estimatedTotalHorizonMs = directCost;
        plan.summary = "direct-to-BO pack per call (zero persistent extra RAM)";
      } else {
        plan.allPhasesHardwareLegal = false;
        ++out.candidatesHardwareRejected;
        plan.estimatedTotalHorizonMs = std::numeric_limits<double>::infinity();
        plan.summary = "exceeds extraMemoryBudgetBytes and direct pack disabled";
      }
    }
    evaluated.push_back(std::move(plan));
  }

  // Compute breakeven invocation counts against baseline if baseline is legal.
  const double baselinePerCallDma =
      (!evaluated.empty() && out.baselineHardwareLegal && totalInvocations > 0)
          ? (evaluated[0].estimatedTotalDmaMs /
             static_cast<double>(totalInvocations))
          : 0.0;
  for (auto &plan : evaluated) {
    if (!plan.isRowMajor && plan.allPhasesHardwareLegal &&
        out.baselineHardwareLegal && totalInvocations > 0) {
      double candPerCallDma =
          plan.estimatedTotalDmaMs / static_cast<double>(totalInvocations);
      double saving = baselinePerCallDma - candPerCallDma;
      if (saving > 1e-9 && plan.estimatedPackOnceMs > 0.0) {
        plan.persistentBreakevenInvocations = static_cast<uint64_t>(
            std::ceil(plan.estimatedPackOnceMs / saving));
      }
    }
  }

  // Keep baseline at index 0 for transparent comparison; sort remaining
  // candidates with hardware-legal plans first, then lowest estimated horizon
  // cost, then fewest BDs, fewest contiguous runs, and axis order.
  std::vector<LayoutCandidatePlan> ordered;
  if (!evaluated.empty()) {
    ordered.push_back(std::move(evaluated[0]));
    std::vector<LayoutCandidatePlan> rest(
        std::make_move_iterator(evaluated.begin() + 1),
        std::make_move_iterator(evaluated.end()));
    std::stable_sort(
        rest.begin(), rest.end(),
        [](const LayoutCandidatePlan &a, const LayoutCandidatePlan &b) {
          if (a.allPhasesHardwareLegal != b.allPhasesHardwareLegal)
            return a.allPhasesHardwareLegal;
          if (a.allPhasesHardwareLegal) {
            if (std::abs(a.estimatedTotalHorizonMs -
                         b.estimatedTotalHorizonMs) > 1e-9)
              return a.estimatedTotalHorizonMs < b.estimatedTotalHorizonMs;
            if (a.totalRequiredBds != b.totalRequiredBds)
              return a.totalRequiredBds < b.totalRequiredBds;
            if (a.totalContiguousRuns != b.totalContiguousRuns)
              return a.totalContiguousRuns < b.totalContiguousRuns;
          }
          return a.axisOrder < b.axisOrder;
        });

    size_t maxRest = options.maxReturnedCandidates > 0
                         ? options.maxReturnedCandidates - 1
                         : rest.size();
    for (size_t i = 0; i < rest.size() && i < maxRest; ++i) {
      if (options.requireHardwareLegal && !rest[i].allPhasesHardwareLegal)
        continue;
      ordered.push_back(std::move(rest[i]));
    }
  }

  // Pick overall best legal candidate (including baseline if it wins!).
  out.hasBestPlan = false;
  double bestCost = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < ordered.size(); ++i) {
    if (!ordered[i].allPhasesHardwareLegal)
      continue;
    if (!out.hasBestPlan || ordered[i].estimatedTotalHorizonMs < bestCost - 1e-9 ||
        (std::abs(ordered[i].estimatedTotalHorizonMs - bestCost) <= 1e-9 &&
         ordered[i].totalRequiredBds <
             ordered[out.bestCandidateIndex].totalRequiredBds)) {
      out.hasBestPlan = true;
      out.bestCandidateIndex = i;
      bestCost = ordered[i].estimatedTotalHorizonMs;
    }
  }

  out.candidates = std::move(ordered);
  return true;
}

std::string formatLayoutPlanJson(const LayoutEnginePlanResult &plan,
                                 const TargetLayoutSpec &target) {
  std::ostringstream o;
  o << std::fixed << std::setprecision(4);
  o << "{\n";
  o << "  \"schema\": \"orbit.layout-engine-plan.v1\",\n";
  o << "  \"target\": {\n";
  o << "    \"name\": \"" << escapeJson(target.name) << "\",\n";
  o << "    \"columns\": " << target.columns << ",\n";
  o << "    \"total_rows\": " << target.totalRows << ",\n";
  o << "    \"mem_tile_rows\": " << target.memTileRows << ",\n";
  o << "    \"core_rows\": " << target.coreRows << ",\n";
  o << "    \"shim_noc_columns\": [";
  for (size_t i = 0; i < target.shimNocColumns.size(); ++i)
    o << (i ? ", " : "") << target.shimNocColumns[i];
  o << "],\n";
  o << "    \"shim_bd_step_bits\": " << target.shimBd.stepBits << ",\n";
  o << "    \"shim_bd_wrap_bits\": " << target.shimBd.wrapBits << ",\n";
  o << "    \"shim_bd_max_burst_bytes\": " << target.shimBd.maxBurstBytes << "\n";
  o << "  },\n";
  o << "  \"logical_shape\": [";
  for (size_t i = 0; i < plan.logicalShape.size(); ++i)
    o << (i ? ", " : "") << plan.logicalShape[i];
  o << "],\n";
  o << "  \"element_bytes\": " << plan.elementBytes << ",\n";
  o << "  \"tensor_bytes\": " << plan.tensorBytes << ",\n";
  o << "  \"proposal_domain_complete\": "
    << (plan.proposalDomainComplete ? "true" : "false") << ",\n";
  o << "  \"candidates_examined\": " << plan.candidatesExamined << ",\n";
  o << "  \"candidates_hardware_rejected\": " << plan.candidatesHardwareRejected
    << ",\n";
  o << "  \"baseline_hardware_legal\": "
    << (plan.baselineHardwareLegal ? "true" : "false") << ",\n";
  o << "  \"baseline_failure_reason\": \""
    << escapeJson(plan.baselineFailureReason) << "\",\n";
  o << "  \"has_best_plan\": " << (plan.hasBestPlan ? "true" : "false")
    << ",\n";
  o << "  \"best_candidate_index\": " << plan.bestCandidateIndex << ",\n";
  o << "  \"candidates\": [\n";
  for (size_t i = 0; i < plan.candidates.size(); ++i) {
    const auto &c = plan.candidates[i];
    o << "    {\n";
    o << "      \"id\": \"" << escapeJson(c.id) << "\",\n";
    o << "      \"is_row_major\": " << (c.isRowMajor ? "true" : "false")
      << ",\n";
    o << "      \"all_phases_hardware_legal\": "
      << (c.allPhasesHardwareLegal ? "true" : "false") << ",\n";
    o << "      \"all_phases_fit_single_bd\": "
      << (c.allPhasesFitSingleBd ? "true" : "false") << ",\n";
    o << "      \"axis_factors\": [";
    for (size_t d = 0; d < c.dimensionFactors.size(); ++d) {
      o << (d ? ", [" : "[");
      for (size_t f = 0; f < c.dimensionFactors[d].size(); ++f)
        o << (f ? ", " : "") << c.dimensionFactors[d][f];
      o << "]";
    }
    o << "],\n";
    o << "      \"axis_order\": [";
    for (size_t a = 0; a < c.axisOrder.size(); ++a)
      o << (a ? ", " : "") << c.axisOrder[a];
    o << "],\n";
    o << "      \"physical_shape\": [";
    const auto &ps = c.layout.physicalShape();
    for (size_t a = 0; a < ps.size(); ++a)
      o << (a ? ", " : "") << ps[a];
    o << "],\n";
    o << "      \"recommended_policy\": \""
      << layoutMaterializationPolicyName(c.recommendedPolicy) << "\",\n";
    o << "      \"total_contiguous_runs\": " << c.totalContiguousRuns << ",\n";
    o << "      \"total_required_bds\": " << c.totalRequiredBds << ",\n";
    o << "      \"persistent_extra_bytes\": " << c.persistentExtraBytes << ",\n";
    o << "      \"estimated_pack_once_ms\": " << c.estimatedPackOnceMs << ",\n";
    o << "      \"estimated_total_dma_ms\": " << c.estimatedTotalDmaMs << ",\n";
    o << "      \"estimated_total_horizon_ms\": ";
    if (std::isfinite(c.estimatedTotalHorizonMs))
      o << c.estimatedTotalHorizonMs;
    else
      o << "null";
    o << ",\n";
    o << "      \"persistent_breakeven_invocations\": ";
    if (c.persistentBreakevenInvocations.has_value())
      o << *c.persistentBreakevenInvocations;
    else
      o << "null";
    o << ",\n";
    o << "      \"summary\": \"" << escapeJson(c.summary) << "\",\n";
    o << "      \"phases\": [\n";
    for (size_t p = 0; p < c.phases.size(); ++p) {
      const auto &pe = c.phases[p];
      o << "        {\n";
      o << "          \"name\": \"" << escapeJson(pe.phaseName) << "\",\n";
      o << "          \"dma_tile\": \"" << dmaTileKindName(pe.dmaTile) << "\",\n";
      o << "          \"invocations\": " << pe.invocations << ",\n";
      o << "          \"hardware_legal\": "
        << (pe.allWalksHardwareLegal ? "true" : "false") << ",\n";
      o << "          \"total_required_bds\": " << pe.totalRequiredBds << ",\n";
      o << "          \"total_contiguous_runs\": " << pe.totalContiguousRuns
        << ",\n";
      o << "          \"min_effective_burst_bytes\": "
        << pe.minEffectiveBurstBytes << ",\n";
      o << "          \"estimated_per_call_dma_ms\": "
        << pe.estimatedPerCallDmaMs << ",\n";
      o << "          \"first_failure_reason\": \""
        << escapeJson(pe.firstFailureReason) << "\",\n";
      o << "          \"folded_walks\": [\n";
      for (size_t w = 0; w < pe.bdChecks.size(); ++w) {
        const auto &bd = pe.bdChecks[w];
        o << "            {\"offset\": " << bd.foldedOffsetElements
          << ", \"sizes\": [";
        for (size_t k = 0; k < bd.foldedSizes.size(); ++k)
          o << (k ? ", " : "") << bd.foldedSizes[k];
        o << "], \"strides\": [";
        for (size_t k = 0; k < bd.foldedStrides.size(); ++k)
          o << (k ? ", " : "") << bd.foldedStrides[k];
        o << "], \"fits_single_bd\": " << (bd.fitsSingleBd ? "true" : "false")
          << ", \"required_bds\": " << bd.requiredBds
          << ", \"contiguous_runs\": " << bd.contiguousRuns << "}";
        o << (w + 1 < pe.bdChecks.size() ? ",\n" : "\n");
      }
      o << "          ]\n";
      o << "        }" << (p + 1 < c.phases.size() ? ",\n" : "\n");
    }
    o << "      ]\n";
    o << "    }" << (i + 1 < plan.candidates.size() ? ",\n" : "\n");
  }
  o << "  ]\n";
  o << "}\n";
  return o.str();
}

} // namespace orbit::taskflow
