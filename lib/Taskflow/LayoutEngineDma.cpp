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

} // namespace orbit::taskflow
