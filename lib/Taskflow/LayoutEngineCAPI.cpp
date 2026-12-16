#include "Taskflow/LayoutEngine.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace orbit::taskflow;

namespace {

void copyError(const std::string &err, char *errBuf, size_t errBufLen) {
  if (!errBuf || errBufLen == 0)
    return;
  size_t n = std::min(err.size(), errBufLen - 1);
  std::memcpy(errBuf, err.data(), n);
  errBuf[n] = '\0';
}

bool selectTarget(const char *name, TargetLayoutSpec &out) {
  if (!name)
    return false;
  std::string s(name);
  if (s == "vek280" || s == "xcve2802" || s == "aie-ml") {
    out = TargetLayoutSpec::vek280();
    return true;
  }
  if (s == "npu1" || s == "phoenix") {
    out = TargetLayoutSpec::npu1();
    return true;
  }
  if (s == "npu2" || s == "strix") {
    out = TargetLayoutSpec::npu2();
    return true;
  }
  std::string err;
  if (TargetLayoutSpec::fromJsonFile(s, out, err))
    return true;
  return false;
}

bool buildFactoredLayout(size_t rank, const uint64_t *logicalShape,
                         const uint32_t *factorCountsPerDim,
                         const uint64_t *flatFactors, size_t totalAxes,
                         const uint32_t *axisOrder, PhysicalLayout &out,
                         std::string &error) {
  if (!logicalShape || !factorCountsPerDim || !flatFactors || !axisOrder ||
      rank == 0 || totalAxes == 0) {
    error = "null pointer or zero rank/axes";
    return false;
  }
  std::vector<uint64_t> shape(logicalShape, logicalShape + rank);
  std::vector<std::vector<uint64_t>> dimFactors(rank);
  size_t cursor = 0;
  for (size_t d = 0; d < rank; ++d) {
    uint32_t cnt = factorCountsPerDim[d];
    if (cnt == 0 || cursor + cnt > totalAxes) {
      error = "invalid factor counts per dimension";
      return false;
    }
    dimFactors[d].assign(flatFactors + cursor, flatFactors + cursor + cnt);
    cursor += cnt;
  }
  if (cursor != totalAxes) {
    error = "sum of factorCountsPerDim != totalAxes";
    return false;
  }
  std::vector<size_t> order(totalAxes);
  for (size_t i = 0; i < totalAxes; ++i)
    order[i] = axisOrder[i];
  return PhysicalLayout::createFactored(shape, dimFactors, order, out, error);
}

} // namespace

extern "C" {

// Compile a reusable host packing/unpacking transform handle.
// direction == 0: row-major -> factored layout (pack)
// direction == 1: factored layout -> row-major (unpack)
void *orbit_layout_compile_transform(size_t rank, const uint64_t *logicalShape,
                                     const uint32_t *factorCountsPerDim,
                                     const uint64_t *flatFactors,
                                     size_t totalAxes,
                                     const uint32_t *axisOrder,
                                     size_t elementBytes, int direction,
                                     char *errBuf, size_t errBufLen) {
  std::string err;
  PhysicalLayout targetLayout, rmLayout;
  if (!buildFactoredLayout(rank, logicalShape, factorCountsPerDim, flatFactors,
                           totalAxes, axisOrder, targetLayout, err)) {
    copyError(err, errBuf, errBufLen);
    return nullptr;
  }
  if (!PhysicalLayout::rowMajor(targetLayout.logicalShape(), rmLayout, err)) {
    copyError(err, errBuf, errBufLen);
    return nullptr;
  }
  auto handle = std::make_unique<CompiledLayoutTransform>();
  const PhysicalLayout &src = (direction == 0) ? rmLayout : targetLayout;
  const PhysicalLayout &dst = (direction == 0) ? targetLayout : rmLayout;
  if (!CompiledLayoutTransform::compile(src, dst, elementBytes, *handle, err)) {
    copyError(err, errBuf, errBufLen);
    return nullptr;
  }
  return handle.release();
}

int orbit_layout_exec_transform(const void *handle, const void *src,
                                size_t srcBytes, void *dst, size_t dstBytes,
                                unsigned numThreads, char *errBuf,
                                size_t errBufLen) {
  if (!handle) {
    copyError("null transform handle", errBuf, errBufLen);
    return -1;
  }
  const auto *plan = static_cast<const CompiledLayoutTransform *>(handle);
  std::string err;
  if (!plan->execute(src, srcBytes, dst, dstBytes, err, numThreads)) {
    copyError(err, errBuf, errBufLen);
    return -1;
  }
  return 0;
}

size_t orbit_layout_transform_inner_bytes(const void *handle) {
  if (!handle)
    return 0;
  return static_cast<const CompiledLayoutTransform *>(handle)
      ->innerContiguousBytes();
}

void orbit_layout_destroy_transform(void *handle) {
  delete static_cast<CompiledLayoutTransform *>(handle);
}

// Fast one-shot hardware DMA BD check for a physical walk.
// tileKind: 0 = ShimNOC, 1 = MemTile, 2 = CoreTile.
// Returns 1 if fitsSingleBd, 0 if legal with multi-BD split, -1 if illegal.
int orbit_layout_check_dma_bd(const char *targetName, int tileKind,
                              uint32_t elementBytes, uint64_t offset,
                              size_t walkRank, const uint64_t *sizes,
                              const uint64_t *strides, uint64_t *outRequiredBds,
                              uint64_t *outContiguousRuns,
                              uint64_t *outEffectiveBurstBytes, char *errBuf,
                              size_t errBufLen) {
  TargetLayoutSpec target;
  if (!selectTarget(targetName, target)) {
    copyError("unknown target (expected vek280, npu1, or npu2)", errBuf,
              errBufLen);
    return -2;
  }
  if (!sizes || !strides || walkRank == 0) {
    copyError("invalid walk sizes/strides", errBuf, errBufLen);
    return -2;
  }
  DmaTileKind tk = DmaTileKind::ShimNOC;
  if (tileKind == 1)
    tk = DmaTileKind::MemTile;
  else if (tileKind == 2)
    tk = DmaTileKind::CoreTile;

  AccessPatternWalk walk;
  walk.offset = offset;
  walk.sizes.assign(sizes, sizes + walkRank);
  walk.strides.assign(strides, strides + walkRank);

  DmaBdCheckResult r = checkDmaWalkHardware(walk, elementBytes, tk, target);
  if (outRequiredBds)
    *outRequiredBds = r.requiredBds;
  if (outContiguousRuns)
    *outContiguousRuns = r.contiguousRuns;
  if (outEffectiveBurstBytes)
    *outEffectiveBurstBytes = r.effectiveBurstBytes;
  copyError(r.failureReason, errBuf, errBufLen);
  if (r.fitsSingleBd)
    return 1;
  return r.legal ? 0 : -1;
}

} // extern "C"
