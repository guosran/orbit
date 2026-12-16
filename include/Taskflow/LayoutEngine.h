#ifndef ORBIT_TASKFLOW_LAYOUT_ENGINE_H
#define ORBIT_TASKFLOW_LAYOUT_ENGINE_H

#include "Taskflow/AccessPatternLayout.h"
#include "Taskflow/LinearLayout.h"
#include "Taskflow/PhysicalLayout.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace orbit::taskflow {

enum class DmaTileKind { ShimNOC, MemTile, CoreTile };

const char *dmaTileKindName(DmaTileKind kind);

// Hardware register limits for a single tile DMA buffer descriptor (in 32-bit
// words, matching upstream MLIR-AIE AIETargetModel::getDmaBdLayout).
struct DmaBdHardwareLimits {
  uint32_t maxInnerDims = 3;    // d0, d1, d2 (plus optional outer iteration)
  uint32_t maxTotalDims = 4;    // inner dims + iteration dim
  uint32_t numBds = 16;         // total BDs on tile (or per-parity pool)
  uint32_t wrapBits = 10;       // d0_size, d1_size bit width (words)
  uint32_t stepBits = 20;       // d0/d1/d2/iter stride bit width (words)
  uint32_t iterSizeBits = 6;    // iteration_size bit width
  uint32_t bufferLenBits = 32;  // buffer_length bit width (words)
  uint32_t addressAlignBytes = 4;
  uint32_t maxBurstBytes = 256;

  uint64_t maxWrapWords() const {
    return wrapBits >= 63 ? UINT64_MAX : (uint64_t(1) << wrapBits);
  }
  uint64_t maxStepWords() const {
    return stepBits >= 63 ? UINT64_MAX : (uint64_t(1) << stepBits);
  }
  uint64_t maxIterSize() const {
    return iterSizeBits >= 63 ? UINT64_MAX : (uint64_t(1) << iterSizeBits);
  }
  uint64_t maxBufferLenWords() const {
    return bufferLenBits >= 63 ? UINT64_MAX
                               : ((uint64_t(1) << bufferLenBits) - 1);
  }
};

// Target Spatial Dataflow / AIE hardware specification.
// Presets match upstream MLIR-AIE AIETargetModel (VE2802 / NPU1 / NPU2).
struct TargetLayoutSpec {
  std::string name;
  uint32_t columns = 0;
  uint32_t totalRows = 0;
  uint32_t memTileRows = 0;
  uint32_t coreRows = 0;
  std::vector<uint32_t> shimNocColumns;

  uint64_t coreL1Bytes = 65536;
  uint32_t coreBanks = 4;
  uint32_t coreVectorBusBytes = 32;
  uint32_t coreVectorAlignBytes = 32;

  uint64_t memTileL2Bytes = 524288;
  uint32_t memTileBanks = 8;

  DmaBdHardwareLimits shimBd;
  DmaBdHardwareLimits memTileBd;
  DmaBdHardwareLimits coreTileBd;

  // Analytical bandwidth/overhead parameters for ranking & amortization
  // estimates (explicitly advisory; real board timing always supersedes).
  double ddrBandwidthGBs = 25.0;
  double hostPackBandwidthGBs = 12.0;
  double bdSetupUs = 0.8;
  double burstEfficiencyFloor = 0.25;

  const DmaBdHardwareLimits &limitsFor(DmaTileKind kind) const;

  // AMD Versal AI Edge VEK280 (XC2VE2802, AIE-ML):
  // 38 cols x 11 rows (1 Shim + 2 MemTile + 8 Core), 12 ShimNOC cols.
  static TargetLayoutSpec vek280();
  // AMD Ryzen AI Phoenix (NPU1): 4 cols x 6 rows (1 Shim + 1 MemTile + 4 Core).
  static TargetLayoutSpec npu1();
  // AMD Ryzen AI Strix (NPU2): 8 cols x 6 rows (1 Shim + 1 MemTile + 4 Core).
  static TargetLayoutSpec npu2();
  // Architecture-driven loader: construct TargetLayoutSpec from any ORBIT
  // target architecture JSON file (array_cols, array_rows, memories, links).
  static bool fromJsonFile(const std::string &path, TargetLayoutSpec &out,
                           std::string &error);
};

// Result of lossless affine folding + hardware BD register legality checking
// for one DMA walk.
struct DmaBdCheckResult {
  bool legal = false;
  bool fitsSingleBd = false;
  uint64_t requiredBds = 0;
  uint64_t foldedOffsetElements = 0;
  std::vector<uint64_t> foldedSizes;
  std::vector<uint64_t> foldedStrides;
  uint64_t totalElements = 0;
  uint64_t totalBytes = 0;
  uint64_t contiguousRuns = 0;
  uint64_t longestContiguousRunElements = 0;
  uint64_t effectiveBurstBytes = 0;
  std::string failureReason;
};

// Coalesce adjacent affine walk axes where stride[i] == size[i+1]*stride[i+1]
// and drop unit axes, preserving the exact ordered address stream.
AccessPatternWalk foldAffineWalk(const AccessPatternWalk &walk);

// Check whether a physical DMA walk fits the hardware BD limits of `tileKind`
// on `target`, after lossless affine folding.
DmaBdCheckResult checkDmaWalkHardware(const AccessPatternWalk &physicalWalk,
                                      uint32_t elementBytes,
                                      DmaTileKind tileKind,
                                      const TargetLayoutSpec &target);

// Exact bijective equivalence check between two PhysicalLayouts (handles
// distinct unit axes, merged/split contiguous factors, and integer vs F2).
bool arePhysicalLayoutsEquivalent(const PhysicalLayout &lhs,
                                  const PhysicalLayout &rhs);

// Canonicalize an integer PhysicalLayout by dropping unit axes and merging
// adjacent axes that belong to the same logical dimension in canonical order.
bool canonicalizePhysicalLayout(const PhysicalLayout &layout,
                                PhysicalLayout &out, std::string &error);

// Bank conflict analysis for a walk over a banked on-chip SRAM (e.g., AIE-ML
// 4-bank CoreTile L1 or 8-bank MemTile L2).
struct BankConflictReport {
  uint32_t numBanks = 0;
  uint32_t bankWidthBytes = 4;
  uint32_t vectorLanes = 1;
  uint64_t totalVectorAccesses = 0;
  uint64_t maxBankLoadPerVector = 0;
  double averageConflictFactor = 1.0;
  bool conflictFree = true;
};

bool analyzeWalkBankConflicts(const PhysicalLayout &layout,
                              const AccessPatternWalk &logicalWalk,
                              uint32_t elementBytes, uint32_t numBanks,
                              uint32_t bankWidthBytes, uint32_t vectorLanes,
                              uint64_t maxSampleVectors,
                              BankConflictReport &out, std::string &error);

// Synthesize an F2 XOR-swizzled LinearLayout for a 2D power-of-two tile
// [rows, cols] that eliminates bank conflicts along both row and column reads
// across `numBanks` banks (each `bankWidthElements` wide).
bool synthesizeXorBankSwizzleLayout(uint64_t rows, uint64_t cols,
                                    uint32_t numBanks,
                                    uint32_t bankWidthElements,
                                    PhysicalLayout &out, std::string &error);

// Compiled, zero-division/modulo host byte-repacking engine.
// Coalesces contiguous innermost strips into single memcpy spans, eliminates
// double-buffer staging on non-overlapping pointers (direct-to-BO writes), and
// supports deterministic multi-threaded execution across outer tiles.
class CompiledLayoutTransform {
public:
  CompiledLayoutTransform() = default;

  static bool compile(const PhysicalLayout &sourceLayout,
                      const PhysicalLayout &destinationLayout,
                      size_t elementBytes, CompiledLayoutTransform &out,
                      std::string &error);

  bool valid() const { return totalBytes_ > 0; }
  bool isIdentity() const { return identity_; }
  bool usesLinearFallback() const { return linearFallback_; }
  size_t elementBytes() const { return elementBytes_; }
  size_t totalBytes() const { return totalBytes_; }
  size_t innerContiguousBytes() const { return innerContiguousBytes_; }
  size_t outerLoopRank() const { return outerExtents_.size(); }
  uint64_t outerIterationCount() const { return outerCount_; }

  // Execute byte transform from `source` to `destination`.
  // `numThreads == 0` chooses automatically based on totalBytes_; `1` runs
  // single-threaded. Direct-to-BO (zero temporary buffer) whenever [source,
  // source+totalBytes) and [destination, destination+totalBytes) do not overlap.
  bool execute(const void *source, size_t sourceCapacity, void *destination,
               size_t destinationCapacity, std::string &error,
               unsigned numThreads = 0) const;

private:
  PhysicalLayout srcLayout_;
  PhysicalLayout dstLayout_;
  size_t elementBytes_ = 0;
  size_t totalBytes_ = 0;
  size_t innerContiguousBytes_ = 0;
  uint64_t outerCount_ = 0;
  bool identity_ = false;
  bool linearFallback_ = false;
  // Common refined outer loop nest: extents, src byte strides, dst byte strides.
  std::vector<uint64_t> outerExtents_;
  std::vector<size_t> srcByteStrides_;
  std::vector<size_t> dstByteStrides_;
};

// A named consumer phase (e.g., "prefill-M128" + "decode-M32") accessing the
// same logical tensor.
struct LayoutConsumerPhase {
  std::string name;
  DmaTileKind dmaTile = DmaTileKind::ShimNOC;
  uint64_t invocations = 1;
  // Logical DMA walks in the tensor's original row-major coordinate space.
  std::vector<AccessPatternWalk> walks;
};

enum class LayoutMaterializationPolicy {
  Original,          // Keep source layout, zero extra RAM, zero pack time
  DirectPackPerCall, // Pack directly into BO per invocation, zero extra RAM
  PersistentPacked   // Pack once, keep packed BO resident across invocations
};

const char *layoutMaterializationPolicyName(LayoutMaterializationPolicy policy);

struct PhaseLayoutEvaluation {
  std::string phaseName;
  DmaTileKind dmaTile = DmaTileKind::ShimNOC;
  uint64_t invocations = 1;
  bool allWalksAffine = false;
  bool allWalksHardwareLegal = false;
  bool allWalksFitSingleBd = false;
  uint64_t totalRequiredBds = 0;
  uint64_t totalContiguousRuns = 0;
  uint64_t minEffectiveBurstBytes = 0;
  std::vector<AccessPatternMappedWalk> mappedWalks;
  std::vector<DmaBdCheckResult> bdChecks;
  std::string firstFailureReason;
  double estimatedPerCallDmaMs = 0.0;
};

struct LayoutCandidatePlan {
  std::string id;
  PhysicalLayout layout;
  std::vector<std::vector<uint64_t>> dimensionFactors;
  std::vector<size_t> axisOrder;
  bool isRowMajor = false;
  bool allPhasesAffine = false;
  bool allPhasesHardwareLegal = false;
  bool allPhasesFitSingleBd = false;
  uint64_t totalContiguousRuns = 0;
  uint64_t totalRequiredBds = 0;
  uint64_t persistentExtraBytes = 0;
  double estimatedPackOnceMs = 0.0;
  double estimatedDirectPackPerCallMs = 0.0;
  double estimatedTotalDmaMs = 0.0;
  // Selected best materialization policy under capacity & invocation horizon.
  LayoutMaterializationPolicy recommendedPolicy =
      LayoutMaterializationPolicy::Original;
  double estimatedTotalHorizonMs = 0.0;
  // Minimum invocations needed for PersistentPacked to beat Original (if both
  // hardware-legal and packed saves per-call DMA). nullopt if never or if
  // Original is hardware-illegal (packed is mandatory for legality).
  std::optional<uint64_t> persistentBreakevenInvocations;
  std::vector<PhaseLayoutEvaluation> phases;
  std::string summary;
};

struct LayoutEngineOptions {
  AccessPatternLayoutOptions proposalOptions;
  bool immutableTensor = true;
  bool allowDirectPackPerCall = true;
  bool allowPersistentPacked = true;
  bool requireHardwareLegal = true;
  bool allowMultiBdSplit = false; // if false, requires fitsSingleBd per walk
  std::optional<uint64_t> extraMemoryBudgetBytes;
  uint32_t maxReturnedCandidates = 16;
  // Optional measured pack throughput override (0 = use target.hostPackBandwidthGBs).
  double measuredPackBandwidthGBs = 0.0;
};

struct LayoutEnginePlanResult {
  std::string targetName;
  std::vector<uint64_t> logicalShape;
  uint32_t elementBytes = 0;
  uint64_t tensorBytes = 0;
  std::vector<std::vector<uint64_t>> inferredDimensionFactors;
  bool proposalDomainComplete = false;
  uint64_t candidatesExamined = 0;
  uint64_t candidatesHardwareRejected = 0;
  bool hasBestPlan = false;
  size_t bestCandidateIndex = 0;
  bool baselineHardwareLegal = false;
  std::string baselineFailureReason;
  std::vector<LayoutCandidatePlan> candidates;
  std::vector<std::string> diagnostics;
};

// End-to-end multi-phase hardware-aware layout planning engine:
// 1. Infers unified mixed-radix factor domain across all consumer phases.
// 2. Proposes bijective physical layouts with symbolic/exact multi-walk proof.
// 3. Folds affine walks & checks target hardware DMA BD limits (e.g., VEK280).
// 4. Evaluates Original vs DirectPackPerCall vs PersistentPacked under memory
//    budget and multi-phase invocation horizon, computing exact breakeven.
bool planTensorLayouts(const std::vector<uint64_t> &logicalShape,
                       uint32_t elementBytes,
                       const std::vector<LayoutConsumerPhase> &phases,
                       const TargetLayoutSpec &target,
                       const LayoutEngineOptions &options,
                       LayoutEnginePlanResult &out, std::string &error);

// Emit a self-contained JSON report (hardware BD descriptors, VEK280 ShimNOC
// column mapping, amortization summary, and chosen layout factors/order).
std::string formatLayoutPlanJson(const LayoutEnginePlanResult &plan,
                                 const TargetLayoutSpec &target);

} // namespace orbit::taskflow

#endif
