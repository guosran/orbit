// Standalone pure-C++17 ORBIT Layout Engine CLI (zero MLIR dependency; builds
// natively on x86_64 host and on VEK280 ARM64 PS).
#include "Taskflow/LayoutEngine.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace orbit::taskflow;

namespace {

std::vector<uint64_t> parseU64List(const std::string &s) {
  std::vector<uint64_t> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty())
      out.push_back(std::stoull(tok));
  }
  return out;
}

TargetLayoutSpec parseTarget(const std::string &name) {
  if (name == "vek280" || name == "xcve2802" || name == "aie-ml")
    return TargetLayoutSpec::vek280();
  if (name == "npu1" || name == "phoenix")
    return TargetLayoutSpec::npu1();
  if (name == "npu2" || name == "strix")
    return TargetLayoutSpec::npu2();
  TargetLayoutSpec fromJson;
  std::string err;
  if (TargetLayoutSpec::fromJsonFile(name, fromJson, err))
    return fromJson;
  std::cerr << "Unknown target '" << name
            << "'; expected a target JSON path or vek280/npu1/npu2 (" << err
            << ")\n";
  std::exit(2);
}

DmaTileKind parseTile(const std::string &name) {
  if (name == "shim" || name == "shim_noc")
    return DmaTileKind::ShimNOC;
  if (name == "mem" || name == "mem_tile")
    return DmaTileKind::MemTile;
  if (name == "core" || name == "core_tile")
    return DmaTileKind::CoreTile;
  std::cerr << "Unknown tile '" << name << "'; expected shim, mem, or core\n";
  std::exit(2);
}

// Construct exact per-column B DMA walks for a column-major weight W[N, K]
// tiled as (n, k) across `cols` array columns (matching Qwen down_proj / FFN).
std::vector<AccessPatternWalk>
makeColumnMajorMatrixWalks(uint64_t N, uint64_t K, uint64_t nTile,
                           uint64_t kTile, uint64_t cols, uint64_t mBlocks) {
  std::vector<AccessPatternWalk> walks;
  const uint64_t ng = N / (nTile * cols);
  const uint64_t kg = K / kTile;
  // Each column c reads ng output-N groups x kg K-blocks x nTile x kTile.
  // Outer M-block repetition uses stride 0 (re-reading the column stream).
  for (uint64_t c = 0; c < cols; ++c) {
    AccessPatternWalk w;
    w.offset = c * nTile * K;
    if (mBlocks > 1) {
      w.sizes = {mBlocks, ng, kg, nTile, kTile};
      w.strides = {0, cols * nTile * K, kTile, K, 1};
    } else {
      w.sizes = {ng, kg, nTile, kTile};
      w.strides = {cols * nTile * K, kTile, K, 1};
    }
    walks.push_back(std::move(w));
  }
  return walks;
}

void printUsage() {
  std::cout
      << "Usage:\n"
      << "  orbit-layout-engine plan-qwen-down [--target vek280|npu1|npu2] "
         "[--cols 8] [--prefill-calls 1] [--decode-calls 255] "
         "[--budget-mb 2048] [--json]\n"
      << "  orbit-layout-engine plan-ffn [--target vek280|npu1|npu2] "
         "[--invocations 64] [--budget-mb 512] [--json]\n"
      << "  orbit-layout-engine check-bd --target vek280|npu1|npu2 "
         "--tile shim|mem|core --elem-bytes 2 --offset 0 "
         "--sizes 8,43,32,256 --strides 2818048,256,11008,1\n"
      << "  orbit-layout-engine bench-pack [--N 2048] [--K 11008] [--cols 8] "
         "[--n-tile 32] [--k-tile 256] [--threads 0] [--iters 5] "
         "[--compare-legacy]\n"
      << "  orbit-layout-engine swizzle-check --rows 64 --cols 64 --banks 8 "
         "--bank-width-bytes 4 --elem-bytes 2\n";
}

int cmdPlanQwenDown(int argc, char **argv) {
  std::string targetName = "vek280";
  uint64_t cols = 8;
  uint64_t prefillCalls = 1;
  uint64_t decodeCalls = 255;
  uint64_t budgetMB = 2048;
  bool asJson = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--target" && i + 1 < argc)
      targetName = argv[++i];
    else if (a == "--cols" && i + 1 < argc)
      cols = std::stoull(argv[++i]);
    else if (a == "--prefill-calls" && i + 1 < argc)
      prefillCalls = std::stoull(argv[++i]);
    else if (a == "--decode-calls" && i + 1 < argc)
      decodeCalls = std::stoull(argv[++i]);
    else if (a == "--budget-mb" && i + 1 < argc)
      budgetMB = std::stoull(argv[++i]);
    else if (a == "--json")
      asJson = true;
  }

  TargetLayoutSpec target = parseTarget(targetName);
  // Qwen2.5-3B down_proj weight in column-major physical source [N=2048, K=11008]
  // BF16, shared by prefill (M=128 -> 2 M-blocks of 64) and decode (M=32 -> 1
  // M-block of 32, l1_m=8 x 4 rows), both consuming (n=32, k=256, cols).
  const uint64_t N = 2048, K = 11008, nTile = 32, kTile = 256;
  if (cols == 0 || cols > N / nTile || (N / nTile) % cols != 0) {
    std::cerr << "cols=" << cols << " must be positive and divide N/nTile="
              << (N / nTile) << "\n";
    return 2;
  }

  std::vector<LayoutConsumerPhase> phases;
  if (prefillCalls > 0) {
    LayoutConsumerPhase prefill;
    prefill.name = "qwen-prefill-M128-m16r4";
    prefill.dmaTile = DmaTileKind::ShimNOC;
    prefill.invocations = prefillCalls;
    // Per-M-block stream (each M-block reads all column B tiles once).
    prefill.walks = makeColumnMajorMatrixWalks(N, K, nTile, kTile, cols, 1);
    phases.push_back(std::move(prefill));
  }
  if (decodeCalls > 0) {
    LayoutConsumerPhase decode;
    decode.name = "qwen-decode-M32-m8r4";
    decode.dmaTile = DmaTileKind::ShimNOC;
    decode.invocations = decodeCalls;
    decode.walks = makeColumnMajorMatrixWalks(N, K, nTile, kTile, cols, 1);
    phases.push_back(std::move(decode));
  }

  LayoutEngineOptions opts;
  opts.immutableTensor = true;
  opts.extraMemoryBudgetBytes = budgetMB * 1024ULL * 1024ULL;
  opts.allowMultiBdSplit = false;

  LayoutEnginePlanResult res;
  std::string err;
  auto t0 = std::chrono::steady_clock::now();
  if (!planTensorLayouts({N, K}, 2, phases, target, opts, res, err)) {
    std::cerr << "Layout planning failed: " << err << "\n";
    return 1;
  }
  double planMs =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();

  if (asJson) {
    std::cout << formatLayoutPlanJson(res, target);
    return 0;
  }

  std::cout << "=== ORBIT Layout Engine: Qwen2.5-3B down_proj [" << N << "x"
            << K << " BF16, " << (res.tensorBytes / (1024.0 * 1024.0))
            << " MiB] ===\n";
  std::cout << "Target: " << target.name << " (" << target.columns << "x"
            << target.totalRows << ", " << target.shimNocColumns.size()
            << " ShimNOC cols)\n";
  std::cout << "Planning wall time: " << std::fixed << std::setprecision(3)
            << planMs << " ms | Examined: " << res.candidatesExamined
            << " | HW-rejected: " << res.candidatesHardwareRejected << "\n";
  std::cout << "Baseline row-major HW-legal: "
            << (res.baselineHardwareLegal ? "YES" : "NO");
  if (!res.baselineHardwareLegal)
    std::cout << " (" << res.baselineFailureReason << ")";
  std::cout << "\n";
  if (res.hasBestPlan) {
    const auto &best = res.candidates[res.bestCandidateIndex];
    std::cout << "Selected best: " << best.id
              << " | policy=" << layoutMaterializationPolicyName(best.recommendedPolicy)
              << " | single-BD=" << (best.allPhasesFitSingleBd ? "YES" : "NO")
              << " | total_BDs=" << best.totalRequiredBds
              << " | runs=" << best.totalContiguousRuns
              << " | pack_once=" << best.estimatedPackOnceMs << " ms"
              << " | horizon=" << best.estimatedTotalHorizonMs << " ms\n";
    std::cout << "Physical shape: [";
    for (size_t i = 0; i < best.layout.physicalShape().size(); ++i)
      std::cout << (i ? ", " : "") << best.layout.physicalShape()[i];
    std::cout << "] | axis_order=[";
    for (size_t i = 0; i < best.axisOrder.size(); ++i)
      std::cout << (i ? ", " : "") << best.axisOrder[i];
    std::cout << "]\n";
    if (!best.phases.empty() && !best.phases[0].bdChecks.empty()) {
      const auto &bd0 = best.phases[0].bdChecks[0];
      std::cout << "Folded col-0 BD: offset=" << bd0.foldedOffsetElements
                << " sizes=[";
      for (size_t i = 0; i < bd0.foldedSizes.size(); ++i)
        std::cout << (i ? "," : "") << bd0.foldedSizes[i];
      std::cout << "] strides=[";
      for (size_t i = 0; i < bd0.foldedStrides.size(); ++i)
        std::cout << (i ? "," : "") << bd0.foldedStrides[i];
      std::cout << "] burst=" << bd0.effectiveBurstBytes << "B\n";
    }
    if (cols <= target.shimNocColumns.size()) {
      std::cout << "Assigned " << target.name << " ShimNOC columns: [";
      for (uint64_t c = 0; c < cols; ++c)
        std::cout << (c ? ", " : "") << target.shimNocColumns[c];
      std::cout << "]\n";
    }
  }
  return 0;
}

int cmdPlanFfn(int argc, char **argv) {
  std::string targetName = "vek280";
  uint64_t invocations = 64;
  uint64_t budgetMB = 512;
  bool asJson = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--target" && i + 1 < argc)
      targetName = argv[++i];
    else if (a == "--invocations" && i + 1 < argc)
      invocations = std::stoull(argv[++i]);
    else if (a == "--budget-mb" && i + 1 < argc)
      budgetMB = std::stoull(argv[++i]);
    else if (a == "--json")
      asJson = true;
  }
  TargetLayoutSpec target = parseTarget(targetName);
  // FFN W_gate / W_up [K=4096, N=14336] BF16 (non-power-of-two N=14336=56*4*64).
  const uint64_t K = 4096, N = 14336, cols = 4, nTile = 64, ng = 56;
  LayoutConsumerPhase phase;
  phase.name = "ffn-front-4col";
  phase.dmaTile = DmaTileKind::ShimNOC;
  phase.invocations = invocations;
  for (uint64_t c = 0; c < cols; ++c) {
    AccessPatternWalk w;
    w.offset = c * nTile;
    w.sizes = {ng, K, nTile};
    w.strides = {cols * nTile, N, 1};
    phase.walks.push_back(std::move(w));
  }
  LayoutEngineOptions opts;
  opts.immutableTensor = true;
  opts.extraMemoryBudgetBytes = budgetMB * 1024ULL * 1024ULL;
  LayoutEnginePlanResult res;
  std::string err;
  if (!planTensorLayouts({K, N}, 2, {phase}, target, opts, res, err)) {
    std::cerr << "FFN layout planning failed: " << err << "\n";
    return 1;
  }
  if (asJson) {
    std::cout << formatLayoutPlanJson(res, target);
    return 0;
  }
  if (!res.hasBestPlan || res.bestCandidateIndex >= res.candidates.size()) {
    std::cerr << "FFN layout planning produced no feasible candidate\n";
    return 1;
  }
  const auto &best = res.candidates[res.bestCandidateIndex];
  std::cout << "=== ORBIT Layout Engine: FFN W [4096x14336 BF16] on "
            << target.name << " ===\n";
  std::cout << "Baseline HW-legal: " << (res.baselineHardwareLegal ? "YES" : "NO")
            << " | Baseline runs: " << res.candidates[0].totalContiguousRuns
            << "\n";
  std::cout << "Selected best: " << best.id
            << " | policy=" << layoutMaterializationPolicyName(best.recommendedPolicy)
            << " | runs=" << best.totalContiguousRuns
            << " | BDs=" << best.totalRequiredBds
            << " | pack_once=" << std::fixed << std::setprecision(3)
            << best.estimatedPackOnceMs << " ms"
            << " | horizon=" << best.estimatedTotalHorizonMs << " ms";
  if (best.persistentBreakevenInvocations)
    std::cout << " | breakeven_N=" << *best.persistentBreakevenInvocations;
  std::cout << "\n";
  return 0;
}

int cmdCheckBd(int argc, char **argv) {
  std::string targetName = "vek280", tileName = "shim";
  uint32_t elemBytes = 2;
  uint64_t offset = 0;
  std::vector<uint64_t> sizes, strides;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--target" && i + 1 < argc)
      targetName = argv[++i];
    else if (a == "--tile" && i + 1 < argc)
      tileName = argv[++i];
    else if (a == "--elem-bytes" && i + 1 < argc)
      elemBytes = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--offset" && i + 1 < argc)
      offset = std::stoull(argv[++i]);
    else if (a == "--sizes" && i + 1 < argc)
      sizes = parseU64List(argv[++i]);
    else if (a == "--strides" && i + 1 < argc)
      strides = parseU64List(argv[++i]);
  }
  TargetLayoutSpec target = parseTarget(targetName);
  DmaTileKind tile = parseTile(tileName);
  AccessPatternWalk w{offset, sizes, strides};
  DmaBdCheckResult r = checkDmaWalkHardware(w, elemBytes, tile, target);
  std::cout << "target=" << target.name << " tile=" << dmaTileKindName(tile)
            << " fits_single_bd=" << (r.fitsSingleBd ? "true" : "false")
            << " legal_multi_bd=" << (r.legal ? "true" : "false")
            << " required_bds=" << r.requiredBds
            << " runs=" << r.contiguousRuns
            << " longest_run=" << r.longestContiguousRunElements
            << " effective_burst=" << r.effectiveBurstBytes << "B\n";
  if (!r.failureReason.empty())
    std::cout << "reason=" << r.failureReason << "\n";
  return r.fitsSingleBd ? 0 : 1;
}

int cmdBenchPack(int argc, char **argv) {
  uint64_t N = 2048, K = 11008, cols = 8, nTile = 32, kTile = 256;
  unsigned threads = 0;
  int iters = 5;
  bool compareLegacy = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--N" && i + 1 < argc)
      N = std::stoull(argv[++i]);
    else if (a == "--K" && i + 1 < argc)
      K = std::stoull(argv[++i]);
    else if (a == "--cols" && i + 1 < argc)
      cols = std::stoull(argv[++i]);
    else if (a == "--n-tile" && i + 1 < argc)
      nTile = std::stoull(argv[++i]);
    else if (a == "--k-tile" && i + 1 < argc)
      kTile = std::stoull(argv[++i]);
    else if (a == "--threads" && i + 1 < argc)
      threads = static_cast<unsigned>(std::stoul(argv[++i]));
    else if (a == "--iters" && i + 1 < argc)
      iters = std::stoi(argv[++i]);
    else if (a == "--compare-legacy")
      compareLegacy = true;
  }

  if (cols == 0 || nTile == 0 || kTile == 0 || iters <= 0 ||
      N % (cols * nTile) != 0 || K % kTile != 0) {
    std::cerr << "Invalid parameters: require cols>0, nTile>0, kTile>0, "
                 "iters>0, N%(cols*nTile)==0, and K%kTile==0\n";
    return 1;
  }
  std::string err;
  PhysicalLayout rm, packed;
  if (!PhysicalLayout::rowMajor({N, K}, rm, err) ||
      !PhysicalLayout::createFactored(
          {N, K}, {{N / (cols * nTile), cols, nTile}, {K / kTile, kTile}},
          {1, 0, 3, 2, 4}, packed, err)) {
    std::cerr << "Layout creation failed: " << err << "\n";
    return 1;
  }

  CompiledLayoutTransform compiled;
  if (!CompiledLayoutTransform::compile(rm, packed, 2, compiled, err)) {
    std::cerr << "Compile failed: " << err << "\n";
    return 1;
  }

  const size_t bytes = compiled.totalBytes();
  std::vector<uint16_t> src(N * K);
  for (size_t i = 0; i < src.size(); ++i) {
    src[i] = static_cast<uint16_t>((i * 2654435761ULL) >> 16);
  }
  std::vector<uint16_t> dst(N * K, 0);

  // Warmup
  if (!compiled.execute(src.data(), bytes, dst.data(), bytes, err, threads)) {
    std::cerr << "Execute failed: " << err << "\n";
    return 1;
  }

  double bestMs = 1e30, sumMs = 0.0;
  for (int it = 0; it < iters; ++it) {
    auto startTime = std::chrono::steady_clock::now();
    compiled.execute(src.data(), bytes, dst.data(), bytes, err, threads);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - startTime)
                    .count();
    bestMs = std::min(bestMs, ms);
    sumMs += ms;
  }
  double avgMs = sumMs / iters;
  double bwGBs = (static_cast<double>(bytes) / 1e9) / (bestMs * 1e-3);
  std::cout << std::fixed << std::setprecision(3)
            << "CompiledLayoutTransform [" << N << "x" << K << " BF16, "
            << (bytes / (1024.0 * 1024.0)) << " MiB]\n"
            << "  innerContiguousBytes=" << compiled.innerContiguousBytes()
            << " outerLoopRank=" << compiled.outerLoopRank()
            << " outerIters=" << compiled.outerIterationCount()
            << " threads=" << threads << "\n"
            << "  best=" << bestMs << " ms | avg=" << avgMs
            << " ms | throughput=" << bwGBs << " GB/s"
            << " | 36-layer Qwen est=" << (bestMs * 36.0) << " ms\n";

  if (compareLegacy) {
    std::vector<uint16_t> legacyDst(N * K, 0);
    auto t0 = std::chrono::steady_clock::now();
    if (!packPhysicalLayoutBytes(packed, 2, src.data(), bytes, legacyDst.data(),
                                 bytes, err)) {
      std::cerr << "Legacy pack failed: " << err << "\n";
      return 1;
    }
    double legMs = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
    bool exact = (dst == legacyDst);
    std::cout << "Legacy PhysicalLayout::packPhysicalLayoutBytes: " << legMs
              << " ms | speedup=" << (legMs / bestMs)
              << "x | bit-identical=" << (exact ? "YES" : "NO") << "\n";
    if (!exact)
      return 1;
  }
  return 0;
}

int cmdSwizzleCheck(int argc, char **argv) {
  uint64_t rows = 64, cols = 64;
  uint32_t banks = 8, bankWidthBytes = 4, elemBytes = 2;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rows" && i + 1 < argc)
      rows = std::stoull(argv[++i]);
    else if (a == "--cols" && i + 1 < argc)
      cols = std::stoull(argv[++i]);
    else if (a == "--banks" && i + 1 < argc)
      banks = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--bank-width-bytes" && i + 1 < argc)
      bankWidthBytes = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--elem-bytes" && i + 1 < argc)
      elemBytes = static_cast<uint32_t>(std::stoul(argv[++i]));
  }
  if (elemBytes == 0 || bankWidthBytes == 0 ||
      bankWidthBytes % elemBytes != 0) {
    std::cerr << "Invalid swizzle parameters: require elemBytes>0, "
                 "bankWidthBytes>0, and bankWidthBytes%elemBytes==0\n";
    return 2;
  }
  std::string err;
  PhysicalLayout rm, swizzled;
  if (!PhysicalLayout::rowMajor({rows, cols}, rm, err) ||
      !synthesizeXorBankSwizzleLayout(rows, cols, banks,
                                      bankWidthBytes / elemBytes, swizzled,
                                      err)) {
    std::cerr << "Swizzle synthesis failed: " << err << "\n";
    return 1;
  }
  // Column-wise vector read walk: reads down columns (stride = cols).
  AccessPatternWalk colWalk{0, {cols, rows}, {1, cols}};
  BankConflictReport before, after;
  uint32_t lanes = banks;
  if (!analyzeWalkBankConflicts(rm, colWalk, elemBytes, banks, bankWidthBytes,
                                lanes, 256, before, err) ||
      !analyzeWalkBankConflicts(swizzled, colWalk, elemBytes, banks,
                                bankWidthBytes, lanes, 256, after, err)) {
    std::cerr << "Bank conflict analysis failed: " << err << "\n";
    return 1;
  }
  std::cout << "Column-read bank conflicts (" << rows << "x" << cols
            << ", banks=" << banks << "):\n"
            << "  Row-major: maxBankLoad=" << before.maxBankLoadPerVector
            << " avgConflict=" << before.averageConflictFactor
            << " conflictFree=" << (before.conflictFree ? "YES" : "NO") << "\n"
            << "  XOR-swizzled: maxBankLoad=" << after.maxBankLoadPerVector
            << " avgConflict=" << after.averageConflictFactor
            << " conflictFree=" << (after.conflictFree ? "YES" : "NO") << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    printUsage();
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "plan-qwen-down")
    return cmdPlanQwenDown(argc, argv);
  if (cmd == "plan-ffn")
    return cmdPlanFfn(argc, argv);
  if (cmd == "check-bd")
    return cmdCheckBd(argc, argv);
  if (cmd == "bench-pack")
    return cmdBenchPack(argc, argv);
  if (cmd == "swizzle-check")
    return cmdSwizzleCheck(argc, argv);
  printUsage();
  return 2;
}
