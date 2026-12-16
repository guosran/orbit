#include "Taskflow/LayoutEngine.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace orbit::taskflow;

namespace {

int checks = 0;
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL at line " << __LINE__ << ": " #cond "\n";             \
      return 1;                                                                \
    }                                                                          \
    ++checks;                                                                  \
  } while (0)

std::vector<uint64_t> enumerateWalk(const AccessPatternWalk &w) {
  std::vector<uint64_t> out;
  uint64_t total = 1;
  for (uint64_t s : w.sizes)
    total *= s;
  out.reserve(total);
  for (uint64_t pt = 0; pt < total; ++pt) {
    uint64_t rem = pt;
    uint64_t addr = w.offset;
    for (size_t a = w.sizes.size(); a-- > 0;) {
      uint64_t idx = rem % w.sizes[a];
      rem /= w.sizes[a];
      addr += idx * w.strides[a];
    }
    out.push_back(addr);
  }
  return out;
}

} // namespace

int main() {
  std::string err;

  // 1. Target presets match upstream MLIR-AIE AIETargetModel.
  {
    auto vek = TargetLayoutSpec::vek280();
    CHECK(vek.columns == 38);
    CHECK(vek.totalRows == 11);
    CHECK(vek.memTileRows == 2);
    CHECK(vek.coreRows == 8);
    CHECK(vek.shimNocColumns.size() == 12);
    CHECK(vek.shimNocColumns.front() == 2 && vek.shimNocColumns.back() == 35);
    CHECK(vek.shimBd.stepBits == 20);
    CHECK(vek.memTileBd.stepBits == 17);
    CHECK(vek.coreTileBd.stepBits == 13);

    auto npu1 = TargetLayoutSpec::npu1();
    CHECK(npu1.columns == 4 && npu1.shimNocColumns.size() == 4);
    auto npu2 = TargetLayoutSpec::npu2();
    CHECK(npu2.columns == 8 && npu2.shimBd.maxBurstBytes == 512);
  }

  // 2. Lossless affine folding preserves exact ordered address stream.
  {
    AccessPatternWalk w{16, {1, 4, 3, 8, 1, 16}, {999, 384, 128, 16, 7, 1}};
    auto folded = foldAffineWalk(w);
    CHECK(folded.sizes.size() == 1);
    CHECK(folded.sizes[0] == 4 * 3 * 8 * 16);
    CHECK(folded.strides[0] == 1);
    CHECK(enumerateWalk(w) == enumerateWalk(folded));

    // Non-coalescable outer stride stays separate while inner merges.
    AccessPatternWalk w2{0, {4, 2, 8}, {1000, 8, 1}};
    auto foldedWalk = foldAffineWalk(w2);
    CHECK(foldedWalk.sizes == (std::vector<uint64_t>{4, 16}));
    CHECK(foldedWalk.strides == (std::vector<uint64_t>{1000, 1}));
    CHECK(enumerateWalk(w2) == enumerateWalk(foldedWalk));
  }

  // 3. Exact Qwen2.5-3B down_proj hardware BD failure detection vs packed recovery.
  {
    auto vek = TargetLayoutSpec::vek280();
    // Original Qwen down_proj (16,32,256,4,8) column-major B walk:
    // strides = [2818048, 256, 11008, 1] BF16 -> outer stride = 1,409,024 words
    // > 2^20 (1,048,576) -> fails ShimNOC BD 20-bit step limit!
    AccessPatternWalk origDown{0, {8, 43, 32, 256}, {2818048, 256, 11008, 1}};
    auto rOrig = checkDmaWalkHardware(origDown, 2, DmaTileKind::ShimNOC, vek);
    CHECK(!rOrig.fitsSingleBd);
    CHECK(rOrig.failureReason.find("iteration_stride") != std::string::npos);

    // Packed down_proj walk: strides = [352256, 8192, 256, 1] -> folds to 1D!
    AccessPatternWalk packedDown{0, {8, 43, 32, 256}, {352256, 8192, 256, 1}};
    auto rPack = checkDmaWalkHardware(packedDown, 2, DmaTileKind::ShimNOC, vek);
    CHECK(rPack.fitsSingleBd);
    CHECK(rPack.legal);
    CHECK(rPack.requiredBds == 1);
    CHECK(rPack.foldedSizes == (std::vector<uint64_t>{2818048}));
    CHECK(rPack.foldedStrides == (std::vector<uint64_t>{1}));
    CHECK(rPack.contiguousRuns == 1);
    CHECK(rPack.effectiveBurstBytes == 256);

    // Sub-32bit alignment rejection on BF16: odd offset or odd stride.
    AccessPatternWalk oddOff{1, {8, 16}, {16, 1}};
    CHECK(!checkDmaWalkHardware(oddOff, 2, DmaTileKind::ShimNOC, vek).legal);
    AccessPatternWalk oddStride{0, {8, 16}, {17, 1}};
    CHECK(!checkDmaWalkHardware(oddStride, 2, DmaTileKind::ShimNOC, vek).legal);
  }

  // 4. Canonical layout equivalence (integer-integer & integer-F2).
  {
    PhysicalLayout a, b, c, lin;
    CHECK(PhysicalLayout::rowMajor({8, 16}, a, err));
    CHECK(PhysicalLayout::createFactored({8, 16}, {{2, 4}, {1, 4, 4}},
                                         {0, 1, 2, 3, 4}, b, err));
    CHECK(arePhysicalLayoutsEquivalent(a, b));

    CHECK(canonicalizePhysicalLayout(b, c, err));
    CHECK(arePhysicalLayoutsEquivalent(a, c));
    CHECK(c.dimensionFactors()[0] == (std::vector<uint64_t>{8}));
    CHECK(c.dimensionFactors()[1] == (std::vector<uint64_t>{16}));

    // F2 identity LinearLayout equals integer row-major.
    LinearLayout idF2;
    std::vector<uint64_t> bases(7);
    for (size_t i = 0; i < 7; ++i)
      bases[i] = uint64_t(1) << i;
    CHECK(LinearLayout::create({8, 16}, {8, 16}, bases, idF2, err));
    CHECK(PhysicalLayout::fromLinearLayout(idF2, lin, err));
    CHECK(arePhysicalLayoutsEquivalent(a, lin));
    CHECK(arePhysicalLayoutsEquivalent(lin, b));

    // Transposed layout is NOT equivalent.
    PhysicalLayout tr;
    CHECK(PhysicalLayout::createFactored({8, 16}, {{8}, {16}}, {1, 0}, tr, err));
    CHECK(!arePhysicalLayoutsEquivalent(a, tr));
    CHECK(!arePhysicalLayoutsEquivalent(lin, tr));
  }

  // 5. F2 XOR bank-conflict swizzle eliminates 8-way MemTile column conflicts.
  {
    PhysicalLayout rm, swiz;
    CHECK(PhysicalLayout::rowMajor({64, 64}, rm, err));
    CHECK(synthesizeXorBankSwizzleLayout(64, 64, 8, 2, swiz, err));
    CHECK(swiz.isLinearLayout());
    CHECK(!arePhysicalLayoutsEquivalent(rm, swiz));

    AccessPatternWalk colWalk{0, {64, 64}, {1, 64}};
    BankConflictReport before, after;
    CHECK(analyzeWalkBankConflicts(rm, colWalk, 2, 8, 4, 8, 256, before, err));
    CHECK(analyzeWalkBankConflicts(swiz, colWalk, 2, 8, 4, 8, 256, after, err));
    CHECK(!before.conflictFree);
    CHECK(before.maxBankLoadPerVector == 8);
    CHECK(after.conflictFree);
    CHECK(after.maxBankLoadPerVector == 1);

    // Byte roundtrip via CompiledLayoutTransform on F2 LinearLayout!
    CompiledLayoutTransform toSwiz, fromSwiz;
    CHECK(CompiledLayoutTransform::compile(rm, swiz, 2, toSwiz, err));
    CHECK(CompiledLayoutTransform::compile(swiz, rm, 2, fromSwiz, err));
    std::vector<uint16_t> orig(64 * 64), packed(64 * 64, 0),
        restored(64 * 64, 0), ref(64 * 64, 0);
    for (size_t i = 0; i < orig.size(); ++i)
      orig[i] = static_cast<uint16_t>(i * 131 + 7);
    const size_t bytes = orig.size() * 2;
    CHECK(toSwiz.execute(orig.data(), bytes, packed.data(), bytes, err, 2));
    CHECK(packPhysicalLayoutBytes(swiz, 2, orig.data(), bytes, ref.data(),
                                  bytes, err));
    CHECK(packed == ref);
    CHECK(fromSwiz.execute(packed.data(), bytes, restored.data(), bytes, err, 2));
    CHECK(restored == orig);
  }

  // 6. CompiledLayoutTransform bit-exactness across complex factorings,
  //    packed->packed, in-place overlap, and multi-threading.
  {
    // Scaled Qwen down layout: [64, 384] -> [[2, 4, 8], [6, 64]] order [1,0,3,2,4]
    PhysicalLayout rm, l1, l2;
    CHECK(PhysicalLayout::rowMajor({64, 384}, rm, err));
    CHECK(PhysicalLayout::createFactored({64, 384}, {{2, 4, 8}, {6, 64}},
                                         {1, 0, 3, 2, 4}, l1, err));
    // Different tiling on compatible divisibility chain: [[4, 2, 8], [3, 2, 64]]
    CHECK(PhysicalLayout::createFactored({64, 384}, {{4, 2, 8}, {3, 2, 64}},
                                         {3, 0, 4, 1, 2, 5}, l2, err));

    CompiledLayoutTransform rmToL1, l1ToL2, l2ToRm;
    CHECK(CompiledLayoutTransform::compile(rm, l1, 2, rmToL1, err));
    CHECK(rmToL1.innerContiguousBytes() == 64 * 2); // 64 BF16 = 128B coalesced!
    CHECK(!rmToL1.usesLinearFallback());
    CHECK(CompiledLayoutTransform::compile(l1, l2, 2, l1ToL2, err));
    // Both l1 and l2 share innermost (dim0:8, dim1:64) -> coalesces entire 2D
    // 8x64 BF16 tile (1024B) into a single memcpy!
    CHECK(l1ToL2.innerContiguousBytes() == 8 * 64 * 2);
    CHECK(CompiledLayoutTransform::compile(l2, rm, 2, l2ToRm, err));

    const size_t n = 64 * 384, bytes = n * 2;
    std::vector<uint16_t> src(n), p1(n), p1Ref(n), p2(n), p2Ref(n), back(n);
    for (size_t i = 0; i < n; ++i)
      src[i] = static_cast<uint16_t>((i * 40503u) ^ 0x5a5au);

    // Out-of-place single-thread and multi-thread match legacy oracle.
    CHECK(rmToL1.execute(src.data(), bytes, p1.data(), bytes, err, 4));
    CHECK(packPhysicalLayoutBytes(l1, 2, src.data(), bytes, p1Ref.data(), bytes,
                                  err));
    CHECK(p1 == p1Ref);

    CHECK(l1ToL2.execute(p1.data(), bytes, p2.data(), bytes, err, 4));
    CHECK(transformPhysicalLayoutBytes(l1, l2, 2, p1.data(), bytes,
                                       p2Ref.data(), bytes, err));
    CHECK(p2 == p2Ref);

    CHECK(l2ToRm.execute(p2.data(), bytes, back.data(), bytes, err, 3));
    CHECK(back == src);

    // In-place aliasing (src == dst) safely stages and produces exact output.
    std::vector<uint16_t> inplace = src;
    CHECK(rmToL1.execute(inplace.data(), bytes, inplace.data(), bytes, err, 2));
    CHECK(inplace == p1Ref);
  }

  // 7. End-to-end multi-phase Qwen down_proj planning on VEK280:
  //    prefill (M=128) + decode (M=32) share ONE packed weight BO!
  {
    auto vek = TargetLayoutSpec::vek280();
    const uint64_t N = 2048, K = 11008, nTile = 32, kTile = 256, cols = 8;
    const uint64_t ng = N / (nTile * cols), kg = K / kTile;

    LayoutConsumerPhase prefill{"qwen-prefill", DmaTileKind::ShimNOC, 1, {}};
    LayoutConsumerPhase decode{"qwen-decode", DmaTileKind::ShimNOC, 255, {}};
    for (uint64_t c = 0; c < cols; ++c) {
      AccessPatternWalk w{c * nTile * K,
                          {ng, kg, nTile, kTile},
                          {cols * nTile * K, kTile, K, 1}};
      prefill.walks.push_back(w);
      decode.walks.push_back(w);
    }

    LayoutEngineOptions opts;
    opts.immutableTensor = true;
    opts.extraMemoryBudgetBytes = 256ULL * 1024 * 1024;
    LayoutEnginePlanResult res;
    CHECK(planTensorLayouts({N, K}, 2, {prefill, decode}, vek, opts, res, err));
    CHECK(!res.baselineHardwareLegal);
    CHECK(res.hasBestPlan);
    const auto &best = res.candidates[res.bestCandidateIndex];
    CHECK(best.allPhasesHardwareLegal);
    CHECK(best.allPhasesFitSingleBd);
    CHECK(best.recommendedPolicy == LayoutMaterializationPolicy::PersistentPacked);
    CHECK(best.totalContiguousRuns == 2 * cols); // 1 run per col per phase!
    CHECK(best.totalRequiredBds == 2 * cols);    // 1 BD per col per phase!

    // With zero extra RAM budget, policy switches to DirectPackPerCall!
    opts.extraMemoryBudgetBytes = 0;
    LayoutEnginePlanResult resDirect;
    CHECK(planTensorLayouts({N, K}, 2, {prefill, decode}, vek, opts, resDirect,
                            err));
    CHECK(resDirect.hasBestPlan);
    CHECK(resDirect.candidates[resDirect.bestCandidateIndex].recommendedPolicy ==
          LayoutMaterializationPolicy::DirectPackPerCall);

    // JSON formatting succeeds and contains schema + target name.
    std::string json = formatLayoutPlanJson(res, vek);
    CHECK(json.find("orbit.layout-engine-plan.v1") != std::string::npos);
    CHECK(json.find("vek280_xcve2802_aie_ml") != std::string::npos);
  }

  // 8. FFN hardware wrap check (K=4096 > 1024) + staged amortization switching
  //    (K=512 fits single BD, so N=1 picks Original and N=64 picks PersistentPacked).
  {
    auto vek = TargetLayoutSpec::vek280();
    // 8a: Unstaged K=4096 exceeds ShimNOC 10-bit d1_wrap (1024); packed recovers!
    {
      const uint64_t K = 4096, N = 14336, cols = 4, nTile = 64, ng = 56;
      LayoutConsumerPhase unstaged{"ffn-unstaged-K4096", DmaTileKind::ShimNOC, 64, {}};
      for (uint64_t c = 0; c < cols; ++c)
        unstaged.walks.push_back({c * nTile, {ng, K, nTile}, {cols * nTile, N, 1}});
      LayoutEngineOptions opts;
      opts.extraMemoryBudgetBytes = 512ULL * 1024 * 1024;
      LayoutEnginePlanResult r;
      CHECK(planTensorLayouts({K, N}, 2, {unstaged}, vek, opts, r, err));
      CHECK(!r.baselineHardwareLegal);
      CHECK(r.baselineFailureReason.find("d1_wrap") != std::string::npos);
      CHECK(r.hasBestPlan);
      CHECK(r.candidates[r.bestCandidateIndex].allPhasesFitSingleBd);
    }
    // 8b: Staged K=512 fits single BD (d1_wrap=512 <= 1024) with 128B burst;
    //     packed folds to 256B full burst -> N=1 picks Original, N=64 picks PersistentPacked.
    {
      const uint64_t K = 512, N = 14336, cols = 4, nTile = 64, ng = 56;
      LayoutConsumerPhase oneCall{"ffn-stageK512-1", DmaTileKind::ShimNOC, 1, {}};
      LayoutConsumerPhase manyCalls{"ffn-stageK512-64", DmaTileKind::ShimNOC, 64, {}};
      for (uint64_t c = 0; c < cols; ++c) {
        AccessPatternWalk w{c * nTile, {ng, K, nTile}, {cols * nTile, N, 1}};
        oneCall.walks.push_back(w);
        manyCalls.walks.push_back(w);
      }
      LayoutEngineOptions opts;
      opts.immutableTensor = true;
      opts.extraMemoryBudgetBytes = 512ULL * 1024 * 1024;
      LayoutEnginePlanResult r1, r64;
      CHECK(planTensorLayouts({K, N}, 2, {oneCall}, vek, opts, r1, err));
      CHECK(planTensorLayouts({K, N}, 2, {manyCalls}, vek, opts, r64, err));
      CHECK(r1.baselineHardwareLegal);
      CHECK(r1.hasBestPlan && r64.hasBestPlan);
      CHECK(r1.candidates[r1.bestCandidateIndex].recommendedPolicy ==
            LayoutMaterializationPolicy::Original);
      CHECK(r64.candidates[r64.bestCandidateIndex].recommendedPolicy ==
            LayoutMaterializationPolicy::PersistentPacked);
      CHECK(r64.candidates[r64.bestCandidateIndex]
                .persistentBreakevenInvocations.has_value());
    }
  }

  // 9. Reject invalid target JSON and a word walk that exceeds the dimension limit.
  {
    TargetLayoutSpec loaded;
    std::string loadError;
    CHECK(!TargetLayoutSpec::fromJsonFile(
        "/tmp/orbit-layout-engine-does-not-exist.json", loaded, loadError));

    auto target = TargetLayoutSpec::npu1();
    target.shimBd.maxTotalDims = 4;
    AccessPatternWalk stridedMultiWord{0, {2, 2, 2, 2}, {32, 16, 8, 2}};
    auto result = checkDmaWalkHardware(stridedMultiWord, 8,
                                       DmaTileKind::ShimNOC, target);
    CHECK(!result.legal);
    CHECK(result.failureReason.find("exceeding hardware limit 4") !=
          std::string::npos);
  }

  std::cout << "layout-engine checks: " << checks << "\n";
  return 0;
}
