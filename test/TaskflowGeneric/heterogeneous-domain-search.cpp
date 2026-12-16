#include "Taskflow/ProgramHeterogeneousSearch.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace orbit::taskflow;

static void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static StaticConfig makeVek280Target(int64_t lutCap, int64_t uramCap) {
  StaticConfig cfg;
  cfg.domains = {
      {"versal.chip", "", "chip", {}},
      {"ps.arm", "versal.chip", "processor", {}},
      {"pl.fabric", "versal.chip", "fpga_fabric", {}},
      {"aie.array", "versal.chip", "spatial_array", {}},
  };
  cfg.resources = {
      {"arm_neon", "compute", "ps.arm", 2, "ps.arm", {}, "temporal"},
      {"aie_32core", "compute", "aie.array", 32, "aie.array", {}, "temporal"},
      {"pl_ip", "compute", "pl.fabric", 8, "pl.fabric", {}, "temporal"},
      {"dma_engine", "transfer", "versal.chip", 4, "versal.chip", {},
       "temporal"},
      {"pl_lut", "shared", "pl.fabric", lutCap, "pl.fabric", {},
       "spatial_static"},
      {"pl_bram", "shared", "pl.fabric", 967, "pl.fabric", {},
       "spatial_static"},
      {"pl_uram", "shared", "pl.fabric", uramCap, "pl.fabric", {},
       "spatial_static"},
      {"pl_dsp58", "shared", "pl.fabric", 1968, "pl.fabric", {},
       "spatial_static"},
  };
  cfg.memories = {
      {"ddr", 8LL * 1024 * 1024 * 1024, {"ps.arm"}, "ps.arm", "system-ddr",
       {"arm_neon"}},
      {"pl_uram_cache", 12 * 1024 * 1024, {"pl.fabric"}, "pl.fabric",
       "on-chip-uram", {"pl_ip"}},
      {"aie_l1", 2 * 1024 * 1024, {"aie.array"}, "aie.array", "local-sram",
       {"aie_32core"}},
  };

  auto makeLink = [](std::string id, std::string src, std::string dst,
                     double latMs, double bwGBs, std::string mode,
                     double iiMs = 0.0, int64_t maxB = INT64_MAX,
                     int64_t maxD = 0, int64_t maxS = 0,
                     std::map<std::string, int64_t> demands = {}) {
    StaticTransfer t;
    t.id = std::move(id);
    t.source = std::move(src);
    t.target = std::move(dst);
    t.resource = "dma_engine";
    t.latencyMs = latMs;
    t.bandwidthBytesPerMs = bwGBs * 1.0e6;
    t.maxBytes = maxB;
    t.maxDims = maxD;
    t.maxStrideBytes = maxS;
    t.transferMode = std::move(mode);
    t.initiationIntervalMs = iiMs;
    t.staticResourceDemands = std::move(demands);
    return t;
  };

  // Fixed AIE Shim DMA: 4 MiB max payload (cannot directly move 5.375 MiB
  // packed Qwen down_proj weights in a single 3D BD).
  cfg.links.push_back(makeLink("fixed_dma_ddr_to_aie", "ddr", "aie_l1", 0.02,
                               4.0, "materialized", 0.0, 4LL * 1024 * 1024, 3,
                               4LL * 1024 * 1024));

  // Lightweight PL Hardware Layout Engine (measured VEK280 OOC: 3,537 LUT,
  // 16 BRAM, 1 DSP58, 4.79 GB/s).
  cfg.links.push_back(makeLink(
      "pl_hle_ddr_to_aie", "ddr", "aie_l1", 0.005, 4.79, "streaming", 0.001,
      64LL * 1024 * 1024, 4, 64LL * 1024 * 1024,
      {{"pl_lut", 3537}, {"pl_bram", 16}, {"pl_dsp58", 1}}));

  // PL Q4_G32 zero-DSP online dequant + layout streaming link (higher LUT,
  // 40 GB/s effective BF16 feed into 32-core AIE-ML).
  cfg.links.push_back(
      makeLink("pl_dequant_q4_to_aie", "ddr", "aie_l1", 0.004, 40.0,
               "streaming", 0.0005, 64LL * 1024 * 1024, 4, 64LL * 1024 * 1024,
               {{"pl_lut", 14000}, {"pl_bram", 32}}));

  // Streaming PLIO between AIE-ML and PL URAM.
  cfg.links.push_back(makeLink("aie_to_pl_plio", "aie_l1", "pl_uram_cache",
                               0.002, 32.0, "streaming", 0.0005));
  cfg.links.push_back(makeLink("pl_to_aie_plio", "pl_uram_cache", "aie_l1",
                               0.002, 32.0, "streaming", 0.0005));

  // Standard materialized DDR <-> AIE/PL transfers for host fallback.
  cfg.links.push_back(
      makeLink("aie_to_ddr", "aie_l1", "ddr", 0.02, 6.0, "materialized"));
  cfg.links.push_back(
      makeLink("ddr_to_pl", "ddr", "pl_uram_cache", 0.015, 12.0, "materialized"));
  cfg.links.push_back(
      makeLink("pl_to_ddr", "pl_uram_cache", "ddr", 0.015, 12.0, "materialized"));

  return cfg;
}

static HeterogeneousDomainSearchProblem makeQwenFfnProblem() {
  HeterogeneousDomainSearchProblem p;
  p.hostDomain = "ps.arm";
  p.submissionLatencyMs = 0.12; // XRT host submit/wait per accelerator region

  // Task 0: Host weight buffer in DDR (fixed source).
  p.taskCandidates.push_back({
      {"ddr_source", {"weight_src", "ps.arm", "arm_neon", "ddr", 0.01, {}}},
  });
  // Task 1: GateUp GEMM (ARM NEON vs. 32-core AIE-ML).
  p.taskCandidates.push_back({
      {"gate_up_arm", {"gate_up_gemm", "ps.arm", "arm_neon", "ddr", 4.20, {}}},
      {"gate_up_aie",
       {"gate_up_gemm", "aie.array", "aie_32core", "aie_l1", 0.38, {}}},
  });
  // Task 2: SwiGLU activation (ARM NEON vs. PL RTL IP using 6,500 LUT + 16 URAM).
  p.taskCandidates.push_back({
      {"swiglu_arm", {"swiglu", "ps.arm", "arm_neon", "ddr", 0.18, {}}},
      {"swiglu_pl",
       {"swiglu",
        "pl.fabric",
        "pl_ip",
        "pl_uram_cache",
        0.04,
        {{"pl_lut", 6500}, {"pl_uram", 16}}}},
  });
  // Task 3: Down GEMM (ARM NEON vs. 32-core AIE-ML).
  p.taskCandidates.push_back({
      {"down_arm", {"down_gemm", "ps.arm", "arm_neon", "ddr", 3.80, {}}},
      {"down_aie",
       {"down_gemm", "aie.array", "aie_32core", "aie_l1", 0.34, {}}},
  });
  // Task 4: Activation cache writeback (ARM DDR vs. PL 16-URAM cache).
  p.taskCandidates.push_back({
      {"cache_ddr", {"act_cache", "ps.arm", "arm_neon", "ddr", 0.12, {}}},
      {"cache_pl_uram",
       {"act_cache",
        "pl.fabric",
        "pl_ip",
        "pl_uram_cache",
        0.01,
        {{"pl_lut", 2500}, {"pl_uram", 16}}}},
  });

  // Edge 0 -> 1: 5.375 MiB packed weights (exceeds 4 MiB fixed DMA cap).
  p.edges.push_back({0, 1, 5636096, 3, 5636096, 16, {}});
  // Edges 1 -> 2 -> 3 -> 4: 16 KiB BF16 activations across 16 tiles.
  p.edges.push_back({1, 2, 16384, 2, 4096, 16, {}});
  p.edges.push_back({2, 3, 16384, 2, 4096, 16, {}});
  p.edges.push_back({3, 4, 16384, 2, 4096, 16, {}});
  return p;
}

int main() {
  const auto problem = makeQwenFfnProblem();

  // 1. Verify ProgramSearchSpace generation & DMA-incapable link exclusion.
  {
    StaticConfig fullVek280 = makeVek280Target(519680, 32);
    HeterogeneousDomainSearchOptions opts;
    opts.searchChainingPolicy = true;
    ProgramSearchSpace space;
    std::string err;
    check(buildHeterogeneousDomainSearchSpace(fullVek280, problem, opts, space,
                                              err),
          ("buildHeterogeneousDomainSearchSpace failed: " + err).c_str());
    check(space.dimensions.size() == 5 + 4 + 1,
          "expected 5 task + 4 edge + 1 chaining dimensions");
    check(space.constraints.size() == 4,
          "expected 4 endpoint compatibility constraint tables");
    const auto &edge0Dim = space.dimensions[5];
    int64_t fixedDmaIdx = -1;
    for (size_t i = 0; i < edge0Dim.choices.size(); ++i)
      if (edge0Dim.choices[i].id == "fixed_dma_ddr_to_aie")
        fixedDmaIdx = int64_t(i);
    check(fixedDmaIdx >= 0, "expected fixed_dma_ddr_to_aie in edge 0 choices");
    for (const auto &row : space.constraints[0].allowedTuples)
      check(row[2] != fixedDmaIdx,
            "fixed_dma_ddr_to_aie must be pruned by 4 MiB DMA cap");
  }

  // 2. Full VEK280 budget (519,680 LUT, 32 URAM): compiler should auto-offload
  // SwiGLU + ActCache to PL, pick Q4_Dequant streaming link, and chain into 1
  // accelerator submission.
  HeterogeneousDomainSearchResult fullRes;
  {
    StaticConfig fullVek280 = makeVek280Target(519680, 32);
    HeterogeneousDomainSearchOptions opts;
    opts.searchChainingPolicy = true;
    fullRes = searchHeterogeneousDomainMapping(fullVek280, problem, opts);
    check(fullRes.found && fullRes.exhaustive,
          "full VEK280 search must exhaustively find optimal plan");
    check(fullRes.bestTaskCandidateIds[1] == "gate_up_aie",
          "full VEK280: gate_up should map to aie.array");
    check(fullRes.bestTaskCandidateIds[2] == "swiglu_pl",
          "full VEK280: swiglu should auto-offload to pl.fabric");
    check(fullRes.bestTaskCandidateIds[3] == "down_aie",
          "full VEK280: down_gemm should map to aie.array");
    check(fullRes.bestTaskCandidateIds[4] == "cache_pl_uram",
          "full VEK280: act_cache should auto-offload to pl.fabric URAM");
    check(fullRes.bestEdgeLinkIds[0] == "pl_dequant_q4_to_aie",
          "full VEK280: edge 0->1 should pick pl_dequant_q4_to_aie");
    check(fullRes.bestChoice.chainStreamingRegions,
          "full VEK280: streaming region chaining should be enabled");
    check(fullRes.bestEvaluation.submissionCount == 1,
          "full VEK280: entire AIE+PL pipeline should chain into 1 submission");
    check(fullRes.bestEvaluation.usedSpatialResources["pl_uram"] == 32,
          "full VEK280: expected 32 URAM used");
    check(fullRes.bestEvaluation.usedSpatialResources["pl_lut"] == 23000,
          "full VEK280: expected 14000+6500+2500 = 23000 LUT used");
  }

  // 3. Tight PL budget (12,000 LUT, 16 URAM): compiler must prune 14,000-LUT
  // dequant link and dual-16-URAM offloads, automatically selecting lightweight
  // 3,537-LUT PL HLE + PL SwiGLU (keeping streaming chain intact) and falling
  // back act_cache to ARM DDR.
  HeterogeneousDomainSearchResult tightRes;
  {
    StaticConfig tightPl = makeVek280Target(12000, 16);
    HeterogeneousDomainSearchOptions opts;
    opts.searchChainingPolicy = true;
    tightRes = searchHeterogeneousDomainMapping(tightPl, problem, opts);
    check(tightRes.found && tightRes.exhaustive,
          "tight PL search must exhaustively find optimal plan");
    check(tightRes.prunedSpatialCount > 0,
          "tight PL search must prune over-budget PL subtrees");
    check(tightRes.bestEdgeLinkIds[0] == "pl_hle_ddr_to_aie",
          "tight PL: edge 0->1 should fall back to 3,537-LUT pl_hle_ddr_to_aie");
    check(tightRes.bestTaskCandidateIds[1] == "gate_up_aie",
          "tight PL: gate_up should stay on aie.array");
    check(tightRes.bestTaskCandidateIds[2] == "swiglu_pl",
          "tight PL: swiglu should stay on pl.fabric to preserve streaming chain");
    check(tightRes.bestTaskCandidateIds[3] == "down_aie",
          "tight PL: down_gemm should stay on aie.array");
    check(tightRes.bestTaskCandidateIds[4] == "cache_ddr",
          "tight PL: act_cache must fall back to DDR under 16-URAM cap");
    check(tightRes.bestEvaluation.usedSpatialResources["pl_lut"] == 10037,
          "tight PL: expected 3537+6500 = 10037 LUT used");
    check(tightRes.bestEvaluation.usedSpatialResources["pl_uram"] == 16,
          "tight PL: expected 16 URAM used");
    check(tightRes.bestEvaluation.makespanMs > fullRes.bestEvaluation.makespanMs,
          "tight PL makespan should be slower than full VEK280");
  }

  // 4. Minimal PL budget (1,000 LUT, 4 URAM — smaller than every PL IP & link):
  // Edge 0->1 (5.375 MiB) cannot cross fixed 4 MiB DMA or PL links, forcing
  // gate_up + swiglu onto ps.arm; however Edge 2->3 (16 KiB) still fits in
  // fixed_dma_ddr_to_aie, so the solver automatically discovers partial AIE
  // offload for down_gemm with 0 PL LUT/URAM!
  HeterogeneousDomainSearchResult zeroPlRes;
  {
    StaticConfig zeroPl = makeVek280Target(1000, 4);
    HeterogeneousDomainSearchOptions opts;
    opts.searchChainingPolicy = false;
    zeroPlRes = searchHeterogeneousDomainMapping(zeroPl, problem, opts);
    check(zeroPlRes.found && zeroPlRes.exhaustive,
          "zero PL search must exhaustively find optimal partial-AIE plan");
    check(zeroPlRes.prunedSpatialCount > 0,
          "zero PL search must prune PL candidates");
    check(zeroPlRes.bestTaskCandidateIds[1] == "gate_up_arm" &&
              zeroPlRes.bestTaskCandidateIds[2] == "swiglu_arm" &&
              zeroPlRes.bestTaskCandidateIds[3] == "down_aie" &&
              zeroPlRes.bestTaskCandidateIds[4] == "cache_ddr",
          "zero PL: gate_up/swiglu/cache fall back to ARM while down_gemm "
          "still offloads to AIE via fixed 4 MiB DMA");
    check(zeroPlRes.bestEdgeLinkIds[2] == "fixed_dma_ddr_to_aie",
          "zero PL: edge 2->3 (16 KiB) should use fixed_dma_ddr_to_aie");
    check(zeroPlRes.bestEvaluation.submissionCount == 1,
          "zero PL: partial AIE offload has 1 accelerator submission");
    check(zeroPlRes.bestEvaluation.usedSpatialResources.empty(),
          "zero PL: 0 PL spatial resources consumed");
    check(zeroPlRes.bestEvaluation.makespanMs >
              tightRes.bestEvaluation.makespanMs,
          "zero PL makespan must be slower than tight PL + AIE");
  }

  std::cout << "heterogeneous-domain-search PASS:\n"
            << "  full_vek280: makespan=" << fullRes.bestEvaluation.makespanMs
            << " ms, subs=" << fullRes.bestEvaluation.submissionCount
            << ", LUT=" << fullRes.bestEvaluation.usedSpatialResources["pl_lut"]
            << ", URAM=" << fullRes.bestEvaluation.usedSpatialResources["pl_uram"]
            << " (evals=" << fullRes.evaluatedCount
            << ", pruned_dma=" << fullRes.prunedDmaCount << ")\n"
            << "  tight_pl:    makespan=" << tightRes.bestEvaluation.makespanMs
            << " ms, subs=" << tightRes.bestEvaluation.submissionCount
            << ", LUT=" << tightRes.bestEvaluation.usedSpatialResources["pl_lut"]
            << ", URAM=" << tightRes.bestEvaluation.usedSpatialResources["pl_uram"]
            << " (evals=" << tightRes.evaluatedCount
            << ", pruned_spatial=" << tightRes.prunedSpatialCount << ")\n"
            << "  zero_pl_arm: makespan=" << zeroPlRes.bestEvaluation.makespanMs
            << " ms, subs=" << zeroPlRes.bestEvaluation.submissionCount
            << " (evals=" << zeroPlRes.evaluatedCount
            << ", pruned_spatial=" << zeroPlRes.prunedSpatialCount << ")\n";
  return 0;
}
