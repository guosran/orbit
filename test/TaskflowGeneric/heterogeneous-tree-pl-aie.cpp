#include "Taskflow/HeterogeneousMapping.h"
#include "Taskflow/ProgramTargetBinding.h"
#include "Taskflow/StaticMapping.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

using namespace orbit::taskflow;

namespace {

// Construct a real-hardware-faithful AMD Versal AI Edge VEK280 (xcve2802)
// resource domain tree:
//   system -> { ps.arm, pl.fabric, aie.array -> { aie.k_cascade } }
StaticConfig buildVEK280Architecture() {
  StaticConfig c;
  c.domains = {
      {"system", "", "system", {}},
      {"ps.arm", "system", "host", {}},
      {"pl.fabric", "system", "device", {}},
      {"aie.array", "system", "device", {{"cols", 38}, {"rows", 8}}},
      {"aie.k_cascade", "aie.array", "subarray", {{"k_stages", 4}, {"n_par", 8}}},
  };

  // Temporal compute/transfer resources + SpatialStatic PL fabric resources
  c.resources = {
      {"arm.a72", "compute", "ps.arm", 2, "ps.arm", {}, "temporal"},
      {"pl.engine", "compute", "pl.fabric", 8, "pl.fabric", {}, "temporal"},
      {"aie.core32", "compute", "aie.array", 32, "aie.k_cascade", {}, "temporal"},
      {"ddr.axi_fixed", "transfer", "system", 4, "system", {}, "temporal"},
      {"pl.hle_dma", "transfer", "pl.fabric", 4, "pl.fabric", {}, "temporal"},
      {"pl.plio_stream", "communication", "pl.fabric", 32, "pl.fabric", {}, "temporal"},
      {"aie.cascade_link", "communication", "aie.array", 8, "aie.k_cascade", {}, "temporal"},
      // SpatialStatic PL fabric pools (exact xcve2802 capacities)
      {"pl.lut", "shared", "pl.fabric", 520704, "pl.fabric", {}, "spatial_static"},
      {"pl.bram", "shared", "pl.fabric", 600, "pl.fabric", {}, "spatial_static"},
      {"pl.uram", "shared", "pl.fabric", 264, "pl.fabric", {}, "spatial_static"},
      {"pl.dsp58", "shared", "pl.fabric", 1312, "pl.fabric", {}, "spatial_static"},
  };

  c.memories = {
      {"lpddr4", 8LL * 1024 * 1024 * 1024, {"ps.arm"}, "system", "ddr",
       {"arm.a72"}, 64, true},
      {"pl.uram_cache", 9LL * 1024 * 1024, {"pl.fabric"}, "pl.fabric", "uram",
       {"pl.engine"}, 64, true},
      {"aie.l1_sram", 32LL * 65536, {"aie.array"}, "aie.k_cascade", "local-sram",
       {"aie.core32"}, 64, true},
  };

  // 1. Fixed ShimDMA-like link with 4D / 4 MiB stride ceiling (materialized)
  {
    StaticTransfer l;
    l.id = "ddr_to_aie_fixed_dma";
    l.source = "lpddr4";
    l.target = "aie.l1_sram";
    l.resource = "ddr.axi_fixed";
    l.domain = "system";
    l.latencyMs = 0.05;
    l.bandwidthBytesPerMs = 22.57e6; // 22.57 GB/s
    l.transferMode = "materialized";
    l.maxDims = 4;
    l.maxStrideBytes = 4 * 1024 * 1024; // 4 MiB hard ceiling
    c.links.push_back(l);
  }

  // 2. Active Transforming Link: PL Hardware Layout Engine + Q4_G32 Dequantizer
  //    (arbitrary >20-bit strides, streaming II, consumes static PL LUT/BRAM/DSP)
  {
    StaticTransfer l;
    l.id = "ddr_to_pl_hle_q4";
    l.source = "lpddr4";
    l.target = "pl.uram_cache";
    l.resource = "pl.hle_dma";
    l.domain = "pl.fabric";
    l.sourceLayout = "row_major_q4";
    l.targetLayout = "blocked_5d_bf16";
    l.sourceDtype = "q4_g32";
    l.targetDtype = "bf16";
    l.latencyMs = 0.005;
    l.bandwidthBytesPerMs = 80.24e6; // 80.24 GB/s effective BF16
    l.transferMode = "streaming";
    l.initiationIntervalMs = 0.001;
    l.fifoDepthBytes = 32768;
    l.maxDims = 0;        // arbitrary dims
    l.maxStrideBytes = 0; // arbitrary >20-bit strides
    l.staticResourceDemands = {
        {"pl.lut", 3537 + 50768}, // HLE (3,537) + 256-lane Q4 dequant (50,768)
        {"pl.bram", 16},
        {"pl.dsp58", 1}, // 1 DSP in HLE, 0 DSP in Q4 dequantizer
    };
    c.links.push_back(l);
  }

  // 3. Streaming PLIO link from PL URAM Activation Cache -> AIE-ML 32-core array
  {
    StaticTransfer l;
    l.id = "pl_to_aie_plio_stream";
    l.source = "pl.uram_cache";
    l.target = "aie.l1_sram";
    l.resource = "pl.plio_stream";
    l.domain = "pl.fabric";
    l.latencyMs = 0.002;
    l.bandwidthBytesPerMs = 153.6e6; // 153.6 GB/s (32x 128b @ 300 MHz)
    l.transferMode = "streaming";
    l.initiationIntervalMs = 0.0005;
    l.fifoDepthBytes = 16384;
    c.links.push_back(l);
  }

  // 4. Materialized writeback from AIE-ML -> LPDDR4 (for ARM host consumption)
  {
    StaticTransfer l;
    l.id = "aie_to_ddr_wb";
    l.source = "aie.l1_sram";
    l.target = "lpddr4";
    l.resource = "ddr.axi_fixed";
    l.domain = "system";
    l.latencyMs = 0.02;
    l.bandwidthBytesPerMs = 22.57e6;
    l.transferMode = "materialized";
    c.links.push_back(l);
  }

  // 5. Streaming drain from AIE-ML -> PL (for PL-offloaded Softmax/SiLU)
  {
    StaticTransfer l;
    l.id = "aie_to_pl_stream";
    l.source = "aie.l1_sram";
    l.target = "pl.uram_cache";
    l.resource = "pl.plio_stream";
    l.domain = "pl.fabric";
    l.latencyMs = 0.002;
    l.bandwidthBytesPerMs = 38.4e6; // 8x 128b PLIO @ 300 MHz
    l.transferMode = "streaming";
    l.initiationIntervalMs = 0.0005;
    l.fifoDepthBytes = 8192;
    c.links.push_back(l);
  }

  return c;
}

} // namespace

int main() {
  std::string err;
  StaticConfig vek = buildVEK280Architecture();
  assert(validateMemoryArchitecture(vek, err) && err.c_str());

  // Test 1: JSON round-trip preserves allocation_mode, transfer_mode,
  // dma_capability, and static_resource_demands.
  auto serialized = serializeMemoryArchitecture(vek);
  StaticConfig parsed;
  assert(parseMemoryArchitecture(serialized, parsed, err) && err.c_str());
  auto lutRes = programResource(parsed, "pl.lut");
  assert(lutRes && lutRes->allocationMode == "spatial_static");
  auto hleLink = programLink(parsed, "ddr_to_pl_hle_q4");
  assert(hleLink && hleLink->transferMode == "streaming");
  assert(hleLink->staticResourceDemands.at("pl.lut") == 3537 + 50768);
  assert(hleLink->staticResourceDemands.at("pl.dsp58") == 1);

  // Test 2: DMA capability check — Qwen2.5-3B down_proj 5.375 MiB stride is
  // rejected by fixed 4 MiB DMA but accepted by PL Hardware Layout Engine.
  const int64_t downProjStride = 5636096; // 5.375 MiB
  auto fixedDma = programLink(parsed, "ddr_to_aie_fixed_dma");
  assert(fixedDma != nullptr);
  assert(!checkLinkDmaCapability(*fixedDma, 4, downProjStride, 45088768, err));
  assert(checkLinkDmaCapability(*hleLink, 5, downProjStride, 45088768, err));

  // Test 3: Heterogeneous 3-domain evaluation — compare:
  //   (A) Unfused: ARM prepare -> AIE GEMM (materialized) -> ARM Softmax
  //   (B) PL-offloaded + Streaming PLIO + Region-Chained:
  //       PL ActCache/HLE -> (streaming) AIE GEMM -> (streaming) PL Softmax
  HeterogeneousDomainMappingChoice unfused;
  unfused.hostDomain = "ps.arm";
  unfused.submissionLatencyMs = 0.22; // ~220 us XRT submit/wait per call
  unfused.tasks = {
      {"arm_prep", "ps.arm", "arm.a72", "lpddr4", 0.30, {}},
      {"aie_gemm", "aie.k_cascade", "aie.core32", "aie.l1_sram", 0.56, {}},
      {"arm_act", "ps.arm", "arm.a72", "lpddr4", 0.45, {}},
  };
  unfused.edges = {
      {0, 1, "ddr_to_aie_fixed_dma", 131072, 2, 4096, 1},
      {1, 2, "aie_to_ddr_wb", 131072, 2, 4096, 1},
  };
  HeterogeneousDomainMappingResult unfusedRes;
  assert(evaluateHeterogeneousDomainMapping(parsed, unfused, unfusedRes, err));
  assert(unfusedRes.slices.size() == 3);
  assert(unfusedRes.submissionCount == 1);

  HeterogeneousDomainMappingChoice plChained;
  plChained.hostDomain = "ps.arm";
  plChained.submissionLatencyMs = 0.22;
  plChained.chainStreamingRegions = true;
  plChained.tasks = {
      {"pl_act_cache", "pl.fabric", "pl.engine", "pl.uram_cache", 0.12,
       {{"pl.uram", 32}, {"pl.lut", 8062}}},
      {"aie_gemm", "aie.k_cascade", "aie.core32", "aie.l1_sram", 0.56, {}},
      {"pl_softmax", "pl.fabric", "pl.engine", "pl.uram_cache", 0.10,
       {{"pl.lut", 12000}, {"pl.dsp58", 16}}},
  };
  plChained.edges = {
      {0, 1, "pl_to_aie_plio_stream", 131072, 2, 0, 16},
      {1, 2, "aie_to_pl_stream", 131072, 2, 0, 16},
  };
  HeterogeneousDomainMappingResult plChainedRes;
  assert(
      evaluateHeterogeneousDomainMapping(parsed, plChained, plChainedRes, err));
  // Streaming PL <-> AIE tasks chain into ONE accelerator execution region!
  assert(plChainedRes.slices.size() == 1);
  assert(plChainedRes.submissionCount == 1);
  assert(plChainedRes.usedSpatialResources.at("pl.uram") == 32);
  assert(plChainedRes.usedSpatialResources.at("pl.lut") == 20062);
  assert(plChainedRes.usedSpatialResources.at("pl.dsp58") == 16);
  // Pipelined streaming + PL offload beats unfused ARM round-trip!
  assert(plChainedRes.makespanMs < unfusedRes.makespanMs);

  // Test 4: SpatialStatic fabric budget overflow guard (URAM > 264 rejected)
  HeterogeneousDomainMappingChoice overflow = plChained;
  overflow.tasks[2].staticResourceDemands["pl.uram"] = 240; // 32 + 240 > 264
  HeterogeneousDomainMappingResult overflowRes;
  assert(!evaluateHeterogeneousDomainMapping(parsed, overflow, overflowRes,
                                             err));
  assert(err.find("spatial_static budget exceeded on pl.uram") !=
         std::string::npos);

  // Test 5: PR 1 schema fields and cascade self-links survive JSON round-trip.
  StaticConfig schemaArchitecture = parsed;
  schemaArchitecture.clockFreqMHz = 1200.0;
  schemaArchitecture.arrayCols = 38;
  schemaArchitecture.arrayRows = 8;
  auto aieMemory = std::find_if(schemaArchitecture.memories.begin(),
                                schemaArchitecture.memories.end(),
                                [](const StaticMemory &memory) {
                                  return memory.id == "aie.l1_sram";
                                });
  assert(aieMemory != schemaArchitecture.memories.end());
  aieMemory->numBanks = 4;
  aieMemory->channelTags = {"aie-channel-0", "aie-channel-1"};
  StaticTransfer cascadeLink;
  cascadeLink.id = "aie_cascade_self";
  cascadeLink.source = "aie.l1_sram";
  cascadeLink.target = "aie.l1_sram";
  cascadeLink.resource = "aie.cascade_link";
  cascadeLink.domain = "aie.array";
  cascadeLink.commMode = "cascade";
  schemaArchitecture.links.push_back(cascadeLink);
  StaticTransfer conversion;
  conversion.id = "aie_conversion";
  conversion.domain = "aie.array";
  schemaArchitecture.conversions.push_back(conversion);
  StaticTransfer synchronization;
  synchronization.id = "aie_synchronization";
  synchronization.domain = "aie.array";
  schemaArchitecture.synchronizations.push_back(synchronization);
  StaticConfig schemaRoundTrip;
  assert(parseMemoryArchitecture(serializeMemoryArchitecture(schemaArchitecture),
                                 schemaRoundTrip, err));
  assert(schemaRoundTrip.clockFreqMHz == 1200.0);
  assert(schemaRoundTrip.arrayCols == 38 && schemaRoundTrip.arrayRows == 8);
  auto roundTripMemory = std::find_if(
      schemaRoundTrip.memories.begin(), schemaRoundTrip.memories.end(),
      [](const StaticMemory &memory) { return memory.id == "aie.l1_sram"; });
  assert(roundTripMemory != schemaRoundTrip.memories.end());
  assert(roundTripMemory->numBanks == 4);
  assert(roundTripMemory->channelTags.size() == 2);
  auto roundTripCascade = programLink(schemaRoundTrip, "aie_cascade_self");
  assert(roundTripCascade && roundTripCascade->commMode == "cascade");
  assert(roundTripCascade->source == "aie.l1_sram" &&
         roundTripCascade->target == "aie.l1_sram");
  assert(schemaRoundTrip.conversions.size() == 1 &&
         schemaRoundTrip.conversions[0].domain == "aie.array");
  assert(schemaRoundTrip.synchronizations.size() == 1 &&
         schemaRoundTrip.synchronizations[0].domain == "aie.array");

  // Test 6: reject uncalibrated paths, mismatched explicit links, and
  // per-task compute demands above the resource capacity.
  HeterogeneousDomainMappingChoice uncalibrated = unfused;
  StaticConfig uncalibratedArchitecture = parsed;
  auto uncalibratedLink = std::find_if(
      uncalibratedArchitecture.links.begin(), uncalibratedArchitecture.links.end(),
      [](const StaticTransfer &link) {
        return link.id == "ddr_to_aie_fixed_dma";
      });
  assert(uncalibratedLink != uncalibratedArchitecture.links.end());
  uncalibratedLink->bandwidthBytesPerMs = 0;
  HeterogeneousDomainMappingResult invalidResult;
  assert(!evaluateHeterogeneousDomainMapping(uncalibratedArchitecture,
                                              uncalibrated, invalidResult, err));

  HeterogeneousDomainMappingChoice mismatchedLink = unfused;
  mismatchedLink.edges[0].linkId = "aie_to_ddr_wb";
  assert(!evaluateHeterogeneousDomainMapping(parsed, mismatchedLink,
                                              invalidResult, err));

  HeterogeneousDomainMappingChoice excessComputeDemand = unfused;
  excessComputeDemand.tasks[1].staticResourceDemands["aie.core32"] = 33;
  assert(!evaluateHeterogeneousDomainMapping(parsed, excessComputeDemand,
                                              invalidResult, err));

  // Edgeless host->device slice causality: device slice must wait for host slice end.
  HeterogeneousDomainMappingChoice edgelessHostToDev;
  edgelessHostToDev.hostDomain = unfused.hostDomain;
  edgelessHostToDev.submissionLatencyMs = unfused.submissionLatencyMs;
  edgelessHostToDev.tasks = {unfused.tasks[0], unfused.tasks[1]};
  HeterogeneousDomainMappingResult edgelessRes;
  assert(evaluateHeterogeneousDomainMapping(parsed, edgelessHostToDev,
                                            edgelessRes, err));
  assert(edgelessRes.taskStartMs[1] >=
         unfused.tasks[0].computeMs + unfused.submissionLatencyMs - 1e-9);

  std::cout << "heterogeneous-tree-pl-aie PASS: unfused="
            << unfusedRes.makespanMs
            << " ms vs pl_chained=" << plChainedRes.makespanMs
            << " ms (LUT=" << plChainedRes.usedSpatialResources.at("pl.lut")
            << ", URAM=" << plChainedRes.usedSpatialResources.at("pl.uram")
            << ", slices=" << plChainedRes.slices.size() << ")\n";
  return 0;
}
