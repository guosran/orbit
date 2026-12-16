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
