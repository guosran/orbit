#include "Taskflow/ProgramTargetBinding.h"
#include <set>
using namespace orbit::taskflow;
namespace {
bool fail(std::string &error, const std::string &message) {
  error = "program target binding: " + message;
  return false;
}
} // namespace
const StaticResourceDomain *
orbit::taskflow::programDomain(const StaticConfig &c, llvm::StringRef id) {
  for (const auto &d : c.domains)
    if (d.id == id)
      return &d;
  return nullptr;
}
const StaticResource *orbit::taskflow::programResource(const StaticConfig &c,
                                                       llvm::StringRef id) {
  for (const auto &r : c.resources)
    if (r.id == id)
      return &r;
  return nullptr;
}
const StaticMemory *orbit::taskflow::programMemory(const StaticConfig &c,
                                                   llvm::StringRef id) {
  for (const auto &m : c.memories)
    if (m.id == id)
      return &m;
  return nullptr;
}
const StaticTransfer *orbit::taskflow::programLink(const StaticConfig &c,
                                                   llvm::StringRef id) {
  for (const auto &l : c.links)
    if (l.id == id)
      return &l;
  return nullptr;
}
bool orbit::taskflow::programOwnerExists(const StaticConfig &c,
                                         llvm::StringRef id) {
  return !id.empty() && programDomain(c, id);
}
bool orbit::taskflow::programDomainContains(const StaticConfig &c,
                                            llvm::StringRef ancestor,
                                            llvm::StringRef descendant) {
  if (!programOwnerExists(c, ancestor) || !programOwnerExists(c, descendant))
    return false;
  std::set<std::string> seen;
  auto current = descendant.str();
  while (!current.empty()) {
    if (current == ancestor)
      return true;
    if (!seen.insert(current).second)
      return false;
    auto d = programDomain(c, current);
    if (!d)
      return false;
    current = d->parent;
  }
  return false;
}
bool orbit::taskflow::programResourceOwner(const StaticConfig &c,
                                           llvm::StringRef id,
                                           std::string &owner,
                                           std::string &error) {
  owner.clear();
  auto r = programResource(c, id);
  if (!r || !programOwnerExists(c, r->domain))
    return fail(error, "resource has no declared owner instance: " + id.str());
  owner = r->domain;
  return true;
}
bool orbit::taskflow::programMemoryOwner(const StaticConfig &c,
                                         llvm::StringRef id, std::string &owner,
                                         std::string &error) {
  owner.clear();
  auto m = programMemory(c, id);
  if (!m || !programOwnerExists(c, m->domain))
    return fail(error, "memory has no declared owner instance: " + id.str());
  owner = m->domain;
  return true;
}
bool orbit::taskflow::checkProgramTargetBinding(const StaticConfig &c,
                                                ProgramTargetBindingView b,
                                                int64_t capacity,
                                                std::string &error) {
  if (!validateMemoryArchitecture(c, error))
    return false;
  auto host = programMemory(c, b.hostMemory),
       local = programMemory(c, b.localMemory);
  auto compute = programResource(c, b.computeResource),
       dma = programResource(c, b.dmaResource),
       submit = programResource(c, b.submissionResource);
  if (!host || !local || host == local || !compute ||
      compute->kind != "compute" || !dma ||
      (dma->kind != "transfer" && dma->kind != "communication") || !submit ||
      submit->kind != "submission")
    return fail(error, "missing or incompatible memory/resource references");
  std::string owner;
  if (!programResourceOwner(c, b.computeResource, owner, error) ||
      !programMemoryOwner(c, b.localMemory, owner, error) ||
      !programMemoryOwner(c, b.hostMemory, owner, error) ||
      !programResourceOwner(c, b.dmaResource, owner, error) ||
      !programResourceOwner(c, b.submissionResource, owner, error))
    return false;
  if (capacity <= 0 ||
      (local->capacityKnown && capacity > local->capacityBytes))
    return fail(error,
                "payload budget exceeds target execution memory capacity");
  if (!memoryAccessible(c, b.localMemory, b.computeResource))
    return fail(error, "selected compute cannot access execution memory");
  for (bool input : {true, false}) {
    auto link = programLink(c, input ? b.inputLink : b.outputLink);
    if (!link || link->resource != b.dmaResource ||
        link->source != (input ? b.hostMemory : b.localMemory) ||
        link->target != (input ? b.localMemory : b.hostMemory))
      return fail(error, "transfer binding does not reference the selected "
                         "directed path/resource");
  }
  return true;
}

bool orbit::taskflow::programResourceDemands(
    const StaticConfig &c, const std::map<std::string, int64_t> &base,
    std::map<std::string, int64_t> &expanded, std::string &error) {
  expanded = base;
  if (!validateMemoryArchitecture(c, error))
    return false;
  // Architecture validation rejects cycles, so at most |resources| expansion
  // rounds propagate every implication, including transitive shared parents.
  for (size_t round = 0; round <= c.resources.size(); ++round) {
    bool changed = false;
    auto current = expanded;
    for (const auto &entry : current) {
      auto r = programResource(c, entry.first);
      if (!r || entry.second <= 0 || entry.second > r->capacity)
        return fail(error,
                    "invalid or over-capacity reservation: " + entry.first);
      for (const auto &share : r->sharedResources) {
        if (entry.second > INT64_MAX / share.second)
          return fail(error, "shared reservation overflow");
        int64_t need = entry.second * share.second;
        if (expanded[share.first] < need) {
          expanded[share.first] = need;
          changed = true;
        }
      }
    }
    if (!changed)
      return true;
  }
  return fail(error, "resource implication closure did not converge");
}

bool orbit::taskflow::checkStaticSpatialBudget(
    const StaticConfig &c,
    const std::vector<std::map<std::string, int64_t>> &activeDemands,
    std::map<std::string, int64_t> &usedSpatial, std::string &error) {
  usedSpatial.clear();
  if (!validateMemoryArchitecture(c, error))
    return false;
  for (const auto &base : activeDemands) {
    if (base.empty())
      continue;
    std::map<std::string, int64_t> expanded;
    if (!programResourceDemands(c, base, expanded, error))
      return false;
    for (const auto &entry : expanded) {
      auto resource = programResource(c, entry.first);
      if (!resource || resource->allocationMode != "spatial_static") {
        continue;
      }
      int64_t &sum = usedSpatial[entry.first];
      if (entry.second > INT64_MAX - sum) {
        return fail(error, "spatial_static budget overflow on " + entry.first);
      }
      sum += entry.second;
      if (sum > resource->capacity) {
        return fail(error, "spatial_static budget exceeded on " + entry.first +
                               " (" + std::to_string(sum) + " > " +
                               std::to_string(resource->capacity) + ")");
      }
    }
  }
  return true;
}

bool orbit::taskflow::checkLinkDmaCapability(const StaticTransfer &link,
                                             int64_t dims,
                                             int64_t maxStrideBytes,
                                             int64_t payloadBytes,
                                             std::string &error) {
  if (payloadBytes < link.minBytes || payloadBytes > link.maxBytes)
    return fail(error, "link " + link.id + " payload out of bounds (" +
                           std::to_string(payloadBytes) + " B)");
  if (link.maxDims > 0 && dims > link.maxDims)
    return fail(error, "link " + link.id + " exceeds max_dims (" +
                           std::to_string(dims) + " > " +
                           std::to_string(link.maxDims) + ")");
  if (link.maxStrideBytes > 0 && maxStrideBytes > link.maxStrideBytes)
    return fail(error, "link " + link.id + " exceeds max_stride_bytes (" +
                           std::to_string(maxStrideBytes) + " > " +
                           std::to_string(link.maxStrideBytes) + ")");
  return true;
}

bool orbit::taskflow::tryEstimateLinkTransferMs(const StaticTransfer &link,
                                                int64_t payloadBytes,
                                                int64_t streamTiles,
                                                double &outMs,
                                                std::string &error) {
  if (payloadBytes < 0 || streamTiles <= 0) {
    return fail(error, "invalid payloadBytes or streamTiles on link " + link.id);
  }
  if (payloadBytes > 0 && link.bandwidthBytesPerMs <= 0.0) {
    return fail(error, "uncalibrated bandwidth on link " + link.id +
                           " for non-zero payload");
  }
  double bwMs = (payloadBytes > 0)
                    ? (static_cast<double>(payloadBytes) /
                       link.bandwidthBytesPerMs)
                    : 0.0;
  if (link.transferMode == "streaming") {
    double pipeMs = (streamTiles > 1 && link.initiationIntervalMs > 0.0)
                        ? static_cast<double>(streamTiles - 1) *
                              link.initiationIntervalMs
                        : bwMs;
    outMs = link.latencyMs + std::max(pipeMs, bwMs);
    return true;
  }
  outMs = link.latencyMs + bwMs;
  return true;
}

double orbit::taskflow::estimateLinkTransferMs(const StaticTransfer &link,
                                               int64_t payloadBytes,
                                               int64_t streamTiles) {
  double outMs = 0.0;
  std::string ignored;
  if (tryEstimateLinkTransferMs(link, payloadBytes, streamTiles, outMs,
                                ignored)) {
    return outMs;
  }
  return link.latencyMs;
}
