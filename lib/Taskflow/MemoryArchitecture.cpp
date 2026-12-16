#include "Taskflow/GenericMapping.h"
#include "Taskflow/ProgramTargetBinding.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <queue>
#include <set>
using namespace orbit::taskflow;
namespace {
using O = llvm::json::Object;
using A = llvm::json::Array;
using V = llvm::json::Value;
bool fail(std::string &e, const std::string &s) {
  e = "memory architecture: " + s;
  return false;
}
const StaticMemory *memory(const StaticConfig &c, llvm::StringRef id) {
  for (const auto &m : c.memories)
    if (m.id == id)
      return &m;
  return nullptr;
}
const StaticResource *resource(const StaticConfig &c, llvm::StringRef id) {
  for (const auto &r : c.resources)
    if (r.id == id)
      return &r;
  return nullptr;
}
A strings(const std::vector<std::string> &v) {
  A a;
  for (const auto &x : v)
    a.push_back(x);
  return a;
}
bool textFields(const O &o, std::initializer_list<llvm::StringRef> keys,
                std::string &e) {
  for (auto key : keys)
    if (auto v = o.get(key))
      if (!v->getAsString())
        return fail(e, "expected string " + key.str());
  return true;
}
bool readStrings(const O &o, llvm::StringRef key, std::vector<std::string> &out,
                 std::string &e) {
  auto value = o.get(key);
  if (!value)
    return true;
  auto a = value->getAsArray();
  if (!a)
    return fail(e, "expected array " + key.str());
  for (const auto &v : *a) {
    auto s = v.getAsString();
    if (!s || s->empty())
      return fail(e, "invalid string in " + key.str());
    out.push_back(s->str());
  }
  return true;
}
std::string string(const O &o, llvm::StringRef key) {
  return o.getString(key).value_or("").str();
}
StaticConfig npuArchitecture(int64_t capacity) {
  StaticConfig c;
  c.domains = {{"system", "", "system"},
               {"npu", "system", "device"},
               {"npu.tile(0,2)", "npu", "tile", {{"column", 0}, {"row", 2}}}};
  c.resources = {{"npu.compute", "compute", "npu", 1, "npu.tile(0,2)"},
                 {"npu.dma", "transfer", "npu", 1, "npu"},
                 {"host-submission", "submission", "host", 1, "system"},
                 {"host.worker", "compute", "host", 1, "system"}};
  c.memories = {{"system_memory_bo",
                 INT64_MAX,
                 {"host"},
                 "system",
                 "system-bo",
                 {"host.worker"}},
                {"aie_l1",
                 capacity,
                 {"npu"},
                 "npu.tile(0,2)",
                 "local-sram",
                 {"npu.compute"}}};
  for (bool input : {true, false}) {
    StaticTransfer t;
    t.id = input ? "host_to_l1" : "l1_to_host";
    t.source = input ? "system_memory_bo" : "aie_l1";
    t.target = input ? "aie_l1" : "system_memory_bo";
    t.resource = "npu.dma";
    t.domain = "npu";
    t.provenance = {"target_contract",
                    "serial explicit DMA; latency/bandwidth uncalibrated"};
    c.links.push_back(t);
  }
  return c;
}
} // namespace
bool orbit::taskflow::memoryAccessible(const StaticConfig &c,
                                       llvm::StringRef mid,
                                       llvm::StringRef rid) {
  auto m = memory(c, mid);
  auto r = resource(c, rid);
  if (!m || !r || r->kind != "compute")
    return false;
  if (!m->accessibleResources.empty())
    return std::find(m->accessibleResources.begin(),
                     m->accessibleResources.end(),
                     rid.str()) != m->accessibleResources.end();
  return std::find(m->accessibleDevices.begin(), m->accessibleDevices.end(),
                   r->device) != m->accessibleDevices.end();
}
bool orbit::taskflow::validateMemoryArchitecture(const StaticConfig &c,
                                                 std::string &e) {
  std::map<std::string, std::string> domains;
  std::set<std::string> ids;
  for (const auto &d : c.domains) {
    for (const auto &axis : d.coordinates)
      if (axis.first.empty())
        return fail(e, "empty coordinate axis");
    if (d.id.empty() || d.kind.empty() ||
        !domains.emplace(d.id, d.parent).second)
      return fail(e, "invalid/duplicate domain");
  }
  for (const auto &d : c.domains) {
    std::set<std::string> seen;
    std::string id = d.id;
    while (!id.empty()) {
      if (!domains.count(id) || !seen.insert(id).second)
        return fail(e, "unknown parent or cyclic domain ownership");
      id = domains.at(id);
    }
  }
  auto domain = [&](const std::string &d) {
    return d.empty() || domains.count(d);
  };
  for (const auto &r : c.resources)
    if (r.id.empty() || !ids.insert(r.id).second || r.capacity <= 0 ||
        (r.kind == "compute" && r.device.empty()) || !domain(r.domain) ||
        (r.kind != "compute" && r.kind != "communication" &&
         r.kind != "transfer" && r.kind != "submission" && r.kind != "shared") ||
        (r.allocationMode != "temporal" &&
         r.allocationMode != "spatial_static"))
      return fail(e, "invalid resource/domain/capacity/allocation_mode");
  std::map<std::string, int> sharedState;
  std::function<bool(const StaticResource &)> sharedVisit = [&](const auto &r) {
    if (sharedState[r.id] == 1)
      return false;
    if (sharedState[r.id] == 2)
      return true;
    sharedState[r.id] = 1;
    for (const auto &entry : r.sharedResources) {
      auto target = resource(c, entry.first);
      if (!target || entry.second <= 0 || entry.second > target->capacity ||
          !sharedVisit(*target))
        return false;
    }
    sharedState[r.id] = 2;
    return true;
  };
  for (const auto &r : c.resources)
    if (!sharedVisit(r))
      return fail(e, "invalid/cyclic shared resource reference");
  if (!std::isfinite(c.clockFreqMHz) || c.clockFreqMHz < 0.0 ||
      c.arrayCols < 0 || c.arrayRows < 0) {
    return fail(e, "invalid target clock_freq_mhz or array dimensions");
  }
  ids.clear();
  for (const auto &m : c.memories) {
    if (m.id.empty() || !ids.insert(m.id).second || m.capacityBytes <= 0 ||
        m.alignmentBytes <= 0 || !domain(m.domain) ||
        (m.accessibleDevices.empty() && m.accessibleResources.empty())) {
      return fail(e, "invalid memory/domain/capacity/access");
    }
    if (m.numBanks < 0 || m.bankWidthBytes < 0 || m.readPorts < 0 ||
        m.writePorts < 0 || m.physicalChannels < 0 ||
        !std::isfinite(m.accessCycles) || m.accessCycles < 0.0 ||
        !std::isfinite(m.bandwidthBytesPerMs) || m.bandwidthBytesPerMs < 0.0 ||
        !std::isfinite(m.contentionPenaltyPerExtraPort) ||
        m.contentionPenaltyPerExtraPort < 0.0) {
      return fail(e, "invalid memory bank/port/bandwidth/contention parameters");
    }
    for (const auto &latEntry : m.accessorLatencyCycles) {
      if (!std::isfinite(latEntry.second) || latEntry.second < 0.0) {
        return fail(e, "invalid memory accessor_latency_cycles value");
      }
    }
    if (!m.capacityKnown && m.capacityBytes != INT64_MAX)
      return fail(
          e,
          "unknown memory capacity must use the arithmetic accounting ceiling");
    std::set<std::string> seen;
    for (const auto &id : m.accessibleResources) {
      auto r = resource(c, id);
      if (!r || r->kind != "compute" || !seen.insert(id).second)
        return fail(e, "memory has unknown/duplicate compute accessor");
    }
  }
  if (c.memories.empty() || c.resources.empty())
    return fail(e, "memory and resource instances required");
  ids.clear();
  for (const auto &l : c.links) {
    auto r = resource(c, l.resource);
    bool allowPeerSelfLink =
        (l.commMode == "cascade" || l.commMode == "neighbor_shared");
    if (l.id.empty() || !ids.insert(l.id).second || !memory(c, l.source) ||
        !memory(c, l.target) || (l.source == l.target && !allowPeerSelfLink) ||
        !r ||
        (r->kind != "transfer" && r->kind != "communication") ||
        !domain(l.domain) || l.minBytes < 0 || l.maxBytes < l.minBytes ||
        l.temporaryBytes < 0 || !std::isfinite(l.latencyMs) ||
        l.latencyMs < 0 || !std::isfinite(l.bandwidthBytesPerMs) ||
        l.bandwidthBytesPerMs < 0)
      return fail(e, "invalid transfer path/resource/domain/cost");
    if (l.transferMode != "materialized" && l.transferMode != "streaming") {
      return fail(e, "invalid link transfer_mode");
    }
    if (l.commMode != "unicast" && l.commMode != "broadcast" &&
        l.commMode != "packet_multicast" && l.commMode != "cascade" &&
        l.commMode != "neighbor_shared") {
      return fail(e, "invalid link comm_mode: " + l.commMode);
    }
    if (l.maxFanout <= 0 || l.repeatCountMax <= 0 || l.portsPerChannel <= 0) {
      return fail(e, "invalid link fanout/repeat_count/ports_per_channel");
    }
    if (!std::isfinite(l.initiationIntervalMs) || l.initiationIntervalMs < 0 ||
        l.fifoDepthBytes < 0 || l.maxDims < 0 || l.maxStrideBytes < 0) {
      return fail(e, "invalid transfer path/resource/domain/cost");
    }
    for (const auto &demand : l.staticResourceDemands) {
      auto target = resource(c, demand.first);
      if (!target || demand.second <= 0) {
        return fail(e, "invalid link static resource demand: " + demand.first);
      }
    }
  }
  auto validateAuxiliaryTransfers = [&](const std::vector<StaticTransfer> &list,
                                        const char *kindName) -> bool {
    std::set<std::string> auxIds;
    for (const auto &item : list) {
      if (item.id.empty() || !auxIds.insert(item.id).second ||
          !domain(item.domain) || !std::isfinite(item.latencyMs) ||
          item.latencyMs < 0.0 || !std::isfinite(item.bandwidthBytesPerMs) ||
          item.bandwidthBytesPerMs < 0.0) {
        return fail(e, std::string("invalid ") + kindName + " entry");
      }
      if (!item.resource.empty() && !resource(c, item.resource)) {
        return fail(e, std::string("unknown ") + kindName + " resource: " +
                           item.resource);
      }
    }
    return true;
  };
  if (!validateAuxiliaryTransfers(c.conversions, "conversion") ||
      !validateAuxiliaryTransfers(c.synchronizations, "synchronization")) {
    return false;
  }
  return true;
}
bool orbit::taskflow::findMemoryPath(const StaticConfig &c,
                                     llvm::StringRef source,
                                     llvm::StringRef target,
                                     std::vector<std::string> &path,
                                     std::string &e) {
  path.clear();
  if (!validateMemoryArchitecture(c, e))
    return false;
  if (!memory(c, source) || !memory(c, target))
    return fail(e, "unknown path endpoint");
  std::queue<std::string> q;
  std::map<std::string, std::pair<std::string, std::string>> prev;
  q.push(source.str());
  prev[source.str()] = {"", ""};
  while (!q.empty()) {
    auto at = q.front();
    q.pop();
    if (at == target) {
      std::string cur = at;
      while (cur != source) {
        path.push_back(prev.at(cur).second);
        cur = prev.at(cur).first;
      }
      std::reverse(path.begin(), path.end());
      return true;
    }
    for (const auto &l : c.links)
      if (l.source == at && !prev.count(l.target)) {
        prev[l.target] = {at, l.id};
        q.push(l.target);
      }
  }
  return fail(e,
              "no transfer path from " + source.str() + " to " + target.str());
}
llvm::json::Value
orbit::taskflow::serializeMemoryArchitecture(const StaticConfig &c) {
  A domains, resources, memories, links;
  for (const auto &d : c.domains) {
    O x{{"id", d.id}, {"parent", d.parent}, {"kind", d.kind}};
    if (!d.coordinates.empty()) {
      O coords;
      for (auto &a : d.coordinates)
        coords[a.first] = a.second;
      x["coordinates"] = std::move(coords);
    }
    domains.push_back(std::move(x));
  }
  for (const auto &r : c.resources) {
    O x{{"id", r.id},
        {"kind", r.kind},
        {"device", r.device},
        {"capacity", r.capacity},
        {"domain", r.domain}};
    if (!r.sharedResources.empty()) {
      O shares;
      for (auto &a : r.sharedResources)
        shares[a.first] = a.second;
      x["shared_resources"] = std::move(shares);
    }
    if (r.allocationMode != "temporal") {
      x["allocation_mode"] = r.allocationMode;
    }
    resources.push_back(std::move(x));
  }
  for (const auto &m : c.memories) {
    O entry{{"id", m.id},
            {"capacity_bytes", m.capacityBytes},
            {"accessible_devices", strings(m.accessibleDevices)},
            {"accessible_resources", strings(m.accessibleResources)},
            {"domain", m.domain},
            {"kind", m.kind}};
    if (!m.capacityKnown) {
      entry["capacity_bytes"] = nullptr;
      entry["capacity_known"] = false;
    }
    if (m.alignmentBytes != 1) {
      entry["alignment_bytes"] = m.alignmentBytes;
    }
    if (m.numBanks > 0) {
      entry["num_banks"] = m.numBanks;
    }
    if (m.bankWidthBytes > 0) {
      entry["bank_width_bytes"] = m.bankWidthBytes;
    }
    if (m.readPorts > 0) {
      entry["read_ports"] = m.readPorts;
    }
    if (m.writePorts > 0) {
      entry["write_ports"] = m.writePorts;
    }
    if (m.accessCycles > 0) {
      entry["access_cycles"] = m.accessCycles;
    }
    if (m.bandwidthBytesPerMs > 0) {
      entry["bandwidth_bytes_per_ms"] = m.bandwidthBytesPerMs;
    }
    if (m.physicalChannels > 0) {
      entry["physical_channels"] = m.physicalChannels;
    }
    if (m.contentionPenaltyPerExtraPort > 0) {
      entry["contention_penalty_per_extra_port"] =
          m.contentionPenaltyPerExtraPort;
    }
    if (!m.channelTags.empty()) {
      A tags;
      for (const auto &tag : m.channelTags) {
        tags.push_back(tag);
      }
      entry["channel_tags"] = std::move(tags);
    }
    if (!m.accessorLatencyCycles.empty()) {
      O lats;
      for (const auto &latEntry : m.accessorLatencyCycles) {
        lats[latEntry.first] = latEntry.second;
      }
      entry["accessor_latency_cycles"] = std::move(lats);
    }
    memories.push_back(std::move(entry));
  }
  for (const auto &link : c.links) {
    O entry{{"id", link.id},
            {"source", link.source},
            {"target", link.target},
            {"resource", link.resource},
            {"domain", link.domain},
            {"latency_ms", link.latencyMs},
            {"bandwidth_bytes_per_ms", link.bandwidthBytesPerMs},
            {"min_bytes", link.minBytes},
            {"max_bytes", link.maxBytes},
            {"temporary_bytes", link.temporaryBytes},
            {"source_layout", link.sourceLayout},
            {"target_layout", link.targetLayout},
            {"source_dtype", link.sourceDtype},
            {"target_dtype", link.targetDtype},
            {"memory", link.memory},
            {"source_device", link.sourceDevice},
            {"target_device", link.targetDevice},
            {"provenance", O{{"kind", link.provenance.kind},
                             {"source", link.provenance.source}}},
            {"cost_status",
             link.bandwidthBytesPerMs > 0 && !link.provenance.source.empty()
                 ? "target_estimate"
                 : "uncalibrated"}};
    if (link.transferMode != "materialized") {
      entry["transfer_mode"] = link.transferMode;
    }
    if (link.commMode != "unicast") {
      entry["comm_mode"] = link.commMode;
    }
    if (link.maxFanout > 1) {
      entry["max_fanout"] = link.maxFanout;
    }
    if (link.supportsInFlightRelayout) {
      entry["supports_in_flight_relayout"] = true;
    }
    if (link.repeatCountMax > 1) {
      entry["repeat_count_max"] = link.repeatCountMax;
    }
    if (link.portsPerChannel > 1) {
      entry["ports_per_channel"] = link.portsPerChannel;
    }
    if (link.initiationIntervalMs > 0) {
      entry["initiation_interval_ms"] = link.initiationIntervalMs;
    }
    if (link.fifoDepthBytes > 0) {
      entry["fifo_depth_bytes"] = link.fifoDepthBytes;
    }
    if (link.maxDims > 0) {
      entry["max_dims"] = link.maxDims;
    }
    if (link.maxStrideBytes > 0) {
      entry["max_stride_bytes"] = link.maxStrideBytes;
    }
    if (!link.staticResourceDemands.empty()) {
      O demands;
      for (const auto &demand : link.staticResourceDemands) {
        demands[demand.first] = demand.second;
      }
      entry["static_resource_demands"] = std::move(demands);
    }
    links.push_back(std::move(entry));
  }
  O root{{"domains", std::move(domains)},
         {"resources", std::move(resources)},
         {"memories", std::move(memories)},
         {"links", std::move(links)}};
  if (!c.name.empty())
    root["name"] = c.name;
  if (c.clockFreqMHz > 0)
    root["clock_freq_mhz"] = c.clockFreqMHz;
  if (c.arrayCols > 0)
    root["array_cols"] = c.arrayCols;
  if (c.arrayRows > 0)
    root["array_rows"] = c.arrayRows;
  if (!c.conversions.empty()) {
    A convs;
    for (const auto &transfer : c.conversions) {
      O obj{{"id", transfer.id},
            {"source", transfer.source},
            {"target", transfer.target},
            {"resource", transfer.resource},
            {"latency_ms", transfer.latencyMs},
            {"bandwidth_bytes_per_ms", transfer.bandwidthBytesPerMs},
            {"source_layout", transfer.sourceLayout},
            {"target_layout", transfer.targetLayout},
            {"source_dtype", transfer.sourceDtype},
            {"target_dtype", transfer.targetDtype}};
      if (!transfer.domain.empty()) {
        obj["domain"] = transfer.domain;
      }
      convs.push_back(std::move(obj));
    }
    root["conversions"] = std::move(convs);
  }
  if (!c.synchronizations.empty()) {
    A syncs;
    for (const auto &transfer : c.synchronizations) {
      O obj{{"id", transfer.id},
            {"source", transfer.source},
            {"target", transfer.target},
            {"resource", transfer.resource},
            {"latency_ms", transfer.latencyMs},
            {"bandwidth_bytes_per_ms", transfer.bandwidthBytesPerMs}};
      if (!transfer.domain.empty()) {
        obj["domain"] = transfer.domain;
      }
      syncs.push_back(std::move(obj));
    }
    root["synchronizations"] = std::move(syncs);
  }
  return root;
}
bool orbit::taskflow::parseMemoryArchitecture(const V &v, StaticConfig &c,
                                              std::string &e) {
  c = {};
  auto o = v.getAsObject();
  if (!o)
    return fail(e, "expected target object");
  if (auto name = o->getString("name")) {
    c.name = name->str();
  }
  if (const V *p = o->get("clock_freq_mhz")) {
    if (auto number = p->getAsNumber()) {
      c.clockFreqMHz = *number;
    } else {
      return fail(e, "clock_freq_mhz must be number");
    }
  }
  if (const V *p = o->get("array_cols")) {
    if (auto number = p->getAsInteger()) {
      c.arrayCols = *number;
    } else {
      return fail(e, "array_cols must be integer");
    }
  }
  if (const V *p = o->get("array_rows")) {
    if (auto number = p->getAsInteger()) {
      c.arrayRows = *number;
    } else {
      return fail(e, "array_rows must be integer");
    }
  }
  if (auto domainsValue = o->get("domains")) {
    if (!domainsValue->getAsArray()) {
      return fail(e, "domains must be array");
    }
  }
  if (auto ds = o->getArray("domains"))
    for (const auto &v : *ds) {
      auto x = v.getAsObject();
      if (!x || !textFields(*x, {"id", "parent", "kind"}, e))
        return fail(e, "invalid domain");
      StaticResourceDomain d{string(*x, "id"), string(*x, "parent"),
                             string(*x, "kind")};
      if (auto value = x->get("coordinates")) {
        auto coords = value->getAsObject();
        if (!coords)
          return fail(e, "coordinates must be integer object");
        for (const auto &entry : *coords) {
          auto n = entry.second.getAsInteger();
          if (!n || entry.first.str().empty())
            return fail(e, "invalid coordinate axis/value");
          d.coordinates[entry.first.str()] = *n;
        }
      }
      c.domains.push_back(std::move(d));
    }
  auto rs = o->getArray("resources"), ms = o->getArray("memories"),
       ls = o->getArray("links");
  if (!rs || !ms || !ls)
    return fail(e, "resources/memories/links arrays required");
  for (const auto &v : *rs) {
    auto x = v.getAsObject();
    if (!x || !textFields(*x, {"id", "kind", "device", "domain", "allocation_mode"}, e))
      return fail(e, "invalid resource");
    auto capacity = x->getInteger("capacity");
    if (!capacity)
      return fail(e, "resource capacity required");
    StaticResource r{string(*x, "id"), string(*x, "kind"), string(*x, "device"),
                     *capacity, string(*x, "domain")};
    if (auto mode = x->getString("allocation_mode"))
      r.allocationMode = mode->str();
    if (auto value = x->get("shared_resources")) {
      auto shares = value->getAsObject();
      if (!shares)
        return fail(e, "shared_resources must be integer object");
      for (const auto &entry : *shares) {
        auto number = entry.second.getAsInteger();
        if (!number)
          return fail(e, "invalid shared resource units");
        r.sharedResources[entry.first.str()] = *number;
      }
    }
    c.resources.push_back(std::move(r));
  }
  for (const auto &v : *ms) {
    auto x = v.getAsObject();
    if (!x || !textFields(*x, {"id", "kind", "domain"}, e))
      return fail(e, "invalid memory");
    StaticMemory m;
    m.id = string(*x, "id");
    m.domain = string(*x, "domain");
    m.kind = string(*x, "kind");
    if (auto known = x->get("capacity_known")) {
      auto value = known->getAsBoolean();
      if (!value)
        return fail(e, "capacity_known must be boolean");
      m.capacityKnown = *value;
    }
    auto capacity = x->getInteger("capacity_bytes");
    if (m.capacityKnown) {
      if (!capacity)
        return fail(e, "known memory capacity required");
      m.capacityBytes = *capacity;
    } else {
      auto value = x->get("capacity_bytes");
      if (!value || !value->getAsNull())
        return fail(e, "unknown memory capacity requires null bytes");
      m.capacityBytes = INT64_MAX;
    }
    if (auto value = x->get("alignment_bytes")) {
      auto alignment = value->getAsInteger();
      if (!alignment)
        return fail(e, "integer memory alignment required");
      m.alignmentBytes = *alignment;
    }
    for (auto entry :
         {std::make_pair("num_banks", &m.numBanks),
          std::make_pair("bank_width_bytes", &m.bankWidthBytes),
          std::make_pair("read_ports", &m.readPorts),
          std::make_pair("write_ports", &m.writePorts),
          std::make_pair("physical_channels", &m.physicalChannels)})
      if (const V *p = x->get(entry.first)) {
        auto val = p->getAsInteger();
        if (!val || *val < 0)
          return fail(e, std::string("invalid integer memory field ") + entry.first);
        *entry.second = *val;
      }
    for (auto entry :
         {std::make_pair("access_cycles", &m.accessCycles),
          std::make_pair("bandwidth_bytes_per_ms", &m.bandwidthBytesPerMs),
          std::make_pair("contention_penalty_per_extra_port",
                         &m.contentionPenaltyPerExtraPort)})
      if (const V *p = x->get(entry.first)) {
        auto val = p->getAsNumber();
        if (!val || *val < 0)
          return fail(e, std::string("invalid numeric memory field ") + entry.first);
        *entry.second = *val;
      }
    if (auto value = x->get("accessor_latency_cycles")) {
      auto lats = value->getAsObject();
      if (!lats)
        return fail(e, "accessor_latency_cycles must be object");
      for (const auto &entry : *lats) {
        auto val = entry.second.getAsNumber();
        if (!val || *val < 0)
          return fail(e, "invalid accessor_latency_cycles value");
        m.accessorLatencyCycles[entry.first.str()] = *val;
      }
    }
    if (!readStrings(*x, "accessible_devices", m.accessibleDevices, e) ||
        !readStrings(*x, "accessible_resources", m.accessibleResources, e))
      return false;
    if (x->get("channel_tags") && !readStrings(*x, "channel_tags", m.channelTags, e)) {
      return false;
    } else if (x->get("sp_tags") && !readStrings(*x, "sp_tags", m.channelTags, e)) {
      return false;
    }
    c.memories.push_back(m);
  }
  for (const auto &v : *ls) {
    auto x = v.getAsObject();
    if (!x ||
        !textFields(*x,
                    {"id", "source", "target", "resource", "domain", "memory",
                     "source_device", "target_device", "source_layout",
                     "target_layout", "source_dtype", "target_dtype",
                     "transfer_mode", "comm_mode"},
                    e))
      return fail(e, "invalid link");
    StaticTransfer link;
    link.id = string(*x, "id");
    link.source = string(*x, "source");
    link.target = string(*x, "target");
    link.resource = string(*x, "resource");
    link.domain = string(*x, "domain");
    for (auto entry :
         {std::make_pair("latency_ms", &link.latencyMs),
          std::make_pair("bandwidth_bytes_per_ms", &link.bandwidthBytesPerMs)}) {
      if (const V *value = x->get(entry.first)) {
        auto number = value->getAsNumber();
        if (!number) {
          return fail(e, "invalid link cost");
        }
        *entry.second = *number;
      }
    }
    for (auto entry : {std::make_pair("min_bytes", &link.minBytes),
                       std::make_pair("max_bytes", &link.maxBytes),
                       std::make_pair("temporary_bytes", &link.temporaryBytes)}) {
      if (const V *value = x->get(entry.first)) {
        auto number = value->getAsInteger();
        if (!number) {
          return fail(e, "invalid link byte constraint");
        }
        *entry.second = *number;
      }
    }
    link.sourceLayout = string(*x, "source_layout");
    link.targetLayout = string(*x, "target_layout");
    link.sourceDtype = string(*x, "source_dtype");
    link.targetDtype = string(*x, "target_dtype");
    link.memory = string(*x, "memory");
    link.sourceDevice = string(*x, "source_device");
    link.targetDevice = string(*x, "target_device");
    if (auto p = x->getObject("provenance"))
      link.provenance = {string(*p, "kind"), string(*p, "source")};
    if (auto mode = x->getString("transfer_mode"))
      link.transferMode = mode->str();
    if (auto cmode = x->getString("comm_mode"))
      link.commMode = cmode->str();
    if (const V *p = x->get("supports_in_flight_relayout")) {
      auto booleanValue = p->getAsBoolean();
      if (!booleanValue)
        return fail(e, "supports_in_flight_relayout must be boolean");
      link.supportsInFlightRelayout = *booleanValue;
    }
    for (auto entry :
         {std::make_pair("max_fanout", &link.maxFanout),
          std::make_pair("repeat_count_max", &link.repeatCountMax),
          std::make_pair("ports_per_channel", &link.portsPerChannel)}) {
      if (const V *value = x->get(entry.first)) {
        auto number = value->getAsInteger();
        if (!number || *number <= 0) {
          return fail(e, std::string("invalid integer link field ") + entry.first);
        }
        *entry.second = *number;
      }
    }
    if (const V *p = x->get("initiation_interval_ms")) {
      auto number = p->getAsNumber();
      if (!number)
        return fail(e, "invalid link initiation_interval_ms");
      link.initiationIntervalMs = *number;
    }
    for (auto entry : {std::make_pair("fifo_depth_bytes", &link.fifoDepthBytes),
                       std::make_pair("max_dims", &link.maxDims),
                       std::make_pair("max_stride_bytes", &link.maxStrideBytes)}) {
      if (const V *value = x->get(entry.first)) {
        auto number = value->getAsInteger();
        if (!number) {
          return fail(e, "invalid link streaming/dma constraint");
        }
        *entry.second = *number;
      }
    }
    if (auto value = x->get("static_resource_demands")) {
      auto demands = value->getAsObject();
      if (!demands)
        return fail(e, "static_resource_demands must be integer object");
      for (const auto &entry : *demands) {
        auto number = entry.second.getAsInteger();
        if (!number)
          return fail(e, "invalid link static resource units");
        link.staticResourceDemands[entry.first.str()] = *number;
      }
    }
    c.links.push_back(std::move(link));
  }
  auto parseOptionalTransfers = [&](const char *key,
                                    std::vector<StaticTransfer> &dst) -> bool {
    const V *transfersValue = o->get(key);
    if (!transfersValue) {
      return true;
    }
    const A *transfers = transfersValue->getAsArray();
    if (!transfers) {
      return fail(e, std::string(key) + " must be array");
    }
    for (const auto &item : *transfers) {
      auto object = item.getAsObject();
      if (!object) {
        return fail(e, std::string("invalid entry in ") + key);
      }
      StaticTransfer transfer;
      transfer.id = string(*object, "id");
      transfer.source = string(*object, "source");
      transfer.target = string(*object, "target");
      transfer.resource = string(*object, "resource");
      transfer.domain = string(*object, "domain");
      if (auto number = object->getNumber("latency_ms")) {
        transfer.latencyMs = *number;
      }
      if (auto number = object->getNumber("bandwidth_bytes_per_ms")) {
        transfer.bandwidthBytesPerMs = *number;
      }
      transfer.sourceLayout = string(*object, "source_layout");
      transfer.targetLayout = string(*object, "target_layout");
      transfer.sourceDtype = string(*object, "source_dtype");
      transfer.targetDtype = string(*object, "target_dtype");
      dst.push_back(std::move(transfer));
    }
    return true;
  };
  if (!parseOptionalTransfers("conversions", c.conversions) ||
      !parseOptionalTransfers("synchronizations", c.synchronizations))
    return false;
  return validateMemoryArchitecture(c, e);
}
GenericMemoryBinding::GenericMemoryBinding()
    : architecture(npuArchitecture(24576)) {}
llvm::json::Value
orbit::taskflow::serializeGenericMemory(const GenericMemoryBinding &b) {
  return O{{"architecture", serializeMemoryArchitecture(b.architecture)},
           {"binding", O{{"host_memory", b.hostMemory},
                         {"local_memory", b.localMemory},
                         {"compute_resource", b.computeResource},
                         {"dma_resource", b.dmaResource},
                         {"input_link", b.inputLink},
                         {"output_link", b.outputLink},
                         {"submission_resource", b.submissionResource},
                         {"host_air_memory_space", 0},
                         {"local_air_memory_space", 2}}}};
}
bool orbit::taskflow::checkGenericMemory(const GenericMemoryBinding &b,
                                         int64_t capacity, std::string &e) {
  ProgramTargetBindingView view{
      b.hostMemory, b.localMemory, b.computeResource,   b.dmaResource,
      b.inputLink,  b.outputLink,  b.submissionResource};
  return checkProgramTargetBinding(b.architecture, view, capacity, e);
}
bool orbit::taskflow::configureGenericMemory(const V &config, int64_t capacity,
                                             GenericMemoryBinding &b,
                                             std::string &e) {
  b = GenericMemoryBinding{};
  b.architecture = npuArchitecture(capacity);
  auto object = config.getAsObject();
  auto cfg = object ? object->getObject("generic_air") : nullptr;
  if (cfg) {
    if (auto v = cfg->get("memory_architecture"))
      if (!parseMemoryArchitecture(*v, b.architecture, e))
        return false;
    if (auto v = cfg->get("memory_binding")) {
      auto o = v->getAsObject();
      if (!o)
        return fail(e, "expected memory_binding object");
      for (auto entry :
           {std::make_pair("host_memory", &b.hostMemory),
            std::make_pair("local_memory", &b.localMemory),
            std::make_pair("compute_resource", &b.computeResource),
            std::make_pair("dma_resource", &b.dmaResource),
            std::make_pair("input_link", &b.inputLink),
            std::make_pair("output_link", &b.outputLink),
            std::make_pair("submission_resource", &b.submissionResource)})
        if (const V *v = o->get(entry.first)) {
          auto s = v->getAsString();
          if (!s || s->empty())
            return fail(e, "invalid memory binding identifier");
          *entry.second = s->str();
        }
    }
  }
  return checkGenericMemory(b, capacity, e);
}
llvm::json::Value orbit::taskflow::serializeGenericCapabilities(
    const GenericTargetCapabilities &c) {
  A align, impl;
  for (auto n : c.tileAlignment)
    align.push_back(n);
  for (const auto &i : c.implementations)
    impl.push_back(O{{"kind", i.kind}, {"lanes", i.lanes}});
  return O{
      {"capacity_bytes", c.capacityBytes},
      {"max_group_inputs", c.maxGroupInputs},
      {"max_group_outputs", c.maxGroupOutputs},
      {"acquire_all_inputs_at_group_entry", c.acquireAllInputsAtGroupEntry},
      {"tile_alignment", std::move(align)},
      {"implementations", std::move(impl)}};
}
bool orbit::taskflow::checkGenericCapabilities(
    const GenericMemoryBinding &b, const GenericTargetCapabilities &c,
    std::string &e) {
  if (c.maxGroupInputs < 0 || c.maxGroupOutputs < 0 ||
      c.tileAlignment.size() != 3 || c.implementations.empty() ||
      !checkGenericMemory(b, c.capacityBytes, e))
    return fail(e, "invalid target capability coverage");
  for (auto n : c.tileAlignment)
    if (n <= 0)
      return fail(e, "positive tile alignment required");
  std::set<std::pair<std::string, int64_t>> seen;
  for (const auto &i : c.implementations)
    if (!((i.kind == "scalar" && i.lanes == 1) ||
          (i.kind == "scalar-product-vector-add-f32" && i.lanes == 8) ||
          (i.kind == "aie2p-bf16-mmul-f32acc" && i.lanes == 1)) ||
        !seen.emplace(i.kind, i.lanes).second)
      return fail(e, "unsupported/duplicate target implementation");
  if (c.identity !=
      staticFingerprint(O{{"memory", serializeGenericMemory(b)},
                          {"capabilities", serializeGenericCapabilities(c)}}))
    return fail(e, "target capability identity changed");
  return true;
}
bool orbit::taskflow::getGenericTargetCapabilities(const V &config,
                                                   GenericTargetCapabilities &c,
                                                   std::string &e) {
  c = {};
  auto object = config.getAsObject();
  auto cfg = object ? object->getObject("generic_air") : nullptr;
  if (cfg)
    if (auto v = cfg->get("capacity_bytes")) {
      auto n = v->getAsInteger();
      if (!n)
        return fail(e, "integer capacity required");
      c.capacityBytes = *n;
    }
  GenericMemoryBinding b;
  if (!configureGenericMemory(config, c.capacityBytes, b, e))
    return false;
  if (cfg)
    if (auto v = cfg->get("capabilities")) {
      auto cap = v->getAsObject();
      if (!cap)
        return fail(e, "capabilities must be object");
      for (auto entry :
           {std::make_pair("max_group_inputs", &c.maxGroupInputs),
            std::make_pair("max_group_outputs", &c.maxGroupOutputs)})
        if (auto v = cap->get(entry.first)) {
          auto n = v->getAsInteger();
          if (!n || *n < 0)
            return fail(e, "nonnegative group stream limit required");
          *entry.second = *n;
        }
      if (auto v = cap->get("acquire_all_inputs_at_group_entry")) {
        auto b = v->getAsBoolean();
        if (!b)
          return fail(e, "input acquisition policy must be boolean");
        c.acquireAllInputsAtGroupEntry = *b;
      }
      if (auto v = cap->get("tile_alignment")) {
        auto a = v->getAsArray();
        if (!a || a->size() != 3)
          return fail(e, "three tile alignments required");
        c.tileAlignment.clear();
        for (const auto &v : *a) {
          auto n = v.getAsInteger();
          if (!n || *n <= 0)
            return fail(e, "positive tile alignment required");
          c.tileAlignment.push_back(*n);
        }
      }
      if (auto v = cap->get("implementations")) {
        auto a = v->getAsArray();
        if (!a)
          return fail(e, "implementation capabilities must be array");
        c.implementations.clear();
        for (const auto &v : *a) {
          auto o = v.getAsObject();
          if (!o)
            return fail(e, "invalid implementation capability");
          GenericTaskImplementation i;
          i.kind = string(*o, "kind");
          i.lanes = (i.kind == "scalar" || i.kind == "aie2p-bf16-mmul-f32acc")
                        ? 1
                        : 8;
          if (auto v = o->get("lanes")) {
            auto n = v->getAsInteger();
            if (!n)
              return fail(e, "integer vector lanes required");
            i.lanes = *n;
          }
          c.implementations.push_back(i);
        }
      }
    }
  c.identity =
      staticFingerprint(O{{"memory", serializeGenericMemory(b)},
                          {"capabilities", serializeGenericCapabilities(c)}});
  return checkGenericCapabilities(b, c, e);
}

std::string orbit::taskflow::staticFingerprint(const llvm::json::Value &v) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << v;
  auto d = llvm::SHA256::hash(llvm::arrayRefFromStringRef(s));
  return llvm::toHex(d, true);
}
