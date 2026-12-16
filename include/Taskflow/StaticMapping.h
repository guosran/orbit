#ifndef ORBIT_TASKFLOW_STATIC_MAPPING_H
#define ORBIT_TASKFLOW_STATIC_MAPPING_H
#include "Taskflow/StructuredProgram.h"
#include "llvm/Support/JSON.h"
#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
namespace orbit::taskflow {
struct StaticProvenance {
  std::string kind, source;
};
// Ownership is independent of accessibility and transfer connectivity.
struct StaticResourceDomain {
  std::string id, parent, kind;
  // Target-defined physical axes. Generic code validates types/references only.
  std::map<std::string, int64_t> coordinates;
};
struct StaticResource {
  std::string id, kind, device;
  int64_t capacity = 0;
  std::string domain;
  // Minimum reservation implications per unit; concurrent activities contend
  // through the referenced shared resource, independently of identifier names.
  std::map<std::string, int64_t> sharedResources;
  // "temporal" (time-multiplexed cores/DMAs, default) or "spatial_static"
  // (statically resident fabric resources such as PL LUT/BRAM/URAM/DSP/PLIO).
  std::string allocationMode = "temporal";
};
struct StaticMemory {
  std::string id;
  int64_t capacityBytes = 0;
  std::vector<std::string> accessibleDevices;
  std::string domain, kind;
  // When present, this is the precise allow-list; device access is legacy.
  std::vector<std::string> accessibleResources;
  // Allocation byte quantum; default 1 is payload accounting, not physical bank
  // alignment.
  int64_t alignmentBytes = 1;
  // False means physical byte capacity is not modeled by this target. The
  // internal INT64_MAX ceiling is arithmetic accounting, never physical SRAM.
  bool capacityKnown = true;
  // Fine-grained SRAM / DRAM architecture parameters (imported from target file;
  // aligned with amoeba/Orbit TargetArchitecture HardwareMemory):
  int64_t numBanks = 0;
  int64_t bankWidthBytes = 0;
  int64_t readPorts = 0;
  int64_t writePorts = 0;
  double accessCycles = 0.0;
  double bandwidthBytesPerMs = 0.0;
  // Off-chip channel contention model (e.g., 4-channel LPDDR4 on VEK280):
  int64_t physicalChannels = 0;
  double contentionPenaltyPerExtraPort = 0.0;
  // Physical Vitis/platform SP channel tags for round-robin AXI binding (e.g. ["LPDDR"] or ["DDR[0]","DDR[1]"]).
  std::vector<std::string> spTags;
  // Optional per-accessor direct access latency in cycles (e.g., local L1 = 0,
  // N/S/E/W neighbor shared L1 = 1, adjacent-column MemTile = 2).
  std::map<std::string, double> accessorLatencyCycles;
};
struct StaticTransfer {
  std::string id, source, target, resource, memory, sourceLayout, targetLayout;
  std::string sourceDtype, targetDtype, sourceDevice, targetDevice;
  double latencyMs = 0, bandwidthBytesPerMs = 0;
  int64_t minBytes = 0, maxBytes = INT64_MAX, temporaryBytes = 0;
  StaticProvenance provenance;
  std::string domain;
  // "materialized" (store-and-forward buffer transfer, default) or "streaming"
  // (pipelined PLIO / AIE cascade / ObjectFIFO channel with II & FIFO depth).
  std::string transferMode = "materialized";
  // On-chip communication primitive:
  // "unicast" | "broadcast" | "packet_multicast" | "cascade" | "neighbor_shared"
  std::string commMode = "unicast";
  int64_t maxFanout = 1;
  bool supportsInFlightRelayout = false;
  int64_t repeatCountMax = 1;
  int64_t portsPerChannel = 1;
  double initiationIntervalMs = 0;
  int64_t fifoDepthBytes = 0;
  // Optional DMA capability ceilings (0 = unconstrained, e.g. PL layout engine).
  int64_t maxDims = 0, maxStrideBytes = 0;
  // Optional static fabric resources consumed when this transforming link is
  // instantiated (e.g., PL hardware layout engine or Q4_G32 dequantizer).
  std::map<std::string, int64_t> staticResourceDemands;
};
struct StaticAssumptions {
  std::map<std::string, std::string> initialLocations, outputLocations;
  std::string overlap;
};
struct StaticConfig {
  std::string name;
  double clockFreqMHz = 0.0;
  int64_t arrayCols = 0;
  int64_t arrayRows = 0;
  std::vector<StaticResourceDomain> domains;
  std::vector<StaticResource> resources;
  std::vector<StaticMemory> memories;
  std::vector<StaticTransfer> links, conversions, synchronizations;
  StaticAssumptions assumptions;
  llvm::json::Value original = nullptr; // immutable identity/export only
};
struct StaticEvent {
  std::string id, kind;
  std::vector<std::string> dependsOn;
  std::map<std::string, int64_t> resourceDemands;
  double durationMs = 0, startMs = 0, endMs = 0;
  int64_t bytes = 0;
};
struct StaticAllocation {
  std::string id, buffer, memory, createdBy, lifetime;
  int64_t bytes = 0;
  double startMs = 0, endMs = 0;
};
struct StaticTotals {
  double makespanMs = 0, computeMs = 0, copyMs = 0, convertMs = 0, syncMs = 0,
         regionWallMs = 0;
  std::map<std::string, int64_t> peakMemoryBytes;
  int64_t transferBytes = 0;
};
struct StaticPlan {
  std::vector<StaticEvent> events;
  std::vector<StaticAllocation> allocations;
  StaticTotals totals;
};
// These functions validate topology/capacity without requiring calibrated
// costs.
bool validateMemoryArchitecture(const StaticConfig &, std::string &error);
bool memoryAccessible(const StaticConfig &, llvm::StringRef memory,
                      llvm::StringRef computeResource);
bool findMemoryPath(const StaticConfig &, llvm::StringRef source,
                    llvm::StringRef target, std::vector<std::string> &links,
                    std::string &error);
bool parseMemoryArchitecture(const llvm::json::Value &, StaticConfig &,
                             std::string &error);
llvm::json::Value serializeMemoryArchitecture(const StaticConfig &);
std::string staticFingerprint(const llvm::json::Value &);
bool scheduleStaticPlan(StaticPlan &, const StaticConfig &, std::string &error);
} // namespace orbit::taskflow
#endif
