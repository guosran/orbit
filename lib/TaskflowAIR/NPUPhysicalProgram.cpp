#include "Taskflow/NPUPhysicalProgram.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
namespace j = llvm::json;
bool orbit::taskflow::buildNPUPhysicalProgram(
    ModuleOp source, const j::Value &config, ArrayRef<NPUShardBinding> bindings,
    OwningOpRef<ModuleOp> &normalized, ProgramGraph &graph, j::Value &receipt,
    std::string &error, ArrayRef<MappingTaskPlacement> taskPlacements) {
  NPUIndependentTargetDomain domain;
  TaskflowSourceNormalizationWitness witness;
  GenericAnalysis analysis;
  if (!readNPUIndependentTargetDomain(config, domain, error) ||
      failed(normalizeTaskflowSource(source, normalized, witness, error)) ||
      !analyzeGenericProgram(*normalized, analysis, error))
    return false;
  StaticConfig target;
  target.domains = {{"system", "", "system"}, {"npu", "system", "device"}};
  target.resources = {{"host.worker", "compute", "host", 1, "system"},
                      {"host-submission", "submission", "host", 1, "system"}};
  target.memories = {{"system_memory_bo",
                      INT64_MAX,
                      {"host"},
                      "system",
                      "system-bo",
                      {"host.worker"}}};
  for (const auto &binding : bindings) {
    if (binding.column < domain.firstColumn ||
        binding.column >= domain.firstColumn + domain.columns ||
        binding.row < domain.firstComputeRow ||
        binding.row >= domain.firstComputeRow + domain.computeRows) {
      error = "physical NPU program: duplicate or out-of-target coordinate";
      return false;
    }
  }
  for (int64_t column = domain.firstColumn;
       column < domain.firstColumn + domain.columns; ++column)
    target.domains.push_back({"npu.column." + std::to_string(column),
                              "npu",
                              "column",
                              {{"column", column}}});
  // Both shim DMA directions have two hardware channels per column. These
  // are shared reservations, not a limit on how many compute rows may exist.
  for (int64_t column = domain.firstColumn;
       column < domain.firstColumn + domain.columns; ++column)
    for (bool input : {true, false})
      target.resources.push_back(
          {(input ? "npu.shim.input." : "npu.shim.output.") +
               std::to_string(column),
           "transfer", "npu", 2, "npu.column." + std::to_string(column)});
  // Keep the entire configured fabric in the target identity. An unused core
  // remains a target fact; only actual allocations cause AIR herd emission.
  for (int64_t row = domain.firstComputeRow;
       row < domain.firstComputeRow + domain.computeRows; ++row)
    for (int64_t column = domain.firstColumn;
         column < domain.firstColumn + domain.columns; ++column) {
      std::string suffix = std::to_string(column) + "." + std::to_string(row);
      std::string core = "npu.tile." + suffix, memory = "npu.l1." + suffix;
      std::string dma = "npu.dma." + suffix;
      target.domains.push_back({core,
                                "npu.column." + std::to_string(column),
                                "tile",
                                {{"column", column}, {"row", row}}});
      target.resources.push_back({core, "compute", "npu", 1, core});
      target.memories.push_back(
          {memory, domain.capacityBytes, {"npu"}, core, "local-sram", {core}});
      for (bool input : {true, false}) {
        StaticTransfer link;
        link.id = (input ? "host_to_l1." : "l1_to_host.") + suffix;
        link.source = input ? "system_memory_bo" : memory;
        link.target = input ? memory : "system_memory_bo";
        link.resource = dma + (input ? ".input" : ".output");
        const auto shared = (input ? "npu.shim.input." : "npu.shim.output.") +
                            std::to_string(column);
        target.resources.push_back(
            {link.resource, "transfer", "npu", 1, core, {{shared, 1}}});
        link.domain = core;
        link.provenance = {"target_contract",
                           "concrete direct DMA; timing uncalibrated"};
        target.links.push_back(std::move(link));
      }
    }
  std::vector<MappingTaskPlacement> choices;
  choices.assign(taskPlacements.begin(), taskPlacements.end());
  if (choices.empty())
    for (size_t task = 0; task < analysis.tasks.size(); ++task) {
      auto *operation = analysis.tasks[task].operation;
      auto attr =
          operation->getAttrOfType<IntegerAttr>("orbit.replica.instance");
      int64_t instance = attr ? attr.getInt() : 0;
      if (instance < 0 || uint64_t(instance) >= bindings.size()) {
        error =
            "physical NPU program: missing concrete source-instance binding";
        return false;
      }
      const auto &binding = bindings[instance];
      std::string suffix =
          std::to_string(binding.column) + "." + std::to_string(binding.row);
      choices.push_back({task,
                         "npu.tile." + suffix,
                         "npu.l1." + suffix,
                         "scalar",
                         1,
                         {1, 1}});
    }
  for (const auto &storage : analysis.storages) {
    if (isInputStorageRole(storage.role))
      target.assumptions.initialLocations[storage.id] = "system_memory_bo";
    if (isOutputStorageRole(storage.role))
      target.assumptions.outputLocations[storage.id] = "system_memory_bo";
  }
  if (!setTaskPlacementChoices(*normalized, analysis.function.getSymName(),
                               choices, error) ||
      failed(refreshSourceMappingActionBindings(
          source, *normalized, analysis.function.getSymName(), error)) ||
      !analyzeGenericProgram(*normalized, analysis, error) ||
      !buildPhysicalProgramGraph(analysis, target, choices, config, graph,
                                 error))
    return false;
  // Complete each physical owner's existing copy ledger before starting the
  // next owner. The common permutation checker remaps and revalidates every
  // event reference; no dependency, transfer or source operation is removed.
  std::vector<std::string> eventOwners;
  for (size_t event = 0; event < graph.events.size(); ++event) {
    const auto &value = graph.events[event];
    std::set<std::string> owners;
    if (value.kind == "compute" || value.kind == "initialize") {
      auto resource = llvm::find_if(graph.resources, [&](const auto &r) {
        return r.id == value.resource;
      });
      if (resource != graph.resources.end())
        owners.insert(resource->domain);
    } else if (value.kind == "transfer") {
      for (const auto &copies : {value.reads, value.writes})
        for (size_t copy : copies) {
          auto memory = llvm::find_if(graph.memories, [&](const auto &m) {
            return m.id ==
                   graph.allocations[graph.copies[copy].allocation].memory;
          });
          if (memory != graph.memories.end() && memory->kind == "local-sram")
            owners.insert(memory->domain);
        }
    }
    if (owners.size() != 1) {
      error = "physical NPU program: event lacks one concrete compute owner";
      return false;
    }
    eventOwners.push_back(*owners.begin());
  }
  std::vector<size_t> eventOrder, pending(graph.events.size());
  std::vector<std::vector<size_t>> consumers(graph.events.size());
  std::set<size_t> ready;
  std::map<std::string, std::set<size_t>> readyByOwner;
  for (size_t event = 0; event < graph.events.size(); ++event) {
    pending[event] = graph.events[event].dependencies.size();
    for (auto dependency : graph.events[event].dependencies)
      consumers[dependency].push_back(event);
    if (!pending[event]) {
      ready.insert(event);
      readyByOwner[eventOwners[event]].insert(event);
    }
  }
  std::string currentOwner;
  while (!ready.empty()) {
    auto &sameOwner = readyByOwner[currentOwner];
    size_t event = sameOwner.empty() ? *ready.begin() : *sameOwner.begin();
    currentOwner = eventOwners[event];
    ready.erase(event);
    readyByOwner[currentOwner].erase(event);
    eventOrder.push_back(event);
    for (auto consumer : consumers[event])
      if (!--pending[consumer]) {
        ready.insert(consumer);
        readyByOwner[eventOwners[consumer]].insert(consumer);
      }
  }
  if (eventOrder.size() != graph.events.size()) {
    error = "physical NPU program: event dependency cycle";
    return false;
  }
  if (!reorderProgramGraphEvents(graph, eventOrder, error))
    return false;
  receipt =
      j::Object{{"schema", "orbit.npu-global-physical-program.v1"},
                {"immutable_source_fingerprint", witness.sourceFingerprint},
                {"normalized_fingerprint_before_physical_binding",
                 witness.normalizedFingerprint},
                {"physical_program_graph", serializeProgramGraph(graph)},
                {"global_source_ledger", true},
                {"final_aie_checked", false}};
  return true;
}
