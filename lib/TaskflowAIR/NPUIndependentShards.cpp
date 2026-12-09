#include "Taskflow/NPUIndependentShards.h"
#include "Taskflow/AIRBackend.h"
#include "Taskflow/GenericMapping.h"
#include "Taskflow/NPUConstraintSchedule.h"
#include "Taskflow/NPUPhysicalProgram.h"
#include "Taskflow/NPUShapePolicyProjection.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/ProgramGraphAIE.h"
#include "Taskflow/ProgramGraphAIR.h"
#include "Taskflow/ProgramGraphAIRSelection.h"
#include "Taskflow/ProgramPartition.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskflowReplica.h"
#include "Taskflow/TaskflowSourceNormalization.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <chrono>
#include <optional>
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
namespace j = llvm::json;
namespace {
bool placedWaveGraph(ModuleOp, const j::Value &, OwningOpRef<ModuleOp> &,
                     ProgramGraph &, std::vector<ProgramGraphAIRSelection> &,
                     j::Value &, std::string &,
                     bool forceSingleInvocation = false);
bool fail(std::string &e, llvm::StringRef s) {
  e = "independent NPU shards: " + s.str();
  return false;
}
using Coordinate = std::pair<int64_t, int64_t>;
bool namedCoordinate(StringRef name, StringRef prefix, Coordinate &coordinate) {
  if (!name.consume_front(prefix))
    return false;
  auto parts = name.split('.');
  return !parts.first.empty() && !parts.second.empty() &&
         !parts.first.getAsInteger(10, coordinate.first) &&
         !parts.second.getAsInteger(10, coordinate.second);
}
bool placementCoordinate(const MappingTaskPlacement &choice,
                         const NPUIndependentTargetDomain &domain,
                         std::optional<Coordinate> &coordinate,
                         std::string &e) {
  if (choice.resourceCount != 1)
    return fail(e, "unsupported explicit placement resource count");
  coordinate.reset();
  Coordinate named;
  if (!choice.resource.empty() && choice.resource != "npu.compute") {
    if (!namedCoordinate(choice.resource, "npu.tile.", named))
      return fail(e, "unknown concrete NPU compute resource");
    coordinate = named;
  }
  if (!choice.memory.empty() && choice.memory != "aie_l1") {
    if (!namedCoordinate(choice.memory, "npu.l1.", named) ||
        (coordinate && *coordinate != named))
      return fail(e, "explicit NPU SRAM does not belong to selected core");
    coordinate = named;
  }
  if (coordinate &&
      (coordinate->first < domain.firstColumn ||
       coordinate->first >= domain.firstColumn + domain.columns ||
       coordinate->second < domain.firstComputeRow ||
       coordinate->second >= domain.firstComputeRow + domain.computeRows))
    return fail(
        e, "explicit NPU coordinate is outside configured target geometry");
  return true;
}
bool named(Operation *o, llvm::StringRef n) {
  return o->getName().getStringRef() == n;
}
Operation *unique(Operation *root, llvm::StringRef name) {
  Operation *answer = nullptr;
  bool multiple = false;
  root->walk([&](Operation *o) {
    if (named(o, name)) {
      multiple |= answer != nullptr;
      answer = o;
    }
  });
  return multiple ? nullptr : answer;
}
Block *body(Operation *o) {
  return o && o->getNumRegions() == 1 && llvm::hasSingleElement(o->getRegion(0))
             ? &o->getRegion(0).front()
             : nullptr;
}
bool restore(Operation *o, unsigned leading, ArrayRef<Type> types,
             std::string &e) {
  auto *b = body(o);
  if (!b || b->getNumArguments() != leading + types.size())
    return fail(e, "hierarchy ABI mismatch");
  for (size_t i = 0; i < types.size(); ++i)
    b->getArgument(leading + i).setType(types[i]);
  return true;
}
bool shiftDMA(Operation *herd, int64_t delta, std::string &e) {
  auto *b = body(herd);
  bool bad = false;
  herd->walk([&](Operation *op) {
    if (!named(op, "air.dma_memcpy_nd"))
      return;
    auto segments = op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (!segments || segments.size() != 9) {
      bad = true;
      return;
    }
    auto lengths = segments.asArrayRef();
    SmallVector<unsigned> starts;
    unsigned total = 0;
    for (auto n : lengths) {
      if (n < 0) {
        bad = true;
        return;
      }
      starts.push_back(total);
      total += n;
    }
    if (total != op->getNumOperands() || lengths[1] != 1 || lengths[5] != 1) {
      bad = true;
      return;
    }
    unsigned external = 0;
    for (unsigned segment : {1u, 5u}) {
      auto arg = dyn_cast<BlockArgument>(op->getOperand(starts[segment]));
      if (!arg || arg.getOwner() != b || arg.getArgNumber() < 4)
        continue;
      ++external;
      const auto key =
          segment == 1 ? "static_dst_offsets" : "static_src_offsets";
      auto offsets = op->getAttrOfType<DenseI64ArrayAttr>(key);
      auto type = dyn_cast<MemRefType>(arg.getType());
      if (!type || type.getRank() < 1 || !offsets ||
          offsets.size() != type.getRank()) {
        bad = true;
        return;
      }
      auto values = llvm::to_vector(offsets.asArrayRef());
      OpBuilder builder(op);
      if (values[0] == ShapedType::kDynamic) {
        if (lengths[segment + 1] < 1) {
          bad = true;
          return;
        }
        auto old = op->getOperand(starts[segment + 1]);
        auto c = builder.create<arith::ConstantIndexOp>(op->getLoc(), delta);
        auto shifted = builder.create<arith::AddIOp>(op->getLoc(), old, c);
        op->setOperand(starts[segment + 1], shifted);
      } else {
        if ((delta > 0 && values[0] > INT64_MAX - delta) ||
            (delta < 0 && values[0] < -delta)) {
          bad = true;
          return;
        }
        values[0] += delta;
        op->setAttr(key, builder.getDenseI64ArrayAttr(values));
      }
    }
    if (external != 1)
      bad = true;
  });
  return bad ? fail(e, "unsupported host DMA layout or rebase") : true;
}
std::string printModule(ModuleOp m) {
  std::string s;
  llvm::raw_string_ostream out(s);
  m.print(out, OpPrintingFlags().printGenericOpForm());
  return s;
}
} // namespace
bool orbit::taskflow::readNPUIndependentTargetDomain(
    const j::Value &config, NPUIndependentTargetDomain &domain,
    std::string &e) {
  domain = {};
  auto *root = config.getAsObject();
  auto *air = root ? root->getObject("generic_air") : nullptr;
  if (!air || !air->get("npu_independent_target"))
    return true;
  auto *profile = air->getObject("npu_independent_target");
  if (!profile || profile->getString("device") != "npu2")
    return fail(e, "explicit independent target must identify npu2");
  for (const auto &entry : *profile)
    if (entry.first != "device" && entry.first != "columns" &&
        entry.first != "first_column" && entry.first != "first_compute_row" &&
        entry.first != "compute_rows" && entry.first != "capacity_bytes" &&
        entry.first != "max_static_bds")
      return fail(e, "unknown independent target field");
  if (profile->get("first_column")) {
    auto first = profile->getInteger("first_column");
    if (!first || *first < 0 || *first > 7)
      return fail(e, "invalid configured first NPU column");
    domain.firstColumn = *first;
  }
  auto read = [&](StringRef name, int64_t &value) {
    auto integer = profile->getInteger(name);
    if (!integer || *integer < 1)
      return false;
    value = *integer;
    return true;
  };
  if (!read("columns", domain.columns) ||
      !read("first_compute_row", domain.firstComputeRow) ||
      !read("compute_rows", domain.computeRows) ||
      !read("capacity_bytes", domain.capacityBytes) ||
      !read("max_static_bds", domain.maxStaticBdsPerDirection) ||
      domain.columns > 8 - domain.firstColumn || domain.firstComputeRow < 2 ||
      domain.firstComputeRow > 5 ||
      domain.computeRows > 6 - domain.firstComputeRow ||
      domain.capacityBytes > 24576 || domain.maxStaticBdsPerDirection > 4)
    return fail(e,
                "independent target exceeds certified npu2 geometry/resources");
  return true;
}
bool orbit::taskflow::mergeIndependentAIRShards(
    ArrayRef<ModuleOp> shards, ArrayRef<NPUShardBinding> bindings,
    ArrayRef<Type> types, int64_t rows, OwningOpRef<ModuleOp> &result,
    std::string &e) {
  return mergeIndependentAIRShards(shards, bindings, types, rows,
                                   NPUIndependentTargetDomain{}, result, e);
}
bool orbit::taskflow::mergeIndependentAIRShards(
    ArrayRef<ModuleOp> shards, ArrayRef<NPUShardBinding> bindings,
    ArrayRef<Type> types, int64_t rows,
    const NPUIndependentTargetDomain &domain, OwningOpRef<ModuleOp> &result,
    std::string &e) {
  if (shards.empty() || shards.size() != bindings.size() || rows <= 0)
    return fail(e, "invalid shard inputs");
  std::vector<std::pair<int64_t, int64_t>> ranges;
  std::set<std::pair<int64_t, int64_t>> coordinates;
  for (auto b : bindings) {
    if (b.rowOffset < 0 || b.rowCount <= 0 || b.rowOffset > rows ||
        b.rowCount > rows - b.rowOffset || b.column < 0 ||
        b.column < domain.firstColumn ||
        b.column >= domain.firstColumn + domain.columns ||
        b.row < domain.firstComputeRow ||
        b.row >= domain.firstComputeRow + domain.computeRows ||
        !coordinates.emplace(b.column, b.row).second)
      return fail(e, "invalid/duplicate shard placement");
    ranges.emplace_back(b.rowOffset, b.rowOffset + b.rowCount);
  }
  std::sort(ranges.begin(), ranges.end());
  int64_t next = 0;
  for (auto r : ranges) {
    if (r.first != next)
      return fail(e, "shards overlap or leave a gap");
    next = r.second;
  }
  if (next != rows)
    return fail(e, "incomplete output partition");
  std::vector<func::FuncOp> functions;
  std::vector<Operation *> launches, segments;
  for (auto m : shards) {
    auto functionsInModule = m.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(functionsInModule))
      return fail(e, "one shard function required");
    auto f = *functionsInModule.begin();
    auto *l = unique(m, "air.launch"), *s = unique(m, "air.segment"),
         *h = unique(m, "air.herd");
    if (f.isExternal() || f.getNumArguments() != types.size() ||
        f.getNumResults() || !l || !s || !h || s->getParentOp() != l ||
        h->getParentOp() != s || l->getNumResults() || s->getNumResults() ||
        h->getNumResults() || !body(l) || !body(s) || !body(h))
      return fail(e, "one synchronous launch/segment/herd per shard required");
    functions.push_back(f);
    launches.push_back(l);
    segments.push_back(s);
  }
  OwningOpRef<ModuleOp> merged(cast<ModuleOp>(shards.front()->clone()));
  auto f = *merged->getOps<func::FuncOp>().begin();
  f.setType(FunctionType::get(merged->getContext(), types, {}));
  for (size_t i = 0; i < types.size(); ++i)
    f.getArgument(i).setType(types[i]);
  auto *launch = unique(*merged, "air.launch"),
       *segment = unique(*merged, "air.segment");
  if (!restore(launch, 4, types, e) || !restore(segment, 0, types, e))
    return false;
  auto *destination = body(segment);
  while (!destination->empty())
    destination->back().erase();
  OpBuilder b(destination, destination->end());
  for (size_t i = 0; i < shards.size(); ++i) {
    IRMapping mapping;
    auto *source = body(segments[i]);
    for (auto pair : llvm::zip(functions[i].getArguments(), f.getArguments()))
      mapping.map(std::get<0>(pair), std::get<1>(pair));
    for (auto pair : llvm::zip(body(launches[i])->getArguments(),
                               body(launch)->getArguments()))
      mapping.map(std::get<0>(pair), std::get<1>(pair));
    for (auto pair :
         llvm::zip(source->getArguments(), destination->getArguments()))
      mapping.map(std::get<0>(pair), std::get<1>(pair));
    for (auto &op : *source) {
      if (named(&op, "air.segment_terminator"))
        continue;
      bool bad = false;
      op.walk([&](Operation *nested) {
        for (auto value : nested->getOperands()) {
          if (mapping.contains(value))
            continue;
          if (auto arg = dyn_cast<BlockArgument>(value)) {
            auto *parent = arg.getOwner()->getParentOp();
            if (parent == &op || op.isProperAncestor(parent))
              continue;
            bad = true;
            continue;
          }
          auto *definition = value.getDefiningOp();
          if (definition == &op || op.isProperAncestor(definition) ||
              segments[i]->isProperAncestor(definition))
            continue;
          if (definition && named(definition, "arith.constant"))
            b.clone(*definition, mapping);
          else
            bad = true;
        }
      });
      if (bad)
        return fail(e, "unproved capture between independent shards");
      auto *copy = b.clone(op, mapping);
      if (!named(copy, "air.herd"))
        continue;
      if (!restore(copy, 4, types, e))
        return false;
      copy->setAttr("x_loc", b.getI32IntegerAttr(bindings[i].column));
      copy->setAttr("y_loc", b.getI32IntegerAttr(bindings[i].row));
      copy->setAttr("orbit.spatial_owner",
                    b.getStringAttr("npu.tile(" +
                                    std::to_string(bindings[i].column) + "," +
                                    std::to_string(bindings[i].row) + ")"));
      copy->setAttr("sym_name",
                    b.getStringAttr("orbit_shard_" + std::to_string(i)));
      copy->setAttr("orbit.shard", b.getI64IntegerAttr(i));
      copy->setAttr("orbit.row_offset",
                    b.getI64IntegerAttr(bindings[i].rowOffset));
      copy->setAttr("orbit.row_count",
                    b.getI64IntegerAttr(bindings[i].rowCount));
      if (!bindings[i].sourceCoordinatesGlobal &&
          !shiftDMA(copy, bindings[i].rowOffset, e))
        return false;
    }
  }
  OperationState terminator(segment->getLoc(), "air.segment_terminator");
  b.create(terminator);
  if (failed(verify(*merged)))
    return fail(e, "merged AIR failed SSA/IR verification");
  // Child plan/graph identities describe normalized local templates, not the
  // merged physical program. Preserve them only in per-shard manifest records.
  for (auto key :
       {"orbit.mapping_plan", "orbit.program_graph", "orbit.source_fingerprint",
        "orbit.graph_schedule_realization"})
    merged->getOperation()->removeAttr(key);
  merged->getOperation()->setAttr(
      "orbit.multicore_realization",
      b.getStringAttr(
          "independent row shards, one segment, disjoint static local pools"));
  result = std::move(merged);
  return true;
}
namespace {
bool lowerShardTemplate(ModuleOp child, int64_t extent,
                        GenericAnalysis &analysis, const j::Value &config,
                        GenericMappingPlan &plan, OwningOpRef<ModuleOp> &air,
                        std::string &e) {
  // A single full-task group keeps internal copies on one physical shard.
  // Source-derived external ports and all local versions still pass the
  // planner.
  ProgramMappingChoice choice;
  choice.residency = "tiled-phase-local";
  choice.grouping = "tile-major";
  choice.dataOrganization = "retain-across-users";
  ProgramResidencyGroup group;
  for (size_t t = 0; t < analysis.tasks.size(); ++t)
    group.tasks.push_back(t);
  for (size_t s = 0; s < analysis.storages.size(); ++s) {
    int writers = 0, readers = 0;
    for (const auto &task : analysis.tasks) {
      bool w = false, r = false;
      for (const auto &x : task.accesses)
        if (x.storage == s) {
          w |= x.write;
          r |= x.read;
        }
      writers += w;
      readers += r;
    }
    if ((writers == 1 && readers) || (writers == 0 && readers > 1))
      group.retainedStorages.push_back(s);
  }
  if (group.tasks.size() > 1)
    choice.residencyGroups.push_back(group);
  else {
    choice.residency = "tiled-phase-local";
    choice.grouping = "task-shape-stages";
    choice.dataOrganization = "phase-local";
  }
  if (!setNativeAIRTileSizes(child, extent,
                             analysis.tasks.front().loops.size() > 1
                                 ? analysis.tasks.front().loops[1].upper
                                 : 1,
                             1, e) ||
      !setNativeMappingChoice(child, choice, e) ||
      !analyzeGenericProgram(child, analysis, e))
    return false;
  if (!planGenericMapping(analysis, config, plan, e) ||
      !lowerGenericToAIR(analysis, plan, air, e))
    return false;
  if (plan.communication.executionGroups.size() != 1 ||
      plan.moduleWideChannelConversion)
    return fail(
        e, "each spatial shard must lower to one synchronous direct-DMA group");
  return true;
}
} // namespace
bool orbit::taskflow::lowerNPUIndependentProgram(
    ModuleOp source, const j::Value &config, int64_t count,
    OwningOpRef<ModuleOp> &output, j::Value &manifest, std::string &e) {
  if (hasTaskflowReplicaGroups(source)) {
    if (!lowerNPUReplicaProgram(source, config, output, manifest, e))
      return false;
    auto *object = manifest.getAsObject();
    auto *shards = object ? object->getArray("shards") : nullptr;
    if (count > 0 && (!shards || int64_t(shards->size()) != count))
      return fail(
          e, "requested shards differ from actual source replica instances");
    return true;
  }
  auto start = std::chrono::steady_clock::now();
  GenericAnalysis original;
  if (!analyzeGenericProgram(source, original, e))
    return false;
  NPUIndependentTargetDomain domain;
  if (!readNPUIndependentTargetDomain(config, domain, e))
    return false;
  if (count < 1 || count > domain.columns || original.tasks.empty())
    return fail(e, "shards exceed distinct configured shim columns");
  auto rows = original.tasks.front().loops.empty()
                  ? 0
                  : original.tasks.front().loops.front().upper;
  if (rows < count)
    return fail(e, "more shards than independent rows");
  int64_t chunk = rows / count + (rows % count != 0);
  ProgramPartitionPlan partition;
  if (!planProgramPartition(original, chunk, partition, e))
    return false;
  for (auto axis : partition.storageAxes)
    if (axis != 0)
      return fail(e, "first multicore subset requires every storage "
                     "partitioned on axis zero");
  std::vector<OwningOpRef<ModuleOp>> sources, airs;
  std::vector<GenericAnalysis> analyses;
  std::vector<GenericMappingPlan> plans;
  NPUScheduleProblem problem;
  for (int64_t i = 0; i < count; ++i) {
    problem.dmaResources.push_back({2 * i, domain.maxStaticBdsPerDirection});
    problem.dmaResources.push_back(
        {2 * i + 1, domain.maxStaticBdsPerDirection});
    problem.tiles.push_back({i, domain.firstColumn + i, domain.firstComputeRow,
                             domain.capacityBytes, 2 * i, 2 * i + 1, 0, 0});
  }
  j::Array sourceRecords;
  int64_t offset = 0;
  while (offset < rows) {
    auto extent = std::min(chunk, rows - offset);
    OwningOpRef<ModuleOp> child, air;
    if (!materializeProgramPartition(source, partition, extent, child, e))
      return false;
    GenericAnalysis analysis;
    if (!analyzeGenericProgram(*child, analysis, e))
      return false;
    GenericMappingPlan plan;
    if (!lowerShardTemplate(*child, extent, analysis, config, plan, air, e))
      return false;
    NPUIndependentShard shard;
    shard.id = problem.shards.size();
    shard.staticBytes = plan.residentBytes;
    shard.computeNs = 200;
    shard.inputNs = 500;
    shard.outputNs = 500;
    std::set<size_t> inputs, outputs;
    for (auto &p : plan.phases)
      for (auto &bounds : p.loops)
        shard.computeNs +=
            std::max<int64_t>(1, bounds.upper - bounds.lower) * 10;
    for (auto &transfer : plan.transfers) {
      if (transfer.direction == "host_to_l1") {
        shard.inputNs += transfer.bytes;
        inputs.insert(transfer.storage);
      } else {
        shard.outputNs += transfer.bytes;
        outputs.insert(transfer.storage);
      }
    }
    shard.inputBdCount = inputs.size();
    shard.outputBdCount = outputs.size();
    for (size_t t = 0; t < problem.tiles.size(); ++t)
      shard.candidateTileIndices.push_back(t);
    problem.shards.push_back(shard);
    sourceRecords.push_back(
        j::Object{{"row_offset", offset},
                  {"row_count", extent},
                  {"source_mlir", printModule(*child)},
                  {"source_fingerprint", analysis.bodyFingerprint},
                  {"plan", serializeGenericMapping(analysis, plan)}});
    sources.push_back(std::move(child));
    airs.push_back(std::move(air));
    analyses.push_back(std::move(analysis));
    plans.push_back(std::move(plan));
    offset += extent;
  }
  ConstraintSearchOptions options;
  options.wallSeconds = 1;
  auto solved = solveNPUConstraintSchedule(problem, options);
  if (solved.status != ConstraintSearchStatus::Optimal &&
      solved.status != ConstraintSearchStatus::Feasible)
    return fail(e, "CP-SAT returned no physical placement: " + solved.message);
  std::vector<NPUShardBinding> bindings(problem.shards.size());
  j::Array placement;
  for (auto s : solved.shards) {
    auto &b = bindings[s.shardIndex];
    auto &record = *sourceRecords[s.shardIndex].getAsObject();
    b.rowOffset = *record.getInteger("row_offset");
    b.rowCount = *record.getInteger("row_count");
    b.column = s.column;
    b.row = s.row;
    placement.push_back(j::Object{{"shard", s.shardIndex},
                                  {"column", s.column},
                                  {"row", s.row},
                                  {"input_channel", s.inputChannel},
                                  {"output_channel", s.outputChannel},
                                  {"input_start_ns", s.inputStartNs},
                                  {"compute_start_ns", s.computeStartNs},
                                  {"output_start_ns", s.outputStartNs}});
  }
  SmallVector<ModuleOp> modules;
  for (auto &m : airs)
    modules.push_back(*m);
  SmallVector<Type> types(original.function.getArgumentTypes());
  if (!mergeIndependentAIRShards(modules, bindings, types, rows, domain, output,
                                 e))
    return false;
  output->getOperation()->setAttr(
      "orbit.source_fingerprint",
      StringAttr::get(source.getContext(), original.bodyFingerprint));
  output->getOperation()->setAttr(
      "orbit.graph_schedule_realization",
      StringAttr::get(source.getContext(),
                      "independent physical shards; per-shard normalized graph "
                      "and concrete placement in manifest"));
  manifest = j::Object{
      {"schema", "orbit.npu-independent-shards.v22"},
      {"source_fingerprint", original.bodyFingerprint},
      {"partition", serializeProgramPartition(original, partition)},
      {"shards", std::move(sourceRecords)},
      {"placement", std::move(placement)},
      {"solver_status", constraintSearchStatusName(solved.status)},
      {"solver_model_build_ms", solved.telemetry.modelBuildMs},
      {"solver_ms", solved.telemetry.solveMs},
      {"solver_variables", solved.telemetry.variables},
      {"solver_constraints", solved.telemetry.constraints},
      {"model_makespan_ns", solved.makespanNs},
      {"model_is_assumed", true},
      {"schedule_realization", "independent resources; event readiness and DMA "
                               "arbitration, no timed dispatch guarantee"},
      {"total_lower_ms", std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count()},
      {"final_aie_checked", false}};
  return true;
}

bool orbit::taskflow::lowerNPUReplicaProgram(ModuleOp source,
                                             const j::Value &config,
                                             OwningOpRef<ModuleOp> &output,
                                             j::Value &manifest,
                                             std::string &error) {
  if (!hasTaskflowReplicaGroups(source))
    return fail(error, "source has no actual replica group");
  OwningOpRef<ModuleOp> physicalSource;
  ProgramGraph graph;
  std::vector<ProgramGraphAIRSelection> unusedSelections;
  if (!placedWaveGraph(source, config, physicalSource, graph, unusedSelections,
                       manifest, error, true))
    return false;
  j::Value realization = nullptr;
  if (!lowerProgramGraphToAIR(graph, output, realization, error))
    return false;
  std::map<std::string, j::Array> tasksByResource;
  for (const auto &placement : graph.placements)
    tasksByResource[placement.resource].push_back(int64_t(placement.task));
  j::Array shards, placements;
  for (auto &[resource, tasks] : tasksByResource) {
    Coordinate coordinate;
    if (!namedCoordinate(resource, "npu.tile.", coordinate))
      return fail(error, "global graph lost concrete source replica binding");
    shards.push_back(
        j::Object{{"resource", resource}, {"tasks", std::move(tasks)}});
    placements.push_back(j::Object{{"resource", resource},
                                   {"column", coordinate.first},
                                   {"row", coordinate.second}});
  }
  auto &record = *manifest.getAsObject();
  record["schema"] = "orbit.npu-source-replicas.global.v2";
  record["shards"] = std::move(shards);
  record["placement"] = std::move(placements);
  record["full_configuration_implementation"] = std::move(realization);
  record["air_graph_binding"] = "exact global ProgramGraph emission";
  return true;
}

namespace {
bool expandPlacedSource(ModuleOp source, const j::Value &config,
                        OwningOpRef<ModuleOp> &expanded, j::Value &effective,
                        j::Value &policyProjection, std::string &e) {
  NPUIndependentTargetDomain domain;
  if (!readNPUIndependentTargetDomain(config, domain, e))
    return false;
  auto functions = source.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return fail(e, "placed AIR requires exactly one source function");
  auto function = *functions.begin();
  std::vector<MappingTaskPlacement> choices;
  if (!readTaskPlacementChoices(source, function.getSymName(), choices, e))
    return false;
  struct Request {
    std::string name, implementation;
    int64_t rows = 1, columns = 1;
    std::optional<Coordinate> anchor;
    std::vector<TaskflowReplicaLevel> hierarchy;
  };
  std::vector<Request> requests;
  source.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    Request request;
    request.name = task.getTaskName().str();
    requests.push_back(std::move(request));
  });
  size_t ordinal = 0;
  bool hierarchyValid = true;
  source.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    hierarchyValid &= succeeded(
        readTaskflowReplicaHierarchy(task, requests[ordinal++].hierarchy, e));
  });
  if (!hierarchyValid)
    return false;
  for (const auto &choice : choices) {
    if (choice.task >= requests.size())
      return fail(e, "stale source placement index");
    auto &r = requests[choice.task];
    if (!placementCoordinate(choice, domain, r.anchor, e))
      return false;
    r.implementation = choice.implementation;
    if (!choice.resourceShape.empty()) {
      if (choice.resourceShape.size() != 2 || choice.resourceShape[0] < 1 ||
          choice.resourceShape[1] < 1 ||
          choice.resourceShape[0] > domain.computeRows ||
          choice.resourceShape[1] > domain.columns)
        return fail(e, "task shape exceeds configured physical geometry");
      r.rows = choice.resourceShape[0];
      r.columns = choice.resourceShape[1];
    }
  }
  expanded = source.clone();
  effective = config;
  if (llvm::none_of(requests, [](const auto &r) {
        return r.rows != 1 || r.columns != 1;
      }))
    return true;
  // Reserve a concrete rectangle per existing replica leaf. A parent-stage
  // prefix uses the first descendant rectangle; actual owner-set checking
  // subsequently proves all sibling scopes independent on the real fabric.
  struct Family {
    int64_t rows = 1, columns = 1;
    std::vector<int64_t> counts;
  };
  std::map<std::string, Family> families;
  for (const auto &r : requests)
    if (!r.hierarchy.empty()) {
      auto &f = families[r.hierarchy.front().owner];
      f.rows = std::max(f.rows, r.rows);
      f.columns = std::max(f.columns, r.columns);
      for (size_t d = 0; d < r.hierarchy.size(); ++d) {
        if (f.counts.size() <= d)
          f.counts.push_back(r.hierarchy[d].count);
        else
          f.counts[d] = std::max(f.counts[d], r.hierarchy[d].count);
      }
    }
  for (auto &r : requests) {
    if (!r.anchor && !r.hierarchy.empty()) {
      const auto &f = families.at(r.hierarchy.front().owner);
      int64_t leaf = 0;
      for (size_t d = 0; d < f.counts.size(); ++d) {
        const int64_t digit =
            d < r.hierarchy.size() ? r.hierarchy[d].instance : 0;
        if (leaf > (INT64_MAX - digit) / f.counts[d])
          return fail(e, "replica shape domain overflows");
        leaf = leaf * f.counts[d] + digit;
      }
      const int64_t perRow = domain.columns / f.columns;
      if (!perRow || leaf / perRow >= domain.computeRows / f.rows)
        return fail(
            e, "cannot pack replica shape rectangles in the configured target");
      r.anchor = Coordinate{domain.firstColumn + (leaf % perRow) * f.columns,
                            domain.firstComputeRow + (leaf / perRow) * f.rows};
    }
    if (!r.anchor)
      r.anchor = Coordinate{domain.firstColumn, domain.firstComputeRow};
    if (r.rows >
            domain.firstComputeRow + domain.computeRows - r.anchor->second ||
        r.columns > domain.firstColumn + domain.columns - r.anchor->first)
      return fail(e, "anchored shape escapes configured fabric");
  }
  j::Array projections;
  for (const auto &r : requests) {
    if (r.rows == 1 && r.columns == 1)
      continue;
    auto parent = expanded->clone();
    TaskflowReplicaAction action{function.getSymName().str(), r.name, 0,
                                 r.rows * r.columns};
    j::Value projection = nullptr;
    if (failed(materializeTaskflowReplicas(*expanded, action, e)) ||
        !projectNPUReplicaPolicies(parent, *expanded, action, projection, e)) {
      parent.erase();
      return false;
    }
    std::vector<MappingTaskPlacement> current;
    if (!readTaskPlacementChoices(*expanded, function.getSymName(), current,
                                  e)) {
      parent.erase();
      return false;
    }
    std::map<std::string, size_t> taskIndices;
    size_t index = 0;
    expanded->walk([&](mlir::taskflow::TaskflowTaskOp task) {
      taskIndices.emplace(task.getTaskName().str(), index++);
    });
    for (int64_t child = 0; child < r.rows * r.columns; ++child) {
      auto name = r.name + ".replica.0." + std::to_string(child);
      auto found = taskIndices.find(name);
      if (found == taskIndices.end()) {
        parent.erase();
        return fail(e, "missing authenticated shape descendant");
      }
      const std::string suffix =
          std::to_string(r.anchor->first + child % r.columns) + "." +
          std::to_string(r.anchor->second + child / r.columns);
      auto old = llvm::find_if(
          current, [&](const auto &p) { return p.task == found->second; });
      MappingTaskPlacement placed{found->second,
                                  "npu.tile." + suffix,
                                  "npu.l1." + suffix,
                                  r.implementation,
                                  1,
                                  {1, 1}};
      if (old == current.end())
        current.push_back(std::move(placed));
      else
        *old = std::move(placed);
    }
    if (!setTaskPlacementChoices(*expanded, function.getSymName(), current,
                                 e) ||
        failed(refreshSourceMappingActionBindings(parent, *expanded,
                                                  function.getSymName(), e))) {
      parent.erase();
      return false;
    }
    parent.erase();
    projections.push_back(std::move(projection));
  }
  // Unit parent stages retain their source identity but receive the same
  // concrete prefix owner as their descendants, never a new repeated task.
  std::map<std::string, size_t> finalNames;
  size_t index = 0;
  expanded->walk([&](mlir::taskflow::TaskflowTaskOp task) {
    finalNames.emplace(task.getTaskName().str(), index++);
  });
  std::vector<MappingTaskPlacement> finalChoices;
  if (!readTaskPlacementChoices(*expanded, function.getSymName(), finalChoices,
                                e))
    return false;
  auto parent = expanded->clone();
  for (const auto &r : requests)
    if (r.rows == 1 && r.columns == 1) {
      auto found = finalNames.find(r.name);
      if (found == finalNames.end())
        return fail(e, "unit source task disappeared");
      const auto suffix = std::to_string(r.anchor->first) + "." +
                          std::to_string(r.anchor->second);
      MappingTaskPlacement placed{found->second,
                                  "npu.tile." + suffix,
                                  "npu.l1." + suffix,
                                  r.implementation,
                                  1,
                                  {1, 1}};
      auto old = llvm::find_if(
          finalChoices, [&](const auto &p) { return p.task == found->second; });
      if (old == finalChoices.end())
        finalChoices.push_back(std::move(placed));
      else
        *old = std::move(placed);
    }
  bool okay = setTaskPlacementChoices(*expanded, function.getSymName(),
                                      finalChoices, e) &&
              succeeded(refreshSourceMappingActionBindings(
                  parent, *expanded, function.getSymName(), e));
  parent.erase();
  if (!okay)
    return false;
  policyProjection = std::move(projections);
  return true;
}
} // namespace
bool orbit::taskflow::lowerNPUPlacedProgram(ModuleOp source,
                                            const j::Value &config,
                                            OwningOpRef<ModuleOp> &output,
                                            j::Value &manifest,
                                            std::string &error) {
  OwningOpRef<ModuleOp> physicalSource, originalNormalized;
  ProgramGraph graph;
  std::vector<ProgramGraphAIRSelection> unusedSelections;
  if (!placedWaveGraph(source, config, physicalSource, graph, unusedSelections,
                       manifest, error, true))
    return false;
  j::Value realization = nullptr;
  if (!lowerProgramGraphToAIR(graph, output, realization, error))
    return false;
  TaskflowSourceNormalizationWitness witness;
  if (failed(
          normalizeTaskflowSource(source, originalNormalized, witness, error)))
    return false;
  auto &record = *manifest.getAsObject();
  record["immutable_source_fingerprint"] = witness.sourceFingerprint;
  record["shape_expansion_replay_verified"] =
      hasTaskflowReplicaGroups(*physicalSource) &&
      !hasTaskflowReplicaGroups(source);
  record["full_configuration_implementation"] = std::move(realization);
  record["air_graph_binding"] = "exact global ProgramGraph emission";
  return true;
}
bool orbit::taskflow::checkNPUPlacedAIE(ModuleOp source, const j::Value &config,
                                        ModuleOp actual, j::Value &receipt,
                                        std::string &error) {
  OwningOpRef<ModuleOp> physicalSource, expected;
  ProgramGraph graph;
  std::vector<ProgramGraphAIRSelection> unusedSelections;
  j::Value manifest = nullptr, realization = nullptr;
  if (!placedWaveGraph(source, config, physicalSource, graph, unusedSelections,
                       manifest, error, true) ||
      !lowerProgramGraphToAIR(graph, expected, realization, error))
    return false;
  return checkProgramGraphAIE(graph, *expected, actual, receipt, error);
}
bool orbit::taskflow::needsPlacedNPUImplementation(ModuleOp source) {
  bool needed = hasTaskflowReplicaGroups(source);
  source.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    needed |= task->hasAttr("orbit.placement");
  });
  return needed;
}

namespace {
bool placedWaveGraph(ModuleOp source, const j::Value &config,
                     OwningOpRef<ModuleOp> &physicalSource, ProgramGraph &graph,
                     std::vector<ProgramGraphAIRSelection> &selections,
                     j::Value &manifest, std::string &error,
                     bool forceSingleInvocation) {
  OwningOpRef<ModuleOp> expanded, normalized;
  j::Value effective = nullptr, policyProjection = nullptr;
  NPUIndependentTargetDomain domain;
  GenericAnalysis analysis;
  TaskflowSourceNormalizationWitness witness;
  if (!expandPlacedSource(source, config, expanded, effective, policyProjection,
                          error) ||
      !readNPUIndependentTargetDomain(effective, domain, error) ||
      failed(normalizeTaskflowSource(*expanded, normalized, witness, error)) ||
      !analyzeGenericProgram(*normalized, analysis, error))
    return false;
  struct ExecutionSlot {
    std::string group;
    std::optional<Coordinate> coordinate;
    std::vector<TaskflowReplicaLevel> hierarchy;
  };
  std::vector<ExecutionSlot> slots;
  std::map<std::string, size_t> slotIndices;
  std::vector<size_t> taskSlots;
  std::set<std::string> nestedRoots;
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    auto *operation = analysis.tasks[task].operation;
    std::vector<TaskflowReplicaLevel> hierarchy;
    if (failed(readTaskflowReplicaHierarchy(operation, hierarchy, error)))
      return false;
    std::string key =
        hierarchy.empty() ? "task:" + std::to_string(task) : "replica:";
    for (const auto &level : hierarchy)
      key += std::to_string(level.owner.size()) + ":" + level.owner + ":" +
             std::to_string(level.instance) + ";";
    if (hierarchy.size() > 1)
      nestedRoots.insert(hierarchy.front().owner);
    auto [it, inserted] = slotIndices.emplace(key, slots.size());
    if (inserted)
      slots.push_back({hierarchy.empty() ? "" : hierarchy.back().owner,
                       std::nullopt, hierarchy});
    taskSlots.push_back(it->second);
  }
  std::vector<MappingTaskPlacement> choices;
  if (!readTaskPlacementChoices(*normalized, analysis.function.getSymName(),
                                choices, error))
    return false;
  for (const auto &choice : choices) {
    if (choice.task >= analysis.tasks.size())
      return fail(error, "stale source placement index");
    auto &slot = slots[taskSlots[choice.task]];
    std::optional<Coordinate> coordinate;
    if (!placementCoordinate(choice, domain, coordinate, error))
      return false;
    if (coordinate && slot.coordinate && coordinate != slot.coordinate)
      return fail(error, "one source instance names different physical cores");
    if (coordinate)
      slot.coordinate = coordinate;
  }
  std::map<std::string, std::set<Coordinate>> groupCoordinates;
  for (const auto &slot : slots)
    if (!slot.group.empty() && slot.coordinate &&
        !groupCoordinates[slot.group].insert(*slot.coordinate).second)
      return fail(error, "independent source instances alias physical cores");
  for (auto &slot : slots) {
    if (slot.coordinate)
      continue;
    if (slot.group.empty()) {
      slot.coordinate = Coordinate{domain.firstColumn, domain.firstComputeRow};
      continue;
    }
    if (nestedRoots.count(slot.hierarchy.front().owner)) {
      // The target has real chip -> column -> compute-tile ownership. Outer
      // siblings occupy columns; inner siblings occupy rows in that column.
      // Explicit choices are still certified by the common hierarchy checker.
      if (slot.hierarchy.size() > 2 ||
          slot.hierarchy.front().count > domain.columns ||
          (slot.hierarchy.size() == 2 &&
           slot.hierarchy.back().count > domain.computeRows))
        return fail(
            error,
            "nested source hierarchy exceeds actual NPU column/tile scopes");
      slot.coordinate = Coordinate{
          domain.firstColumn + slot.hierarchy.front().instance,
          domain.firstComputeRow + (slot.hierarchy.size() == 2
                                        ? slot.hierarchy.back().instance
                                        : 0)};
      if (!groupCoordinates[slot.group].insert(*slot.coordinate).second)
        return fail(error,
                    "nested source siblings alias an actual compute tile");
      continue;
    }
    for (int64_t row = domain.firstComputeRow;
         row < domain.firstComputeRow + domain.computeRows && !slot.coordinate;
         ++row)
      for (int64_t col = domain.firstColumn;
           col < domain.firstColumn + domain.columns && !slot.coordinate; ++col)
        if (groupCoordinates[slot.group].emplace(col, row).second)
          slot.coordinate = Coordinate{col, row};
    if (!slot.coordinate)
      return fail(error,
                  "source replica group exceeds physical target geometry");
  }
  std::vector<NPUShardBinding> bindings;
  std::vector<MappingTaskPlacement> concreteChoices;
  for (size_t task = 0; task < analysis.tasks.size(); ++task) {
    const auto coordinate = *slots[taskSlots[task]].coordinate;
    bindings.push_back({0, 1, coordinate.first, coordinate.second, true});
    const auto suffix = std::to_string(coordinate.first) + "." +
                        std::to_string(coordinate.second);
    auto selected = llvm::find_if(
        choices, [&](const auto &choice) { return choice.task == task; });
    concreteChoices.push_back(
        {task,
         "npu.tile." + suffix,
         "npu.l1." + suffix,
         selected == choices.end() ? "" : selected->implementation,
         1,
         {1, 1}});
  }
  j::Value physicalReceipt = nullptr, unionReceipt = nullptr;
  if (!buildNPUPhysicalProgram(*expanded, effective, bindings, physicalSource,
                               graph, physicalReceipt, error, concreteChoices))
    return false;
  std::vector<ProgramInvocationWave> invocations;
  if (forceSingleInvocation) {
    invocations.push_back({0, graph.events.size()});
  } else {
    if (!buildProgramGraphAIRSelections(graph, domain.maxStaticBdsPerDirection,
                                        selections, unionReceipt, error))
      return false;
    for (const auto &selection : selections)
      invocations.push_back({selection.begin, selection.end});
  }
  if (!bindProgramInvocationWaves(graph, invocations, "host-submission",
                                  "system_memory_bo", error))
    return false;
  if (!forceSingleInvocation) {
    for (auto &selection : selections)
      selection.graphId = programGraphIdentity(graph);
    if (!checkProgramGraphAIRSelectionUnion(graph, selections, unionReceipt,
                                            error))
      return false;
  }
  manifest = j::Object{{"schema", "orbit.npu-placed-program-waves.v1"},
                       {"program_graph", serializeProgramGraph(graph)},
                       {"program_graph_dot", renderProgramGraphDOT(graph)},
                       {"cost_summary", summarizeProgramGraphCost(graph)},
                       {"physical_graph_receipt", std::move(physicalReceipt)},
                       {"shape_policy_projection", std::move(policyProjection)},
                       {"configuration_union", std::move(unionReceipt)},
                       {"effective_target", std::move(effective)},
                       {"serial_wait_between_configurations_required", true},
                       {"final_aie_checked", false},
                       {"timing_claim", false}};
  return true;
}
} // namespace
bool orbit::taskflow::lowerNPUPlacedProgramWaves(
    ModuleOp source, const j::Value &config,
    std::vector<OwningOpRef<ModuleOp>> &outputs, j::Value &manifest,
    std::string &error) {
  outputs.clear();
  OwningOpRef<ModuleOp> physicalSource;
  ProgramGraph graph;
  std::vector<ProgramGraphAIRSelection> selections;
  if (!placedWaveGraph(source, config, physicalSource, graph, selections,
                       manifest, error))
    return false;
  j::Array records;
  for (const auto &selection : selections) {
    OwningOpRef<ModuleOp> output;
    j::Value record = nullptr;
    if (!lowerProgramGraphAIRSelection(graph, selection, output, record,
                                       error)) {
      outputs.clear();
      return false;
    }
    outputs.push_back(std::move(output));
    records.push_back(std::move(record));
  }
  (*manifest.getAsObject())["wave_implementations"] = std::move(records);
  return true;
}
bool orbit::taskflow::checkNPUPlacedWaveAIE(ModuleOp source,
                                            const j::Value &config,
                                            size_t waveIndex, ModuleOp actual,
                                            j::Value &receipt,
                                            std::string &error) {
  OwningOpRef<ModuleOp> physicalSource, expected;
  ProgramGraph graph;
  j::Value manifest = nullptr, waveManifest = nullptr;
  std::vector<ProgramGraphAIRSelection> selections;
  if (!placedWaveGraph(source, config, physicalSource, graph, selections,
                       manifest, error))
    return false;
  if (waveIndex >= selections.size())
    return fail(error, "wave index is outside reconstructed source coverage");
  if (!lowerProgramGraphAIRSelection(graph, selections[waveIndex], expected,
                                     waveManifest, error) ||
      !checkProgramGraphAIE(graph, *expected, actual, receipt, error,
                            &selections[waveIndex]))
    return false;
  (*receipt.getAsObject())["configuration_union"] =
      *manifest.getAsObject()->get("configuration_union");
  (*receipt.getAsObject())["wave_index"] = int64_t(waveIndex);
  return true;
}
