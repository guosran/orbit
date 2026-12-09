// Actual source instance groups lower to concrete independently owned herds.
#include "Taskflow/NPUIndependentShards.h"
#include "Taskflow/NPUPhysicalProgram.h"
#include "Taskflow/NativeTransforms.h"
#include "Taskflow/ProgramGraphAIE.h"
#include "Taskflow/ProgramGraphAIR.h"
#include "Taskflow/ProgramGraphAIRSelection.h"
#include "Taskflow/SourceMappingActions.h"
#include "Taskflow/TaskPlacement.h"
#include "Taskflow/TaskTiling.h"
#include "Taskflow/TaskflowFission.h"
#include "Taskflow/TaskflowReplica.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
int main(int argc, char **argv) {
  if (argc != 2 && argc != 3 && argc != 4)
    return 2;
  DialectRegistry registry;
  registry.insert<mlir::taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto source = parseSourceFile<ModuleOp>(argv[1], &context);
  auto parsed = llvm::json::parse(R"json({"generic_air":{
    "capacity_bytes":24576,
    "capabilities":{"tile_alignment":[1,1,1],"implementations":[{"kind":"scalar","lanes":1}]},
    "npu_independent_target":{"device":"npu2","columns":8,
      "first_compute_row":3,"compute_rows":1,"capacity_bytes":24576,"max_static_bds":4}}})json");
  if (!source || !parsed)
    return 3;
  std::string error;
  if (failed(materializeTaskflowReplicas(
          *source, {"pointwise", "Pointwise", 0, 6}, error)) ||
      failed(materializeTaskflowFission(
          *source, "pointwise", "Pointwise.replica.0.0", {0, 1}, error))) {
    llvm::errs() << error;
    return 4;
  }
  OwningOpRef<ModuleOp> air;
  llvm::json::Value manifest = nullptr;
  if (!lowerNPUReplicaProgram(*source, *parsed, air, manifest, error)) {
    llvm::errs() << error;
    return 5;
  }
  auto *records = manifest.getAsObject()->getArray("shards");
  if (!records || records->size() != 6)
    return 6;
  std::set<std::pair<int64_t, int64_t>> coordinates;
  unsigned herds = 0;
  air->walk([&](Operation *op) {
    if (op->getName().getStringRef() != "air.herd")
      return;
    ++herds;
    coordinates.emplace(op->getAttrOfType<IntegerAttr>("x_loc").getInt(),
                        op->getAttrOfType<IntegerAttr>("y_loc").getInt());
  });
  if (herds != 6 || coordinates.size() != 6 || !coordinates.count({5, 3}))
    return 7;
  auto emit = [&](StringRef label, ModuleOp input, ModuleOp lowered,
                  const llvm::json::Value &record) {
    if (argc < 3)
      return;
    std::string prefix = std::string(argv[2]) + "/" + label.str();
    llvm::sys::fs::create_directories(argv[2]);
    std::error_code ec;
    llvm::raw_fd_ostream src(prefix + ".source.mlir", ec);
    input.print(src, OpPrintingFlags().printGenericOpForm());
    llvm::raw_fd_ostream physical(prefix + ".air.mlir", ec);
    lowered.print(physical, OpPrintingFlags().printGenericOpForm());
    llvm::raw_fd_ostream receipt(prefix + ".manifest.json", ec);
    receipt << llvm::formatv("{0:2}\n", record);
    llvm::raw_fd_ostream target(prefix + ".target.json", ec);
    target << llvm::formatv("{0:2}\n", *parsed);
  };
  emit("replica6-fission", *source, *air, manifest);
  // A narrower explicit geometry cannot inherit the old placement meaning.
  auto *profile = parsed->getAsObject()
                      ->getObject("generic_air")
                      ->getObject("npu_independent_target");
  (*profile)["columns"] = 4;
  if (lowerNPUReplicaProgram(*source, *parsed, air, manifest, error))
    return 8;
  (*profile)["columns"] = 8;
  auto malformed = source->clone();
  malformed.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    task->setAttr("orbit.replica.instance",
                  IntegerAttr::get(IntegerType::get(&context, 64), 0));
  });
  if (lowerNPUReplicaProgram(malformed, *parsed, air, manifest, error))
    return 9;
  malformed.erase();
  // A single task's shape is actually expanded and placed over a 2x2 grid.
  // It does not change resourceCount into repeated program work.
  auto shaped = parseSourceFile<ModuleOp>(argv[1], &context);
  (*profile)["compute_rows"] = 2;
  const std::vector<MappingTaskPlacement> shapeChoice{
      {0, "", "", "scalar", 1, {2, 2}}};
  if (!setTaskPlacementChoices(*shaped, "pointwise", shapeChoice, error) ||
      !lowerNPUPlacedProgram(*shaped, *parsed, air, manifest, error)) {
    llvm::errs() << error;
    return 10;
  }
  coordinates.clear();
  air->walk([&](Operation *op) {
    if (op->getName().getStringRef() == "air.herd")
      coordinates.emplace(op->getAttrOfType<IntegerAttr>("x_loc").getInt(),
                          op->getAttrOfType<IntegerAttr>("y_loc").getInt());
  });
  if (coordinates !=
      std::set<std::pair<int64_t, int64_t>>{{0, 3}, {1, 3}, {0, 4}, {1, 4}})
    return 11;
  emit("shape2x2", *shaped, *air, manifest);
  // The public source-bound tile policy must survive shape expansion and
  // produce two actual temporal instances per physical core, not one task/core.
  auto policyShape = parseSourceFile<ModuleOp>(argv[1], &context);
  SourceMappingActionOptions policyOptions;
  policyOptions.mapping = false;
  if (!setTaskPlacementChoices(*policyShape, "pointwise", shapeChoice, error) ||
      !getGenericTargetCapabilities(*parsed, policyOptions.capabilities, error))
    return 40;
  std::vector<NeighborhoodAction> policyActions;
  SourceActionOptions policyDomain;
  auto enumeratePolicy = makeSourceMappingActionEnumerator(policyOptions);
  if (failed(enumeratePolicy(*policyShape, "pointwise", policyDomain,
                             policyActions, error)))
    return 41;
  auto tileAction = llvm::find_if(policyActions, [](const auto &action) {
    return action.primitives.size() == 1 &&
           action.primitives.front().kind == "native-task-tile";
  });
  if (tileAction == policyActions.end())
    return 42;
  auto applyPolicy = makeSourceMappingActionMaterializer(policyOptions);
  const std::vector<TaskTileChoice> tilePolicy{{0, {8, 64}}};
  const std::vector<NativeTaskImplementationChoice> scalarPolicy{
      {0, "scalar", 1}};
  if (failed(applyPolicy(*policyShape, "pointwise",
                         tileAction->primitives.front(), error)) ||
      !setTaskTileChoices(*policyShape, 1, tilePolicy, error) ||
      !setNativeTaskImplementations(*policyShape, 1, scalarPolicy, error) ||
      failed(
          checkSourceMappingActionBindings(*policyShape, "pointwise", error))) {
    llvm::errs() << error;
    return 43;
  }
  std::vector<OwningOpRef<ModuleOp>> policyWaves;
  if (!lowerNPUPlacedProgramWaves(*policyShape, *parsed, policyWaves, manifest,
                                  error)) {
    llvm::errs() << error;
    return 44;
  }
  auto *policyGraph = manifest.getAsObject()->getObject("program_graph");
  auto *policyInstances =
      policyGraph ? policyGraph->getArray("instances") : nullptr;
  if (!policyInstances || policyInstances->size() != 8 || policyWaves.empty())
    return 45;
  emit("policy-shape2x2", *policyShape, *policyWaves.front(), manifest);
  // A concrete resource names an actual core and its own SRAM. This is not
  // merely a preferred ordinal: the emitted herd must occupy that coordinate.
  const std::string smallFixture = llvm::sys::path::parent_path(argv[1]).str() +
                                   "/source-placement-pointwise32.mlir";
  auto explicitUnit = parseSourceFile<ModuleOp>(smallFixture, &context);
  const std::vector<MappingTaskPlacement> coordinateChoice{
      {0, "npu.tile.6.4", "npu.l1.6.4", "scalar", 1, {1, 1}}};
  if (!setTaskPlacementChoices(*explicitUnit, "pointwise", coordinateChoice,
                               error) ||
      !lowerNPUPlacedProgram(*explicitUnit, *parsed, air, manifest, error)) {
    llvm::errs() << error;
    return 13;
  }
  coordinates.clear();
  air->walk([&](Operation *op) {
    if (op->getName().getStringRef() == "air.herd")
      coordinates.emplace(op->getAttrOfType<IntegerAttr>("x_loc").getInt(),
                          op->getAttrOfType<IntegerAttr>("y_loc").getInt());
  });
  if (coordinates != std::set<std::pair<int64_t, int64_t>>{{6, 4}})
    return 14;
  auto mismatchedChoice = coordinateChoice;
  mismatchedChoice[0].memory = "npu.l1.5.4";
  if (!setTaskPlacementChoices(*explicitUnit, "pointwise", mismatchedChoice,
                               error) ||
      lowerNPUPlacedProgram(*explicitUnit, *parsed, air, manifest, error))
    return 15;
  auto defaultChoice = coordinateChoice;
  defaultChoice.front().resource = "npu.tile.0.2";
  defaultChoice.front().memory = "npu.l1.0.2";
  const llvm::json::Value defaultTarget = llvm::json::Object{};
  if (!setTaskPlacementChoices(*explicitUnit, "pointwise", defaultChoice,
                               error) ||
      !lowerNPUPlacedProgram(*explicitUnit, defaultTarget, air, manifest,
                             error)) {
    llvm::errs() << error;
    return 28;
  }
  auto state = parseSourceFile<ModuleOp>(argv[1], &context);
  auto stateFunction = *state->getOps<func::FuncOp>().begin();
  stateFunction.getArgument(1).replaceAllUsesWith(stateFunction.getArgument(0));
  stateFunction.eraseArgument(1);
  stateFunction.setArgAttr(0, "orbit.role", StringAttr::get(&context, "state"));
  stateFunction.setArgAttr(0, "orbit.name", StringAttr::get(&context, "S"));
  if (!setTaskPlacementChoices(*state, "pointwise", shapeChoice, error) ||
      !lowerNPUPlacedProgram(*state, *parsed, air, manifest, error)) {
    llvm::errs() << error;
    return 12;
  }
  emit("state2x2", *state, *air, manifest);
  // Three compute rows exceed the two simultaneous direct shim streams per
  // column. Preserve the complete global graph and execute proven event cuts
  // in separate configurations; no local version is allowed to cross a cut.
  (*profile)["columns"] = 2;
  (*profile)["compute_rows"] = 3;
  std::vector<NPUShardBinding> waveBindings;
  for (int64_t instance = 0; instance < 6; ++instance)
    waveBindings.push_back({0, 1, instance % 2, 3 + instance / 2, true});
  OwningOpRef<ModuleOp> physicalSource;
  ProgramGraph graph;
  llvm::json::Value graphReceipt = nullptr, unionReceipt = nullptr;
  if (!buildNPUPhysicalProgram(*source, *parsed, waveBindings, physicalSource,
                               graph, graphReceipt, error)) {
    llvm::errs() << error;
    return 16;
  }
  std::vector<ProgramGraphAIRSelection> waves;
  if (!buildProgramGraphAIRSelections(graph, 4, waves, unionReceipt, error) ||
      waves.size() < 3) {
    llvm::errs() << error;
    return 17;
  }
  std::vector<ProgramInvocationWave> invocationRanges;
  for (const auto &wave : waves)
    invocationRanges.push_back({wave.begin, wave.end});
  if (!bindProgramInvocationWaves(graph, invocationRanges, "host-submission",
                                  "system_memory_bo", error)) {
    llvm::errs() << error;
    return 21;
  }
  for (auto &wave : waves)
    wave.graphId = programGraphIdentity(graph);
  if (!checkProgramGraphAIRSelectionUnion(graph, waves, unionReceipt, error))
    return 22;
  std::set<std::pair<int64_t, int64_t>> waveCores;
  for (size_t i = 0; i < waves.size(); ++i) {
    llvm::json::Value waveManifest = nullptr;
    if (!lowerProgramGraphAIRSelection(graph, waves[i], air, waveManifest,
                                       error)) {
      llvm::errs() << error;
      return 18;
    }
    air->walk([&](Operation *op) {
      if (op->getName().getStringRef() == "air.herd")
        waveCores.emplace(op->getAttrOfType<IntegerAttr>("x_loc").getInt(),
                          op->getAttrOfType<IntegerAttr>("y_loc").getInt());
    });
    (*waveManifest.getAsObject())["configuration_union"] = unionReceipt;
    emit("wave" + std::to_string(i), *physicalSource, *air, waveManifest);
    if (argc == 4) {
      auto actual = parseSourceFile<ModuleOp>(std::string(argv[3]) + "/wave" +
                                                  std::to_string(i) + ".mlir",
                                              &context);
      llvm::json::Value aieReceipt = nullptr;
      if (!actual || !checkProgramGraphAIE(graph, *air, *actual, aieReceipt,
                                           error, &waves[i])) {
        llvm::errs() << error;
        return 19;
      }
      std::error_code ec;
      llvm::raw_fd_ostream proof(std::string(argv[2]) + "/wave" +
                                     std::to_string(i) + ".aie-proof.json",
                                 ec);
      proof << llvm::formatv("{0:2}\n", aieReceipt);
    }
  }
  if (waveCores != std::set<std::pair<int64_t, int64_t>>{
                       {0, 3}, {1, 3}, {0, 4}, {1, 4}, {0, 5}, {1, 5}})
    return 20;
  // Ordinary task placement is independent of replica grouping. A real
  // producer/consumer cut on different cores must materialize its host BO
  // handoff and survive the same checked serial invocation mechanism.
  auto crossCore = parseSourceFile<ModuleOp>(smallFixture, &context);
  if (failed(materializeTaskflowFission(*crossCore, "pointwise", "Pointwise",
                                        {0, 1}, error))) {
    llvm::errs() << error;
    return 23;
  }
  const std::vector<MappingTaskPlacement> crossChoices{
      {0, "npu.tile.0.3", "npu.l1.0.3", "scalar", 1, {1, 1}},
      {1, "npu.tile.1.3", "npu.l1.1.3", "scalar", 1, {1, 1}}};
  std::vector<OwningOpRef<ModuleOp>> crossWaves;
  if (!setTaskPlacementChoices(*crossCore, "pointwise", crossChoices, error) ||
      !lowerNPUPlacedProgramWaves(*crossCore, *parsed, crossWaves, manifest,
                                  error) ||
      crossWaves.size() < 2) {
    llvm::errs() << error;
    return 24;
  }
  emit("crosscore", *crossCore, *crossWaves.front(), manifest);
  auto forgedChoices = crossChoices;
  forgedChoices[1].memory = "npu.l1.0.3";
  if (!setTaskPlacementChoices(*crossCore, "pointwise", forgedChoices, error) ||
      lowerNPUPlacedProgramWaves(*crossCore, *parsed, crossWaves, manifest,
                                 error))
    return 25;
  auto nested = parseSourceFile<ModuleOp>(smallFixture, &context);
  if (failed(materializeTaskflowReplicas(
          *nested, {"pointwise", "Pointwise", 0, 2}, error)) ||
      failed(materializeTaskflowReplicas(
          *nested, {"pointwise", "Pointwise.replica.0.0", 1, 2}, error)) ||
      failed(materializeTaskflowReplicas(
          *nested, {"pointwise", "Pointwise.replica.0.1", 1, 2}, error)) ||
      !lowerNPUPlacedProgramWaves(*nested, *parsed, crossWaves, manifest,
                                  error)) {
    llvm::errs() << error;
    return 26;
  }
  std::set<std::pair<int64_t, int64_t>> nestedCores;
  for (auto &wave : crossWaves)
    wave->walk([&](Operation *op) {
      if (op->getName().getStringRef() == "air.herd")
        nestedCores.emplace(op->getAttrOfType<IntegerAttr>("x_loc").getInt(),
                            op->getAttrOfType<IntegerAttr>("y_loc").getInt());
    });
  if (nestedCores !=
      std::set<std::pair<int64_t, int64_t>>{{0, 3}, {0, 4}, {1, 3}, {1, 4}})
    return 27;
  emit("nested2x2", *nested, *crossWaves.front(), manifest);
  // Distinct source stages retain their own numeric identities while both
  // expand over the same actual grid and communicate through the real ledger.
  auto multiShape = parseSourceFile<ModuleOp>(argv[1], &context);
  const std::vector<MappingTaskPlacement> twoShapeChoices{
      {0, "", "", "scalar", 1, {2, 2}}, {1, "", "", "scalar", 1, {2, 2}}};
  (*profile)["columns"] = 4;
  (*profile)["compute_rows"] = 2;
  if (failed(materializeTaskflowFission(*multiShape, "pointwise", "Pointwise",
                                        {0, 1}, error)) ||
      !setTaskPlacementChoices(*multiShape, "pointwise", twoShapeChoices,
                               error) ||
      !lowerNPUPlacedProgramWaves(*multiShape, *parsed, crossWaves, manifest,
                                  error)) {
    llvm::errs() << error;
    return 46;
  }
  auto *multiGraph = manifest.getAsObject()->getObject("program_graph");
  if (!multiGraph || multiGraph->getArray("instances")->size() != 8)
    return 47;
  emit("multidfg-shape2x2", *multiShape, *crossWaves.front(), manifest);
  auto replicaShape = parseSourceFile<ModuleOp>(argv[1], &context);
  const std::vector<MappingTaskPlacement> replicaShapeChoices{
      {0, "", "", "scalar", 1, {1, 2}}, {1, "", "", "scalar", 1, {1, 2}}};
  if (failed(materializeTaskflowReplicas(
          *replicaShape, {"pointwise", "Pointwise", 0, 2}, error)) ||
      !setTaskPlacementChoices(*replicaShape, "pointwise", replicaShapeChoices,
                               error) ||
      !lowerNPUPlacedProgramWaves(*replicaShape, *parsed, crossWaves, manifest,
                                  error)) {
    llvm::errs() << error;
    return 48;
  }
  auto *replicaShapeGraph = manifest.getAsObject()->getObject("program_graph");
  if (!replicaShapeGraph ||
      replicaShapeGraph->getArray("instances")->size() != 4)
    return 49;
  emit("replica-shape1x2", *replicaShape, *crossWaves.front(), manifest);
  // A valid-width hierarchy can still overflow mixed-radix multiplication
  // plus its digit before full-group coverage validation; reject without UB.
  auto oversizedHierarchy = replicaShape->clone();
  oversizedHierarchy.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    const auto group = task->getAttrOfType<StringAttr>("orbit.replica.group");
    const int64_t instance =
        task->getAttrOfType<IntegerAttr>("orbit.replica.instance").getInt();
    task->setAttr("orbit.replica.path",
                  DenseI64ArrayAttr::get(&context, {instance, 1}));
    task->setAttr("orbit.replica.level_counts",
                  DenseI64ArrayAttr::get(&context, {2, INT64_MAX}));
    task->setAttr(
        "orbit.replica.owners",
        ArrayAttr::get(
            &context,
            {group, StringAttr::get(&context, group.str() + "/oversized")}));
  });
  if (lowerNPUPlacedProgramWaves(oversizedHierarchy, *parsed, crossWaves,
                                 manifest, error) ||
      error.find("overflows") == std::string::npos)
    return 50;
  oversizedHierarchy.erase();
  llvm::outs()
      << "six real replica herds, nondefault target row, grouped "
         "fission stages, geometry and forged-instance rejection passed\n";
  return 0;
}
