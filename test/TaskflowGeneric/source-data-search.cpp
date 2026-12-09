// Real Taskflow tiling + normalized arithmetic + two coupled data dimensions.
// Synthetic complete-plan costs verify search behavior, never hardware speedup.
#include "Taskflow/SourceDataSearch.h"
#include "Taskflow/GenericAnalysis.h"
#include "Taskflow/PhysicalLayout.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <set>
using namespace mlir;
using namespace orbit::taskflow;
static unsigned countTasks(ModuleOp module) {
  unsigned count = 0;
  module.walk([&](taskflow::TaskflowTaskOp) { ++count; });
  return count;
}
// This intentionally supports only the fixture's actual normalized two-axis
// load/add/store arithmetic. Unsupported IR fails; source regions are not used
// to guess arithmetic. Real loop IVs drive actual memory operand indices.
static bool numerical(ModuleOp normalized, bool blocked, bool retain,
                       unsigned &packCalls, std::string &error) {
  GenericAnalysis analysis;
  if (!analyzeGenericProgram(normalized, analysis, error)) return false;
  PhysicalLayout layout;
  if (!(blocked ? PhysicalLayout::createFactored({15, 10}, {{15}, {2, 5}},
                    {1, 0, 2}, layout, error)
                : PhysicalLayout::rowMajor({15, 10}, layout, error))) return false;
  std::vector<int32_t> input(150), output(150, -123456), packed(150);
  std::vector<unsigned> writes(150);
  for (size_t i = 0; i < input.size(); ++i) input[i] = int32_t(i) - 37;
  bool ready = false;
  for (const auto &task : analysis.tasks) {
    if (task.loops.size() != 2) return false;
    if (!retain || !ready) {
      if (!packPhysicalLayoutBytes(layout, sizeof(int32_t), input.data(),
              input.size() * sizeof(int32_t), packed.data(),
              packed.size() * sizeof(int32_t), error)) return false;
      ++packCalls;
      ready = true;
    }
    memref::LoadOp load;
    memref::StoreOp store;
    unsigned loads = 0, stores = 0;
    task.operation->walk([&](memref::LoadOp op) { load = op; ++loads; });
    task.operation->walk([&](memref::StoreOp op) { store = op; ++stores; });
    if (loads != 1 || stores != 1 || load.getIndices().size() != 2 ||
        store.getIndices().size() != 2) return false;
    auto add = store.getValueToStore().getDefiningOp<arith::AddIOp>();
    if (!add || add.getLhs() != load.getResult() || add.getRhs() != load.getResult()) return false;
    llvm::DenseMap<Value, int64_t> iv;
    auto index = [&](Value value, int64_t &out) {
      auto found = iv.find(value);
      if (found != iv.end()) { out = found->second; return true; }
      if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>()) {
        out = constant.value(); return true;
      }
      return false;
    };
    std::function<bool(size_t)> visit = [&](size_t axis) {
      if (axis != task.loops.size()) {
        const auto &loop = task.loops[axis];
        if (loop.step <= 0) return false;
        for (int64_t v = loop.lower; v < loop.upper; v += loop.step) {
          iv[loop.induction] = v;
          if (!visit(axis + 1)) return false;
        }
        return true;
      }
      int64_t r, c, wr, wc;
      if (!index(load.getIndices()[0], r) || !index(load.getIndices()[1], c) ||
          !index(store.getIndices()[0], wr) || !index(store.getIndices()[1], wc) ||
          r < 0 || r >= 15 || c < 0 || c >= 10 || wr < 0 || wr >= 15 || wc < 0 || wc >= 10)
        return false;
      uint64_t position;
      if (!layout.logicalToPhysical({uint64_t(r), uint64_t(c)}, position, error)) return false;
      output[wr * 10 + wc] = packed[position] + packed[position];
      ++writes[wr * 10 + wc];
      return true;
    };
    if (!visit(0)) return false;
  }
  for (size_t i = 0; i < input.size(); ++i)
    if (writes[i] != 1 || output[i] != input[i] * 2) return false;
  return true;
}
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  DialectRegistry registry;
  registry.insert<taskflow::TaskflowDialect, affine::AffineDialect,
                  arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  auto parent = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!parent) return 3;
  SourceDataSearchBackend backend;
  backend.base.identity = "synthetic-source-data-numerical-v1";
  backend.base.capabilityIdentity = "static-pointwise-data-provider-v1";
  backend.base.capability = [](ModuleOp, llvm::ArrayRef<NeighborhoodShape>, std::string &) { return true; };
  unsigned calls = 0, numericCalls = 0;
  std::set<std::string> generatedGraphs;
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp,
      llvm::ArrayRef<NeighborhoodShape>, const TaskflowSourceNormalizationWitness &w,
      SourceDataSearchDomain &domain, std::string &) {
    generatedGraphs.insert(w.sourceFingerprint);
    domain.identity = "data-for-" + std::to_string(countTasks(source));
    domain.sourceFingerprint = w.sourceFingerprint;
    domain.normalizedFingerprint = w.normalizedFingerprint;
    for (auto dimension : {"layout", "copy-retention"}) {
      ProgramSearchDimension d;
      d.id = dimension;
      d.scope = w.sourceFingerprint;
      d.choices = {{"baseline", llvm::json::Object{{"source", w.sourceFingerprint}, {"enabled", false}}},
                   {"alternate", llvm::json::Object{{"source", w.sourceFingerprint}, {"enabled", true}}}};
      domain.space.dimensions.push_back(std::move(d));
    }
    domain.space.constraints.push_back({{0, 1}, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}});
    return success();
  };
  backend.evaluatePlan = [&](ModuleOp source, ModuleOp normalized,
      llvm::ArrayRef<NeighborhoodShape>, const TaskflowSourceNormalizationWitness &w,
      const SourceDataSearchDomain &domain, const std::vector<int64_t> &assignment) {
    ++calls;
    ProgramSearchEvaluation e;
    std::string error;
    unsigned packs = 0;
    if (domain.sourceFingerprint != w.sourceFingerprint || domain.normalizedFingerprint != w.normalizedFingerprint ||
        !numerical(normalized, assignment[0], assignment[1], packs, error)) {
      e.feasibilityKnown = false; e.message = "numerical/provider binding check failed: " + error; return e;
    }
    ++numericCalls;
    const bool transformed = countTasks(source) > 1;
    const bool bothData = assignment == std::vector<int64_t>{1, 1};
    e.feasible = true;
    e.costMs = transformed ? (bothData ? 1.0 : 20.0)
                           : (assignment == std::vector<int64_t>{0, 0} ? 10.0 : 25.0);
    e.result = llvm::json::Object{{"numerical_pass", true}, {"packs", int64_t(packs)},
        {"task_count", int64_t(countTasks(source))}, {"assignment", llvm::json::Array(assignment)},
        {"source_fingerprint", w.sourceFingerprint}, {"physical_speedup_claim", false}};
    return e;
  };
  SourceDataSearchOptions options;
  options.maxEvaluations = 64;
  options.source.maxRounds = 1;
  options.source.beamWidth = 1;
  options.source.actions.shapeDomain = {1, 1};
  options.source.actions.replica = false;
  SourceDataSearchResult result;
  std::string error;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error))) {
    llvm::errs() << error; return 4;
  }
  const bool solver = constraintSearchAvailable();
  if (!result.source.bestCostMs || *result.source.bestCostMs != (solver ? 1.0 : 10.0) ||
      (solver && (result.source.bestActions.empty() || result.bestDataAssignment != std::vector<int64_t>{1, 1})) ||
      generatedGraphs.size() < 2 || calls != numericCalls ||
      result.report.getInteger("evaluations") != int64_t(calls) ||
      result.report.getBoolean("global_optimality_claim").value_or(true)) return 5;
  auto *firstDomain = result.report.getArray("task_data_domains")->front().getAsObject();
  auto *simplification = firstDomain->getObject("compatibility_simplification");
  auto *graphStructure = firstDomain->getObject("structure");
  if (!simplification || simplification->getInteger("raw_tuple_cells") != 8 ||
      simplification->getInteger("solver_tuple_cells") != 0 ||
      simplification->getInteger("tautological_tables_removed") != 1 ||
      !graphStructure || graphStructure->getInteger("source_tasks") != 1 ||
      graphStructure->getInteger("assignment_cartesian_upper_bound") != 4 ||
      !result.report.getObject("phase_ms") ||
      result.report.getObject("initialization")->getString("caller_input_preoptimized") != "unknown")
    return 17;
  const auto initialDomainFingerprint = firstDomain->getString("data_domain_fingerprint")->str();
  std::set<int64_t> baselineSeen;
  for (const auto &row : *result.report.getArray("data_assignments")) {
    auto *object = row.getAsObject();
    auto graph = *object->getInteger("task_graph");
    if (baselineSeen.insert(graph).second)
      for (const auto &v : *object->getArray("assignment"))
        if (v.getAsInteger() != 0) return 6;
  }
  const unsigned beforeReplay = calls;
  if (failed(verifySourceDataSearchReplay(*parent, "pointwise", {}, backend, options, result, error)) || calls != beforeReplay)
    return 7;
  result.bestDataBindings.front().getAsObject()->operator[]("choice") = "forged";
  if (succeeded(verifySourceDataSearchReplay(*parent, "pointwise", {}, backend, options, result, error))) return 8;
  // Turning off exact simplification preserves the source-bound domain and
  // its complete baseline-graph assignment costs. No winner is prepriced.
  options.simplifyCompatibilityTables = false;
  options.maxEvaluations = 4;
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      result.source.bestCostMs != 10.0 ||
      result.report.getArray("task_data_domains")->front().getAsObject()->getString("data_domain_fingerprint") != initialDomainFingerprint)
    return 18;
  options.simplifyCompatibilityTables = true;
  options.maxEvaluations = 1;
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls != 1 || result.source.bestCostMs != 10.0 || !result.source.bestActions.empty() ||
      result.report.getString("termination") != "evaluation-budget") return 9;
  auto normalEvaluator = backend.evaluatePlan;
  bool cancelled = false;
  options.maxEvaluations = 64;
  // A one-shot request is latched for the complete campaign.
  options.stopRequested = [&] { bool requested = cancelled; cancelled = false; return requested; };
  backend.evaluatePlan = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, const SourceDataSearchDomain &domain,
      const std::vector<int64_t> &assignment) {
    auto e = normalEvaluator(source, normalized, shapes, w, domain, assignment);
    cancelled = true; return e;
  };
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls != 1 || result.source.bestCostMs != 10.0 ||
      result.report.getString("termination") != "requested-stop") return 10;
  cancelled = false;
  backend.evaluatePlan = [](ModuleOp, ModuleOp, llvm::ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &, const SourceDataSearchDomain &,
      const std::vector<int64_t> &) {
    ProgramSearchEvaluation e; e.feasible = true; e.feasibilityKnown = false; e.costMs = 0.0; return e;
  };
  options.maxEvaluations = 5;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      result.source.bestCostMs || result.report.getInteger("evaluations") != 5 ||
      result.report.getInteger("unknown") != 5 ||
      result.report.getString("termination") != "evaluation-budget") return 11;
  backend.evaluatePlan = [](ModuleOp, ModuleOp, llvm::ArrayRef<NeighborhoodShape>,
      const TaskflowSourceNormalizationWitness &, const SourceDataSearchDomain &,
      const std::vector<int64_t> &) {
    ProgramSearchEvaluation e; e.feasible = true; return e;
  };
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      result.source.bestCostMs || result.report.getInteger("unpriced") != 5) return 12;
  auto normalBuilder = backend.buildDataSpace;
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    domain.sourceFingerprint = "another-source"; return status;
  };
  if (succeeded(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      error.find("bound") == std::string::npos) return 13;
  backend.buildDataSpace = normalBuilder;
  backend.evaluatePlan = normalEvaluator;
  // Stop raised by a potentially expensive domain builder must prevent the
  // first backend call. This exercises the boundary after domain generation,
  // rather than cancellation already present at campaign entry.
  bool domainFinished = false;
  options.data.stopRequested = [&] { return domainFinished; };
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    domainFinished = true; return status;
  };
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      !domainFinished || calls || result.source.bestCostMs ||
      result.report.getString("termination") != "requested-stop") return 14;
  backend.buildDataSpace = normalBuilder;
  options.data.stopRequested = {};
  options.wallSeconds = 1e-12;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls || result.source.bestCostMs ||
      result.report.getString("termination") != "wall-budget") return 15;
  options.wallSeconds = 600;
  options.data.maxVariables = 0;
  if (succeeded(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) || calls)
    return 16;
  options.data.maxVariables = 100000;
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    // A full Cartesian table plus an invalid row must still fail validation;
    // neither cardinality nor duplicate elimination may hide the bad row.
    domain.space.constraints.front().allowedTuples.push_back({2, 0});
    return status;
  };
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls || result.source.bestCostMs) return 19;
  for (const auto &record : *result.report.getArray("task_data_domains"))
    if (record.getAsObject()->getObject("compatibility_simplification")->getInteger("tautological_tables_removed") != 0)
      return 20;
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    domain.space.constraints.front().allowedTuples = {{0, 0}, {1, 1}, {1, 1}};
    return status;
  };
  options.maxEvaluations = 8;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      result.source.bestCostMs != (solver ? 1.0 : 10.0)) return 21;
  simplification = result.report.getArray("task_data_domains")->front().getAsObject()->getObject("compatibility_simplification");
  if (simplification->getInteger("duplicate_rows_removed") != 1 ||
      simplification->getInteger("raw_tuple_cells") != 6 ||
      simplification->getInteger("solver_tuple_cells") != 4 ||
      simplification->getInteger("tautological_tables_removed") != 0) return 22;
  for (const auto &record : *result.report.getArray("data_assignments")) {
    auto *assignment = record.getAsObject()->getArray("assignment");
    if ((*assignment)[0].getAsInteger() != (*assignment)[1].getAsInteger()) return 23;
  }
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    // Raw table8 + activation2 exceeds cap9, although deleting the full
    // Cartesian table would leave only2. Resource admission precedes that
    // semantics-preserving simplification and all backend evaluation.
    domain.space.activations.push_back({1, {{0, {1}}}});
    return status;
  };
  options.data.maxTupleCells = 9;
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls || result.source.bestCostMs) return 24;
  if (result.report.getArray("task_data_domains")->empty()) return 25;
  for (const auto &record : *result.report.getArray("task_data_domains")) {
    auto *object = record.getAsObject();
    auto *stats = object->getObject("compatibility_simplification");
    if (stats->getBoolean("raw_table_payload_within_limit") != true ||
        stats->getBoolean("raw_combined_payload_within_limit") != false ||
        stats->getInteger("raw_tuple_cells") != 8 ||
        stats->getInteger("tautological_tables_removed") != 0 ||
        object->getObject("data_search")->getString("status") != "RESOURCE_LIMIT") return 25;
  }
  // At the exact raw boundary the same valid guard must survive table
  // simplification and still permit every activated target combination.
  options.data.maxTupleCells = 10;
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      !calls || !result.source.bestCostMs) return 26;
  simplification = result.report.getArray("task_data_domains")->front().getAsObject()->getObject("compatibility_simplification");
  if (simplification->getBoolean("raw_combined_payload_within_limit") != true ||
      simplification->getInteger("raw_tuple_cells") != 8 ||
      simplification->getInteger("raw_activation_literal_cells") != 2 ||
      simplification->getInteger("solver_tuple_cells") != 0 ||
      simplification->getInteger("tautological_tables_removed") != 1) return 27;
  for (const auto &record : *result.report.getArray("data_assignments")) {
    auto *assignment = record.getAsObject()->getArray("assignment");
    if ((*assignment)[1].getAsInteger() != 0 && (*assignment)[0].getAsInteger() != 1) return 28;
  }
  backend.buildDataSpace = [&](ModuleOp source, ModuleOp normalized, llvm::ArrayRef<NeighborhoodShape> shapes,
      const TaskflowSourceNormalizationWitness &w, SourceDataSearchDomain &domain, std::string &reason) {
    auto status = normalBuilder(source, normalized, shapes, w, domain, reason);
    auto table = domain.space.constraints.front();
    for (unsigned i = 1; i < 10; ++i) domain.space.constraints.push_back(table);
    domain.space.activations.push_back({1, {{0, {1}}}});
    return status;
  };
  options.data.maxTupleCells = 1000000;
  options.data.maxConstraints = 10;
  calls = 0;
  // Ten raw tables + one guard also cannot be laundered under a ten-row
  // constraint cap, even though removing the tables would make it fit.
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      calls || result.source.bestCostMs) return 29;
  options.data.maxConstraints = 11;
  calls = 0;
  if (failed(searchTaskflowSourceData(*parent, "pointwise", {}, backend, options, result, error)) ||
      !calls || !result.source.bestCostMs) return 30;
  llvm::outs() << "real source tiling + numerical layout/retention, joint valley, replay, shared quota/cancel/unknown checks passed\n";
  return 0;
}
