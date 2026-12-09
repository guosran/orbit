//===- TaskPlacement.cpp - Source-owned execution placement ---------------===//
#include "Taskflow/TaskPlacement.h"
#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>
#include <set>

using namespace mlir;
namespace orbit::taskflow {
namespace {
constexpr llvm::StringLiteral kPlacement = "orbit.placement";
bool fail(std::string &error, llvm::StringRef message) {
  error = message.str();
  return false;
}
bool tasks(ModuleOp module, llvm::StringRef function,
           SmallVector<mlir::taskflow::TaskflowTaskOp> &out,
           std::string &error) {
  auto selected = module ? dyn_cast_or_null<func::FuncOp>(
                               SymbolTable::lookupSymbolIn(module, function))
                         : func::FuncOp{};
  if (!selected)
    return fail(error, "task placement requires an existing function");
  std::set<std::string> names;
  bool unique = true;
  selected.walk([&](mlir::taskflow::TaskflowTaskOp task) {
    unique &= names.insert(task.getTaskName().str()).second;
    out.push_back(task);
  });
  return unique || fail(error, "task placement requires unique task names");
}
bool geometry(const MappingTaskPlacement &choice, std::string &error) {
  if (choice.resourceCount < 1 || choice.resourceShape.empty())
    return fail(error, "task placement requires positive count and shape");
  int64_t area = 1;
  for (int64_t extent : choice.resourceShape) {
    if (extent < 1 || area > std::numeric_limits<int64_t>::max() / extent)
      return fail(error, "task placement shape is nonpositive or overflows");
    area *= extent;
  }
  // Shape describes a fabric assigned to a task. Count is a separate target
  // reservation; neither quantity divides the task's source iteration domain.
  return true;
}
} // namespace

bool readTaskPlacementChoices(ModuleOp module, llvm::StringRef function,
                              std::vector<MappingTaskPlacement> &out,
                              std::string &error) {
  error.clear();
  out.clear();
  SmallVector<mlir::taskflow::TaskflowTaskOp> selected;
  if (!tasks(module, function, selected, error))
    return false;
  std::vector<MappingTaskPlacement> result;
  for (auto [index, task] : llvm::enumerate(selected)) {
    Attribute raw = task->getAttr(kPlacement);
    if (!raw)
      continue;
    auto value = dyn_cast<DictionaryAttr>(raw);
    auto resource = value ? value.getAs<StringAttr>("resource") : StringAttr{};
    auto memory = value ? value.getAs<StringAttr>("memory") : StringAttr{};
    auto implementation =
        value ? value.getAs<StringAttr>("implementation") : StringAttr{};
    auto count = value ? value.getAs<IntegerAttr>("count") : IntegerAttr{};
    auto shape =
        value ? value.getAs<DenseI64ArrayAttr>("shape") : DenseI64ArrayAttr{};
    if (!value || value.size() != 5 || !resource || !memory ||
        !implementation || !count || !count.getType().isInteger(64) || !shape)
      return fail(error, "orbit.placement requires resource, memory, "
                         "implementation strings, i64 count and i64 shape");
    MappingTaskPlacement choice{index,
                                resource.getValue().str(),
                                memory.getValue().str(),
                                implementation.getValue().str(),
                                count.getInt(),
                                std::vector<int64_t>(shape.asArrayRef().begin(),
                                                     shape.asArrayRef().end())};
    if (!geometry(choice, error))
      return false;
    result.push_back(std::move(choice));
  }
  out = std::move(result);
  return true;
}

bool setTaskPlacementChoices(ModuleOp module, llvm::StringRef function,
                             llvm::ArrayRef<MappingTaskPlacement> choices,
                             std::string &error) {
  error.clear();
  SmallVector<mlir::taskflow::TaskflowTaskOp> selected;
  if (!tasks(module, function, selected, error))
    return false;
  std::set<size_t> seen;
  for (const auto &choice : choices)
    if (choice.task >= selected.size() || !seen.insert(choice.task).second ||
        !geometry(choice, error)) {
      if (error.empty())
        error = "task placement requires unique in-range task indices";
      return false;
    }
  Builder builder(module.getContext());
  SmallVector<std::pair<size_t, DictionaryAttr>> attributes;
  for (const auto &choice : choices)
    attributes.emplace_back(
        choice.task,
        builder.getDictionaryAttr(
            {builder.getNamedAttr("resource",
                                  builder.getStringAttr(choice.resource)),
             builder.getNamedAttr("memory",
                                  builder.getStringAttr(choice.memory)),
             builder.getNamedAttr("implementation",
                                  builder.getStringAttr(choice.implementation)),
             builder.getNamedAttr(
                 "count", builder.getI64IntegerAttr(choice.resourceCount)),
             builder.getNamedAttr("shape", builder.getDenseI64ArrayAttr(
                                               choice.resourceShape))}));
  for (auto task : selected)
    task->removeAttr(kPlacement);
  for (const auto &[task, attribute] : attributes)
    selected[task]->setAttr(kPlacement, attribute);
  return true;
}

bool checkTaskPlacementChoices(const GenericAnalysis &analysis,
                               const ProgramGraph &graph, std::string &error) {
  auto function = analysis.function;
  std::vector<MappingTaskPlacement> choices;
  if (!readTaskPlacementChoices(analysis.function->getParentOfType<ModuleOp>(),
                                function.getSymName(), choices, error))
    return false;
  for (const auto &choice : choices) {
    auto actual = llvm::find_if(graph.placements, [&](const auto &placement) {
      return placement.task == choice.task;
    });
    if (actual == graph.placements.end() ||
        (!choice.resource.empty() && choice.resource != actual->resource) ||
        (!choice.memory.empty() && choice.memory != actual->memory) ||
        (!choice.implementation.empty() &&
         choice.implementation != actual->implementation) ||
        choice.resourceCount != actual->resourceCount ||
        choice.resourceShape != actual->resourceShape)
      return fail(error,
                  "realized graph does not implement source task placement");
  }
  return true;
}
} // namespace orbit::taskflow
