#include "Taskflow/TaskTiling.h"
#include "mlir/IR/Builders.h"
#include <algorithm>

using namespace mlir;
namespace orbit::taskflow {
namespace {
bool validate(size_t count, const std::vector<TaskTileChoice> &choices,
              std::string &error) {
  for (size_t i = 0; i < choices.size(); ++i) {
    const auto &choice = choices[i];
    if (choice.task >= count || (i && choices[i - 1].task >= choice.task)) {
      error = "task tiles require unique, in-range task indices";
      return false;
    }
    if (choice.sizes.empty() ||
        std::any_of(choice.sizes.begin(), choice.sizes.end(),
                    [](int64_t n) { return n <= 0; })) {
      error = "task tiles require a nonempty list of positive iteration sizes";
      return false;
    }
  }
  return true;
}
} // namespace
bool readTaskTileChoices(ModuleOp module, size_t count,
                         std::vector<TaskTileChoice> &out, std::string &error) {
  out.clear();
  auto raw = module->getAttr("orbit.task_tiles");
  if (!raw)
    return true;
  auto table = dyn_cast<ArrayAttr>(raw);
  if (!table) {
    error = "orbit.task_tiles requires an array";
    return false;
  }
  for (auto rawEntry : table) {
    auto entry = dyn_cast<DictionaryAttr>(rawEntry);
    auto task = entry ? entry.getAs<IntegerAttr>("task") : IntegerAttr{};
    auto sizes =
        entry ? entry.getAs<DenseI64ArrayAttr>("sizes") : DenseI64ArrayAttr{};
    if (!entry || entry.size() != 2 || !task || !task.getType().isInteger(64) ||
        task.getInt() < 0 || !sizes) {
      error = "task tile entry requires i64 task and dense i64 sizes";
      return false;
    }
    out.push_back({size_t(task.getInt()),
                   std::vector<int64_t>(sizes.asArrayRef().begin(),
                                        sizes.asArrayRef().end())});
  }
  std::sort(out.begin(), out.end(),
            [](const auto &a, const auto &b) { return a.task < b.task; });
  return validate(count, out, error);
}
bool setTaskTileChoices(ModuleOp module, size_t count,
                        const std::vector<TaskTileChoice> &input,
                        std::string &error) {
  auto choices = input;
  std::sort(choices.begin(), choices.end(),
            [](const auto &a, const auto &b) { return a.task < b.task; });
  if (!validate(count, choices, error))
    return false;
  Builder builder(module.getContext());
  SmallVector<Attribute> entries;
  for (const auto &choice : choices)
    entries.push_back(builder.getDictionaryAttr(
        {builder.getNamedAttr("task", builder.getI64IntegerAttr(choice.task)),
         builder.getNamedAttr("sizes",
                              builder.getDenseI64ArrayAttr(choice.sizes))}));
  if (entries.empty())
    module->removeAttr("orbit.task_tiles");
  else
    module->setAttr("orbit.task_tiles", builder.getArrayAttr(entries));
  return true;
}
} // namespace orbit::taskflow
