#ifndef ORBIT_TASKFLOW_TASK_TILING_H
#define ORBIT_TASKFLOW_TASK_TILING_H

#include "mlir/IR/BuiltinOps.h"
#include <cstddef>
#include <string>
#include <vector>

namespace orbit::taskflow {
// Sizes count source iterations, in the selected task's analyzed axis order.
// A local entry overrides the legacy module defaults for this task only.
struct TaskTileChoice {
  size_t task = 0;
  std::vector<int64_t> sizes;
};
bool readTaskTileChoices(mlir::ModuleOp, size_t taskCount,
                         std::vector<TaskTileChoice> &, std::string &error);
bool setTaskTileChoices(mlir::ModuleOp, size_t taskCount,
                        const std::vector<TaskTileChoice> &,
                        std::string &error);
} // namespace orbit::taskflow
#endif
