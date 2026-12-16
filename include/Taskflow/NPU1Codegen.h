#ifndef TASKFLOW_NPU1_CODEGEN_H
#define TASKFLOW_NPU1_CODEGEN_H

#include <cstdint>
#include <string>
#include <vector>

namespace orbit::taskflow {
struct StaticConfig;
}

namespace taskflow {

struct TaskflowMatmulOp {
  std::string taskName;
  int64_t M = 0;
  int64_t K = 0;
  int64_t N = 0;
  std::string inType = "bf16";
  std::string outType = "bf16";
};

struct NPU1SchedulePlan {
  std::string deviceName = "npu1";
  int64_t m = 64;
  int64_t k = 64;
  int64_t n = 64;
  int64_t nRows = 4;
  int64_t nCols = 4;
  bool bPacked5D = true;
  bool dualPortShim = true;
  bool barrierFreeStream = true;
  int64_t l1BytesPerCore = 0;
  int64_t candidatesEvaluated = 0;
  int64_t candidatesRejectedSram = 0;
  int64_t candidatesRejectedDma = 0;
  double estimatedMs = 0.0;
};

/// Parse standard Taskflow/Linalg MLIR using MLIR's parser and extract matmul tasks.
bool parseAmoebaTaskflowMatmuls(const std::string &mlirPath,
                                std::vector<TaskflowMatmulOp> &ops,
                                std::string &error);

/// Hardware-constrained ORBIT search for spatial AIE2/XDNA arrays:
/// reads array dimensions, L1 SRAM capacity, DMA stride ceilings, and memory
/// bandwidth from `target` when provided (falling back to npu1 defaults only
/// when `target == nullptr`).
bool searchOptimalNPU1Schedule(
    const TaskflowMatmulOp &op, NPU1SchedulePlan &bestPlan, std::string &error,
    const orbit::taskflow::StaticConfig *target = nullptr);

/// Pure-C++ emitter producing standalone `aie.device(...)` MLIR (`aie.mlir`)
/// and `orbit_npu1_plan.json`, faithfully honoring `plan.bPacked5D`,
/// `plan.dualPortShim`, `plan.nRows`, `plan.nCols`, and `plan.deviceName`.
bool emitNPU1AieMlir(const TaskflowMatmulOp &op,
                     const NPU1SchedulePlan &plan,
                     const std::string &kernelObjPath,
                     const std::string &outDir,
                     std::string &error);

} // namespace taskflow

#endif // TASKFLOW_NPU1_CODEGEN_H
