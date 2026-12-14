#ifndef TASKFLOW_NPU1_CODEGEN_H
#define TASKFLOW_NPU1_CODEGEN_H

#include <cstdint>
#include <string>
#include <vector>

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

/// Parse standard Taskflow MLIR (from `mlir-amoeba-opt --convert-linalg-to-taskflow`)
/// and extract matmul tasks.
bool parseAmoebaTaskflowMatmuls(const std::string &mlirPath,
                                std::vector<TaskflowMatmulOp> &ops,
                                std::string &error);

/// Hardware-constrained ORBIT search for AMD RyzenAI-npu1 (4x4 AIE2):
/// jointly selects L1 tile (m,k,n), 5D weight layout, 2+2 ShimDMA port balance,
/// and barrier-free continuous DMA streaming under AIE2 64 KiB SRAM & 4D BD bounds.
bool searchOptimalNPU1Schedule(const TaskflowMatmulOp &op,
                               NPU1SchedulePlan &bestPlan,
                               std::string &error);

/// Pure-C++ emitter producing standalone `aie.device(npu1)` MLIR (`aie.mlir`)
/// and `orbit_npu1_plan.json` directly compilable by `aiecc.py` with zero Python IRON glue.
bool emitNPU1AieMlir(const TaskflowMatmulOp &op,
                     const NPU1SchedulePlan &plan,
                     const std::string &kernelObjPath,
                     const std::string &outDir,
                     std::string &error);

} // namespace taskflow

#endif // TASKFLOW_NPU1_CODEGEN_H
