#ifndef ORBIT_TASKFLOW_NPU_INDEPENDENT_SHARDS_H
#define ORBIT_TASKFLOW_NPU_INDEPENDENT_SHARDS_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <string>
#include <vector>
namespace orbit::taskflow {
// Explicit AIR target profile. The absent profile retains the historical
// four-column/single-row replay contract. New profiles are checked against the
// npu2 device geometry, then bind actual herd coordinates and AIE checks.
struct NPUIndependentTargetDomain {
  int64_t columns = 4, firstColumn = 0, firstComputeRow = 2, computeRows = 1;
  int64_t capacityBytes = 24576, maxStaticBdsPerDirection = 4;
};
bool readNPUIndependentTargetDomain(const llvm::json::Value &,
                                    NPUIndependentTargetDomain &,
                                    std::string &);
struct NPUShardBinding {
  int64_t rowOffset = 0, rowCount = 0, column = 0, row = 2;
  bool sourceCoordinatesGlobal = false;
};
bool mergeIndependentAIRShards(llvm::ArrayRef<mlir::ModuleOp>,
                               llvm::ArrayRef<NPUShardBinding>,
                               llvm::ArrayRef<mlir::Type>, int64_t fullRows,
                               mlir::OwningOpRef<mlir::ModuleOp> &,
                               std::string &);
bool mergeIndependentAIRShards(llvm::ArrayRef<mlir::ModuleOp>,
                               llvm::ArrayRef<NPUShardBinding>,
                               llvm::ArrayRef<mlir::Type>, int64_t fullRows,
                               const NPUIndependentTargetDomain &,
                               mlir::OwningOpRef<mlir::ModuleOp> &,
                               std::string &);
// Normalize and consume actual source replica groups (including multiple
// stages per instance). requested=0 derives the count from source; positive
// values must agree. Shape expansion is an implementation transform of the
// immutable source, not multiplication of the source's requested work.
bool lowerNPUReplicaProgram(mlir::ModuleOp, const llvm::json::Value &,
                            mlir::OwningOpRef<mlir::ModuleOp> &,
                            llvm::json::Value &, std::string &);
bool lowerNPUPlacedProgram(mlir::ModuleOp, const llvm::json::Value &,
                           mlir::OwningOpRef<mlir::ModuleOp> &,
                           llvm::json::Value &, std::string &);
// Deterministic empty-local-copy configuration cuts over one globally checked
// physical graph. Execute every returned module serially with the same BO ABI.
bool lowerNPUPlacedProgramWaves(
    mlir::ModuleOp, const llvm::json::Value &,
    std::vector<mlir::OwningOpRef<mlir::ModuleOp>> &, llvm::json::Value &,
    std::string &);
bool checkNPUPlacedWaveAIE(mlir::ModuleOp, const llvm::json::Value &,
                           size_t waveIndex, mlir::ModuleOp actual,
                           llvm::json::Value &, std::string &);
bool needsPlacedNPUImplementation(mlir::ModuleOp);
bool checkNPUPlacedAIE(mlir::ModuleOp, const llvm::json::Value &,
                       mlir::ModuleOp actual, llvm::json::Value &,
                       std::string &);
// A checked independent outer-axis partition. Each shard remains one execution
// group with its own static pools. The manifest binds the source and real AIR;
// the installed AIR compiler and final AIE checker remain mandatory.
bool lowerNPUIndependentProgram(mlir::ModuleOp, const llvm::json::Value &,
                                int64_t shards,
                                mlir::OwningOpRef<mlir::ModuleOp> &,
                                llvm::json::Value &, std::string &);
bool checkNPUIndependentAIE(mlir::ModuleOp, const llvm::json::Value &,
                            int64_t shards, mlir::ModuleOp actual,
                            llvm::json::Value &, std::string &);
} // namespace orbit::taskflow
#endif
