#ifndef ORBIT_TASKFLOW_OUTPUT_COORDINATE_PROOF_H
#define ORBIT_TASKFLOW_OUTPUT_COORDINATE_PROOF_H

#include "TaskflowDialect/TaskflowOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include <limits>
#include <string>

namespace mlir::taskflow {
// A backend-owned proof service. Core never trusts replica metadata as proof.
struct OutputCoordinateProof {
  static constexpr unsigned kConstantAxis =
      std::numeric_limits<unsigned>::max();
  bool proven = false;
  llvm::SmallVector<unsigned> outputCounterAxes;
  llvm::SmallVector<int64_t> taskLowers, taskUppers, producedLowers,
      producedShape;
  std::string reason;
};
using OutputCoordinateProofProvider = OutputCoordinateProof (*)(TaskflowTaskOp,
                                                                int64_t,
                                                                unsigned);
enum class ProofProviderRegistration {
  Registered,
  AlreadyRegistered,
  Conflict,
  Invalid
};

// The context owns the service table through its Taskflow dialect. Register
// during context initialization, before concurrent verification. Re-registering
// the same service is harmless; a different provider cannot replace it.
ProofProviderRegistration
registerOutputCoordinateProofProvider(MLIRContext &context,
                                      llvm::StringRef target,
                                      OutputCoordinateProofProvider provider);

// Compatibility for out-of-tree legacy callers without a context. This fallback
// is immutable after its first registration and is used only when the current
// context has no services. New backends must use the context overload above.
ProofProviderRegistration
registerOutputCoordinateProofProvider(OutputCoordinateProofProvider provider);

// Explicit target lookup never falls back to another target or legacy service.
OutputCoordinateProof analyzeOutputCoordinates(TaskflowTaskOp task,
                                               llvm::StringRef target,
                                               int64_t axis,
                                               unsigned output = 0);
// Legacy verification selects a service only when its context has exactly one.
// Multiple registered targets require explicit selection and fail closed here.
OutputCoordinateProof analyzeOutputCoordinates(TaskflowTaskOp task,
                                               int64_t axis,
                                               unsigned output = 0);
} // namespace mlir::taskflow
#endif
