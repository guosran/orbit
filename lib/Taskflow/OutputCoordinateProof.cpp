#include "Taskflow/OutputCoordinateProof.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/IR/DialectInterface.h"
#include <map>
#include <mutex>

namespace mlir::taskflow {
namespace {
// Owning this table in the dialect avoids retaining raw context addresses after
// context destruction, including when a later context reuses the same address.
class ProofServices : public DialectInterface::Base<ProofServices> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProofServices)
  explicit ProofServices(Dialect *dialect) : Base(dialect) {}
  std::map<std::string, OutputCoordinateProofProvider> providers;
};
std::mutex servicesMutex;
OutputCoordinateProofProvider legacyProvider = nullptr;

OutputCoordinateProof unavailable(llvm::StringRef reason) {
  OutputCoordinateProof result;
  result.reason = reason.str();
  return result;
}
} // namespace

ProofProviderRegistration
registerOutputCoordinateProofProvider(MLIRContext &context,
                                      llvm::StringRef target,
                                      OutputCoordinateProofProvider provider) {
  if (target.empty() || !provider)
    return ProofProviderRegistration::Invalid;
  // Loading a dialect can execute registry extensions that register services.
  // Do not hold the service mutex while loading it.
  auto *dialect = context.getOrLoadDialect<TaskflowDialect>();
  std::lock_guard<std::mutex> lock(servicesMutex);
  auto *services = dialect->getRegisteredInterface<ProofServices>();
  if (!services)
    services = &dialect->addInterface<ProofServices>();
  auto [entry, inserted] = services->providers.emplace(target.str(), provider);
  if (inserted)
    return ProofProviderRegistration::Registered;
  return entry->second == provider
             ? ProofProviderRegistration::AlreadyRegistered
             : ProofProviderRegistration::Conflict;
}

ProofProviderRegistration
registerOutputCoordinateProofProvider(OutputCoordinateProofProvider provider) {
  if (!provider)
    return ProofProviderRegistration::Invalid;
  std::lock_guard<std::mutex> lock(servicesMutex);
  if (legacyProvider)
    return legacyProvider == provider
               ? ProofProviderRegistration::AlreadyRegistered
               : ProofProviderRegistration::Conflict;
  legacyProvider = provider;
  return ProofProviderRegistration::Registered;
}

OutputCoordinateProof analyzeOutputCoordinates(TaskflowTaskOp task,
                                               llvm::StringRef target,
                                               int64_t axis, unsigned output) {
  if (!task || target.empty())
    return unavailable("output-coordinate proof requires a task and target");
  OutputCoordinateProofProvider callback = nullptr;
  {
    std::lock_guard<std::mutex> lock(servicesMutex);
    auto *services =
        task->getDialect()->getRegisteredInterface<ProofServices>();
    if (services) {
      auto found = services->providers.find(target.str());
      if (found != services->providers.end())
        callback = found->second;
    }
  }
  if (!callback)
    return unavailable(
        "no output-coordinate proof provider for requested target");
  return callback(task, axis, output);
}

OutputCoordinateProof analyzeOutputCoordinates(TaskflowTaskOp task,
                                               int64_t axis, unsigned output) {
  if (!task)
    return unavailable("output-coordinate proof requires a task");
  OutputCoordinateProofProvider callback = nullptr;
  {
    std::lock_guard<std::mutex> lock(servicesMutex);
    auto *services =
        task->getDialect()->getRegisteredInterface<ProofServices>();
    if (services && services->providers.size() > 1)
      return unavailable("multiple output-coordinate proof targets registered; "
                         "explicit target selection is required");
    callback = services && !services->providers.empty()
                   ? services->providers.begin()->second
                   : legacyProvider;
  }
  if (callback)
    return callback(task, axis, output);
  return unavailable("no output-coordinate proof provider registered; legacy "
                     "replica verification fails closed");
}
} // namespace mlir::taskflow
