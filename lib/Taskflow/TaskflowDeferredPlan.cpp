//===- TaskflowDeferredPlan.cpp - Guarded dynamic source actions
//-----------===//
#include "Taskflow/TaskflowDeferredPlan.h"
#include "Taskflow/SourceSearch.h"
using namespace mlir;
namespace orbit::taskflow {
LogicalResult materializeTaskflowDeferredPlan(
    ModuleOp original, const TaskflowDeferredPlan &plan,
    TaskflowDeferredPlanResult &result, std::string &error,
    const SourceActionExtension &extension) {
  result = {};
  error.clear();
  TaskflowDeferredPlanResult trial;
  trial.plan = plan;
  if (failed(specializeTaskflowArguments(original, plan.function,
                                         plan.arguments, trial.specialized,
                                         trial.specialization, error)))
    return failure();
  NeighborhoodAction identity;
  auto canonical =
      applySourceAction(*trial.specialized, plan.function, identity,
                        plan.initialShapes, plan.shapeDomain, error, extension);
  if (failed(canonical))
    return failure();
  trial.source = std::move(canonical->module);
  trial.shapes = std::move(canonical->shapes);
  for (const auto &action : plan.actions) {
    auto next =
        applySourceAction(*trial.source, plan.function, action, trial.shapes,
                          plan.shapeDomain, error, extension);
    if (failed(next))
      return failure();
    trial.source = std::move(next->module);
    trial.shapes = std::move(next->shapes);
  }
  if (failed(normalizeTaskflowSource(*trial.source, trial.normalized,
                                     trial.normalization, error)))
    return failure();
  if (failed(verifyTaskflowDeferredPlan(original, trial, plan.arguments, error,
                                        extension)))
    return failure();
  result = std::move(trial);
  return success();
}
LogicalResult verifyTaskflowDeferredPlan(
    ModuleOp original, const TaskflowDeferredPlanResult &result,
    ArrayRef<TaskflowArgumentBinding> actual, std::string &error,
    const SourceActionExtension &extension) {
  error.clear();
  if (!result.specialized || !result.source || !result.normalized ||
      result.plan.function != result.specialization.function ||
      !checkTaskflowInvocationArguments(result.specialization, actual, error) ||
      !checkTaskflowInvocationArguments(result.specialization,
                                        result.plan.arguments, error)) {
    if (error.empty())
      error = "deferred plan requires complete modules and the original "
              "invocation guard";
    return failure();
  }
  if (failed(verifyTaskflowSpecialization(original, *result.specialized,
                                          result.specialization, error)) ||
      failed(verifySourceActionReplay(
          *result.specialized, *result.source, result.plan.function,
          result.plan.actions, result.plan.initialShapes, result.shapes,
          result.plan.shapeDomain, error, extension)) ||
      failed(verifyTaskflowSourceNormalization(
          *result.source, *result.normalized, result.normalization, error)))
    return failure();
  return success();
}
llvm::json::Value
serializeTaskflowDeferredPlan(const TaskflowDeferredPlanResult &result) {
  llvm::json::Array axes;
  for (int64_t extent : result.plan.shapeDomain.axes)
    axes.push_back(extent);
  return llvm::json::Object{
      {"protocol", "orbit-taskflow-deferred-plan-v1"},
      {"guard", serializeTaskflowSpecialization(result.specialization)},
      {"shape_domain",
       llvm::json::Object{{"rows", result.plan.shapeDomain.rows},
                          {"cols", result.plan.shapeDomain.cols},
                          {"axes", std::move(axes)}}},
      {"initial_replay",
       serializeSourceSearchReplay(result.plan.function, "source",
                                   "guarded-specialization-v1", {},
                                   result.plan.initialShapes)},
      {"replay",
       serializeSourceSearchReplay(result.plan.function, "source",
                                   "guarded-specialization-v1",
                                   result.plan.actions, result.shapes)},
      {"transformed_source_fingerprint",
       result.normalization.sourceFingerprint},
      {"normalized_fingerprint", result.normalization.normalizedFingerprint}};
}
} // namespace orbit::taskflow
