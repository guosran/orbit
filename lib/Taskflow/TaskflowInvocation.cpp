//===- TaskflowInvocation.cpp - Runtime-bound graph ownership
//--------------===//
#include "Taskflow/TaskflowInvocation.h"
#include "llvm/ADT/STLExtras.h"
using namespace mlir;
namespace orbit::taskflow {
bool materializeTaskflowInvocationSequence(
    ModuleOp original, const ProgramInvocationRange &range,
    llvm::ArrayRef<ProgramPersistentState> states,
    const TaskflowInvocationPlanProvider &provider,
    const TaskflowInvocationGraphBuilder &builder,
    TaskflowInvocationSequence &out, std::string &error,
    const SourceActionExtension &extension) {
  out = {};
  if (!provider || !builder) {
    error =
        "runtime-bound sequence requires actual arguments and a graph builder";
    return false;
  }
  TaskflowInvocationSequence trial;
  if (!buildProgramInvocationSequence(
          range, states,
          [&](int64_t iteration, ProgramGraph &graph, std::string &error) {
            TaskflowDeferredPlan plan;
            TaskflowDeferredPlanResult call;
            if (!provider(iteration, plan, error) ||
                failed(materializeTaskflowDeferredPlan(original, plan, call,
                                                       error, extension)) ||
                !builder(*call.normalized, graph, error))
              return false;
            GenericAnalysis actual;
            if (!analyzeGenericProgram(*call.normalized, actual, error) ||
                !checkProgramGraphSource(actual, graph, error))
              return false;
            trial.calls.push_back(std::move(call));
            return true;
          },
          trial.execution, error))
    return false;
  out = std::move(trial);
  return true;
}
bool executeTaskflowInvocationSequence(
    ModuleOp original, const TaskflowInvocationSequence &sequence,
    const TaskflowInvocationArguments &arguments,
    const ProgramInvocationExecutor &executor, std::string &error,
    const SourceActionExtension &extension) {
  if (!arguments || !executor ||
      sequence.calls.size() != sequence.execution.steps.size() ||
      !checkProgramInvocationSequence(sequence.execution, error)) {
    if (error.empty())
      error = "runtime-bound sequence lacks its real call owners or callbacks";
    return false;
  }
  for (auto [index, step] : llvm::enumerate(sequence.execution.steps)) {
    std::vector<TaskflowArgumentBinding> actual;
    if (!arguments(step.iteration, actual, error) ||
        failed(verifyTaskflowDeferredPlan(original, sequence.calls[index],
                                          actual, error, extension)))
      return false;
    GenericAnalysis source;
    if (!analyzeGenericProgram(*sequence.calls[index].normalized, source,
                               error) ||
        !checkProgramGraphSource(source, step.graph, error))
      return false;
  }
  return executeProgramInvocationSequence(sequence.execution, executor, error);
}
llvm::json::Value serializeTaskflowInvocationSequence(
    const TaskflowInvocationSequence &sequence) {
  llvm::json::Array calls;
  for (const auto &call : sequence.calls)
    calls.push_back(serializeTaskflowDeferredPlan(call));
  return llvm::json::Object{
      {"schema", "orbit-taskflow-runtime-invocations-v1"},
      {"calls", std::move(calls)},
      {"execution", serializeProgramInvocationSequence(sequence.execution)}};
}
} // namespace orbit::taskflow
