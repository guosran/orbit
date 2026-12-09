#ifndef ORBIT_TASKFLOW_ANALYTICAL_COST_MODEL_H
#define ORBIT_TASKFLOW_ANALYTICAL_COST_MODEL_H

#include "Taskflow/ProgramSearch.h"
#include "llvm/Support/Error.h"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace orbit::taskflow {
struct AnalyticalCostModelLimits {
  size_t maxNodes = 4096;
  size_t maxDepth = 64;
  // Sum of choice values and operator argument references.
  size_t maxCells = 65536;
  size_t maxDimensions = 100000;
};

// A ranking prediction only: neither feasibility nor a checked execution cost.
struct AnalyticalCostPrediction {
  std::optional<double> predictedCostMs;
  std::string message;
};

// Explicit, bounded arithmetic over a complete finite-domain assignment.
// Schema: {schema:"orbit.analytical-cost-model.v1", id, expression,
//          description?:string}.
// Nodes: {op:"constant",value:number},
//        {op:"choice",dimension:index,values:[number per source choice]},
//        {op:"add"|"mul"|"div"|"max",args:[nodes]}.
// All numbers are finite and nonnegative. Div has exactly two arguments;
// add/mul/max have at least two. Max denotes only the author's explicit
// arithmetic assumption; it supplies no evidence of physical overlap.
class AnalyticalCostModel {
public:
  static llvm::Expected<AnalyticalCostModel>
  parse(const llvm::json::Object &, const ProgramSearchSpace &,
        const AnalyticalCostModelLimits & = {});

  AnalyticalCostPrediction predict(const std::vector<int64_t> &) const;
  const std::string &id() const { return modelId; }
  llvm::json::Object describe() const;

private:
  enum class Op { Constant, Choice, Add, Mul, Div, Max };
  struct Node {
    Op op = Op::Constant;
    double value = 0;
    size_t dimension = 0;
    std::vector<double> values;
    std::vector<size_t> args;
  };
  std::string modelId, description;
  std::vector<size_t> cardinalities;
  // Postorder permits iterative prediction with bounded stack usage.
  std::vector<Node> nodes;
  size_t cells = 0;
};
} // namespace orbit::taskflow
#endif
