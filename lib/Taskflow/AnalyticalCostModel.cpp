#include "Taskflow/AnalyticalCostModel.h"
#include "llvm/ADT/StringRef.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <system_error>

namespace orbit::taskflow {
namespace {
llvm::Error invalid(const std::string &message) {
  return llvm::createStringError(std::errc::invalid_argument,
                                 "analytical cost model: %s", message.c_str());
}
bool fields(const llvm::json::Object &object,
            std::initializer_list<llvm::StringRef> allowed) {
  for (const auto &field : object) {
    bool found = false;
    for (auto name : allowed)
      found |= llvm::StringRef(field.first) == name;
    if (!found)
      return false;
  }
  return true;
}
bool validNumber(double value) {
  return std::isfinite(value) && value >= 0;
}
} // namespace

llvm::Expected<AnalyticalCostModel> AnalyticalCostModel::parse(
    const llvm::json::Object &object, const ProgramSearchSpace &space,
    const AnalyticalCostModelLimits &limits) {
  // A caller cannot disable the recursive parser's stack bound.
  if (!limits.maxNodes || !limits.maxCells || !limits.maxDimensions ||
      !limits.maxDepth || limits.maxDepth > 128)
    return invalid("positive resource limits required; depth must be <=128");
  if (!fields(object, {"schema", "id", "expression", "description"}))
    return invalid("unknown model field");
  auto schema = object.getString("schema");
  auto id = object.getString("id");
  if (!schema || *schema != "orbit.analytical-cost-model.v1")
    return invalid("schema must be orbit.analytical-cost-model.v1");
  if (!id || id->empty() || id->size() > 256 || id->contains('\0'))
    return invalid("id must be a nonempty string of at most 256 bytes");
  const auto *expression = object.get("expression");
  if (!expression)
    return invalid("missing expression");
  if (space.dimensions.size() > limits.maxDimensions)
    return invalid("domain dimension resource limit");
  AnalyticalCostModel model;
  model.modelId = id->str();
  if (object.get("description")) {
    auto text = object.getString("description");
    if (!text || text->size() > 4096 || text->contains('\0'))
      return invalid("description must be a string of at most 4096 bytes");
    model.description = text->str();
  }
  for (const auto &dimension : space.dimensions) {
    if (dimension.choices.empty())
      return invalid("source domain contains an empty choice dimension");
    model.cardinalities.push_back(dimension.choices.size());
  }
  size_t visited = 0;
  std::function<llvm::Expected<size_t>(const llvm::json::Value &, size_t)>
      parseNode;
  parseNode = [&](const llvm::json::Value &value,
                  size_t depth) -> llvm::Expected<size_t> {
    if (depth > limits.maxDepth || visited >= limits.maxNodes)
      return invalid("expression node or depth resource limit");
    ++visited;
    const auto *nodeObject = value.getAsObject();
    if (!nodeObject)
      return invalid("expression node must be an object");
    auto op = nodeObject->getString("op");
    if (!op)
      return invalid("expression node requires an op string");
    Node node;
    if (*op == "constant") {
      if (!fields(*nodeObject, {"op", "value"}))
        return invalid("unknown constant field");
      auto number = nodeObject->getNumber("value");
      if (!number || !validNumber(*number))
        return invalid("constant value must be finite and nonnegative");
      node.value = *number;
    } else if (*op == "choice") {
      if (!fields(*nodeObject, {"op", "dimension", "values"}))
        return invalid("unknown choice field");
      auto dimension = nodeObject->getInteger("dimension");
      const auto *values = nodeObject->getArray("values");
      if (!dimension || *dimension < 0 ||
          uint64_t(*dimension) >= model.cardinalities.size())
        return invalid("choice dimension must index the source domain");
      node.op = Op::Choice;
      node.dimension = size_t(*dimension);
      if (!values || values->size() != model.cardinalities[node.dimension])
        return invalid("choice values must match source choice cardinality");
      if (values->size() > limits.maxCells - model.cells)
        return invalid("expression cell resource limit");
      model.cells += values->size();
      node.values.reserve(values->size());
      for (const auto &entry : *values) {
        auto number = entry.getAsNumber();
        if (!number || !validNumber(*number))
          return invalid("choice values must be finite and nonnegative");
        node.values.push_back(*number);
      }
    } else {
      if (*op == "add")
        node.op = Op::Add;
      else if (*op == "mul")
        node.op = Op::Mul;
      else if (*op == "div")
        node.op = Op::Div;
      else if (*op == "max")
        node.op = Op::Max;
      else
        return invalid("unsupported expression op");
      if (!fields(*nodeObject, {"op", "args"}))
        return invalid("unknown arithmetic field");
      const auto *args = nodeObject->getArray("args");
      if (!args || (node.op == Op::Div ? args->size() != 2 : args->size() < 2))
        return invalid("div needs two args; add/mul/max need at least two");
      if (args->size() > limits.maxNodes - visited ||
          args->size() > limits.maxCells - model.cells)
        return invalid("expression node or cell resource limit");
      model.cells += args->size();
      node.args.reserve(args->size());
      for (const auto &arg : *args) {
        auto child = parseNode(arg, depth + 1);
        if (!child)
          return child.takeError();
        node.args.push_back(*child);
      }
    }
    const size_t index = model.nodes.size();
    model.nodes.push_back(std::move(node));
    return index;
  };
  auto root = parseNode(*expression, 1);
  if (!root)
    return root.takeError();
  return model;
}

AnalyticalCostPrediction
AnalyticalCostModel::predict(const std::vector<int64_t> &assignment) const {
  if (nodes.empty() || assignment.size() != cardinalities.size())
    return {std::nullopt, "assignment arity differs from model source domain"};
  for (size_t d = 0; d < assignment.size(); ++d)
    if (assignment[d] < 0 || uint64_t(assignment[d]) >= cardinalities[d])
      return {std::nullopt, "assignment choice is outside model source domain"};
  std::vector<double> values;
  values.reserve(nodes.size());
  for (const auto &node : nodes) {
    double value = node.value;
    if (node.op == Op::Choice)
      value = node.values[size_t(assignment[node.dimension])];
    else if (!node.args.empty()) {
      value = values[node.args[0]];
      for (size_t i = 1; i < node.args.size(); ++i) {
        const double argument = values[node.args[i]];
        switch (node.op) {
        case Op::Add:
          value += argument;
          break;
        case Op::Mul:
          value *= argument;
          break;
        case Op::Div:
          if (argument == 0)
            return {std::nullopt, "prediction has a zero denominator"};
          value /= argument;
          break;
        case Op::Max:
          value = std::max(value, argument);
          break;
        default:
          break;
        }
        if (!validNumber(value))
          return {std::nullopt, "prediction arithmetic overflow or invalid value"};
      }
    }
    values.push_back(value);
  }
  return {values.back(), "analytical prediction; ranking only"};
}

llvm::json::Object AnalyticalCostModel::describe() const {
  return llvm::json::Object{
      {"schema", "orbit.analytical-cost-model.v1"},
      {"id", modelId},
      {"description", description},
      {"units", "ms"},
      {"nodes", int64_t(nodes.size())},
      {"cells", int64_t(cells)},
      {"dimensions", int64_t(cardinalities.size())},
      {"ranking_only", true},
      {"proves_feasibility", false},
      {"measured_cost", false},
      {"overlap_assumptions", "only explicit max expressions; unverified"}};
}
} // namespace orbit::taskflow
