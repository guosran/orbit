#include "Taskflow/AnalyticalCostModel.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
#include <limits>

using namespace orbit::taskflow;
namespace j = llvm::json;

namespace {
ProgramSearchSpace sourceSpace() {
  ProgramSearchSpace space;
  for (const char *id : {"packing", "reuse", "compute", "transfer"}) {
    ProgramSearchDimension dimension;
    dimension.id = id;
    for (const char *choice : {"baseline", "alternative"}) {
      ProgramSearchChoice c;
      c.id = choice;
      dimension.choices.push_back(std::move(c));
    }
    space.dimensions.push_back(std::move(dimension));
  }
  return space;
}
j::Value constant(double value) {
  return j::Object{{"op", "constant"}, {"value", value}};
}
j::Value choice(int64_t dimension, double baseline, double alternative) {
  return j::Object{{"op", "choice"},
                   {"dimension", dimension},
                   {"values", j::Array{baseline, alternative}}};
}
j::Value binary(const char *op, j::Value lhs, j::Value rhs) {
  return j::Object{{"op", op},
                   {"args", j::Array{std::move(lhs), std::move(rhs)}}};
}
j::Object model(j::Value expression) {
  return j::Object{{"schema", "orbit.analytical-cost-model.v1"},
                   {"id", "synthetic-ranking-test"},
                   {"expression", std::move(expression)}};
}
} // namespace

int main() {
  unsigned checks = 0;
  auto require = [&](bool condition, const char *message) {
    ++checks;
    if (!condition)
      llvm::errs() << "FAILED: " << message << "\n";
    return condition;
  };
  const auto space = sourceSpace();
  auto rejects = [&](j::Object object,
                     const AnalyticalCostModelLimits &limits = {}) {
    auto parsed = AnalyticalCostModel::parse(object, space, limits);
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return true;
    }
    return false;
  };
  // Explicit pack + reuse * max(compute, transfer) has joint interactions:
  // reducing compute helps only after transfer ceases to dominate.
  auto parsed = AnalyticalCostModel::parse(
      model(binary("add", choice(0, 2, 1),
                   binary("mul", choice(1, 3, 1),
                          binary("max", choice(2, 8, 2), choice(3, 10, 1))))),
      space);
  if (!parsed) {
    llvm::errs() << llvm::toString(parsed.takeError()) << "\n";
    return 1;
  }
  if (!require(parsed->predict({0, 0, 0, 0}).predictedCostMs == 32. &&
                   parsed->predict({0, 0, 1, 0}).predictedCostMs == 32. &&
                   parsed->predict({0, 0, 0, 1}).predictedCostMs == 26. &&
                   parsed->predict({0, 0, 1, 1}).predictedCostMs == 8. &&
                   parsed->predict({1, 1, 1, 1}).predictedCostMs == 3.,
               "nonadditive interactions use complete source assignments"))
    return 1;
  auto metadata = parsed->describe();
  if (!require(parsed->id() == "synthetic-ranking-test" &&
                   metadata.getBoolean("ranking_only") == true &&
                   metadata.getBoolean("proves_feasibility") == false &&
                   metadata.getBoolean("measured_cost") == false,
               "prediction metadata makes no physical or measured claims"))
    return 1;
  if (!require(!parsed->predict({0, 0, 0}).predictedCostMs &&
                   !parsed->predict({0, 0, 0, 2}).predictedCostMs &&
                   !parsed->predict({0, -1, 0, 0}).predictedCostMs,
               "prediction rejects partial or out-of-domain assignments"))
    return 1;
  auto division = AnalyticalCostModel::parse(
      model(binary("div", constant(12), choice(0, 2, 0))), space);
  if (!division) {
    llvm::consumeError(division.takeError());
    return 1;
  }
  if (!require(division->predict({0, 0, 0, 0}).predictedCostMs == 6. &&
                   !division->predict({1, 0, 0, 0}).predictedCostMs,
               "choice-dependent zero division stays unknown"))
    return 1;
  auto overflow = AnalyticalCostModel::parse(
      model(binary("mul", constant(std::numeric_limits<double>::max()),
                   constant(2))),
      space);
  if (!overflow) {
    llvm::consumeError(overflow.takeError());
    return 1;
  }
  if (!require(!overflow->predict({0, 0, 0, 0}).predictedCostMs,
               "finite operands whose arithmetic overflows stay unknown"))
    return 1;
  auto serial = AnalyticalCostModel::parse(
      model(binary("add", constant(8), constant(10))), space);
  auto explicitMax = AnalyticalCostModel::parse(
      model(binary("max", constant(8), constant(10))), space);
  if (!serial || !explicitMax) {
    if (!serial)
      llvm::consumeError(serial.takeError());
    if (!explicitMax)
      llvm::consumeError(explicitMax.takeError());
    return 1;
  }
  if (!require(serial->predict({0, 0, 0, 0}).predictedCostMs == 18. &&
                   explicitMax->predict({0, 0, 0, 0}).predictedCostMs == 10.,
               "overlap arithmetic is explicit and never inferred"))
    return 1;
  if (!require(rejects(model(constant(-1))) &&
                   rejects(model(constant(
                       std::numeric_limits<double>::infinity()))) &&
                   rejects(model(constant(
                       std::numeric_limits<double>::quiet_NaN()))) &&
                   rejects(model(j::Object{{"op", "constant"},
                                           {"value", "12"}})) &&
                   rejects(model(j::Object{{"op", "choice"},
                                           {"dimension", 0},
                                           {"values", j::Array{1, -2}}})),
               "leaves require finite nonnegative numbers"))
    return 1;
  if (!require(rejects(model(choice(-1, 1, 2))) &&
                   rejects(model(choice(4, 1, 2))) &&
                   rejects(model(j::Object{{"op", "choice"},
                                           {"dimension", .5},
                                           {"values", j::Array{1, 2}}})) &&
                   rejects(model(j::Object{{"op", "choice"},
                                           {"dimension", 0},
                                           {"values", j::Array{1}}})),
               "choice indices and cardinality match the real source domain"))
    return 1;
  for (const char *op : {"add", "mul", "max", "div"})
    if (!require(rejects(model(j::Object{{"op", op}, {"args", j::Array{}}})) &&
                     rejects(model(j::Object{{"op", op},
                                             {"args", j::Array{constant(1)}}})),
                 "empty or unary arithmetic is rejected"))
      return 1;
  if (!require(rejects(model(j::Object{
                   {"op", "div"},
                   {"args", j::Array{constant(1), constant(2), constant(3)}}})) &&
                   rejects(model(binary("sub", constant(2), constant(1)))) &&
                   rejects(model(j::Object{{"op", "constant"},
                                           {"value", 2}, {"vlaue", 3}})) &&
                   rejects(model(nullptr)),
               "unsupported ops, arity, unknown fields and nonobjects fail"))
    return 1;
  auto wrongSchema = model(constant(1));
  wrongSchema["schema"] = "future-schema";
  auto emptyId = model(constant(1));
  emptyId["id"] = "";
  if (!require(rejects(std::move(wrongSchema)) && rejects(std::move(emptyId)),
               "model schema and identity are validated"))
    return 1;
  AnalyticalCostModelLimits limits;
  limits.maxNodes = 2;
  if (!require(rejects(model(binary("add", constant(1), constant(2))), limits),
               "node quota rejects a wide expression"))
    return 1;
  limits = {};
  limits.maxDepth = 2;
  if (!require(rejects(model(binary("add", constant(1),
                                    binary("mul", constant(2), constant(3)))),
                       limits),
               "depth quota rejects nested expression before recursion grows"))
    return 1;
  limits = {};
  limits.maxCells = 1;
  if (!require(rejects(model(choice(0, 1, 2)), limits) &&
                   rejects(model(binary("max", constant(1), constant(2))),
                           limits),
               "cell quota bounds both tables and operand arrays"))
    return 1;
  limits = {};
  limits.maxDimensions = 3;
  if (!require(rejects(model(constant(1)), limits),
               "domain cardinality storage is bounded even for constant model"))
    return 1;
  limits = {};
  limits.maxNodes = 0;
  if (!require(rejects(model(constant(1)), limits),
               "zero resource controls cannot disable bounded parsing"))
    return 1;
  auto emptyDomain = AnalyticalCostModel::parse(model(constant(0)), {});
  if (!emptyDomain) {
    llvm::consumeError(emptyDomain.takeError());
    return 1;
  }
  if (!require(emptyDomain->predict({}).predictedCostMs == 0.,
               "zero-dimensional source has a valid constant prediction"))
    return 1;
  llvm::outs() << checks << " analytical cost model checks passed\n";
  return 0;
}
