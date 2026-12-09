#include "Taskflow/OutputCoordinateProof.h"
#include "Taskflow/SourceIterationDomain.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace mlir::taskflow;

static OutputCoordinateProof first(TaskflowTaskOp, int64_t axis,
                                   unsigned output) {
  OutputCoordinateProof result;
  result.proven = axis == 3 && output == 2;
  result.reason = "first";
  return result;
}
static OutputCoordinateProof second(TaskflowTaskOp, int64_t, unsigned) {
  OutputCoordinateProof result;
  result.proven = true;
  result.reason = "second";
  return result;
}

int main() {
  bool ok = true;
  unsigned checks = 0;
  auto require = [&](bool condition, const char *label) {
    if (condition)
      ++checks;
    else {
      ok = false;
      llvm::errs() << "proof-services: " << label << '\n';
    }
  };
  DialectRegistry registry;
  registry.insert<TaskflowDialect, affine::AffineDialect, arith::ArithDialect,
                  func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext left(registry), right(registry);
  left.loadAllAvailableDialects();
  right.loadAllAvailableDialects();
  auto makeTask = [](MLIRContext &context) {
    OperationState state(UnknownLoc::get(&context),
                         TaskflowTaskOp::getOperationName());
    return cast<TaskflowTaskOp>(Operation::create(state));
  };
  auto leftTask = makeTask(left), rightTask = makeTask(right);
  auto cleanup = llvm::make_scope_exit([&] {
    leftTask->destroy();
    rightTask->destroy();
  });
  require(!analyzeOutputCoordinates(leftTask, 3, 2).proven,
          "unregistered context fails closed");
  require(registerOutputCoordinateProofProvider(left, "npu", first) ==
              ProofProviderRegistration::Registered,
          "first target registers");
  require(registerOutputCoordinateProofProvider(left, "npu", first) ==
              ProofProviderRegistration::AlreadyRegistered,
          "identical duplicate is idempotent");
  require(registerOutputCoordinateProofProvider(left, "npu", second) ==
              ProofProviderRegistration::Conflict,
          "different duplicate cannot replace proof");
  require(registerOutputCoordinateProofProvider(left, "", first) ==
                  ProofProviderRegistration::Invalid &&
              registerOutputCoordinateProofProvider(left, "null", nullptr) ==
                  ProofProviderRegistration::Invalid,
          "empty target and null callback rejected");
  require(analyzeOutputCoordinates(leftTask, 3, 2).reason == "first" &&
              analyzeOutputCoordinates(leftTask, 3, 2).proven &&
              !analyzeOutputCoordinates(leftTask, 4, 2).proven,
          "sole provider receives original axis and output");
  require(!analyzeOutputCoordinates(rightTask, 3, 2).proven,
          "context registration does not leak");
  require(registerOutputCoordinateProofProvider(right, "npu", second) ==
                  ProofProviderRegistration::Registered &&
              analyzeOutputCoordinates(rightTask, "npu", 3, 2).reason ==
                  "second" &&
              analyzeOutputCoordinates(leftTask, "npu", 3, 2).reason == "first",
          "same target can use independent context services");
  require(registerOutputCoordinateProofProvider(left, "neura", second) ==
                  ProofProviderRegistration::Registered &&
              !analyzeOutputCoordinates(leftTask, 3, 2).proven,
          "ambiguous implicit target fails closed");
  require(analyzeOutputCoordinates(leftTask, "npu", 3, 2).reason == "first" &&
              analyzeOutputCoordinates(leftTask, "neura", 3, 2).reason ==
                  "second" &&
              !analyzeOutputCoordinates(leftTask, "missing", 3, 2).proven,
          "explicit target selection and unknown target");

  // Source-domain certification must be recomputed from current source values;
  // neither an old witness nor the function-bound hint freezes the source IR.
  const char *source = R"mlir(module {
    func.func @source(%bound: index) attributes {amoeba.static_bound.arg.0 = 6 : i64} {
      taskflow.task @loop value_inputs(%bound : index) : (index) -> () {
      ^bb0(%n: index):
        affine.for %i = 0 to %n {
        }
        taskflow.yield
      }
      return
    }
  })mlir";
  auto module = parseSourceString<ModuleOp>(source, &right);
  require(bool(module), "source-domain fixture parses without Neura");
  if (module) {
    TaskflowTaskOp task;
    affine::AffineForOp loop;
    module->walk([&](TaskflowTaskOp value) { task = value; });
    module->walk([&](affine::AffineForOp value) { loop = value; });
    auto initial = certifySourceIterationDomain(task, {loop});
    require(initial.complete && initial.sourceMultiplicity == 6,
            "source function bound resolves through task input");
    Builder builder(&right);
    task->setAttr(kSourceIterationDomainAttr,
                  makeSourceIterationDomainAttr(builder, initial));
    std::string error;
    require(succeeded(parseSourceIterationDomain(task, error)),
            "consistent source certificate parses");
    auto function = task->getParentOfType<func::FuncOp>();
    function->setAttr("amoeba.static_bound.arg.0",
                      builder.getI64IntegerAttr(9));
    auto changed = certifySourceIterationDomain(task, {loop});
    require(changed.complete && changed.sourceMultiplicity == 9 &&
                sourceIterationDomainCanonicalWitness(changed) !=
                    sourceIterationDomainCanonicalWitness(initial),
            "changed source bound requires a new certificate");
    auto forged = initial;
    forged.axes.front().extent = 5;
    task->setAttr(kSourceIterationDomainAttr,
                  makeSourceIterationDomainAttr(builder, forged));
    require(failed(parseSourceIterationDomain(task, error)),
            "self-consistent text cannot conceal invalid extent");
    function->setAttr("amoeba.static_bound.arg.0",
                      builder.getI64IntegerAttr(-1));
    require(!certifySourceIterationDomain(task, {loop}).complete,
            "invalid changed source bound fails certification");
  }

  // Exercise legacy compatibility last, after checking truly empty contexts.
  require(registerOutputCoordinateProofProvider(first) ==
                  ProofProviderRegistration::Registered &&
              registerOutputCoordinateProofProvider(second) ==
                  ProofProviderRegistration::Conflict,
          "legacy compatibility never overwrites first provider");
  MLIRContext fallback(registry);
  fallback.loadAllAvailableDialects();
  auto fallbackTask = makeTask(fallback);
  require(analyzeOutputCoordinates(fallbackTask, 3, 2).reason == "first" &&
              !analyzeOutputCoordinates(fallbackTask, "missing", 3, 2).proven &&
              !analyzeOutputCoordinates(leftTask, 3, 2).proven,
          "legacy fallback cannot satisfy unknown or ambiguous target");
  fallbackTask->destroy();
  llvm::outs() << "proof services: " << checks << " checks\n";
  return ok ? 0 : 1;
}
