// Access-derived layout proposals + production branch-and-check. Costs come
// only from an external full-plan evaluator; locality never prices a plan.
#include "Taskflow/AccessPatternLayout.h"
#include "Taskflow/ProgramDataLayoutSearch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/FormatVariadic.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <string>
using namespace orbit::taskflow;
namespace j = llvm::json;
static j::Value read(const std::string &path) {
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf) { llvm::errs()<<"cannot read "<<path<<'\n'; std::exit(2); }
  auto value = j::parse((*buf)->getBuffer());
  if (!value) { llvm::errs()<<llvm::toString(value.takeError())<<'\n'; std::exit(2); }
  return std::move(*value);
}
static void write(const std::string &path, const j::Value &value) {
  std::error_code ec; llvm::raw_fd_ostream stream(path,ec);
  if (ec) { llvm::errs()<<ec.message()<<'\n'; std::exit(2); }
  stream<<llvm::formatv("{0:2}",value)<<'\n';
}
static bool integers(const j::Array *array, std::vector<uint64_t> &out, bool positive=false) {
  if (!array) return false;
  for (const auto &v : *array) { auto n=v.getAsInteger(); if (!n || *n < (positive?1:0)) return false; out.push_back(*n); }
  return !out.empty();
}
template<typename T> static j::Array nums(const std::vector<T> &values) {
  j::Array a; for (auto n:values) a.push_back(int64_t(n)); return a;
}
static std::string str(const j::Object &o, llvm::StringRef key) { return o.getString(key).value_or("").str(); }
int main(int argc, char **argv) {
  if (argc!=2) { llvm::errs()<<"usage: orbit-layout-search CONFIG.json\n"; return 2; }
  auto configV=read(argv[1]); auto *config=configV.getAsObject();
  if (!config) return 2;
  auto descV=read(str(*config,"description")); auto *desc=descV.getAsObject();
  if (!desc || !desc->getArray("weights") || str(*desc,"source_identity").empty()) return 2;
  const auto source=str(*desc,"source_identity"), output=str(*config,"output");
  if (output.empty() || std::filesystem::exists(output)) { llvm::errs()<<"output must be a new directory\n"; return 2; }
  auto limit=config->getInteger("max_choices_per_weight").value_or(3);
  const bool proposeOnly=config->getBoolean("propose_only").value_or(false);
  auto *versions=config->getObject("input_versions"); auto *command=config->getArray("evaluator_command");
  if (limit<1 || limit>256 || !versions || (!proposeOnly && (!command || command->empty()))) return 2;
  const auto horizon=config->getInteger("invocations").value_or(64);
  const auto capacity=config->getInteger("extra_capacity_bytes").value_or(512LL*1024*1024);
  const auto budget=config->getInteger("max_evaluations").value_or(9);
  const auto wall=config->getNumber("wall_seconds").value_or(900);
  if (horizon<=0 || capacity<0 || budget<=0 || !std::isfinite(wall) || wall<=0) return 2;
  for (auto key:{"max_choices_per_weight","invocations","extra_capacity_bytes","max_evaluations"})
    if (config->get(key) && !config->getInteger(key)) return 2;
  if (config->get("wall_seconds") && !config->getNumber("wall_seconds")) return 2;
  std::vector<std::string> commandStrings;
  if (command) for (auto &v:*command) { auto s=v.getAsString(); if (!s || s->empty()) return 2; commandStrings.push_back(s->str()); }
  auto executable=llvm::sys::findProgramByName(commandStrings.empty()?"true":commandStrings[0]);
  if (!proposeOnly && !executable) { llvm::errs()<<"evaluator executable missing\n"; return 2; }
  std::filesystem::create_directories(output);
  std::vector<DataLayoutChoiceGroup> groups;
  std::vector<std::vector<j::Object>> bindings;
  j::Array domains;
  const auto start=std::chrono::steady_clock::now();
  bool fullProposalDomain=true;
  for (auto &weightV:*desc->getArray("weights")) {
    const auto *w=weightV.getAsObject(); if (!w || !w->getInteger("argument_index") || *w->getInteger("argument_index")<0) return 2;
    auto role=str(*w,"role"); auto version=versions->getString(role);
    std::vector<uint64_t> shape; std::vector<AccessPatternWalk> walks;
    if (!version || version->empty() || !integers(w->getArray("shape"),shape,true)) return 2;
    auto *walkArray=w->getArray("walks"); if (!walkArray) return 2;
    for (auto &v:*walkArray) {
      auto *o=v.getAsObject(); AccessPatternWalk walk;
      if (!o || !o->getInteger("index") || *o->getInteger("index")<0 || !o->getInteger("offset") || *o->getInteger("offset")<0 ||
          !integers(o->getArray("sizes"),walk.sizes,true) || !integers(o->getArray("strides"),walk.strides)) return 2;
      walk.offset=*o->getInteger("offset"); walks.push_back(std::move(walk));
    }
    AccessPatternLayoutResult generated; std::string error;
    if (!generateAccessPatternLayouts(shape,walks,{},generated,error)) { llvm::errs()<<role<<": "<<error<<'\n'; return 2; }
    DataLayoutChoiceGroup group; group.id=role; group.sourceVersionKey=source+":"+version->str(); group.immutableSource=true;
    std::vector<j::Object> choices; j::Array candidates;
    size_t count=std::min(size_t(limit),generated.candidates.size());
    fullProposalDomain &= generated.complete && count==generated.candidates.size();
    for (size_t i=0;i<count;++i) {
      const auto &c=generated.candidates[i];
      DataLayoutChoice choice; choice.id="access-layout-"+std::to_string(i); choice.layout=c.layout;
      choice.consumerSupported=true;
      choice.consumerContractId="static-affine-dma-rewrite-and-full-plan-check:"+source;
      uint64_t bytes=2; for (auto n:shape) { if(n>UINT64_MAX/bytes) return 2; bytes*=n; }
      choice.persistentBytes=c.layout.isRowMajor()?0:bytes;
      group.choices.push_back(choice);
      j::Array factors, mapped;
      for (const auto &f:generated.dimensionFactors) factors.push_back(nums(f));
      uint64_t runs=0;
      for (size_t n=0;n<c.walks.size();++n) {
        auto *old=(*walkArray)[n].getAsObject(); const auto &nw=c.walks[n]; runs+=nw.contiguousRuns;
        mapped.push_back(j::Object{{"index",*old->getInteger("index")},{"offset",int64_t(nw.offset)},
            {"sizes",nums(walks[n].sizes)},{"strides",nums(nw.strides)},
            {"symbolically_proved",nw.symbolicallyProved},{"contiguous_runs",int64_t(nw.contiguousRuns)},
            {"longest_contiguous_run",int64_t(nw.longestContiguousRun)}});
      }
      j::Object binding{{"argument_index",*w->getInteger("argument_index")},{"role",role},
        {"layout",j::Object{{"kind","split-permutation"},{"axis_factors",std::move(factors)}, {"axis_order",nums(c.axisOrder)}}},
        {"walks",std::move(mapped)}};
      candidates.push_back(j::Object{{"id",choice.id},{"hint_contiguous_runs",int64_t(runs)},{"binding",j::Value(j::Object(binding))}});
      choices.push_back(std::move(binding));
    }
    j::Array diagnostics; for (auto &s:generated.diagnostics) diagnostics.push_back(s);
    domains.push_back(j::Object{{"role",role},{"permutations_examined",int64_t(generated.permutationsExamined)},
      {"proved_candidates",int64_t(generated.candidates.size())},{"generator_complete",generated.complete},
      {"selected_choices",int64_t(count)},{"unknown_proof",int64_t(generated.unknownProof)},
      {"diagnostics",std::move(diagnostics)},{"candidates",std::move(candidates)}});
    groups.push_back(std::move(group)); bindings.push_back(std::move(choices));
  }
  write(output+"/domain.json",j::Object{{"source_identity",source},{"groups",std::move(domains)},
    {"all_generated_candidates_searched",fullProposalDomain},
    {"selection","baseline plus lowest complete-stream contiguous-run counts; locality only proposes, whole-plan callback prices"}});
  if (proposeOnly) return 0;
  DataLayoutSearchOptions layoutOptions; ProgramSearchOptions options;
  layoutOptions.invocations=horizon;
  layoutOptions.capacityBytes=capacity;
  options.maxEvaluations=budget;
  options.wallSeconds=wall;
  layoutOptions.maxEvaluations=options.maxEvaluations; layoutOptions.wallSeconds=options.wallSeconds;
  j::Array evaluations; int64_t serial=0;
  auto result=searchProgramDataLayouts(groups,[&](const DataLayoutAssignment &assignment) {
    ProgramSearchEvaluation evaluation; evaluation.feasibilityKnown=false;
    const auto id="plan-"+std::to_string(serial++); auto directory=output+"/"+id;
    std::filesystem::create_directory(directory); j::Array weights;
    for (size_t g=0;g<groups.size();++g) weights.push_back(j::Value(j::Object(bindings[g][assignment.choiceIndices[g]])));
    const auto candidatePath=directory+"/candidate.json", resultPath=directory+"/evaluation.json";
    write(candidatePath,j::Object{{"id",id},{"source_identity",source},{"weights",std::move(weights)},
      {"input_versions",j::Value(j::Object(*versions))},{"source_version_keys",j::Array(assignment.sourceVersionKeys)},
      {"invocations",int64_t(layoutOptions.invocations)}});
    auto strings=commandStrings; strings.push_back(candidatePath); strings.push_back(resultPath);
    std::vector<llvm::StringRef> args; for (auto &s:strings) args.push_back(s);
    llvm::outs()<<"evaluating "<<id<<" choices="; for(auto c:assignment.choiceIndices) llvm::outs()<<c<<' '; llvm::outs()<<'\n'; llvm::outs().flush();
    const auto t=std::chrono::steady_clock::now();
    // No shell. The worker owns its bounded compilation and device waits.
    std::string executionError;
    int rc=llvm::sys::ExecuteAndWait(*executable,args,std::nullopt,{},0,0,&executionError);
    if (rc==0 && std::filesystem::exists(resultPath)) {
      auto ev=read(resultPath); auto *o=ev.getAsObject();
      if (o) { evaluation.feasibilityKnown=o->getBoolean("feasibility_known").value_or(false);
        evaluation.feasible=o->getBoolean("feasible").value_or(false); evaluation.costMs=o->getNumber("cost_ms");
        evaluation.message=str(*o,"message"); evaluation.result=std::move(ev); }
    } else evaluation.message="evaluator unavailable/failed: "+std::to_string(rc)+" "+executionError;
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    evaluations.push_back(j::Object{{"id",id},{"choice_indices",nums(assignment.choiceIndices)},
      {"candidate",candidatePath},{"evaluation",resultPath},{"worker_seconds",elapsed},
      {"feasibility_known",evaluation.feasibilityKnown},{"feasible",evaluation.feasible},
      {"cost_ms",evaluation.costMs?j::Value(*evaluation.costMs):j::Value(nullptr)},{"message",evaluation.message}});
    write(output+"/progress.json",j::Object{{"evaluations",j::Value(j::Array(evaluations))}});
    return evaluation;
  },layoutOptions,options);
  write(output+"/search.json",j::Object{{"schema","orbit.executable-layout-search.v1"},
    {"source_identity",source},{"validation_error",result.validationError},{"report",std::move(result.search.report)},
    {"has_best",result.search.hasBest},{"best_assignment",nums(result.search.bestAssignment)},
    {"best_evaluation",std::move(result.search.bestEvaluation.result)},{"evaluations",std::move(evaluations)},
    {"all_generated_candidates_searched",fullProposalDomain},
    {"total_wall_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}});
  return result.search.hasBest?0:1;
}
