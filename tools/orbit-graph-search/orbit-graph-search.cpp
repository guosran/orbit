// Unified search clients. Source mode performs real Taskflow rewrites and
// regenerates data domains. Finite mode lets a target expose local task/data
// implementation choices, checked together by the same production optimizer.
#include "Taskflow/SourceDataSearch.h"
#include "Taskflow/AnalyticalCostModel.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <map>
#include <memory>
#include <limits>
using namespace orbit::taskflow;
namespace j=llvm::json;
static volatile std::sig_atomic_t cancelled=0;
static void interrupt(int) {cancelled=1;}
static std::string digest(llvm::StringRef bytes) {return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)),true);}
static bool read(const std::string &path,j::Value &out,std::string &error) {
  auto b=llvm::MemoryBuffer::getFile(path);if(!b){error="cannot read "+path;return false;}
  auto v=j::parse((*b)->getBuffer());if(!v){error=llvm::toString(v.takeError());return false;}out=std::move(*v);return true;
}
static bool textFile(const std::string &path,llvm::StringRef text,std::string &error){
  std::error_code ec;llvm::raw_fd_ostream s(path,ec);if(ec){error=ec.message();return false;}s<<text;return true;
}
static bool write(const std::string &path,const j::Value &v,std::string &error){return textFile(path,llvm::formatv("{0:2}\n",v).str(),error);}
static std::string string(const j::Object &o,llvm::StringRef key){return o.getString(key).value_or("").str();}
static std::string moduleText(mlir::ModuleOp m){std::string s;llvm::raw_string_ostream stream(s);m.print(stream,mlir::OpPrintingFlags().printGenericOpForm());return s;}
static bool parseSpace(const j::Object &o,ProgramSearchSpace &space,std::string &error){
  auto fail=[&]{error="malformed finite local choice domain";return false;};
  auto *dimensions=o.getArray("dimensions");if(!dimensions)return fail();
  for(const auto &v:*dimensions){auto *d=v.getAsObject();if(!d||!d->getArray("choices")||string(*d,"id").empty())return fail();
    ProgramSearchDimension dim;dim.id=string(*d,"id");dim.scope=string(*d,"scope");dim.status="provider-local-choices";
    dim.reason="unpriced local decisions; performance prices require complete provider evaluation";
    for(const auto &c:*d->getArray("choices")){auto *x=c.getAsObject();if(!x||string(*x,"id").empty()||!x->get("binding"))return fail();dim.choices.push_back({string(*x,"id"),*x->get("binding")});}
    space.dimensions.push_back(std::move(dim));
  }
  if(auto *constraints=o.getArray("constraints"))for(const auto &v:*constraints){auto *c=v.getAsObject();if(!c||!c->getArray("dimensions")||!c->getArray("allowed_tuples"))return fail();
    ProgramSearchConstraint constraint;
    for(const auto &d:*c->getArray("dimensions")){auto n=d.getAsInteger();if(!n||*n<0)return fail();constraint.dimensions.push_back(*n);}
    for(const auto &t:*c->getArray("allowed_tuples")){auto *a=t.getAsArray();if(!a)return fail();std::vector<int64_t> row;for(const auto &v:*a){auto n=v.getAsInteger();if(!n)return fail();row.push_back(*n);}constraint.allowedTuples.push_back(std::move(row));}
    space.constraints.push_back(std::move(constraint));
  }
  if(o.get("activation_constraints")&&!o.getArray("activation_constraints"))return fail();
  if(auto *activations=o.getArray("activation_constraints"))for(const auto &v:*activations){
    auto *a=v.getAsObject();if(!a||!a->getArray("any_of"))return fail();
    auto target=a->getInteger("dimension");if(!target||*target<0)return fail();
    ProgramSearchActivation activation;activation.dimension=*target;
    for(const auto &value:*a->getArray("any_of")){
      auto *t=value.getAsObject();if(!t||!t->getArray("choices"))return fail();
      auto dimension=t->getInteger("dimension");if(!dimension||*dimension<0)return fail();
      ProgramSearchActivationTerm term;term.dimension=*dimension;
      for(const auto &choice:*t->getArray("choices")){auto c=choice.getAsInteger();if(!c)return fail();term.choices.push_back(*c);}
      activation.anyOf.push_back(std::move(term));
    }
    space.activations.push_back(std::move(activation));
  }
  return true;
}
static j::Array bindings(const ProgramSearchSpace &s,const std::vector<int64_t> &assignment){
  j::Array rows;for(size_t i=0;i<assignment.size();++i){const auto &d=s.dimensions[i];const auto &c=d.choices[assignment[i]];
    rows.push_back(j::Object{{"dimension",d.id},{"choice",c.id},{"index",assignment[i]},{"binding",c.binding}});}return rows;
}
struct Provider {
  std::vector<std::string> command;std::string output,identity;int64_t serial=0;unsigned timeout=180;
  std::map<std::string,std::string> files;
  bool stable(std::string &error,int64_t &bytes,int64_t &checks)const{for(auto &f:files){auto b=llvm::MemoryBuffer::getFile(f.first);if(b){bytes+=(*b)->getBufferSize();++checks;}if(!b||digest((*b)->getBuffer())!=f.second){error="bound provider dependency changed: "+f.first;return false;}}return true;}
  bool call(llvm::StringRef mode,j::Value request,j::Value &response,std::string &error){
    if(cancelled && mode=="evaluate"){error="stop-requested";return false;}
    // Account for full dependency hashing and protocol work independently of
    // the provider's own model/compile/execute timers. Large model weights made
    // this a substantial search cost; never hide it inside solver time or skip
    // the before/after checks to obtain a lower reported search duration.
    using Clock=std::chrono::steady_clock;
    const auto started=Clock::now();auto phaseStarted=started;
    std::string phase="setup";j::Object phases;
    int64_t dependencyBytes=0,dependencyChecks=0;bool validated=false;
    auto nextPhase=[&](llvm::StringRef next){
      const auto now=Clock::now();const auto seconds=std::chrono::duration<double>(now-phaseStarted).count();
      phases[phase]=phases.getNumber(phase).value_or(0.0)+seconds;
      phase=next.str();phaseStarted=now;
    };
    std::string folder=output+"/provider-"+std::to_string(serial++);std::filesystem::create_directory(folder);
    auto saveProfile=llvm::make_scope_exit([&]{
      nextPhase("finished");
      j::Value profile=j::Object{{"schema","orbit.provider-protocol-profile.v1"},
        {"seconds",std::chrono::duration<double>(phaseStarted-started).count()},
        {"phases_seconds",std::move(phases)},{"dependency_bytes_hashed",dependencyBytes},
        {"dependency_file_checks",dependencyChecks},{"response_validated",validated},
        {"worker_timeout_seconds",static_cast<int64_t>(timeout)},
        {"worker_termination",timeout?"hard-process-timeout":"provider-cooperative"},
        {"error",error},{"boundary","callback protocol including worker and before/after full dependency hashes; excludes this receipt serialization"}};
      std::string profileError;
      if(!write(folder+"/protocol-profile.json",profile,profileError))
        llvm::errs()<<"cannot save provider protocol profile: "<<profileError<<"\n";
    });
    nextPhase("dependencies_before");if(!stable(error,dependencyBytes,dependencyChecks))return false;
    nextPhase("request_preparation");
    auto *o=request.getAsObject();if(!o){error="internal provider request";return false;}
    (*o)["provider_identity"]=identity;auto input=folder+"/request.json",result=folder+"/response.json";
    for(auto key:{"source","normalized"})if(auto path=o->getString(key)){
      auto expected=o->getString(std::string(key)+"_sha256");auto bytes=llvm::MemoryBuffer::getFile(*path);
      if(!expected||!bytes||digest((*bytes)->getBuffer())!=*expected){error="source artifact binding mismatch";return false;}
    }
    if(!write(input,request,error))return false;
    auto inputBytes=llvm::MemoryBuffer::getFile(input);if(!inputBytes)return false;
    const auto requestDigest=digest((*inputBytes)->getBuffer());
    auto strings=command;strings.push_back(mode.str());strings.push_back(input);strings.push_back(result);
    std::vector<llvm::StringRef> args;for(auto &s:strings)args.push_back(s);
    auto program=llvm::sys::findProgramByName(command.front());if(!program){error="missing provider executable";return false;}
    std::string log=folder+"/stdout.log";std::optional<llvm::StringRef> redirects[]={std::nullopt,log,std::nullopt};
    nextPhase("worker_process");
    int rc=llvm::sys::ExecuteAndWait(*program,args,std::nullopt,redirects,timeout,0,&error);
    nextPhase("dependencies_after");if(!stable(error,dependencyBytes,dependencyChecks))return false;
    nextPhase("response_validation");
    if(rc){error="provider failed/timeout (unknown feasibility): "+std::to_string(rc)+" "+error;return false;}
    if(!read(result,response,error))return false;
    auto *reply=response.getAsObject();
    if(!reply||reply->getString("request_sha256")!=requestDigest){error="provider response is not bound to exact source/domain/assignment request";return false;}
    auto afterRequest=llvm::MemoryBuffer::getFile(input);
    if(!afterRequest||digest((*afterRequest)->getBuffer())!=requestDigest){error="provider modified its bound request";return false;}
    for(auto key:{"source","normalized"})if(auto path=o->getString(key)){
      auto bytes=llvm::MemoryBuffer::getFile(*path);
      if(!bytes||digest((*bytes)->getBuffer())!=*o->getString(std::string(key)+"_sha256")){error="provider changed source artifact";return false;}
    }
    validated=true;return true;
  }
  ProgramSearchEvaluation evaluate(j::Value request){
    ProgramSearchEvaluation ev;ev.feasibilityKnown=false;j::Value result=nullptr;
    if(!call("evaluate",std::move(request),result,ev.message))return ev;
    auto *o=result.getAsObject();if(!o){ev.message="provider result is not an object";return ev;}
    ev.feasibilityKnown=o->getBoolean("feasibility_known").value_or(false);ev.feasible=o->getBoolean("feasible").value_or(false);
    ev.costMs=o->getNumber("cost_ms");ev.message=string(*o,"message");ev.result=std::move(result);return ev;
  }
};
int main(int argc,char **argv){
  if(argc!=2){llvm::errs()<<"usage: orbit-graph-search CONFIG.json\n";return 2;}
  std::signal(SIGINT,interrupt);std::signal(SIGTERM,interrupt);
  std::string error;j::Value cfg=nullptr;if(!read(argv[1],cfg,error)){llvm::errs()<<error;return 2;}auto *config=cfg.getAsObject();if(!config)return 2;
  Provider provider;provider.output=string(*config,"output");auto *command=config->getArray("provider_command");
  if(provider.output.empty()||std::filesystem::exists(provider.output)||!command||command->empty()){llvm::errs()<<"new output and provider_command required\n";return 2;}
  std::string provenance=llvm::formatv("{0}",cfg).str();
  for(auto &v:*command){auto s=v.getAsString();if(!s||s->empty())return 2;provider.command.push_back(s->str());
    if(std::filesystem::is_regular_file(s->str())){auto b=llvm::MemoryBuffer::getFile(*s);if(!b)return 2;auto h=digest((*b)->getBuffer());provider.files[s->str()]=h;provenance+=s->str()+":"+h;}}
  // Config may name further backend source/calibration dependencies explicitly.
  if(auto *files=config->getArray("dependencies"))for(auto &v:*files){auto p=v.getAsString();if(!p)return 2;auto b=llvm::MemoryBuffer::getFile(*p);if(!b)return 2;auto h=digest((*b)->getBuffer());provider.files[p->str()]=h;provenance+=p->str()+":"+h;}
  provider.identity=digest(provenance);
  ProgramSearchOptions options;options.maxEvaluations=config->getInteger("max_evaluations").value_or(256);options.wallSeconds=config->getNumber("wall_seconds").value_or(600);options.stopRequested=[] {return bool(cancelled);};
  options.proposalPolicy=config->getString("proposal_policy").value_or("coverage").str();
  if(auto *value=config->get("local_coverage_policy")){
    auto policy=value->getAsString();
    if(!policy||(*policy!="attempt"&&*policy!="priced-source")||
       string(*config,"mode")!="finite-task-data"||
       (*policy=="priced-source"&&options.proposalPolicy=="coverage")){
      llvm::errs()<<"local_coverage_policy requires attempt or priced-source in finite-task-data; priced-source requires a neighborhood policy\n";return 2;
    }
    options.localCoveragePolicy=policy->str();
  }
  options.globalCoveragePeriod=config->getInteger("global_coverage_period").value_or(3);
  options.proposalSolveSeconds=config->getNumber("proposal_solve_seconds").value_or(1.0);
  if(config->get("proposal_context_dimension")){
    // Unlike getInteger(), getAsUINT64 does not accept a JSON floating value
    // merely because it happens to represent an integer (e.g. 0.0).
    auto coordinate=config->get("proposal_context_dimension")->getAsUINT64();
    if(!coordinate||*coordinate>uint64_t(std::numeric_limits<int64_t>::max())||
       *coordinate>uint64_t(std::numeric_limits<size_t>::max())||
       string(*config,"mode")!="finite-task-data"||options.proposalPolicy=="coverage"){
      llvm::errs()<<"proposal_context_dimension requires a nonnegative integer and finite-task-data neighborhood policy\n";return 2;
    }
    options.proposalContextDimension=static_cast<size_t>(*coordinate);
  }
  // Predictions order legal candidates only. The entire model is part of the
  // exact configuration/provider identity, separate from callback prices.
  if((config->get("candidate_pool_size")&&!config->getInteger("candidate_pool_size"))||
     (config->get("prediction_exploration_period")&&!config->getInteger("prediction_exploration_period"))||
     (config->get("prediction_model")&&!config->getObject("prediction_model"))){
    llvm::errs()<<"malformed prediction options\n";return 2;
  }
  auto poolSize=config->getInteger("candidate_pool_size").value_or(config->get("prediction_model")?8:1);
  auto explorationPeriod=config->getInteger("prediction_exploration_period").value_or(5);
  if(poolSize<1||poolSize>64||explorationPeriod<2||explorationPeriod>1024||
     (poolSize>1&&!config->getObject("prediction_model"))){
    llvm::errs()<<"prediction pool requires a model and bounded pool/exploration sizes\n";return 2;
  }
  options.candidatePoolSize=poolSize;
  options.predictionExplorationPeriod=explorationPeriod;
  if(string(*config,"mode")!="finite-task-data"&&
     (config->get("prediction_model")||config->get("candidate_pool_size")||config->get("prediction_exploration_period"))){
    llvm::errs()<<"CLI prediction models currently require finite-task-data; source domains need per-rewrite model binding\n";return 2;
  }
  auto callbackSeconds=config->getInteger("callback_timeout_seconds").value_or(180);
  // Native providers may own an in-flight device operation. An explicitly zero
  // timeout leaves cancellation/draining with that owner rather than killing it
  // and releasing its lease while hardware may still be active. The default
  // remains bounded; total search wall is checked between synchronous callbacks.
  if(options.maxEvaluations<1||!std::isfinite(options.wallSeconds)||options.wallSeconds<=0||callbackSeconds<0||callbackSeconds>3600||
     (options.proposalPolicy!="coverage"&&options.proposalPolicy!="adaptive-neighborhood"&&options.proposalPolicy!="multiscale-neighborhood")||options.globalCoveragePeriod<2||options.globalCoveragePeriod>1024||
     !std::isfinite(options.proposalSolveSeconds)||options.proposalSolveSeconds<=0)return 2;
  provider.timeout=callbackSeconds;std::filesystem::create_directories(provider.output);
  if(!write(provider.output+"/config.json",cfg,error))return 2;
  const auto start=std::chrono::steady_clock::now();auto mode=string(*config,"mode");
  if(mode=="finite-task-data"){
    ProgramSearchSpace space;auto *domain=config->getObject("space");if(!domain||!parseSpace(*domain,space,error)){llvm::errs()<<error;return 2;}
    if(options.proposalContextDimension&&*options.proposalContextDimension>=space.dimensions.size()){
      llvm::errs()<<"proposal_context_dimension outside finite domain\n";return 2;
    }
    auto sourceIdentity=string(*config,"source_identity");if(sourceIdentity.empty())return 2;
    std::shared_ptr<AnalyticalCostModel> predictionModel;
    std::string predictionFingerprint;
    double predictionModelBuildMs=0;
    if(auto *spec=config->getObject("prediction_model")){
      const auto modelStart=std::chrono::steady_clock::now();
      auto parsed=AnalyticalCostModel::parse(*spec,space);
      if(!parsed){llvm::errs()<<llvm::toString(parsed.takeError())<<"\n";return 2;}
      predictionModel=std::make_shared<AnalyticalCostModel>(std::move(*parsed));
      predictionFingerprint=digest(llvm::formatv("{0}",*config->get("prediction_model")).str());
      options.predict=[predictionModel](const std::vector<int64_t>&assignment){
        auto estimate=predictionModel->predict(assignment);
        ProgramSearchPrediction prediction;
        prediction.predictedCostMs=estimate.predictedCostMs;
        prediction.model=predictionModel->id();prediction.message=estimate.message;
        return prediction;
      };
      predictionModelBuildMs=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-modelStart).count();
    }
    auto result=searchProgramSpace(space,[&](const auto &assignment){return provider.evaluate(j::Object{
      {"schema","orbit.graph-plan-evaluation.v1"},{"source_identity",sourceIdentity},{"choices",bindings(space,assignment)}});},options);
    if(predictionModel){
      result.report["prediction_model"]=predictionModel->describe();
      result.report["prediction_model_sha256"]=predictionFingerprint;
      result.report["prediction_model_build_ms"]=predictionModelBuildMs;
      result.report["prediction_model_build_boundary"]="CLI setup, included in outer wall_seconds; not duplicated in inner search total_ms";
    }
    write(provider.output+"/search.json",j::Object{{"mode",mode},{"provider_identity",provider.identity},{"report",std::move(result.report)},
      {"has_best",result.hasBest},{"best_choices",result.hasBest?j::Value(bindings(space,result.bestAssignment)):j::Value(nullptr)},
      {"best_result",std::move(result.bestEvaluation.result)},
      {"wall_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}},error);
    return result.hasBest?0:1;
  }
  if(mode!="source-data"){llvm::errs()<<"mode must be source-data or finite-task-data\n";return 2;}
  mlir::DialectRegistry registry;registry.insert<mlir::taskflow::TaskflowDialect,mlir::affine::AffineDialect,mlir::arith::ArithDialect,mlir::func::FuncDialect,mlir::math::MathDialect,mlir::memref::MemRefDialect,mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry);auto source=mlir::parseSourceFile<mlir::ModuleOp>(string(*config,"source"),&context);if(!source)return 2;
  auto function=string(*config,"function");if(function.empty())return 2;
  SourceDataSearchOptions joint;joint.maxEvaluations=options.maxEvaluations;joint.wallSeconds=options.wallSeconds;joint.stopRequested=options.stopRequested;
  joint.data.proposalPolicy=options.proposalPolicy;joint.data.globalCoveragePeriod=options.globalCoveragePeriod;
  joint.data.proposalSolveSeconds=options.proposalSolveSeconds;
  auto positive=[&](llvm::StringRef key,int64_t fallback){return config->getInteger(key).value_or(fallback);};
  auto rounds=positive("rounds",2),beam=positive("beam_width",8),expansions=positive("max_expansions",128),perGraph=positive("data_evaluations_per_graph",16),rows=positive("resource_rows",4),cols=positive("resource_cols",4);
  if(rounds<1||beam<1||expansions<1||perGraph<1||rows<1||cols<1)return 2;
  joint.source.maxRounds=rounds;joint.source.beamWidth=beam;joint.source.maxCandidateExpansions=expansions;joint.source.actions.shapeDomain={rows,cols};joint.data.maxEvaluations=perGraph;
  SourceDataSearchBackend backend;backend.base.identity="external-source-data-v1:"+provider.identity;backend.base.capabilityIdentity=provider.identity;
  backend.base.capability=[](mlir::ModuleOp,llvm::ArrayRef<NeighborhoodShape>,std::string &){return true;};
  std::map<std::string,j::Object> requests;
  backend.buildDataSpace=[&](mlir::ModuleOp original,mlir::ModuleOp normalized,llvm::ArrayRef<NeighborhoodShape> shapes,const TaskflowSourceNormalizationWitness &w,SourceDataSearchDomain &domain,std::string &why){
    auto folder=provider.output+"/source-"+w.sourceFingerprint;std::filesystem::create_directories(folder);
    if(!textFile(folder+"/source.mlir",moduleText(original),why)||!textFile(folder+"/normalized.mlir",moduleText(normalized),why))return mlir::failure();
    j::Array geometry;for(auto &s:shapes){j::Array dims;for(auto n:s.dimensions())dims.push_back(n);geometry.push_back(j::Object{{"task",s.task},{"dimensions",std::move(dims)}});}
    j::Object request{{"schema","orbit.source-data-domain-request.v1"},{"source",folder+"/source.mlir"},{"normalized",folder+"/normalized.mlir"},
      {"source_fingerprint",w.sourceFingerprint},{"normalized_fingerprint",w.normalizedFingerprint},
      {"source_sha256",digest(moduleText(original))},{"normalized_sha256",digest(moduleText(normalized))},{"shapes",std::move(geometry)}};
    j::Value response=nullptr;if(!provider.call("domain",j::Object(request),response,why))return mlir::failure();auto *o=response.getAsObject();
    if(!o||!o->getObject("space")){why="provider must return a bound data space";return mlir::failure();}
    domain.identity=string(*o,"identity");domain.sourceFingerprint=string(*o,"source_fingerprint");domain.normalizedFingerprint=string(*o,"normalized_fingerprint");
    if(!parseSpace(*o->getObject("space"),domain.space,why))return mlir::failure();
    requests[w.sourceFingerprint+":"+w.normalizedFingerprint]=std::move(request);return mlir::success();
  };
  backend.evaluatePlan=[&](mlir::ModuleOp,mlir::ModuleOp,llvm::ArrayRef<NeighborhoodShape>,const TaskflowSourceNormalizationWitness &w,const SourceDataSearchDomain &domain,const std::vector<int64_t> &assignment){
    auto request=requests.at(w.sourceFingerprint+":"+w.normalizedFingerprint);request["domain_identity"]=domain.identity;request["choices"]=bindings(domain.space,assignment);return provider.evaluate(std::move(request));
  };
  SourceDataSearchResult result;if(mlir::failed(searchTaskflowSourceData(*source,function,{},backend,joint,result,error))){llvm::errs()<<error;return 1;}
  bool replay=false;
  if(result.source.bestSource){
    replay=mlir::succeeded(verifySourceDataSearchReplay(*source,function,{},backend,joint,result,error));
    textFile(provider.output+"/best.source.mlir",moduleText(*result.source.bestSource),error);
    textFile(provider.output+"/best.normalized.mlir",moduleText(*result.source.bestNormalized),error);
    write(provider.output+"/replay.json",j::Object{{"task",serializeSourceSearchReplay(function,backend.base.identity,backend.base.capabilityIdentity,result.source.bestActions,result.source.bestShapes)},
      {"source_fingerprint",digest(moduleText(*source))},{"core_replay",result.report.get("replay")?*result.report.get("replay"):j::Value(nullptr)},
      {"data_domain_identity",result.bestDataDomainIdentity},{"data_domain_fingerprint",result.bestDataDomainFingerprint},{"data_bindings",j::Array(result.bestDataBindings)}},error);
  }
  write(provider.output+"/search.json",j::Object{{"mode",mode},{"provider_identity",provider.identity},{"report",std::move(result.report)},
    {"has_best",bool(result.source.bestSource)},{"data_bindings",std::move(result.bestDataBindings)},
    {"best_result",std::move(result.bestBackendResult)},{"replay_verified",replay},{"replay_error",error}},error);
  return result.source.bestSource&&replay?0:1;
}
