#include "Taskflow/ProgramSearch.h"
#include "Taskflow/detail/ProgramSearchLocalCoverage.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <tuple>
using namespace orbit::taskflow;
static int checks=0;
static void require(bool ok,const char *message) {
 ++checks; if(!ok) {std::cerr<<"FAIL "<<message<<"\n";std::exit(1);}
}
static ProgramSearchSpace coupled(const std::vector<std::string> &scopes) {
 ProgramSearchSpace s;
 for(size_t i=0;i<scopes.size();++i) {
  ProgramSearchDimension d;d.id=i==0?"scope:x":i==1?"x":"y";d.scope=scopes[i];
  for(int c=0;c<3;++c)d.choices.push_back({std::to_string(c),c});
  s.dimensions.push_back(std::move(d));
 }
 s.constraints.push_back({{0,1,2},{{0,0,0},{1,1,1},{2,2,2}}});return s;
}
static ProgramSearchEvaluation cost(const std::vector<int64_t> &) {
 ProgramSearchEvaluation e;e.feasible=true;e.costMs=1.;return e;
}
static ProgramSearchSpace contextSpace(int contexts, int coordinates) {
 ProgramSearchSpace s;
 for(int i=0;i<=coordinates;++i) {
  ProgramSearchDimension d;d.id="coordinate-"+std::to_string(i);
  d.scope=i==0?"execution":"mlp-"+std::to_string((i-1)%3);
  for(int c=0;c<(i==0?contexts:2);++c)d.choices.push_back({std::to_string(c),c});
  s.dimensions.push_back(std::move(d));
 }
 return s;
}
static void contextTests() {
 ProgramSearchOptions o;o.proposalPolicy="multiscale-neighborhood";
 o.proposalContextDimension=0;o.maxEvaluations=80;o.wallSeconds=60;o.proposalSolveSeconds=.5;
 {
  int calls=0;auto invalid=o;invalid.proposalContextDimension=2;
  auto r=searchProgramSpace(contextSpace(2,1),[&](const auto&a){++calls;return cost(a);},invalid);
  require(calls==0&&r.status==ConstraintSearchStatus::InvalidInput,"context range rejected before callback");
  invalid=o;invalid.proposalPolicy="coverage";
  r=searchProgramSpace(contextSpace(2,1),[&](const auto&a){++calls;return cost(a);},invalid);
  require(calls==0&&r.status==ConstraintSearchStatus::InvalidInput,"context requires a neighborhood policy");
 }
 {
  auto s=contextSpace(3,5);
  for(size_t i=1;i<s.dimensions.size();++i)
   s.constraints.push_back({{0,i},{{0,0},{1,0},{1,1},{2,0},{2,1}}});
  std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){
   require(seen.empty()?a==std::vector<int64_t>(6,0):true,"context zero first");
   seen.push_back(a);ProgramSearchEvaluation e;e.feasible=true;
   double price=a[0]?100.:1.;for(size_t i=1;i<a.size();++i)price+=a[i]*double(i);
   e.costMs=price;return e;
  },o);
  if(r.status==ConstraintSearchStatus::Unavailable) {
   require(seen.size()==1&&r.report.getArray("proposal_context_centers")->size()==1,"solver-off preserves baseline and measured center only");
   return;
  }
  require(r.status==ConstraintSearchStatus::Optimal&&seen.size()==65,"context preference preserves complete legal coverage");
  require(std::set<std::vector<int64_t>>(seen.begin(),seen.end()).size()==seen.size(),"no repeated context callbacks");
  require(r.bestAssignment==std::vector<int64_t>(6,0)&&r.bestEvaluation.costMs==1.,"family exploration never replaces cheaper global winner");
  auto &centers=*r.report.getArray("proposal_context_centers");
  require(centers.size()==3,"all three priced contexts retained");
  for(auto &v:centers) {
   const auto &c=*v.getAsObject();auto context=*c.getInteger("context");
   require(c.getBoolean("singleton_proved")==bool(context==0),"only compatibility-proved singleton skipped");
   auto call=*c.getInteger("center_evaluation_call");
   require(seen.at(size_t(call-1))[0]==context,"center binds an actual callback in its family");
   require(c.getNumber("cost_ms")==double(context?100:1),"family best is measured despite losing globally");
  }
  std::map<int64_t,std::vector<std::string>> modes,scopes;
  bool coverage=false;size_t proposal=1;
  for(auto &v:*r.report.getArray("solve_trace")) {
   const auto &row=*v.getAsObject();auto purpose=row.getString("purpose");
   coverage|=purpose=="choice coverage";
   if(auto actual=row.getInteger("actual_context")) {
    require(proposal<seen.size()&&seen[proposal++][0]==*actual,"actual context traces solver output, not preference");
   }
   if(!row.getBoolean("context_preference_active").value_or(false))continue;
   const auto preferred=*row.getInteger("preferred_context");
   require(preferred!=0,"proved singleton is not a local center");
   const auto call=*row.getInteger("center_evaluation_call");
   require(call<=*row.getInteger("evaluations_completed")&&seen.at(size_t(call-1))[0]==preferred,"preferred center is already measured in correct family");
   bool block=row.getString("preferred_scope").has_value();
   modes[preferred].push_back(block?"block":"coordinate");
   if(block)scopes[preferred].push_back(row.getString("preferred_scope")->str());
  }
  require(coverage&&proposal==seen.size(),"unrestricted coverage and proposal accounting retained");
  const auto &groups=*r.report.getArray("proposal_scope_groups");
  for(int64_t family:{1,2}) {
   require(modes[family].size()>=groups.size()*2,"each family receives enough independent local turns");
   for(size_t i=0;i<modes[family].size();++i)
    require(modes[family][i]==(i%2?"coordinate":"block"),"per-family mode alternation avoids round-robin phase lock");
   for(size_t i=0;i<scopes[family].size();++i)
    require(scopes[family][i]==groups[i%groups.size()].getAsString()->str(),"each family visits every scope independently");
  }
 }
 {
  auto s=contextSpace(2,2);
  // A shared scope must not disable bootstrap Hamming penalties. The first
  // unrestricted coverage candidate uniquely selects all nonzero choices, but
  // its checker cannot decide (e.g. compile/resource admission failed).
  for(auto &d:s.dimensions)d.scope="shared";
  s.constraints.push_back({{0,1,2},{{0,0,0},{1,1,1},{1,0,0},{1,1,0}}});
  std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){
   seen.push_back(a);ProgramSearchEvaluation e;e.feasible=true;
   if(a==std::vector<int64_t>{1,1,1}) {e.feasibilityKnown=false;e.costMs=0.;}
   else e.costMs=a[0]?(a[1]?1400.:1500.):840.;
   return e;
  },o);
  require(seen==std::vector<std::vector<int64_t>>{{0,0,0},{1,1,1},{1,0,0},{1,1,0}},"unknown far candidate followed by nearest legal native anchor and native improvement");
  require(r.bestAssignment==std::vector<int64_t>({0,0,0})&&r.bestEvaluation.costMs==840.,"bootstrap does not substitute native or unknown prices for global winner");
  auto &rows=*r.report.getArray("solve_trace");
  const auto &bootstrap=*rows[1].getAsObject();
  require(bootstrap.getString("center_kind")=="global-incumbent-bootstrap"&&bootstrap.getString("context_fallback_reason")=="no-measured-non-singleton-context","bootstrap explicitly identified, not claimed as family center");
  require(!bootstrap.getInteger("preferred_context")&&bootstrap.getInteger("center_evaluation_call")==1&&bootstrap.getInteger("actual_context")==1,"bootstrap binds actual CPU measurement and records different returned context");
  require(bootstrap.getBoolean("neighborhood_preference_active")==true&&bootstrap.getBoolean("context_preference_active")==false&&!bootstrap.getString("preferred_scope"),"bootstrap uses Hamming without freeing a shared scope or claiming family preference");
  const auto &family=*rows[2].getAsObject();
  require(family.getString("center_kind")=="measured-context"&&family.getInteger("preferred_context")==1&&family.getInteger("center_evaluation_call")==3&&family.getBoolean("context_preference_active")==true,"measured native anchor becomes next family center");
  require(family.getString("preferred_scope")=="scope:shared","bootstrap does not consume first family block cursor");
  auto &evaluationRows=*r.report.getArray("evaluation_trace");
  require(!evaluationRows[1].getAsObject()->getNumber("cost_ms"),"unknown initial candidate retains no price");
  const auto &centers=*r.report.getArray("proposal_context_centers");
  require(centers.size()==2&&centers[1].getAsObject()->getNumber("cost_ms")==1400.&&centers[1].getAsObject()->getInteger("center_evaluation_call")==4,"native center improves from actual fourth callback");
 }
 {
  auto s=contextSpace(2,1);
  // Activation makes family 1 singleton, but this implementation deliberately
  // uses only compatibility projections. Failure to prove it must retain it.
  s.activations.push_back({1,{{0,{0}}}});
  auto r=searchProgramSpace(s,cost,o);
  for(auto &v:*r.report.getArray("proposal_context_centers"))
   require(v.getAsObject()->getBoolean("singleton_proved")==false,"unproved singleton remains eligible; observations are not a proof");
 }
 {
  // Context zero is not inherently CPU/singleton. A higher-arity table may
  // prove another context fixed, while unconstrained context zero stays live.
  auto s=contextSpace(2,2);
  s.constraints.push_back({{0,1,2},{{0,0,0},{0,0,1},{0,1,0},{0,1,1},{1,1,1}}});
  auto r=searchProgramSpace(s,cost,o);
  for(auto &v:*r.report.getArray("proposal_context_centers")) {
   auto &c=*v.getAsObject();require(c.getBoolean("singleton_proved")==bool(*c.getInteger("context")==1),"singleton proof depends on tables, not context label");
  }
 }
 {
  auto s=contextSpace(8,1);auto ranked=o;ranked.candidatePoolSize=3;
  ranked.predict=[](const auto&){ProgramSearchPrediction p;p.predictedCostMs=0.;return p;};
  auto r=searchProgramSpace(s,[](const auto&a){
   ProgramSearchEvaluation e;e.feasible=true;e.costMs=a[0]?50.-10.*a[1]:10.;
   switch(a[0]) {
   case 1:e.feasible=false;break;
   case 2:e.feasibilityKnown=false;break;
   case 3:e.costMs.reset();break;
   case 4:e.costMs=std::numeric_limits<double>::quiet_NaN();break;
   case 5:e.costMs=std::numeric_limits<double>::infinity();break;
   case 6:e.costMs=-1.;break;
   }
   return e;
  },ranked);
  require(r.report.getBoolean("finite_domain_exhausted")==true&&r.status==ConstraintSearchStatus::Feasible,"unknown costs prevent optimality even with context exhaustion");
  auto &centers=*r.report.getArray("proposal_context_centers");
  require(centers.size()==2,"unknown/infeasible/nonfinite/negative/predicted prices never create centers");
  for(auto &v:centers) {
   auto &c=*v.getAsObject();auto context=*c.getInteger("context");
   require(context==0||context==7,"only measured priced contexts admitted");
   auto call=*c.getInteger("center_evaluation_call");
   auto &row=*(*r.report.getArray("evaluation_trace"))[size_t(call-1)].getAsObject();
   require(row.getBoolean("feasible")==true&&row.getBoolean("feasibility_known")==true&&row.getNumber("cost_ms")==c.getNumber("cost_ms"),"ranked family center references actual evaluator result");
   require(c.getNumber("cost_ms")==double(context?40:10),"family incumbent updates only from improved real price");
  }
 }
}

// Recompute the optional objective independently on tiny finite domains. These
// are synthetic evaluator prices, never workload timing or a backend model.
static void checkPricedLocalTrace(const ProgramSearchSpace &space,
                                 const ProgramSearchResult &result,
                                 const std::vector<std::vector<int64_t>> &seen,
                                 bool ranked = false) {
 const auto &evaluations=*result.report.getArray("evaluation_trace");
 std::vector<std::vector<int64_t>> plans(1);
 for(const auto &dimension:space.dimensions) {
  std::vector<std::vector<int64_t>> next;
  for(auto plan:plans)for(size_t c=0;c<dimension.choices.size();++c) {
   auto candidate=plan;candidate.push_back(int64_t(c));next.push_back(std::move(candidate));
  }
  plans=std::move(next);
 }
 bool local=false;
 for(const auto &value:*result.report.getArray("solve_trace")) {
  const auto &row=*value.getAsObject();
  if(row.getString("local_coverage_policy")!="priced-source")continue;
  local=true;
  const size_t completed=size_t(*row.getInteger("evaluations_completed"));
  const size_t centerCall=size_t(*row.getInteger("center_evaluation_call"));
  require(completed<=evaluations.size()&&centerCall>0&&centerCall<=completed,"local center is an earlier actual evaluation");
  const auto &center=seen.at(centerCall-1);
  const auto context=result.report.getInteger("proposal_context_dimension");
  std::vector<std::vector<int64_t>> counts;
  for(const auto &dimension:space.dimensions)counts.emplace_back(dimension.choices.size(),0);
  int64_t priced=0;
  for(size_t call=0;call<completed;++call) {
   const auto &evaluation=*evaluations[call].getAsObject();
   const auto price=evaluation.getNumber("cost_ms");
   if(!evaluation.getBoolean("feasible").value_or(false)||
      !evaluation.getBoolean("feasibility_known").value_or(false)||
      !price||!std::isfinite(*price)||*price<0||
      (context&&seen[call][size_t(*context)]!=center[size_t(*context)]))continue;
   ++priced;
   for(size_t i=0;i<center.size();++i)++counts[i][size_t(seen[call][i])];
  }
  require(row.getInteger("local_priced_row_count")==priced,"local coverage counts only sanitized priced actual rows in selected context");
  if(context)require(row.getInteger("local_priced_context")==center[size_t(*context)],"local coverage filters actual center context");
  // Lookahead proposals need not have been evaluated yet; their predictions
  // must still not contribute to the row count above.
  if(ranked||completed>=seen.size()||row.getString("status")=="INFEASIBLE")continue;
  require(row.getString("status")=="OPTIMAL","tiny objective fixture proves its proposal minimum");
  const auto preferred=row.getString("preferred_scope");
  auto score=[&](const std::vector<int64_t> &plan) {
   int64_t h=0,e=0,r=0;
   for(size_t i=0;i<plan.size();++i) {
    if(plan[i]==center[i])continue;
    const auto &d=space.dimensions[i];
    const auto group=d.scope.empty()?"dimension:"+d.id:"scope:"+d.scope;
    h+=!preferred||group!=preferred->str();
    e+=counts[i][size_t(plan[i])];
    r+=(int64_t(plan.size())+1)*plan[i]+int64_t(i)+1;
   }
   return std::make_tuple(h,e,r);
  };
  const auto actual=score(seen[completed]);
  for(const auto &plan:plans) {
   if(std::find(seen.begin(),seen.begin()+completed,plan)!=seen.begin()+completed)continue;
   bool legal=true;
   for(const auto &constraint:space.constraints) {
    bool admitted=false;
    for(const auto &tuple:constraint.allowedTuples) {
     bool equal=true;
     for(size_t column=0;column<tuple.size();++column)
      equal&=plan[constraint.dimensions[column]]==tuple[column];
     admitted|=equal;
    }
    legal&=admitted;
   }
   if(legal)require(actual<=score(plan),"actual local proposal minimizes changed-only H/E/R over all remaining legal plans");
  }
  const auto [h,e,r]=actual;
  require(row.getNumber("proposal_objective")==double(h* *row.getInteger("local_hamming_weight")+
           e* *row.getInteger("local_exposure_weight")+r),"integer weights encode the independently reconstructed lexicographic score");
 }
 require(local,"priced local regression exercised an actual local solve");
}
static void pricedLocalTests() {
 {
  const auto limit=detail::localCoverageMagnitudeLimit;
  auto weights=detail::pricedLocalWeights(2,3,5);
  require(weights&&weights->exposure==6&&weights->hamming==42,"exact strict H/E/R weights");
  require(42>6*6+5&&6>5,"one higher-priority unit dominates the entire lower-priority range");
  require(!detail::pricedLocalWeights(std::numeric_limits<uint64_t>::max(),std::numeric_limits<uint64_t>::max(),0),"actual dimension/row product cannot wrap Wide");
  require(!detail::pricedLocalWeights(1,1,limit-1),"Hamming weight excess rejected");
  require(!detail::pricedLocalWeights(1,0,limit),"source weight excess rejected at boundary");
  auto boundary=detail::pricedLocalWeights(1,0,limit-1);
  require(boundary&&boundary->hamming==limit,"exact Hamming coefficient boundary admitted");
  uint64_t magnitude=0;
  require(detail::pricedLocalCoefficient(true,0,0,*boundary,magnitude)==int64_t(limit)&&magnitude==limit,"exact total Boolean magnitude limit admitted");
  require(!detail::pricedLocalCoefficient(false,0,1,*weights,magnitude)&&magnitude==limit,"one extra coefficient rejected without overflow or partial update");
  magnitude=0;
  require(!detail::pricedLocalCoefficient(true,limit,limit,*weights,magnitude)&&magnitude==0,"large actual exposure/rank coefficient rejected without truncation");
 }
 ProgramSearchOptions options;options.proposalPolicy="multiscale-neighborhood";
 options.localCoveragePolicy="priced-source";options.proposalContextDimension=0;
 options.maxEvaluations=4;options.wallSeconds=30;options.proposalSolveSeconds=.5;
 {
  int calls=0;auto invalid=options;invalid.localCoveragePolicy="unknown";
  auto r=searchProgramSpace(contextSpace(2,1),[&](const auto&a){++calls;return cost(a);},invalid);
  require(calls==0&&r.status==ConstraintSearchStatus::InvalidInput,"unknown typed local coverage policy rejected before callback");
  invalid=options;invalid.proposalPolicy="coverage";invalid.proposalContextDimension.reset();
  r=searchProgramSpace(contextSpace(2,1),[&](const auto&a){++calls;return cost(a);},invalid);
  require(calls==0&&r.status==ConstraintSearchStatus::InvalidInput,"priced-source requires a neighborhood policy");
 }
 {
  auto s=contextSpace(2,1);auto bounded=options;bounded.maxTupleCells=3;int calls=0;
  auto r=searchProgramSpace(s,[&](const auto&a){++calls;return cost(a);},bounded);
  require(calls==0&&r.status==ConstraintSearchStatus::ModelLimit,"extra local counter cells bounded before baseline callback");
  bounded.maxTupleCells=4;bounded.maxEvaluations=1;
  r=searchProgramSpace(s,[&](const auto&a){++calls;return cost(a);},bounded);
  require(calls==1&&r.status!=ConstraintSearchStatus::ModelLimit,"exact local cell cap is admitted");
  ProgramSearchSpace fixed;
  for(int i=0;i<4;++i){ProgramSearchDimension d;d.id=std::to_string(i);d.choices.push_back({"only",0});fixed.dimensions.push_back(std::move(d));}
  bounded.proposalContextDimension.reset();bounded.maxTupleCells=3;calls=0;
  r=searchProgramSpace(fixed,[&](const auto&a){++calls;return cost(a);},bounded);
  require(calls==0&&r.status==ConstraintSearchStatus::ModelLimit,"singleton dimensions also consume local counter cells");
  bounded.stopRequested=[](){return true;};calls=0;
  r=searchProgramSpace(s,[&](const auto&a){++calls;return cost(a);},bounded);
  require(calls==0&&r.report.getBoolean("stop_requested")==true,"new mode respects cancellation before allocation/callback");
 }
 for(int invalid=0;invalid<6;++invalid) {
  auto s=contextSpace(2,2);s.dimensions[1].choices.push_back({"2",2});
  for(auto &d:s.dimensions)d.scope="shared";
  s.constraints.push_back({{0,1,2},{{0,0,0},{1,1,1},{1,0,0},{1,1,0},{1,2,0}}});
  auto evaluator=[&](const std::vector<int64_t> &a) {
   ProgramSearchEvaluation e;e.feasible=true;e.costMs=a[0]?1500.:840.;
   if(a==std::vector<int64_t>{1,1,1})switch(invalid) {
    case 0:e.feasibilityKnown=false;e.costMs=0.;break;
    case 1:e.costMs.reset();break;
    case 2:e.costMs=std::numeric_limits<double>::quiet_NaN();break;
    case 3:e.costMs=-1.;break;
    case 4:e.feasible=false;e.costMs=0.;break;
    case 5:e.costMs=std::numeric_limits<double>::infinity();break;
   }
   return e;
  };
  std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){seen.push_back(a);return evaluator(a);},options);
  if(r.status==ConstraintSearchStatus::Unavailable)return;
  require(seen==std::vector<std::vector<int64_t>>{{0,0,0},{1,1,1},{1,0,0},{1,1,0}},"unknown global exposure does not displace source Task1 in local native family");
  require(r.bestAssignment==std::vector<int64_t>({0,0,0})&&r.bestEvaluation.costMs==840.,"priced local ordering cannot replace cheaper CPU best");
  require((*(*r.report.getArray("choice_coverage"))[1].getAsObject()->getArray("choice_exposures"))[1].getAsInteger()==2,"global exposure still includes the invalid-price attempt");
  checkPricedLocalTrace(s,r,seen);
  if(invalid==0) {
   auto legacy=options;legacy.localCoveragePolicy="attempt";std::vector<std::vector<int64_t>> old;
   auto original=searchProgramSpace(s,[&](const auto&a){old.push_back(a);return evaluator(a);},legacy);
   require(old==std::vector<std::vector<int64_t>>{{0,0,0},{1,1,1},{1,0,0},{1,2,0}},"explicit legacy mode retains attempt-based next choice");
   require(original.report.getString("local_coverage_policy")=="attempt","legacy mode remains explicit in report");
  }
 }
 {
  // Five legal plans, 816 counter cells: cancellation can deterministically
  // land inside both V reconstruction and coefficient construction without a
  // sleep, wall-clock assumption, or large combinatorial solver model.
  auto s=contextSpace(2,2);
  for(int c=2;c<512;++c)s.dimensions[1].choices.push_back({std::to_string(c),c});
  for(int i=0;i<300;++i){ProgramSearchDimension d;d.id="fixed-"+std::to_string(i);d.choices.push_back({"only",0});s.dimensions.push_back(std::move(d));}
  s.constraints.push_back({{0,1,2},{{0,0,0},{1,1,1},{1,0,0},{1,1,0},{1,2,0}}});
  std::set<std::string> interrupted;
  for(int cutoff=1;cutoff<=24&&interrupted.size()<2;++cutoff) {
   auto stopped=options;int calls=0,polls=0;
   stopped.stopRequested=[&](){return calls==2&&++polls>=cutoff;};
   auto r=searchProgramSpace(s,[&](const auto&a){
    ++calls;ProgramSearchEvaluation e;e.feasible=true;e.costMs=a[0]?1500.:840.;
    if(a[0]==1&&a[1]==1&&a[2]==1)e.feasibilityKnown=false;
    return e;
   },stopped);
   const auto phase=r.report.getString("local_coverage_build_phase");
   if(r.report.getBoolean("stop_requested")==true&&phase&&
      (*phase=="evaluations"||*phase=="coefficients")) {
    require(calls==2,"mid-construction cancellation makes no extra evaluator call");
    require(r.hasBest&&r.report.getBoolean("finite_domain_optimality_proved")==false,"mid-construction cancellation retains measured incumbent without optimum");
    require(r.report.getNumber("model_build_ms").value_or(0)>0,"interrupted local construction is included in build time");
    interrupted.insert(phase->str());
   }
  }
  require(interrupted==std::set<std::string>({"evaluations","coefficients"}),"cancellation checkpoints cover real V scanning and coefficient construction");
 }
 {
  // Exhaust all three families and independently reconstruct every local
  // minimum. Family zero includes a real measured zero; contexts are not labels
  // for CPU/feasibility, and family A's success cannot cover family B.
  auto s=contextSpace(3,3);auto all=options;all.maxEvaluations=40;
  std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){seen.push_back(a);ProgramSearchEvaluation e;e.feasible=true;e.costMs=a[0]?100.:0.;return e;},all);
  require(r.status==ConstraintSearchStatus::Optimal&&seen.size()==24,"priced-source preserves exact complete finite domain");
  checkPricedLocalTrace(s,r,seen);
  std::set<int64_t> contexts;
  for(const auto &v:*r.report.getArray("solve_trace"))
   if(auto c=v.getAsObject()->getInteger("local_priced_context"))contexts.insert(*c);
  require(contexts==std::set<int64_t>({0,1,2}),"all measured contexts receive isolated local coverage statistics");
  auto enormous=all;enormous.maxEvaluations=enormous.maxVariables=enormous.maxConstraints=enormous.maxTupleCells=std::numeric_limits<int64_t>::max();
  auto big=searchProgramSpace(s,cost,enormous);
  require(big.status==ConstraintSearchStatus::Optimal,"weight bounds use actual dimensions/evaluations rather than enormous option maxima");
  auto ranked=all;ranked.candidatePoolSize=3;
  ranked.predict=[](const auto&){ProgramSearchPrediction p;p.predictedCostMs=0.;return p;};seen.clear();
  auto pending=searchProgramSpace(s,[&](const auto&a){seen.push_back(a);return cost(a);},ranked);
  checkPricedLocalTrace(s,pending,seen,true);
  require(pending.report.getBoolean("finite_domain_optimality_proved")==true,"pool predictions/pending plans do not alter measured optimality rules");
 }
 {
  // Soft block moves must keep genuinely coupled legal changes reachable.
  auto s=coupled({"shared","shared","shared"});auto coupledOptions=options;
  coupledOptions.proposalContextDimension.reset();coupledOptions.maxEvaluations=4;
  std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){seen.push_back(a);return cost(a);},coupledOptions);
  require(r.status==ConstraintSearchStatus::Optimal&&seen.size()==3,"priced-source retains compatibility-required multi-coordinate moves");
  checkPricedLocalTrace(s,r,seen);
 }
}

int main() {
 pricedLocalTests();
 contextTests();
 ProgramSearchOptions o;o.proposalPolicy="multiscale-neighborhood";o.maxEvaluations=8;o.wallSeconds=10;o.proposalSolveSeconds=.5;
 for(auto scopes:std::vector<std::vector<std::string>>{{"a","b","c"},{"","",""},{"","dimension:scope:x",""},{"shared","shared","shared"}}) {
  auto s=coupled(scopes);std::vector<std::vector<int64_t>> seen;
  auto r=searchProgramSpace(s,[&](const auto&a){seen.push_back(a);return cost(a);},o);
  if(r.status==ConstraintSearchStatus::Unavailable) {std::cout<<"SKIP: OR-Tools unavailable\n";return 0;}
  require(r.status==ConstraintSearchStatus::Optimal&&seen.size()==3,"coupled domain exhausted");
  require(seen[0]==std::vector<int64_t>({0,0,0}),"baseline first");
  require(seen[2][0]!=0&&seen[2][0]==seen[2][1]&&seen[2][1]==seen[2][2],"block proposal itself changes every required scope");
  auto &solves=*r.report.getArray("solve_trace");
  require(solves[1].getAsObject()->getString("purpose")=="incumbent-scope-block with coverage tie-break","second solve really is block");
  auto &groups=*r.report.getArray("proposal_scope_groups");
  require(groups.size()==(scopes[0]=="shared"?1:3),"scope grouping handles empty/collision names");
 }
 {
  auto s=coupled({"a","b","c"});ProgramSearchDimension fixed;fixed.id="fixed";fixed.scope="fixed";fixed.choices.push_back({"only",0});s.dimensions.insert(s.dimensions.begin(),std::move(fixed));
  for(auto &d:s.constraints[0].dimensions)++d;
  auto r=searchProgramSpace(s,cost,o);require(r.status==ConstraintSearchStatus::Optimal,"fixed-only scope preserves coupled legality");
 }
 {
  auto s=coupled({"a","b","c"});auto bounded=o;bounded.maxEvaluations=1;int calls=0;
  auto r=searchProgramSpace(s,[&](const auto&a){++calls;return cost(a);},bounded);
  require(calls==1&&r.hasBest&&r.status==ConstraintSearchStatus::Feasible,"callback cap one");
  require(r.report.getBoolean("finite_domain_exhausted")==false&&r.report.getBoolean("finite_domain_optimality_proved")==false,"cap does not prove exhaustion");
  require(r.report.getBoolean("budget_exhausted")==true&&r.report.getBoolean("evaluation_quota_exhausted")==true&&r.report.getBoolean("wall_budget_exhausted")==false,"evaluation cap with unchecked assignments is a budget stop");
  auto cancelled=o;cancelled.stopRequested=[](){return true;};calls=0;
  r=searchProgramSpace(s,[&](const auto&a){++calls;return cost(a);},cancelled);
  require(calls==0&&r.status==ConstraintSearchStatus::Unknown&&r.report.getBoolean("stop_requested")==true,"prebaseline cancellation");
  bool stop=false;cancelled.stopRequested=[&](){return stop;};
  r=searchProgramSpace(s,[&](const auto&a){stop=++calls==2;return cost(a);},cancelled);
  require(calls==2&&r.hasBest&&r.status==ConstraintSearchStatus::Feasible&&r.report.getBoolean("finite_domain_optimality_proved")==false,"postcallback cancellation keeps incumbent without optimality");
 }
 for(int kind=0;kind<3;++kind) {
  auto s=coupled({"a","b","c"});int calls=0;
  auto r=searchProgramSpace(s,[&](const auto&a){++calls;auto e=cost(a);if(a[0]==1){if(kind==0)e.feasibilityKnown=false;else if(kind==1)e.costMs.reset();else e.costMs=std::numeric_limits<double>::infinity();}return e;},o);
  require(calls==3&&r.hasBest&&r.status==ConstraintSearchStatus::Feasible,"unknown feasibility/cost prevents exact optimum");
  require(r.report.getBoolean("finite_domain_exhausted")==true&&r.report.getBoolean("finite_domain_optimality_proved")==false,"exhaustion separate from finite optimum");
 }
 {
  ProgramSearchSpace empty;auto r=searchProgramSpace(empty,cost,o);
  require(r.status==ConstraintSearchStatus::Optimal&&r.hasBest,"zero-dimensional multiscale has no modulo-zero");
  auto exactCap=o;exactCap.maxEvaluations=1;
  r=searchProgramSpace(empty,cost,exactCap);
  require(r.status==ConstraintSearchStatus::Optimal&&r.report.getBoolean("evaluation_quota_exhausted")==false&&r.report.getBoolean("budget_exhausted")==false,"exact finite exhaustion at evaluation cap is not a quota stop");
  exactCap.maxEvaluations=3;
  r=searchProgramSpace(coupled({"a","b","c"}),cost,exactCap);
  require(r.status==ConstraintSearchStatus::Optimal&&r.report.getBoolean("evaluation_quota_exhausted")==false&&r.report.getBoolean("budget_exhausted")==false,"solver-proved nonempty domain exhaustion at exact cap stays optimal");
  auto enormous=o;enormous.maxEvaluations=std::numeric_limits<int64_t>::max();enormous.maxVariables=enormous.maxConstraints=enormous.maxTupleCells=std::numeric_limits<int64_t>::max();
  r=searchProgramSpace(coupled({"a","b","c"}),cost,enormous);
  require(r.status==ConstraintSearchStatus::Optimal,"large option bounds do not overflow small objective");
  auto tiny=o;tiny.proposalSolveSeconds=1e-9;
  r=searchProgramSpace(coupled({"a","b","c"}),cost,tiny);
  require(r.hasBest&&r.report.getBoolean("finite_domain_optimality_proved")==false,"tiny solve cap retains baseline without optimum");
  bool fallback=false;for(auto &v:*r.report.getArray("solve_trace"))fallback|=v.getAsObject()->getString("purpose")=="proposal timeout satisfiability fallback";
  require(fallback,"tiny objective solve attempts bounded SAT fallback");
 }
 std::cout<<"independent multiscale/context review "<<checks<<" checks PASS\n";
}
