# Next complete Qwen Task/data search under the explicit revised policy

This document began as an integration plan; the implementation and launched 24-attempt campaign are recorded below. The initial planning figures are historical, not the active budget. The fresh common-native qualification passed all three original prompts, the independently fixed `mountain_pollinator_survey` prompt, and the last timed-forward gate under `kv-atol-1-v1`. It used every original layer and all 252 Transformer Linear modules on the NPU. Its three-call median was 1475.263 ms, versus a fresh CPU median of 861.120 ms. This establishes an admitted native starting point, not acceleration or an optimized winner.

The exact executed implementation is commit `743b967e`; its raw root is `/dev/shm/orbit-qwen-fast-native-relaxed-qualification-v1`. The policy remains `experimental/qwen-full-joint-search/policies/relaxed-kv-v1.json`. It explicitly records user authorization, adjustment after earlier candidate results, and freezing before this new campaign. Do not modify it during search.

## Existing path and the remaining integration work

`prepare_roles_search.py` already describes an original CPU zero plus a global all-native execution choice and seven independent role Task/data pairs. `evaluate_roles.py` lowers a complete assignment into actual per-role native kernels, and the production CLI invokes the full callback through `searchProgramSpace`. These are the right existing integration points.

They cannot currently be run by merely substituting the policy JSON: their delegated `evaluate_direct.py` still loads exactly three old prompts, uses the old policy/config convention, lacks the newly reviewed multi-owner drain wrapper, and does not retain the new per-timed-call policy identity and counter contract. Frozen historical providers must remain unchanged.

The smallest new implementation is two isolated files:

- `prepare_native_policy_search.py`: retain the existing 15-dimensional CPU-zero/all-native role grammar; bind the exact policy, held-out IDs, provider code, original checkpoint/source dependencies, common-native freeze, resource/storage policies and objective before the first callback. Use the existing production CLI and `ProgramSearch` rather than a separate solver.
- `evaluate_native_policy_search.py`: validate the exact request bytes and all choice bindings; lower the entire selected role assignment; reuse the passed `qualify_fast_native_policy.py` execution contract and helpers in a new provider implementation supporting original-CPU or all-252-native execution. Add real selected-plan compile preflight, memory admission, complete source coverage, four complete prompt gates and the final timed-forward gate. Preserve original errors and the device lease through `close_control_adapter`.

The provider must echo the SHA256 of its exact request file. Its full-plan lowering receipt must bind the original request, all seven actual candidate dictionaries, source identity, policy SHA, original CPU source capture, compiled artifacts and the resulting complete-model measurement. A feasible priced native result must prove 252 physical launches and 252 BF16 single-product calls per complete forward, with tiny qualification counts separated. No CPU Linear role fallback, software IEEE or ordered scalar-MAC backend is admitted in this campaign.

## Finite domain and original zero

The first actual callback is the original unmodified CPU graph: no Orbit hooks or native layout preparation. All inactive native coordinates are canonical zero. The first native anchor is the existing source/resource-derived, compiled-but-unpriced full-shape legalization, evaluated freshly; neither the 1475 ms qualification price nor any old winner enters the optimizer.

Use 15 dimensions: `execution` (CPU/all-native), then `role.task` and `role.data` for q/k/v/o/gate/up/down. Each role configuration is reused across its 36 original layer instances; this is not a claim of independent per-layer optimality. CPU-zero compatibility tables are already sufficient at this small arity: execution=CPU requires every other index zero; execution=native activates all role choices. This avoids millions of aliases for the same CPU execution.

Use `mixed_domain.proposals`, which enumerates source/resource candidates and preserves the raw one-core 8x16x8 minimum and core-count strata, rather than taking the first small prefix from `candidate_space` directly. Keep 16 native Task choices per role including the unpriced legal anchor, deduplicated by the five actual Task parameters. Actual fields are `l1_m`, `l1_n`, `l2_k`, `replica_m`, and `replica_n`; data choices are the source column-major weight view and a real row-major materialization. Necessary local memory bounds and geometric ordering hints are not compile-feasibility proofs or prices. The complete selected plan must compile before checkpoint/model loading or any device use. A compiler failure remains unknown and consumes evaluation budget.

Task parameters actually change native core/FIFO/DMA code generation. Data layout changes actual weight preparation and the compiled consumer walk. This is genuine coupled native Task/data lowering, but its data scope is weight storage/layout plus the kernel's existing internal reuse. Cross-call device weight retention, arbitrary blocked layouts, arbitrary intermediate residency, graph fusion/fission and attention offload are excluded until actual implementations exist. The source is the complete captured original model and its declared Linear substitution contract; this campaign does not claim unrestricted MLIR graph equivalence.

## Budget and measurement contract

Proposed first campaign: 96 full-plan callback attempts, soft wall 10800 s, production `multiscale-neighborhood`, `global_coverage_period=3`, and `proposal_solve_seconds=1.0`. Keep prediction ranking disabled for this first revised-policy search so numerical-contract and ranking changes are not conflated. Use the already frozen activation-v4 CLI (`b124571138a6aeb9224f233b05ef51c1e8e926e79c1bde0311ba9bcd89ac1ed3`), whose multiscale preference has no hard neighborhood cutoff. The CPU incumbent may bias local proposals; retain global coverage and inspect the actual solve/evaluation trace rather than assuming native exploration is impossible or complete.

Use warmup=1, calls=3, reuse=8. The objective is the measured complete-forward median plus actual once-per-weight CPU layout preparation divided by eight. Compilation, hashes, model loading and qualification are recorded search costs, not inferred inference latency. Every timed forward includes actual NPU uploads/downloads/waits, original CPU attention/RoPE/cache/residual operations and the original CPU lm_head. No per-layer multiplication or additive kernel price is used.

Every priced result passes all four complete prompt gates and the final timed 73-output gate under the same immutable policy. A candidate may stop after its first fully executed failing prompt, but then it has no price and explicitly records remaining prompts/timing as not-run. The final winner should receive a fresh full four-prompt validation and repeated whole-model timings. The held-out prompt was not used to choose the threshold; once it is checked for every candidate it is a campaign admission input, not an untouched final statistical test set.

The outer provider timeout remains zero/cooperative. The wall budget is checked between callbacks; an active device owner is always drained. Compiler subprocesses have their existing bounded compile timeout; a slow selected-plan compilation can overrun the soft campaign wall and must be reported. No hard process timeout may kill a live NPU owner. Both unknown and known numerical failures consume the 96-attempt quota; none imply a global optimum.

## Resource and evidence limits

The admitted native point has about 0.865–0.869 s device wait and 0.295–0.298 s right upload per timed complete forward. Therefore Task geometry and actual data movement are both meaningful targets, but no speedup is predicted. A larger tile is only a candidate until the complete backend compiles and the full graph is measured.

Use the conservative pre-model memory guard for every complete assignment. A fully row-major host copy can add about 5.55 GB on top of the original 6.17 GB checkpoint, so some assignments may be resource-unknown on this machine; do not suppress the guard or claim the copies are free. Bind the guard's reserve and observation scope.

The last check had only about 4.1 GiB free in tmpfs and 475 MiB on the root filesystem. A 96-point campaign must use fresh output writes followed by exact-byte CAS/hardlink deduplication, retain every provider path and output SHA, and stop safely before storage exhaustion. Preserve old diagnostic roots. New compilation outputs belong to the new campaign cache; verified immutable old compilation artifacts may be reused by content, but no old measurement or price may be reused. Do not copy the checkpoint or 195 MB CLI binary again unnecessarily. Recheck available RAM/tmpfs space before launch.

The current fast backend has no runtime payload-byte counters. Keep source-derived unpadded operand/result byte counts explicitly separate from runtime counters and physical traffic. Keep solver time, outer dependency/protocol time, model load/reference, selected compile, qualification, numerical failures, full candidate execution and final validation as distinct receipts; nested device counters must not be added again to stage wall.

A typical admitted callback is expected to be on the order of the observed tens-of-seconds qualification plus outer protocol hashing; new compiles can be much longer. The 96-point proposal therefore needs a multi-hour soft bound and an agent-owned wait. This is an estimate for planning, not an execution or performance result.

## 实施更新：用户要求继续优化

用户已授权继续。当前实现新的隔离 prepare/provider，将已通过的四输入政策接入生产 ProgramSearch；不改旧冻结后端或旧实验。首先从 CPU 零点和未计价的原生合法化配置重新执行，再联合选择七个角色的真实 Task/data 参数。先检查16/24次评价的准入率与成本，再决定是否继续原上限96次，避免大量重复编译拒绝消耗完整模型预算；这不是预设会取得加速。

本轮不引入新的内核文件租约或长驻哈希服务；保留完整依赖核对成本并分项报告，避免为减少协议耗时扩大运行时复杂度。编译/NPU任务交由子代理持有，主代理负责独立结果审计、profile和文档，设备重任务串行。

资源快照：总RAM约23GiB、available约11GiB，swap已基本用满；tmpfs可用约4.1GiB，根分区约431MiB。继续使用精确输出CAS和准入检查，不能假设所有权重额外拷贝可免费驻留。


### 首轮已启动：24个完整配置评价

实际运行根为 `/dev/shm/orbit-qwen-native-policy-joint-search-v2`，冻结 source `0738da71fb04dfc234149dbce0a997d5ddcf0c5bb4de414c0ba57df05a64466b`。v1仅准备未执行；v2经独立审查后启动。15维、每角色16个Task（含未计价合法化点、原始最小点与不同核数）和2种布局，warmup1/calls3/reuse8；每次求解1秒软限时，callback不强杀。正式设备与编译由一个代理串行持有。

首个实际callback为原CPU零点，四输入及计时后检查通过，完整prefill中位840.954289ms。worker wall22.058s，其中开始/结束来源核对4.514/4.521s、CPU参考3.610s、候选捕获4.340s、正式调用阶段2.586s；外层CLI协议哈希另计。此时尚无原生候选价格，不能宣布优化收益。

针对CPU一直领先时可能隐藏的原生进展，独立审计新增显式执行分组的最佳值曲线：它仅描述已取得的真实合格价格，不修改全局winner或向优化器注入价格。profile另支持显式绑定同campaign、同政策的原CPU零点计时，不在原生候选中伪造CPU样本。

## Production integration checkpoint

The isolated implementation is `experimental/qwen-full-joint-search/prepare_native_policy_search.py`, `evaluate_native_policy_search.py`, `evaluate_native_policy_model.py` and `native_search_protocol.py`; its contract is in `README-native-policy-search.md`. The actual v4 ProgramSearch integration test evaluates five legal whole plans with a nonadditive callback; Task-only and layout-only changes are worse while the joint change wins. The policy and multi-owner drain tests also pass. An independent reviewer checked source/request/plan binding, all252 lowering, four-prompt gates, post-timed output and cancellation/drain.

The running first checkpoint is `/dev/shm/orbit-qwen-native-policy-joint-search-v2`, source identity `0738da71fb04dfc234149dbce0a997d5ddcf0c5bb4de414c0ba57df05a64466b`, configuration SHA256 `1cc68e7bcf412d9186aca18cc1836ff8c6563647f9171c2510c655c6d93b1baa`, provider configuration SHA256 `e3aa279941d28ec466ae0a19b3d86dd2779f9a4322e1ac3c2f9d062e88eccc58`. It uses the frozen v4 binary `b124571138a6aeb9224f233b05ef51c1e8e926e79c1bde0311ba9bcd89ac1ed3`, 24 attempts, 10800s soft wall, 15 dimensions, exactly16 Task choices including the unpriced legalization anchor and raw one-core minimum per role, and two real weight layouts. The source/resource prefix is finite; it is not an exhaustive native-domain result. `v1` was prepared but never executed and was superseded before launch.

Early actual receipts: raw CPU `provider-0` passed four complete prompts and post-timing gates, median840.954289ms. Its worker elapsed22.058058s included source admission4.513586s and final source verification4.520552s; outer CLI source hashing is additional and separately recorded. `provider-1`, all coordinates one, was unknown under the real pre-model RAM guard for all-row-major weight copies and received no price. `provider-2`, all252-native source legalization, passed the same full gates with fresh objective1516.861749ms and worker34.740101s. These are search samples, not a stable speedup result. CPU currently remains faster. Qualification prices were not consumed.

Full SHA verification remains active, including checkpoint shards and the frozen optimizer. No hash daemon, kernel lease or output/price cache was introduced. Successful compiler artifacts are verified and reused; fresh generated outputs use exact-byte CAS. Search is still running; there is no final24-point conclusion yet.

### 中途发现与下一轮算法修改（当前冻结实验不变）

12/24个callback完成时，1个CPU和7个native均通过完整四输入及计时后检查；4个全局提议均选择七角色row-major而触发真实RAM准入，未取得价格。最快native是provider9（只改变v的Task），目标1464.7838705ms，CPU仍全局领先。这些是中途样本，不能替代最终重复测量。

两个独立问题正在修正。第一，旧候选排序将K循环数放在完整输出循环之前：gate/up同为4×8核、n32，m8/k256与m32/k128分别需要1376与688次每核MAC调用，逻辑B tap载荷172与43MiB；两者无padding。这是源码访问模式推导，不能称为已测DDR字节或耗时。新增独立`qwen_traffic_order.py`按B载荷、完整调用数、padding三种排序交替选择，保留全部核数层级、anchor和raw minimum；7项stdlib测试通过。它尚未接入当前运行，编译合法性和性能仍需实际检验。

第二，CPU全局最优导致现有局部提议围绕CPU零点，难以积累多个NPU角色的改进。计划为ProgramSearch增加可选context维度，以各context内已完整验证的最佳实测方案作局部中心；全局winner和全局探索保持，未知结果不能更新中心。各context独立轮转scope和局部模式，避免轮换锁相。此项是算法实现中的新功能，尚未取得设备收益。当前24点用原冻结二进制跑完，之后再构建新路径二进制、建立新source/config和新CPU零点。

静态权重XRT BO复用也已独立实现并通过fake-XRT测试，但尚未上板；它复用设备可访问的权重buffer，不表示所有权重常驻AIE片上SRAM。必须单独验证多权重绑定、命中/上传计数、预算与取消drain，再比较完整模型效果。

## Completed 24-attempt checkpoint

The frozen v2 production search completed with exit0 in1514.329161s (25.239min). `search/search.json` SHA256 is `c34a0fe14ce1a9be140da15f6844a3fbcfbf72ef73461e3e5878c8e57590e441`. There were16 admitted complete plans (raw CPU plus15 all252-native plans),8 resource-unknown plans, zero observed compiler failures and zero numerical rejections. Every admitted plan passed all four complete prompts and the final timed73-output gate. The15 native plans together recorded30240 actual model native launches, excluding qualification. All24 complete receipts report drained owners, each native lifecycle reports zero remaining contexts, and the NPU lock was reacquired nonblocking after CLI exit. No96-attempt extension was launched.

The global winner remains raw CPU840.954289ms. The fastest admitted native point is `provider-15`, objective1339.641874125ms and complete-model median1338.520761ms. Its gate projection uses `(l1_m,l1_n,l2_k,replica_m,replica_n)=(16,32,256,4,8)`, source column-major layout, across all36 layers. All other roles retain the source legalization parameters. This is a search sample, not an independent stable benchmark or an acceleration over CPU. Compared with the fresh native anchor1516.861749ms, the sample objective is11.7% lower; independent event analysis attributes about125ms of the total177ms difference to gate execution, while about52ms lies in other-role/host variation. Fresh isolated CPU/anchor/native-best repeat measurements remain required before any performance claim.

The trace exposes a concrete bounded-coverage limitation: all8 global proposals selected row-major data for all7 roles and were rejected by the actual pre-model RAM guard. None reached multi-role model execution. The14 non-anchor native points changed one role at a time and did exercise every role's Task or compound Task/layout alternatives. Their full indices and distances from CPU zero, native anchor and the previous best native point are retained in [checkpoint-summary.json](orbit-qwen-native-policy-search-20261202/checkpoint-summary.json). A native-family proposal center and source-derived complete iteration/traffic ordering are justified follow-on experiments; they must retain the global CPU winner and full-model oracle and must not treat geometric hints as measured prices.

Worker stage totals were: source admission109.168s, final source verification75.217s, selected-shape compilation107.864s, tiny qualification102.924s, model loading26.711s, fresh CPU references57.076s, complete candidate captures194.800s, formal measurements86.423s and warmups28.570s. These worker stages are nested within callback time1514.170397s, not additional to total wall. CP-SAT solve time was0.129817s and model-build time0.008684s. Each CLI callback additionally verified all dependency bytes before and after the worker; provider0 alone records17,077,915,944 bytes hashed across the two passes and about28.6s for those two protocol phases. The source-verification cost was retained honestly instead of adding a new hash-guard protocol.

The solver reports `FEASIBLE`, finite-domain optimality false, and reason `Evaluation quota reached; unexamined compatible assignments remain`. Its separate `budget_exhausted` boolean is false despite24/24 evaluations; this report inconsistency is recorded without changing the frozen run. Resource handoff left about3.45GiB free tmpfs and399MiB free root storage. Root owns subsequent independent full-array audit/profile and the next resource schedule. The execution implementation is preserved in commit `99d683c5`.

## 新一轮 context-v2 已启动

正式根为`/dev/shm/orbit-qwen-native-policy-context-v2`，source `c7c965299716c78db70c5d8b3401a5ad899f6d5c80be093a5bc1c829d32cf896`，config SHA `6a6a556891ddd1f335f6afc21c81d3f43d528e4f324a45394871d581fc7066e0`。使用独立新binary `cd25084308a84e97c2bb21624788408e3cfb416e8913573a5e3249dd3f921552`，24次/calls3/warmup1/reuse8，同一数值政策。context-v1仅prepare，没有执行。

变化包括：Task按源码逻辑访问量/完整循环/padding三种排序选择；role按源2*M*N*K降序；每个已实测context有独立局部中心；尚无非singleton合格中心时使用全局中心的软Hamming邻域，先建立可执行NPU起点；host row-major拷贝最低字节总量限制3GiB，128种layout组合保留64种，padding/BO等仍由完整动态RAMguard判断。无旧价格注入；33个旧成功compiler项目在逐文件验证后hardlink复用，不复用失败结论或执行输出。新增wrapper给每次compiler失败保存独立request/log字节，避免共享cache重试覆盖旧证据。

运行前增量构建与验证已完成（ProgramSearch59、独立context357、CLI30项检查）。本轮28个未绑定可重建object共152,729,512字节迁移到tmpfs，原路径symlink与SHA保留，释放根盘空间；不是删除实验数据，且未将全部历史空间波动归因构建。新源与四输入政策冻结后开始运行。

早期真实结果：provider0原CPU零点782.151971ms，完整四prompt/post通过；provider1联合配置的down Task1触发AIE DMA描述符编译拒绝，未知无价格，独立失败日志核验通过；provider2随后经bootstrap取得fresh原生anchor1513.69579025ms，完整检查通过。CPU与上轮840.95ms存在波动，因此新旧搜索样本不能直接当冻结加速比。此时搜索仍在运行，尚无本轮最终最优结论。

### 11/24 观察与独立验证准备

中途为6个通过（含CPU与anchor）、5个unknown（实际编译或RAM）。已执行的down row-major、gate Task4+row-major、up row-major、up Task4+row-major均通过四输入及计时后门槛，但没有超过fresh native anchor。gate/up源排序Task1尚未取得独立完整价格；它们只在失败的联合assignment中出现。根代理静态核对`ProgramSearch.cpp`：所有attempt在callback前增加每维exposures，本地和全局提议都以此作coverage代价；候选列表顺序也没有显式rank代价。因此“源排序靠前”不保证“先取得完整实测”。这是后续提议策略的可检验改进方向，不修改正在运行的冻结实验，也不把未知失败当成已知低性能。

独立七调用CPU/anchor/best复测入口已提交`2c282490`。其身份明确为frozen-selected-plan-retest、使用已选映射但无旧价格，不声称重新从零搜索；完整四输入/post门槛、前后hash、RAMguard和owner drain与原worker一致。第二轮若不胜第一轮，使用第一轮best及其原声明域准备复测，不能把域外旧winner偷偷加入新域。

完整模型权重BO复用控制已提交`c9399891`，静态审查修复提交`dbcfd51b`，12项stdlib/fake测试通过。控制为同一完整七role计划的两个独立进程，分别零额外BO预算和显式常驻预算，各自重新生成CPU参考、四输入与最后一次计时输出；最终比较两臂全部输出原始字节。尚未执行完整模型，microcontrol收益不能替代本项结果。


### context-v2：24 点完成与交回

本轮于冻结配置下完成全部24次，optimizer正常退出，实际wall **1890.853818497s（31.514min）**，9点完整通过（原CPU+8个全252-native方案），15点unknown（3次真实compiler拒绝、12次动态RAM准入不足）；没有把unknown赋成价格。全部24个complete记录`device_owners_drained=true`，结束后非阻塞重新取得并释放`/tmp/npu.lock`。累计完整模型native调用16,128次，资格调用另列。设备与重CPU窗口已交回，不自动扩展96。

全局best仍为fresh原CPU **782.151971ms**。本轮最佳native为provider12：down `(m32,n64,k64,4×8,row-major)` 与v `(m32,n16,k256,4×8,column-major)` 联合改变，其余角色保留未计价的源合法化anchor。四prompt全73输出及计时后全73输出通过，完整模型median **1290.635286ms**，实际权重layout准备 **677.191917ms**，reuse8目标 **1375.284275625ms**。这是已实测的两角色联合方案；后续k角色扩展也完整通过但目标更差。相对上一轮gate-only native best目标1339.641874125ms，本轮目标未改善；不能以本轮较低裸median忽略真实layout准备成本，也不能跨轮样本声称稳定收益。冻结复测winner应使用上一轮声明域及其真实完整plan，不注入新域。

后半程存在外部资源变化：prepare时MemAvailable11.80GB，provider16观测7.48GB；本轮tmpfs只增加约0.55GB，同期新增VSCode/浏览器进程占用数GB。此为观察到的相关变化，未证明唯一因果；没有终止用户应用、放宽reserve或把资源未知说成硬件不合法。provider15–23全部未进入模型，故这些预算点只证明尝试过。完整unknown范围与逐点准入错误保存在小summary中。

实际覆盖进一步验证了proposal限制：gate/up Task1只随失败全局组合尝试，未取得独立完整价格；所有attempt都先增加exposures，unknown会消耗choice coverage；排序靠前的index没有显式rank目标。这一实现原因由根代理核对`ProgramSearch.cpp:476/790`，需要后续独立可选priced-coverage/rank改进与测试，不能在冻结运行中改变或补写成功覆盖。原生family center确实在CPU仍为全局winner时保留provider12的两角色中心，故context功能可用，但未解决这一覆盖与资源限制。

阶段证据：实际callback合计1889.392s；CP-SAT solve1.193s、model build0.168s。worker源码准入255.983s、最后绑定检查112.006s、所选shape compile110.928s、tiny资格59.451s、fresh CPU reference46.883s、完整candidate capture114.262s、warmup12.808s、正式3call39.014s。它们是worker实际记录的阶段，不把差额虚构成设备或求解耗时；CLI协议与子进程启动等仍占其余wall。失败快照每role计时为累计nested时间，不能再作为互斥阶段相加。

最终紧凑证据：[context checkpoint summary](orbit-qwen-native-policy-context-search-20261202/checkpoint-summary.json)，绑定search SHA `de430a7412cdf04863c67bfeb9e0f8f359a9302764c4034c4d5d0ccb8008c947`。报告为FEASIBLE、evaluation quota reached、budget exhausted，明确未证明有限域最优。下一步先资源整理、独立CPU/anchor/最佳native七调用完整复测，再完整权重BO复用两臂验证；不因CPU仍最快而丢弃合格native计划。
