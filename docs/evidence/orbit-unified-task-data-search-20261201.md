# Orbit Task/data 综合图优化（继续实施）

> 用户纠正：完整大任务尚未完成。下面的实板结论仅针对FFN；35轮大图分析实验不能替代完整模型真实后端验收。后续进展见[大任务真实执行记录](orbit-full-workload-real-execution-20261202.md)。

## FFN阶段验收结果（2026-12-02；大任务尚未完成）

仅FFN阶段验收完成：原始零起点、联合Task tiling/replica及三权重布局的搜索已结束并独立审计；冻结四组实板复测中，Orbit中值14.847ms，STREAM23.486ms，此前layout-only18.483ms，Task-only20.710ms。6个合格case的配对加速为1.579–1.585×；包含一次实际packing加64次调用仍为1.492–1.499×。24个合格进程×300calls、96份完整输出检查通过；12个压力进程的精度失败全部保留。

原始搜索126次callback、50可执行/76unknown；wall3724.435s、solver0.751s，200份完整Y审计通过。新大图适配器与35轮实际搜索驱动了提案限时、SAT回退和multiscale改进；完整ResNet/Mixer及给定attention的结果是明确分析模型，不作NPU性能声明。真实DMA预检查也已实现并验证。

[最终FFN实板记录与Python图](orbit-ffn-zero-joint-search-20261202.md) · [统一表达/算法说明](../orbit-unified-search-design-20261202.md) · [大图记录](orbit-full-workload-campaign-plan-20261202.md)。本验收对应当前指定FFN/接口与模型检查，不把任意后端、完整Qwen上板或全局最优写成完成。

下面保留阶段性开发记录，其中“进行中/待验证”描述的是当时状态；最新状态以本节和最终证据为准。

用户明确要求：Task replica、tiling与data布局、驻留必须综合优化，布局子问题通过不能作为整体完成。上一阶段提交 `da1f86f5` 保存了真实FFN布局自动搜索及板测证据，作为本阶段可执行基线。

[当前表达、搜索算法与验证边界](../orbit-unified-search-design-20261202.md)统一说明了两条入口、原始起点、提案算法与物理后端合同。

## 验收方式

- 搜索实际Task源图，Task动作经replay/normalize认证；默认只replica和tiling，不引入DFG fusion。
- 对每个变换后的图重新生成data候选，绑定当前source/normalized fingerprint。不能复用旧图data域或先按Task单独价格剪掉组合收益。
- data域可以同时包含layout、copy/retention等决策，assignment由完整计划评估器检查语义、容量、依赖、消费者实现与时间。
- 全campaign共用评价次数、wall和取消状态；局部数据搜索有公平配额，baseline保留，unknown不按0计价。
- 最终输出可重放Task历史、data绑定及完整backend结果。需要“Task单独无益、data单独无益、联合有益”的独立检查，并对可执行FFN扩展真实Task变体。

## 正在实现

1. `SourceDataSearch`：真实source beam外层，每个源候选的数据组合由ProgramSearch检查，外层按组合后完整成本比较；统一预算和取消。
2. `ProgramDataReuseDomain`：从实际ProgramGraph提取可组合驻留域，暴露单assignment物化/完整评估，避免独立优化后锁死winner。
3. `orbit-graph-search`：接入源图、明确provider合同、联合域、结果和重放的CLI。
4. FFN task provider：核查STREAM原生参数究竟对应tiling、replica还是纯allocation，再生成真正不同的计算方案及其访问模式；不把无关配置旋钮标成Task优化。

## 2026-12-02 实时进展

统一构建和三类CPU检查已通过：

- SourceDataSearch：真实源图tiling、独立数值解释器、非可加的联合收益、重放、共享预算、取消、unknown。
- 可组合retention域：同一个完整图同时考虑驻留与传输选择，旧source/target绑定拒绝。
- 真实counter fanout图：Task切分后重新执行分析、exact region划分、copy/allocation/lifetime规划；原始未切分方案在160B容量下失败，合法切分方案通过同一完整图检查。成本按实际元素工作量和DMA事件计算，为模型验证，非实板性能结果。

`graph_search_cli_test.py` 的5组协议集成检查也通过：联合winner、错误request SHA拒收、unknown不按零成本、实际source-data重建与完整replay、源文件篡改拒收。

FFN四个真实native计算配置（front staged/unstaged × down 32/16 cores）已完成源绑定和CPU IR验证；它们与两组各3个访问模式推导的权重布局形成36个完整候选。运行目录为 `/dev/shm/orbit-ffn-joint-search-v1`，开始逐候选重新编译和板测。首个候选的ELF与原STREAM基线字节一致，全输出数值检查通过。此处只记进度，不提前报告最终winner。

## 新验收条件：从零搜索与多个完整workload

用户在2026-12-02进一步要求：确认从0优化开始，随后测多个大的真实完整workload，利用结果继续改进搜索，并持续更新文档。

必须区分两种起点：

1. 通用SourceDataSearch从传入的原始Taskflow源图开始，baseline先评估，随后记录真实变换；只有输入本身未预优化时才能称从零。
2. 当前FFN 36组合诊断沿用了原STREAM搜索选出的计算配置作为baseline，并限定其邻域。**这不是从零优化的证据**。它验证的是联合计算/数据后端与数值正确性，不满足新起点条件。

正在补充：从原始五算子ONNX、硬件资源和kernel最小合法粒度直接生成计算候选，定义无历史winner输入的可执行起点。kernel强制的最小分块须明确标为合法化，不能混作搜索优化。后续完整workload清单单独核查源文件、算子覆盖、输入与后端支持，不能把单个FFN改名为完整Qwen。

当前未标记整体完成，不声称任意图或任意SDA后端均已实现联合优化。

### 原始起点搜索结束与冻结验证记录（2026-12-02）

`/dev/shm/orbit-ffn-zero-joint-v1` 已正常结束：126 次完整 callback，50 可执行、76 unknown、0 数值拒绝。独立审计核对所有 request/source/Task/layout/对象绑定及 200 份完整 Y，逐元素重算两个 oracle 指标均通过。unknown 分类为 68 allocation、5 assertion、2 runtime compile、1 codegen timeout；没有给它们补成本，也没有证明全域穷尽。

实际搜索 wall **3724.434790s**，CP-SAT 提案求解 **0.751106s**。3600s 为同步 callback 之间检查的软预算，最后一个 codegen 在其既有限时结束后收束，没有启动第 127 个候选。原始全零最小合法化计划先被实际测量；best 仍为 provider30，单输入调优测量 14.110412ms/call、首次 packing 65.595768ms，目标 once-pack + 64 calls 为 968.662136ms。该数字尚不替代冻结多输入对照。

实际阶段分解（失败时间保留，不补价格）：

| 阶段 | 秒 |
|---|---:|
| 已记录的 Task codegen/binding | 1510.966 |
| 条件 data 提案 | 1.939 |
| 已记录的完整物化/证明/编译 | 691.125 |
| 板测与输入检查 | 232.177 |
| 失败及其他 worker 时间 | 1260.694 |
| 进程与搜索调度 | 27.534 |

最后一项已包含 solver 的 0.751s，不能再叠加到总和。失败发生前未形成完整阶段 receipt 的耗时归入 residual，不伪称已经精确拆到每一条编译 pass。原生 FFN 与 798 维大图的瓶颈不同：前者主要是候选实现/验证，后者曾主要耗在提案排序的最优性证明。

后续验收已自动启动：固定 winner Task 的三 dense 权重消融；与强 STREAM/layout-only 控制及联合 winner 的冻结验证；每组 6 个合格输入各 300 calls、3 个压力输入单独保留；随后独立审计与归档。若消融本身无法编译，保留失败并继续其他可执行组，不换参数凑成功。最终实板结论已补充于本文顶部与[完整FFN记录](orbit-ffn-zero-joint-search-20261202.md)。

### 阶段检查点（以下为搜索过程记录）

核心实现已保存到 `91e1ce1a`：真实 Task/data 综合搜索、原始 ONNX 的最低合法化起点、三权重布局、完整图检查与回归。长时间板测及大图 campaign 由 sub-agent 持有进程和监控；主 agent 负责实现、独立检查、图表和文档，避免高频轮询。

原始起点 campaign `/dev/shm/orbit-ffn-zero-joint-v1` 的首次完整计划为五维全零：单核最小调用、无额外 hold/stage、三权重 dense。首计划 5 个 timed calls 的中位数为 3301.700933ms；这是原始起点，不是后续性能比较采用的强 STREAM 基线。

在前 35 次已完成 callback 的阶段快照中，18 个可行、17 个 unknown，72 份完整输出均通过独立双 oracle 检查。第 30 个 provider 找到 14.110412ms/call、首次 packing 65.595768ms 的候选（只测一个输入、5 calls，尚不构成稳定加速结论）。其 front 为 `call=(32,64,64), hold_m=64, replica=(2,4), stage_k=512`，down 为 `call=(64,56,64), hold_m=64, replica=(4,8), stage_k=896`，三个权重均采用条件 rank 1。参数来自冻结的 source-divisor small-call grid；没有将旧 winner 放入初始点或优先队列。搜索仍继续到预定预算。

剩余验收：完成此轮搜索并独立审计全部产物；冻结实际 winner，与优化过的 STREAM 和 layout-only 控制组在 2 个合格 profile × 3 seeds × 300 calls 上复测；压力 profile 单独保留。`validate_zero.py` 要求完整独立审计后才可执行，`report_zero.py` 从真实计时与 request 记录生成进度、阶段耗时和强基线对比图，不为 unknown 候选补价格。

大图方面补充重要边界：旧 256MiB 顺序模型没有计算重叠，若完整算子已能放入内存，tiling 不会凭空产生并行加速；这批结果主要反映 retention，不能用来声称 replica 优化收益。正在加入实际 M/N/K streaming、持久 accumulator、归约顺序、Conv halo 和独立输入区域检查，使完整 ResNet50、Mixer、attention 在 256KiB/2MiB 量级容量下检查合法化和搜索。此阶段仍为未校准的分析目标，不冒充实板性能。

### 由大图暴露并驱动的算法修正

逐节点 Mixer 的 399 个算子形成 798 个维度。旧 `adaptive-neighborhood` 在 600 秒配额中仅完成 10 个完整 callback：总 wall 600.084831s，solver 586.653679s，callback 13.424801s，best 分析成本 311.004694ms；同域 coverage 完成 128 次、best 284.586059ms。旧记录保留在 `/tmp/orbit-full-workload-mixer-b16-224-allnodes-128-adaptive-neighborhood`。因此不能笼统声称 adaptive 总是优于 coverage。

问题是 CP-SAT 被允许用全部剩余 wall 证明下一提案的 Hamming/coverage 排序最优，而该排序不是执行成本。当前修正为每次提案求解单独的短预算 `proposal_solve_seconds`（默认 1s），接受 solver 返回的合法 FEASIBLE；若未找到候选，清除提案目标、在相同短预算和剩余总预算内再做一次 SAT。每步刷新 incumbent hints，依然保留所有兼容约束和已测 assignment 排除。若两个限时过程都没找到候选，保留已验证 incumbent、返回 unknown，不虚构可行计划、不声称穷尽或最优。每次 solver 的实际耗时、限时和 fallback 均入 trace。正在进行回归和同域同预算重跑。

限时修正已通过完整 unified 回归并提交 `4856e585`：真实源图联合数值/重放/预算、驻留与路由组合、真实 region/lifetime 容量改变、两策略的耦合合法动作与有限穷尽，以及 6 组 CLI 协议检查。新增边界验证拒绝非有限/非正提案限时；极短限时保留 baseline，不误报穷尽。大图同域重跑使用冻结的新搜索器副本，防止构建替换影响进程身份。

### 多尺度提案与大图复验完成（2026-12-02）

每次提案限时解决了 solver 饥饿，但未解决搜索质量：同一 798 维 Mixer、128 次完整评价，限时 adaptive 最好 307.935241 modeled ms，仍差于 coverage 的 284.586059。新增 `multiscale-neighborhood` 交替使用坐标距离和 Task/data scope 分组偏好，同时保留周期性全域 coverage；组外变化仍合法，没有按局部成本剪枝。

新策略在第 9 个完整候选达到 284.586059 modeled ms；完成 128 次后未进一步改善，总 wall 228.682925s、callback 169.955310s、solver 58.684777s、0 unknown。attention 256KiB 的相同 32 次预算得到 27.249393 modeled ms，与 adaptive 最好值相同。两个结果均是实际完整图/账本检查后的分析成本，不是板测性能，也不证明有限域穷尽。

集成回归 `check-orbit-unified-search` 已通过，包括新增独立的 35 项多尺度对抗检查：跨 scope 耦合变量仍可同时变化、空 scope/命名碰撞、固定维度、取消、预算、unknown 及缺失/非有限成本不会误报最优。大图适配器的 25 项 CPU/独立区域账本检查通过。35 轮完整大图 campaign 的结果与来源见[大图记录](orbit-full-workload-campaign-plan-20261202.md)。

### 完整 attention 的混合分块正例（分析模型）

256KiB 容量、相同 32 次完整评估，coverage 找到全部 7 算子使用 compact/phase-local 的方案：39.444541ms 分析成本，68,681,728B 传输、4,096 个 DMA 事件、1,728 个 compute 事件，峰值 73,728B。adaptive 找到 6 算子 moderate、仅 Softmax compact 的完整方案：27.249393ms，55,050,240B 传输、1,440 个 DMA 事件、624 个 compute 事件，峰值 245,760B；两个方案均经独立完整账本检查。两者 data 选择均为 phase-local，不能把此例解释为 retention 的收益。

事后解释用的 all-moderate 控制在 Softmax 处失败：64 行输入 262,144B、输出 262,144B、scratch 512B，共 524,800B 超过 262,144B。它未作为价格或 winner 注入搜索。逐算子混合避免该超限，同时减少其他算子的 setup/重复读，说明不能把全图都固定为同一 tiling 模式。此例仍为顺序分析模型，不含 replica 并行收益；7 节点是完整给定 projected-attention graph，不是完整 Transformer 层。精确选择、源/ledger hash 和控制结果见 `experimental/full-workload-search/results/attention-256KiB.json`。

### 从零起点已通过实板检查，自动优化仍在实施

新增`native_space.py`直接读取原始ONNX、硬件、kernel库，未读取旧recipe、selected mapping或winner。可执行起点是每GEMM单核、库最小call 16×8×16、无额外M-hold/K-stage、dense三权重。固定两配置和native SiLU/Mul后处理是当前后端合同；最小call分块是必要合法化，不能宣称全张量不分块。

该起点真实codegen约3.35s，五份算术对象新编译约2.04s；全ELF/地址证明物化约8.77s。实板一次完整FFN为3256.24ms，四份完整Y检查均通过两数学oracle；仅一个timed call，不作为稳定性能统计。证据为`experimental/ffn-joint-search/zero-board-baseline-20261202.json`。三权重布局后端`backend_all_weights.py`按当前Task的所有DMA重新推导并证明布局，现已覆盖Wdown；不会把旧8-walk域套到新256-walk起点。

### 面向大域的搜索改进

- 保留默认coverage策略，新增可选`adaptive-neighborhood`：定期全域覆盖，其余步骤优先已完整验证且有价格的incumbent附近尚未测过的组合。近邻只影响提案次序，不限制合法域，不用单算子加法预测成本，也不把预算结束称为最优。
- SourceDataSearch对兼容表做精确去重/恒真消除，原始domain指纹与重放保持；每Task图记录算子规模、域大小上界、tuple cells和domain/solver/callback耗时。
- ResNet50、MLP-Mixer及大attention全图已完成首批32次有限搜索，源图C++checker与逐候选event/version/capacity账本检查均执行。目标参数是未校准分析模型，现有256MiB局部空间不能代表真实SDA SRAM；正在追加真实量级容量与逐节点域的扩展检查，不能用这些分析成本声称硬件加速比。

## 联合邻域诊断与独立审计（2026-12-02）

`/dev/shm/orbit-ffn-joint-search-v1` 已完成全部36个唯一Task/data组合：36可行、0 unknown、0拒绝。此轮仍沿用既有STREAM计算起点，**只是限定邻域诊断，不是从零搜索证据**。生产ProgramSearch穷尽该有限域；这不等于任意Task/data图的全局最优。

独立脚本 `experimental/ffn-joint-search/audit.py` 不导入provider或其数值判定函数，重新核对精确request SHA、源/Task/kernel/object/ELF文件、输出所有权矩形的完整与不重叠、当前Task派生的data binding、原始计时数组及完整成本。144份完整Y捕获均逐位等于本轮baseline；直接读取两个不可变oracle重新计算，canonical FP32相对L2为0.0189293053，staged BF16相对L2为0.0192679291，二者bad elements均为0。审计不将provider的`pass`字段当作证明。紧凑证据保存在 `experimental/ffn-joint-search/joint-diagnostic-audit-20261202.json`，完整逐捕获审计保存在运行目录的 `independent-audit.json`。

本轮best为staged front、down 8 columns以及Wgate/Wup条件布局rank 1/2。完整host:sequence中位时间为18.165407ms，首次host packing为44.317452ms；目标`once pack + 64 complete calls`为1206.9035ms，baseline对应1530.585984ms（23.915406ms/call，原布局无需packing）。该目标排除上传/下载，不是单次冷请求延迟；Task配置本轮winner与起点一致，因此不能据此声称Task动作改善了该FFN。

总搜索wall为520.0898s。阶段合计：Task物化/绑定2.5879s，data域生成0.9291s，完整物化与编译439.6778s，板测/输入验证71.6294s；solver仅约0.0536s。当前主要瓶颈是重复编译，不能用solver加速宣传代替完整campaign改进。

逐receipt进一步拆分完整物化：实际编译181.3165s、IR验证115.6980s、完整地址证明及backend检查126.7669s、组合15.8964s。四张3×3布局热图及阶段图见[诊断图与紧凑结果](orbit-unified-task-data-search-20261201/README.md)，提供PNG/SVG/PDF和完整36行CSV/JSON；图中显式标为继承起点诊断、单输入case，不与从零验收混用。

通用SourceDataSearch补充精确兼容表简化：仅去除重复行和经笛卡尔积基数证明的恒真表，保留原始domain fingerprint与replay，不按独立Task/data成本提前剪枝。新增每图结构规模、域上界、tuple规模和阶段耗时，供更大完整workload的算法研究；此项当前静态编译检查通过，新增运行回归由统一构建执行。

真正从零起点的原布局基线已单独通过板测：`/dev/shm/orbit-ffn-native-zero-ready-v2/recipe.json`，两配置均为kernel最小合法调用`m16/k8/n16`、单输出replica，三个不可变权重均选择访问派生域的原布局index 0。输出目录为`/dev/shm/orbit-ffn-zero-board-baseline-v1`。三权重完整DMA地址证明覆盖24个unique walk、117440512个unique walk元素；整图重新编译的arithmetic objects与该零起点Task对象逐字节相同。warmup 0、timed calls 1的完整host:sequence耗时3256.235301ms，packing为0，整个验证耗时16.878s。4份完整Y在本轮内部稳定，两oracle独立复算均bad elements 0（相对L2分别0.0189293053/0.0192679291）。没有与既有k32起点做逐位等价要求。紧凑源/输入/Task绑定证据保存在`experimental/ffn-joint-search/zero-board-baseline-20261202.json`。这只建立可执行的零起点基线；单个timed call不构成稳定性能结论，也未完成从零自动搜索。
