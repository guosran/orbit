# Orbit 面向 SDA 的数据机会表达与搜索调研

日期：2026-12-01。状态：论文核查、现有代码阅读和设计建议；本轮未实现新布局/调度功能，未重新上板。SDA 在本文指空间数据流架构；以当前 AIE/NPU 后端为首个验证对象。目标是联合表达并搜索副本、布局、物化、驻留和通信实现，同时保持源语义和可执行资源契约。

## 1. 三篇相关工作的实际后端与可借鉴内容

| 工作 | 实际实现/评价后端 | 表达与搜索 | 与本任务的具体关系 |
| --- | --- | --- | --- |
| OLLA | PyTorch 1.11 / torch.FX，Gurobi 9.1.1；训练实验平台 NVIDIA A100 40GB | 算子图，tensor创建/保留和地址；联合ILP，并拆分生命周期/地址求解及预处理 | 可借鉴lifetime/address约束；这里的location主要是内存地址，不应直接理解成CPU/NPU或tile placement。论文未直接测量两种管理方案下的完整训练时间 |
| Checkmate | TensorFlow 2.0、Keras；前向/反向训练图；单NVIDIA V100的profile成本模型 | MILP选择重算/保存，LP松弛与两阶段舍入近似 | 可借鉴重算合法性、内存约束与受限求解；大量时间比较是逐层profile模型估计，不应一概称为端到端实测 |
| VTC | TorchInductor IR和load/store lowering，Triton执行；A100 80GB与H100服务器的单GPU推理 | virtual tensor index mappings；基于边际收益的greedy，选择后重新profile受影响收益 | 可借鉴不物化与访问映射；不直接提供AIE的跨tile buffer/BD/lock调度 |

一手来源：[OLLA §5.1–5.7](https://arxiv.org/html/2210.12924v2#S5)、[Checkmate §5–6](https://proceedings.mlsys.org/paper_files/paper/2020/file/0b816ae8f06f8dd3543dc3d9ef196cab-Paper.pdf)、[VTC §6–7](https://charithmendis.com/assets/pdf/26-osdi-vtc.pdf)。这里只概括已核查能力，不把未审计内容当作“不支持”的证明。

面向SDA是具体差异，但“换后端”本身不足。需要证明SDA的有限分布式存储、直接邻居访问、显式通信路径、静态配置或可重编程资源、背压和同步，会改变候选合法性和最优选择。GPU同样可能有显式异步搬运，不能把所有GPU工作概括为隐藏通信。STREAM、Dato仍是同类架构的直接对照，相关边界见[此前报告](orbit-data-layout-related-work-20261201.md)。

## 2. 当前 Orbit 已有什么、缺什么

以下来自当前共享工作区源码，非新实现；仓库含其它未提交工作，本轮没有修改实现代码。

| 当前结构/入口 | 已可复用的内容 | 本方向仍需补充/核实 |
| --- | --- | --- |
| `include/Taskflow/ProgramMapping.h:MappingVersion/MappingCopy/MappingAllocation` | 逻辑区域/版本、多个副本、共享allocation、users/lastUsers、layout字符串 | typed layout/address map；view和物理副本的区分；别名写入证明；原始/packed同版本副本的具体实现 |
| `MappingEvent/MappingDataEdge` | compute/initialize/transfer；read/write copy、数据和顺序边 | transform的实现契约与producer/consumer融合；异步提交/完成以及资源占用的绑定 |
| `MappingConsumptionRequirement` | memory/layout/dtype要求 | 一个consumer的多种可接受布局、地址访问方式与实现菜单 |
| `ProgramInvocationSequence/ProgramStateHandoff` | 跨调用的现有版本/副本与allocationKey连接 | packed缓存对权重版本的绑定、生成/失效/释放策略搜索；现有字段不自动证明所有状态缓存可执行 |
| `ProgramDataOrganizationChoice` | placement、transfer route/source、PhaseLocal/RetainAcrossUsers、精确矩形访问分区开关 | 逐值逐副本的混合保留选择；一般layout/view和多个转换实现 |
| `ProgramTiming`相关现有契约 | 依赖/资源日历、完成时间、容量复核、未知成本不视为零 | 完整的SDA bank/BD/lock/channel可执行绑定和校准；任意精细BD复用不是现成功能 |
| `ProgramRegionSearch` | 重叠区域、compound covers、有界枚举和cache；完整selection走global evaluator | 将本轮data alternatives接入可执行候选生成和合法性证明 |
| `ProgramEGraph` | 有证明的语义等价、有限节点/重建、区域cover | layout代数规则和实现登记；不能把physical placement、timing或共享资源当成纯代数等价 |

关键限制：`lib/Taskflow/ProgramGraph.cpp` 的copy检查目前明确拒绝非 `row_major`（本轮读取约1286行）。`MappingCopy.layout`存在不代表任意物理layout已实现。`availableFrom/releasedAfter`是拓扑event witness，不是真实异步完成时间；不能仅用两个event编号比较来证明buffer可覆盖。

参考当前代码：[ProgramMapping](/home/shiran/project/orbit/include/Taskflow/ProgramMapping.h)、[图校验](/home/shiran/project/orbit/lib/Taskflow/ProgramGraph.cpp)、[区域搜索](/home/shiran/project/orbit/include/Taskflow/ProgramRegionSearch.h)、[EGraph](/home/shiran/project/orbit/include/Taskflow/ProgramEGraph.h)。现有行为详见 `docs/taskflow-data-organization-actions-v17.md`、`docs/taskflow-program-timing-v16.md`、`docs/taskflow-data-reuse-v21.md`。

## 3. 建议表达：逻辑值、物理副本、执行动作分层

复用现有权威ProgramGraph，不另外维护一张与源图身份脱节的优化图。以下是建议概念，不是现有C++类型承诺。

### 3.1 逻辑值/区域/版本

`Value = (source_storage, logical_region, semantic_version, dtype)`。布局转换保留逻辑值的身份；更新权重或原地写产生新版本。消费者明确需要哪个版本的哪些元素。

### 3.2 物理副本和视图

`Copy = (value, allocation, memory, physical_layout, create_event, consumer_set, validity)`。

`View = (base_copy, consumer_index -> base_logical_index)`不新增allocation。reshape/transpose/slice/broadcast以及分段concat可使用有界的piecewise affine/quasi-affine映射；不适合表达的gather保留显式op，不能强行当仿射view。view组合会改变实际访问成本。

`PhysicalLayout`将逻辑坐标映射到allocation内字节地址，可用分层shape/stride或含合法floor-div/mod的整数映射表达blocked布局。起步只支持有限、可降低的布局集合（row-major与当前FFN packing），而非立即开放任意表达式。

对全值存储要求有效元素地址不冲突、范围/对齐合法；padding另计占用；broadcast只读可多对一，写别名需要单独证明。view的索引映射与copy的地址布局不能混为一个字段。

FFN例：`W[k,N]`与`P[c,j,k,n]`共享逻辑版本，`N=256j+64c+n`；packed字节地址为 `2*(((c*56+j)*4096+k)*64+n)`。CPU packing是一个真实任务，输出布局副本有生成时间和224MiB双权重payload成本。

### 3.3 动作及实现菜单

- Produce/Compute：可选择producer直接写目标layout，必须有兼容实现。
- Copy/Transform：CPU pack、NPU pack、DMA gather/scatter、DMA融合转换；声明读写region、版本、precision与资源要求。
- Share/Replicate：将多个consumer绑定同一copy，或显式生成其它copy；共享数据不等于共享读取带宽。
- Retain/Evict：保留或结束有效期；必要时有spill copy，释放本身未必需要设备指令，但必须可证明安全。
- Rematerialize：由仍有效输入重新执行纯计算，保持原输出语义；随机数、状态、副作用和不同精度不能随意复制。
- ReuseStorage/ReuseTransferResource：不同值使用同一allocation/BD槽，但必须生成安全先后关系；静态BD循环和动态重编程分别作为不同实现。

每个候选都需 implementation ID 与能力谓词，例如rank、alignment、DMA维度/stride范围、目标内存可达性、数值契约。不能表达一个没有kernel或lowering的“零成本转换”。

### 3.4 时间与资源

用事件偏序和区间表达，不逐cycle展开：

- `ready(copy)`在写入/接收真正完成之后；所有consumer读取受它约束。
- `release(copy)`不早于最后一次core读取以及所有从该copy发起的DMA读取完成。
- allocation从保留/分配时刻开始占空间，可能早于copy有效；多copy别名的容量按物理allocation算一次。
- 地址/槽位复用要求旧版本所有读者及相关DMA完成，才能开始覆盖；读写前后必须匹配目标锁/同步语义。
- 分开记录 **buffer占用期、DMA in-flight期、BD配置存活期**。传输完成不必然允许释放BD，硬件循环可能还会再次使用它；重配置又有提交/同步代价。
- 容量、端口、bank、链路、channel、BD、lock分别约束；不同资源共享不自动互相替代。

相同语义可存在多个执行实现；语义等价用于生成候选，资源与时间合法性由目标绑定检查。

## 4. 每种机会如何生成候选

| 机会 | 触发信号 | 有界候选 | 首要合法性检查 |
| --- | --- | --- | --- |
| blocked packing | trace/模型显示短连续段，consumer tile明确 | 从kernel tile和DMA支持推导split/reorder；保留原布局 | 地址映射、完整roundtrip、consumer ABI/DMA一致 |
| view/不物化 | reshape/transpose/slice/concat链 | 保留物化、consumer改读、producer直写、DMA折叠 | 映射组合、alias与最后读者、kernel接受性 |
| 共享/复制 | 同版本同region的多个consumer | 单copy共享、按consumer cluster复制、支持的multicast | 可达性、只读/版本、同步、bank/端口竞争 |
| 生命周期/槽复用 | 容量或BD诊断，长空闲区间 | 调整独立task顺序；早消费；兼容allocation/BD复用 | 偏序不成环、所有读/DMA完成、硬件是否可重编程 |
| 预取 | 临界路径上有输入等待 | 基于计算完成事件的有限prefetch距离、1/2/少量多buffer | 容量、队列/端口和路径占用、背压、尾部 |
| spill/重算 | 长期驻留而消费稀疏 | 保留、spill+reload、已登记纯计算重算 | 输入可用、相同版本/精度、完整成本 |

候选域必须包含baseline；合法但未探索、能力未实现、成本未知和已证明不可行分别报告。

## 5. 搜索：有限候选 + 联动局部修改 + 全图检查

建议以现有`ProgramRegionSearch`和结构化搜索为外层，组合小范围精确/启发式调度。窗口是求解预算单位，不是固定执行stack边界。

1. **先保留可执行基线**。对真实失败输入可保留诊断态，但不能把不可行图当作有性能值的incumbent。
2. **按证据挑窗口**：临界等待、容量/BD超额、重复copy或不必要物化。窗口覆盖相关producer、所有受影响consumer、传输和活跃副本；全图外部读者不从约束中消失。
3. **提出联动动作**：例如 `(tile + packed layout + DMA实现)`，或 `(consumer placement + shared copy + execution order)`。单步中间态可能不可行或更慢，所以允许compound candidate；保留不同组织的候选防止过早锁死。
4. **前置能力和语义筛选**：没有lowering、地址映射错误、版本不匹配、必须驻留payload下界超容量的候选直接拒绝。若只是模型未知或预算耗尽，状态为unknown，不产生全域禁用结论。
5. **对每个组合构建完整图并调度**：有限compute/DMA实现和可达memory为离散选择；用事件级list scheduling给初始解，热点窗口可用CP-SAT/MILP优化interval、precedence、NoOverlap/cumulative和可编程槽位约束。静态不复用BD与可重编程BD分别编码。
6. **全局评估与修复**：重算受影响数据的最后读者、全图依赖、配置边界、容量、通信竞争及完整输出交付。内层不可行反馈外层修改tile、placement、物化或分组；只有证明充分的conflict才能泛化剪枝。
7. **保留可行最优与有限beam/Pareto候选**。对不同边界副本/资源状态，不能仅用“更少字节”或局部latency做支配剪枝；相同边界状态下才比较成本向量。缓存绑定source/version、layout、backend、cost-model和调用范围。
8. **测量少量最终候选**。编译验证实际BD/地址/锁与计划一致，检查完整输出，再以相同计时边界做上板比较。用新profile定位误差；不把未知成本设为零。

该路线是设计建议；现有`ProgramRegionSearch`已有有界局部搜索与全局evaluator接口，尚未接入上述完整候选/资源实现。局部求解器给出的optimal只针对固定候选与固定边界，不能上升为整图全域最优。

不建议一开始给所有tensor、所有memory、所有layout、所有时刻建立一个单体MILP。也不建议简单分别固定layout、placement、schedule后只优化下一项。可使用交替作为强基线，必要时扩大联动窗口；**联合表达不意味着必须每次全量联合求解**。

已有 `docs/taskflow-data-reuse-v21.md` 明确报告强tile-first/alternating在部分受控实例上追平或胜过joint，且成本模型曾出现排序错误。后续必须按相同候选域、完整评估次数与墙钟比较，不能预设joint搜索一定更快或更好。

## 6. 目标函数与实例边界

主目标应是声明场景下的完整执行makespan，而非copy字节之和：

`min completion_time(all required outputs)`，满足语义、容量、执行资源与数值契约。

冷启动、热态、多次调用分别计量。对静态权重，初始化作为真实事件进入N次调用图；只有固定串行且其它开销相同的简化例子才用 `Tpack + N*Tpacked`。N未知时报告不同N的策略/阈值，不凭空假设无限复用。

本次FFN的热态saving约5ms、copy-only packing约36–39ms，能提供一个已测候选；它不是任意N端到端模型的验证。完整规划还须计入weight版本失效、upload、allocation、hash是否属于产品实现、尾部和输出交付。

## 7. 分阶段落地与验收

**第一阶段：一个可执行布局选择。** 扩展typed layout与checker，登记原布局与已验证FFN packing，显式CPU pack成本和持久副本；在N=1/2/4/8/16等有限场景下比较候选，检查生成地址和输出。此阶段不引入任意重算或BD重编程。

**第二阶段：一个共享/复制选择。** gate/up共享X，登记合法的共享buffer、独立副本和支持的multicast实现。随consumer放置/顺序/容量改变，验证共享节省与竞争的取舍；profile覆盖完整块，不只看减少的DMA字节。

**第三阶段：一个生命周期驱动的资源修复。** 从Qwen第一组抽取源语义完整的embedding/RMSNorm相关子图，建立真实最后读者与DMA完成事件；先验证buffer复用，再单独增加后端支持的BD重编程/配置复用。不得靠提高12预算或删除约束使结果“通过”；19对12能否解决尚未证实。

**第四阶段：扩展窗口与跨调用。** 在前述实现可执行后加入producer直写、view、prefetch和纯计算重算，并保留所有跨窗口边界值与状态版本。

验收同时报告：完整数值契约、已降低/已运行能力、makespan、初始化/执行/交付边界、buffer/BD/channel峰值、访问形状/等待、搜索编译耗时与unknown/失败候选；三类证据（语义证明、成本预测、硬件实测）独立记录。

## 8. 面向SDA的贡献假设

候选贡献可以是：**在一个源语义绑定的task-data图上，联合决定数据是否物化、物理副本的位置/布局/生存期，以及任务与通信资源的执行安排，使选择满足SDA的显式存储、通信、同步与配置限制。**

要用实验展示：忽略这些耦合时会选到更慢或不可执行的方案；联合模型能以可控搜索成本产生可执行改进。仅“支持GPU文献里已有的layout/lifetime，但换到NPU”不足以完成贡献论证。与STREAM、Dato的具体候选和资源生命周期范围仍需同样严格对照。
