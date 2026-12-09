# Orbit 数据优化：实现调研、SDA 先例与方案

> 后续实现状态：本文件保留调研时的设计与缺口快照。现已实现 dense typed layout、registered packed-input 检查、host pack/unpack、有限候选与 ProgramSearch 适配；已验证范围及未完成项以[实时实施记录](orbit-data-layout-implementation-20261201.md)为准。

2026-12-01。覆盖 OLLA、Checkmate、VTC、Tenon、Triton Linear Layouts，以及直接相关的 SDA 系统。本文区分论文方法、固定版本源码事实和 Orbit 设计建议。只阅读外部实现，没有运行这些系统的性能实验；motivation 中复用一次既有 FFN 板测，新增的是可复现的小模型实验。

## 1. 结论与应收紧的主张

SDA 上已有数据组织、共享/复制、异步搬运、buffer/channel 复用和映射搜索。**“换成 SDA”“全图 task-data 表示”“layout 与 scheduling 联合”都不足以单独建立新颖性。** 尤其不能遗漏 TileLoom、MLIR-AIR、Dato、Spatial/SARA；Tenon 本身也有完整候选的时间和资源成本评价。

建议 Orbit 的研究对象为：**对有版本、区域身份的逻辑数据，选择其物化方式、一个或多个物理表示、创建/保留/释放事件及消费者绑定，并与跨 CPU/SDA 的任务和通信安排共同优化。** 突出可执行实现、细化到读写完成的生命周期、跨任务/调用边界的联合决策，而不是把所有参数放进一个大 MILP。

这仍是需要实验和持续 related-work 核查的贡献假设。现有小例子证明几个目标/粒度选择会影响结果，不证明 Orbit 已超过这些系统。

## 2. 各工作的实现机制与借鉴边界

### 2.1 OLLA：用生成、保留与地址约束表达生命周期

论文将算子和 tensor 图编码为 ILP，联合重排执行和分配地址，并用 ASAP/ALAP、依赖关系和分解减少求解量。其 location 主要是存储地址，不是通用跨 tile placement。[论文](https://arxiv.org/html/2210.12924v2)

官方旧仓库 OLLA 已重定向到 `facebookresearch/MODel_opt`。本轮固定 `611ff2da69f6f1b83dd73ad90c83217fbaf9535f`：

- [`scheduler.py:211`](https://github.com/facebookresearch/MODel_opt/blob/611ff2da69f6f1b83dd73ad90c83217fbaf9535f/model_opt/scheduler.py#L211) 的 `ComputeOptimalSchedule` 支持可选 rematerialization、swap、fragmentation 和 defrag，不能把当前代码只概括成原论文的地址分配。
- 约284–441行是 tensor/time 的 generate、preserve、fetch 变量及依赖/存在约束；约470–679行增加地址及同时存活时的非重叠条件。
- 约680–724行按调用模式最小化生成/换入加权量或峰值内存；不是 SDA 多资源 makespan 的直接求解器。
- [`fx_optimizer.py:22`](https://github.com/facebookresearch/MODel_opt/blob/611ff2da69f6f1b83dd73ad90c83217fbaf9535f/model_opt/torch/fx_optimizer.py#L22) 将选定顺序映射回 FX。

**借鉴**：把保留、释放、地址复用做成可检查决策；先缩紧生命周期域。**需补足**：DMA 读完成、bank/channel/同步配置资源，以及异步资源占用期间仍然活跃的副本。

### 2.2 Checkmate：执行/保存矩阵，随后还原成动作序列

论文 artifact 分支固定 `1889c578174593854d16e328056672f9d1a8a148`，实际核心是 [`strategy_optimal_ilp.py`](https://github.com/parasj/checkmate/blob/1889c578174593854d16e328056672f9d1a8a148/remat/core/solvers/strategy_optimal_ilp.py)。`R[t,i]` 表示阶段 t 执行 i，`S[t,i]` 表示保存结果，另有释放和逐步占用变量；前驱必须在当前阶段被重算或已保存。目标按 profile 的计算成本计价，在容量预算下选择保存/重算，支持 LP 松弛的近似路径。[论文](https://proceedings.mlsys.org/paper_files/paper/2020/file/0b816ae8f06f8dd3543dc3d9ef196cab-Paper.pdf)

另核对默认分支 `6041c777422328bb8ceaf04b34e3f68575b76ea2` 的 [`gurobi_solver.py`](https://github.com/parasj/checkmate/blob/6041c777422328bb8ceaf04b34e3f68575b76ea2/checkmate/core/solvers/gurobi_solver.py)、`schedule.py`；两者不能混称同一 artifact。

**借鉴**：纯计算的再生成、容量约束、profile 成本和可还原的执行动作。**不直接照搬**：N×N 阶段矩阵扩张到每个 CT×每个时刻×每个 memory；SDA 并行任务不是一个统一顺序的训练阶段。重算也必须保留版本、随机状态和数值顺序契约。

### 2.3 VTC：把数据移动变成索引关系，按收益选择物化边界

论文通过虚拟张量追踪数据移动算子的索引映射，并让 compute 的 load/store 访问底层物理张量；选择盈利的虚拟化策略，而非一律删除搬运。[论文](https://charithmendis.com/assets/pdf/26-osdi-vtc.pdf)

固定源码 `d0b4a41071b666978aec9422af314677c690a93e`：

- [`layout.py`](https://github.com/ADAPT-uiuc/VTC/blob/d0b4a41071b666978aec9422af314677c690a93e/torch/_inductor/vtc/layout.py) 的 `VirtualLayout` 含多个 Segment；segment 指向真实 tensor，地址由 strides/offset 和 floor-division bias 表示。生成 `load_v/store_v` 代码。
- `analysis/deltas.py` 组合 reshape/permute/slice/expand 等映射。
- [`points_to.py:168`](https://github.com/ADAPT-uiuc/VTC/blob/d0b4a41071b666978aec9422af314677c690a93e/torch/_inductor/vtc/analysis/points_to.py#L168) 的公开版本先按 TYPE_I、元素数量和冲突集合贪心；约557行的 matmul decomposition gate 在需要时比较实测。**不能把论文的“边际收益+重 profile”直接当作每一条公开代码路径的精确描述。**

**借鉴**：明确区分 view 与新 allocation；消费者改索引、producer 直写、物化分别作为候选。**需补足**：SDA kernel 未必能接受任意间接/分段地址；一次虚拟化可能增加 descriptor、破坏 burst 或增加核内指令。保留实体转换作为竞争候选。

### 2.4 Linear Layouts：适合做布局代数与转换推导层

Triton 的 Linear Layouts 将硬件坐标位映射到逻辑 tensor 坐标位，使用 F₂ 基向量、XOR、composition 和（伪）逆统一描述 blocked/swizzled/distributed layout。[论文 v5](https://arxiv.org/html/2505.23819v5)

固定 `triton-lang/triton@b7f425d51c5d8d3c489a4e878bb08e497cbf6cc8`：

- [`LinearLayout.h:24`](https://github.com/triton-lang/triton/blob/b7f425d51c5d8d3c489a4e878bb08e497cbf6cc8/include/triton/Tools/LinearLayout.h#L24) 明确方向是 **hardware location → logical index**；不是所有 layout 都一对一，复制可表现为多个物理坐标对应同一逻辑元素。
- `A.invertAndCompose(B)` 求 C 满足 `B(C(x))=A(x)`。若 B 可逆，即 `C=B⁻¹∘A`；非单射时源码按约定选代表，不能把普通逆公式无条件使用。
- [`ConvertLayoutOpToLLVM.cpp`](https://github.com/triton-lang/triton/blob/b7f425d51c5d8d3c489a4e878bb08e497cbf6cc8/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp) 通过布局复合推导 shared-memory store/load 等转换。
- [`RemoveLayoutConversions.cpp`](https://github.com/triton-lang/triton/blob/b7f425d51c5d8d3c489a4e878bb08e497cbf6cc8/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp) 已做 anchor 布局传播、冲突消解和 backward rematerialization。不能说 Triton 只有布局表示、没有布局优化。

**借鉴**：规则子域内做地址和数据所有权等价判断、转换推导、连续性/复制分析。**Orbit 不应把所有数据表达强制变成 F₂**：普通整数加法的 carry、非2次幂尺寸、任意 slice/gather 不是无条件的位线性映射。用带 domain/mask 的 F₂ 子域，外加整数 affine/quasi-affine 或 segmented view；不支持的模式保留显式任务。

### 2.5 Tenon：布局搜索可以利用数学结构缩小空间

Tenon 将 workload、target 和 cost 分开；target 声明层次单元、存储、合法 op/move；有限调度候选通过合法性和生成检查后由完整程序成本排名。它已涉及 placement、residency、传输和时间资源，不能误称“只优化静态布局”。[论文 §III](https://arxiv.org/html/2611.25636v1#S3)

其布局子问题用访问矩阵的 kernel 描述复用方向，以 locality chains 合并等价布局，通过 movement 下界进行分支搜索。全活跃域中，rank 给出每元素涉及的单元数；masked 域使用活跃集合计数并禁用不适用的 rank 下界。movement 最优与 runtime 最优并不等价，预算耗尽不宣称最优。[§IV、VI](https://arxiv.org/html/2611.25636v1#S4)

本轮检索作者/项目公开信息和本地目录，没有找到可核实的 Tenon 源码仓库，所以以上是**论文实现描述**，不是源码审计；不推断不存在公开/内部代码。

**最值得借鉴**：先按复用/局部性结构生成少量不同方案，合法性独立于成本，候选落到实际可生成程序。**对 Orbit 的改动**：用于跨核方案时保留不同 layout/copy/资源占用的备选，不仅留最低 movement；只有在严格相同边界状态下才做等价或支配裁剪。movement 下界不能直接当 makespan 下界。

## 3. SDA 上有人做过吗？有，而且覆盖不少

| 工作与证据 | 已做的相关内容 | 对 Orbit 的约束 |
| --- | --- | --- |
| [Dato](https://arxiv.org/html/2509.06794v1#S4) | VMG，bundle/chain 的有界搜索；kernel layout contract；pack/transpose 规范化、DMA folding；multicast、coalescing、端口调度 | 不是只有 R/S，不能把这些机制本身当空白 |
| [MLIR-AIR](https://arxiv.org/html/2510.14871v1#S7.SS4) | 异步依赖图、ping-pong、channel merging 复用 DMA/端口；MemRef splitting 开放并行数据通路 | “显式时间/通信”“buffer/channel 复用”已有直接 SDA 先例；可以作为 Orbit lowering 和单项优化基线 |
| [TileLoom v2](https://arxiv.org/html/2512.22168v2)（早期 TL） | Triton tile-grid 的时空映射；按 affine index 识别复用；枚举 broadcast、load hoisting，检查 buffer footprint；模型排序后 top-k 上板。评价含 Wormhole、Blackhole | 与“task placement + 数据复用 + 容量 + 通信成本联合”直接重叠，应为强对照 |
| [Spatial](https://csl.stanford.edu/~christos/publications/2018.spatial.pldi.pdf)、[官方 memory 指南](https://spatial-lang.org/perf) | affine banking、为读访问复制 memory、buffering 和调参，面向 FPGA/CGRA | “bank-aware copy”及共享/复制取舍本身已有先例 |
| [SARA](https://hongyu.nl/assets/images/SARA_Scaling_a_Reconfigurable_Dataflow_Accelerator.pdf) | 虚拟 compute/memory units、依赖/credit 协议、分割和资源映射，面向 Plasticine | 数据和计算分离表示、显式内存一致性也不是新概念 |
| [Stardust](https://weiya711.github.io/publications/cgo2025-stardust.pdf) | 稀疏 tensor format 和 schedule，按访问选择 DRAM/SRAM/FIFO/register，插入 allocation/transfer，目标 Capstan | 数据表示可驱动后端实现；其声明 scope/调度及推导细节需与我们的自动选择域区分 |
| STREAM：见本地固定版本审计 | CT placement/scheduling、邻居共享及有限 layout/传输成本选择 | 不再使用“完全没有 layout”“不建模相邻 tile”等宽泛说法 |

### 3.1 两项本轮源码核实

**Dato/Allo 当前实现比“函数跨度”一句话更丰富。** `cornell-zhang/allo@cd4522690c49caea31ca34b6e1776768470902bb` 的 [`mapping.py:248`](https://github.com/cornell-zhang/allo/blob/cd4522690c49caea31ca34b6e1776768470902bb/allo/backend/aie/mapping.py#L248) 已有 `LiveDTensorTile` 的 token、first_use/last_use 及共享接口分组。 [`mlir_codegen.py:2289`](https://github.com/cornell-zhang/allo/blob/cd4522690c49caea31ca34b6e1776768470902bb/allo/backend/aie/mlir_codegen.py#L2289) 管理可用 shim BD 集合；约2448–2464行等待 output DMA guard 后回收相应 BD。论文 §6 的 function-span approximation 是版本明确的描述，不可推广成“当前 Dato 没有生命周期或 BD 复用”。这不等于已经验证任意核内 read-complete 的最细粒度联合搜索。

**TileLoom 有可读的实际候选生成。** `ecolab-nus/loom-dataflow@faa810f840f077b8542924a61e2d68fceccc7aa1` 的 [`analyze_reuse.cpp`](https://github.com/ecolab-nus/loom-dataflow/blob/faa810f840f077b8542924a61e2d68fceccc7aa1/lib/passes/loom-opt/src/analyze_reuse.cpp) 按 iterator 依赖标记 spatial/temporal/sequential reuse；`hoist_block_loading.cpp` 克隆 function 生成 hoist 变体；`mapping_prioritizer.cpp` 用 parallelism、reuse volume/access count 给映射排序。本轮不是所有 pass 的完整审计，不能据此断言其绝不支持某种跨 kernel 扩展。

所有读取过的 19 个源码文件及固定 revision 见 [manifest](orbit-sda-data-motivation-20261201/source-manifest.json)。

## 4. Orbit 的抽象应该怎样发挥作用

### 4.1 把优化对象定义为“一个值的多种物理实现”

继续使用一张权威 ProgramGraph，而不是另造一个只有性能信息、丢失 source/version 的图。

```text
LogicalValue = (source identity, region, version, dtype)
View         = (base logical value/copy, consumer-index map, domain)
PhysicalCopy = (logical value, layout, memory, allocation, creator, users)
Action       = (implementation, reads, writes, completion events, resources)
```

消费者需要逻辑元素，但可以接受多个经过验证的布局和访问实现。一个转换边的实现菜单可包含：view、producer 直写、consumer 改索引、DMA 转换、CPU pack、NPU pack。它们具有相同数据语义，却有不同 task、allocation、时间和资源影响；不允许把未实现的选项计成零成本。

这里可以自然表达：同一个 W 的 row-major 与 packed 两个只读副本；pack 在 CPU 或 NPU 发生；其中一份由多个消费者共享；另一个消费者在之后重建；下一次调用继承仍有效的副本。状态更新产生新版本，旧 packed copy 不能冒充新值。

**抽象的实际优势**应体现为一个可组合接口：新增数据实现时可以自动参与现有 task tiling/placement/fusion/replication 搜索，并触发一致的依赖、容量、时间和代码生成检查。仅仅多几个字段不是贡献。

### 4.2 布局层借 Linear Layouts，跨布局计划留在图层

`LayoutMap` 用 tagged representation：F₂ map / affine-quasi-affine map / segmented map，附 domain、alignment、padding、alias 契约。每个 supported subtype 必须有 canonicalize、compose、coverage、equivalence、address bounds、lowering checks。

F₂ 子域可采用 `physical→logical` 约定，转换求满足 `Ldst(C(u))=Lsrc(u)` 的关系。对于多个源副本，不应简单用伪逆固定的最小地址选择读源；这会把有成本的来源选择隐藏起来。应把可合法读取的 source copy 暴露给上层搜索。

已测 FFN 的 `j=56` 不是2次幂：可将规则内块用 bit-linear 表示，外部块坐标用整数映射，或带显式 mask 的扩展；不能把 padding 引入的资源/成本当成免费。

### 4.3 用读写事件描述生命周期，避免无界逐时刻展开

需要分开：allocation 预留期、数据有效期、最后读取完成、DMA in-flight、BD 配置存活、FIFO credit/lock 使用期。复用地址要求所有旧读者和在途读取完成；BD 是否可回收则由实际循环/重编程协议决定，不能从 payload 释放自动推导。

任务可提供可选的 access phases，例如 `read X complete → compute on registers → write Y complete`。只有后端实现和同步协议确实暴露该边界才允许提前释放。无此契约，保守持有到任务结束。

以事件偏序、区间和周期模板表达时间；稳态循环需要保留 prologue/period/epilogue 与跨迭代活跃状态。FIFO 的 token/credit 平衡、背压及死锁不能仅由一般 NoOverlap 约束证明；选定 pipeline 必须有后端协议验证或有界/结构性进度检查。

### 4.4 当前代码基础与缺口

- [`ProgramMapping.h`](/home/shiran/project/orbit/include/Taskflow/ProgramMapping.h)：已有 region/version/copy/allocation、consumer、lastUsers、跨调用状态；可作为物理表示/动作的身份基础。
- [`ProgramGraph.cpp:1286`](/home/shiran/project/orbit/lib/Taskflow/ProgramGraph.cpp:1286)：当前通用校验仍限制 row_major。新增字符串不等于扩展了后端能力。
- [`ProgramRegionSearch.h`](/home/shiran/project/orbit/include/Taskflow/ProgramRegionSearch.h)：已有重叠窗口、compound cover、完整 evaluator 和预算；适合接入多种数据动作。
- [`ProgramEGraph.h`](/home/shiran/project/orbit/include/Taskflow/ProgramEGraph.h)：已有源语义约束的等价类。适合放经过证明的 view/转换等价，不适合按性能猜测合并有不同版本/效果的节点。

上述是可借用基础；typed layout、通用转换 lowering、读完成契约和完整资源生命周期搜索尚未因此自动具备。

## 5. 具体搜索方案

1. **构建 executable baseline 和数据需求图。** 按 region/version 聚合同值消费者，收集兼容 kernel/layout、合法 memories/routes 和实测/模型成本；模型未知与不可执行分别标记。
2. **从访问关系生成有限候选。** 规则块用 Linear Layouts/Tenon 式复用方向缩小空间；沿 producer-consumer 传播兼容布局；VTC 式 view/物化替代；按 consumer cluster 提共享、复制、multicast。保留原实现。
3. **用 compound action 修改图。** `(tile,layout,转换实现)` 或 `(新副本,consumer binding,释放与执行顺序)` 一起修改，避免只能经过无收益/非法中间态。窗口跨 task 边界，不能切掉外部读者和持久状态。
4. **先便宜检查，再调度。** 版本/覆盖/地址/路径/能力检查；容量必要下界；事件级 list scheduling 提供 incumbent；热点区域才使用 bounded CP-SAT/MILP 优化具体 interval/resource 约束。预算耗尽返回 unknown/已知可行解，不称 infeasible 或 global optimum。
5. **完整图排名和修复。** 重新计算所有受影响用户、allocation 生命周期、资源竞争、CPU packing、配置和输出交付。不同 boundary state 的候选不能用局部最少 bytes 或单独 latency 支配删除；不同 movement 的代表应能进入时间评价。
6. **小数量候选 lower/compile/profile。** 核查实际 DMA/BD/locks 与图一致，检查全输出，再实测目标场景。将模型排序错误反馈给访问形状和争用成本，不把拟合等同跨场景验证。

Tenon 的 locality-chain 商空间是布局子问题的良好参考，但 SRAM bank/NoC 路径的物理编号可影响时间，不能仅因 movement 相同就把所有物理布局视为时间等价。

目标为声明场景的完整输出 makespan（或明确的吞吐/SLO），受容量、数值和硬件限制。调用数 N、冷热状态和权重版本必须成为场景输入；不要只最小化新增字节，也不要假定权重无限复用。

必须与 staged、alternating 搜索比较。在当前 [v21 实验](/home/shiran/project/orbit/docs/taskflow-data-reuse-v21.md) 中，它们有时追平或胜过 joint。所有策略用相同候选、后端、原始评价次数和墙钟预算；先区分“新增可执行候选的收益”和“更好搜索策略的收益”。

## 6. 已做的 motivation 与下一步最小实现

[完整例子、代码、参数和图](orbit-sda-data-motivation-20261201/README.md)：

| 例子 | 证据等级 | 结果与含义 |
| --- | --- | --- |
| A：FFN packed layout | 已有硬件实测，本轮复用 | 同为793 MiB逻辑流量，热态时延下降约21%；访问形状影响供应等待 |
| B：packing 跨调用 | 以实测参数做条件外推 | copy-only 第8次摊销；保留校验 hash 则26–28次；布局策略依赖 setup 和生命周期 |
| C：共享还是复制 | 新增可穷举合成模型 | d=2 时18→12；d>8则共享更好。copy、消费者读源与顺序要联合选择 |
| D：最后读取与任务结束 | 新增可穷举合成模型及数值 oracle | 同一个 SRAM allocation，合法读完成释放使13→10；需要真实核内契约 |

![Motivation](orbit-sda-data-motivation-20261201/motivation.png)

建议实现范围先严格限定为静态只读权重和明确 consumer contracts：

**P0：跑通两种实际物理表示。** 用现有 FFN 原布局/packed 布局实现 `LayoutMap + Copy/Transform contract + checker + lowering`。把 CPU pack、persistent allocation、权重版本和 N 次调用边界纳入图；搜索选择原布局或预打包。报告图构建、候选生成、求解、编译、setup、稳态/完整序列时间。

**P1：让 layout 与共享/复制发生实际冲突。** 选择两个共享 X 的消费者，登记合法共享/复制或 multicast 路径，至少一个消费者有两种可执行 layout/kernel。扫描 SRAM 和放置，观察最优策略变化；与固定布局、layout-only、reuse-only、staged、alternating 对照。没有合法邻居直读时使用真实后端支持的 memtile/FIFO 路径，不伪造硬件共享。

**P2：最后读取事件优化。** 先实现一个确实能暴露 read-complete 的 kernel/pipeline，测量释放、同步与覆写。buffer、channel、BD 的复用分别验证。以 AIR 的已有 merging/splitting 及 Dato 的 epoch/BD 回收作为比较，而非仅和“从不复用”比较。

**P3：跨算子/跨调用整图。** 将前述有限动作组合到更大的 FFN/attention 图；保留 source、边界值和状态版本。Qwen 失败组的19对12是值得验证的真实诊断，但尚未证明这些优化能修复，更不是已有端到端成功结果。

最终论证应是：**同一份 source-bound 数据与任务抽象，使多个独立阶段难以协调的决定可共同选择，并在有限存储/通信/同步资源下产生经过验证、场景自适应的执行计划。** 是否形成足够研究贡献，要靠更强对照和真实组合案例，而不是先宣布所有相关工作都没做。
