# Orbit 数据优化机会：相邻内存、生命周期与物化（2026-12-01）

本轮核查范围：固定 STREAM `51e444e307a4a3c1b2e49dae9c3088741894edd8` 的 AIE2 topology、placement 与资源约束源码；既有 Qwen 不可行报告；官方 MLIR-AIE 文档；OLLA、Checkmate、VTC 一手论文。以下是有证据支持的优化方向与实验建议，不是已实现能力或新颖性证明。本轮没有重跑 Qwen 或修改硬件预算。

## 相邻 tile：STREAM 已建模，但不等于任意存储借用

`AIE2Namespace.shares_memory` 明确识别 Manhattan 距离为 1 的计算 tile。注释说明方向性地址可达性通过 FIFO 两端选择处理，所以该共享关系采用对称测试；不能把它解释成任意 core 可任意读写邻居全部资源。

`DecisionSpace.choice_shares_memory` 对符合条件的 COMPUTE_TO_COMPUTE 非 broadcast transfer 判为共享内存，在相关成本路径上不消耗链路搬运或 DMA channel。因此“STREAM 未建模相邻访问”不成立。与此同时，`mapping.py:placements_of` 给 ComputationNode 的 operand placement 来自已分配 core 的 `memory_of(core,role)`；识别两个端点可共享内存，不等于为一个固定计算 task 的每个 operand 独立枚举所有相邻 SRAM。

官方 MLIR-AIE 文档支持在合法邻近共享内存上通信，但 buffer placement、锁同步和方向性可达性仍须符合具体 target：[ObjectFIFO 与共享内存](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-2/section-2a/)。这只能提供可用机制，不能直接证明当前 Qwen 图可通过借邻居资源求解成功。

## 19 对 12：是当前映射/预算约束，不能当物理硬件定理

当前 `aie_tile.yaml` 的 `max_object_fifo_depth:12` 同时被 `AIE2ObjectFifoDepth` 和 `AIE2BufferDescriptors` 作为约束边界。故先前“硬件只有12个descriptor”的口头表述应修正为“当前 STREAM 硬件配置/模型将预算设为12”。本轮没有证明这个值等于芯片 BD 物理总数；也没有理由绕过合法资源检查直接增大它。

`BufferDescriptors.build` 按每个 tensor 的 holdings、copy 数与 reuse-stop 累加描述符需求，随后施加 memory 总预算；所检查公式没有对任意不同 tensor 做按起止时间的 descriptor-ID 分配/复用。它考虑了 tensor 的分块与复用层级，不能说完全没有复用，但这不同于任意 tensor 间精确时间复用。

Qwen 报告列出32个计算 core本地内存都超出预算；只把同等压力平移到邻居未必有帮助。需要分别验证：是否消除重复副本、是否减少传输、是否改变任务分工、是否允许已完成传输的资源安全重用。邻居 SRAM 的可访问性本身不会自动增加本 tile 的 descriptor 槽位。

[已下载并核对官方源码](stream-neighbor-memory-audit-20261201/manifest.json)；[原 Qwen 诊断](stream-qwen3b-fusion-20261201/diagnosis.md)。

## 除重排以外的决策空间

| 方向 | 具体选择 | 可用的小例子 | 需计入的代价与验证 |
| --- | --- | --- | --- |
| 共享数据或复制数据 | 两个消费者直接读同一份合法可达副本，或各保留一份；配套改变task placement | SwiGLU 的 gate/up 共用 X；Q/K/V 共用 norm 输出 | 共享带来的bank/端口争用、消费者错峰、锁和最后读者；复制可能增加并行度，不能一律去副本 |
| 缩短存活期与资源复用 | task顺序、buffer区间、descriptor/FIFO生命周期共同规划 | RMSNorm展开链、残差fan-out、两个先后执行的分支 | 旧读者和DMA必须完成；环形复用与BD重编程有额外限制/开销，不能仅算区间不重叠就认定可执行 |
| 避免物化 | view/index map、producer直接写目标布局、consumer直接按目标索引读取，或真正copy | split/concat/transpose链，连续KV更新 | 有些view不能由现有kernel/DMA表达；非连续访问可能更慢；别名与版本证明；必须计入双方访问成本 |
| 多消费者的传输合并与驻留 | 独立copy、multicast、共享staging、一次读后多个消费 | gate/up的X，多个head共享同一块K/V | 传输树/共享端口、额外驻留和同步；当前STREAM已有broadcast/multicast建模，差异应是与完整副本生命周期联合选择 |
| 预取时间与分块大小 | 何时搬、搬多大、保留多少个buffer、是否与计算并行 | 本次FFN权重供给、下一层权重预取 | 预取太早占容量，太晚使core等待；大DMA可能阻塞临界小DMA；overlap本身也已有工作 |
| 保留、溢出或重算 | 保留大中间值、写回再读，或之后重做便宜纯计算 | 残差分支旁的cheap pointwise结果、可重算的索引转换 | 输入副本仍须有效；不能随意改变归约顺序、精度、RNG或副作用；比较完整执行时间而不是只减少字节 |
| 访问位置与bank组织 | 副本位于哪个memory/bank、padding、不同数据错开bank | 同时读取X/W或两个消费者访问共享数据 | 地址/对齐、单bank冲突、DMA与core争用；本版STREAM已有bank约束，须比较候选自由度与成本校准，不称全新机制 |

更通用的抽象是“一个逻辑值可以有多个带布局、位置、有效期的物理副本；消费者可在合法副本、视图或重新生成路径中选择”。动作包括生成、转换、共享、传输、保留、覆盖和释放，而不是只有一个位置标签。

## 已有工作与研究边界

- [OLLA](https://arxiv.org/abs/2210.12924) 已联合优化 tensor 生命周期和内存位置；不能把 lifetime+placement本身称为首创。其论文针对训练内存使用；与AIE DMA资源/多存储层级的完整对应仍须审计。
- [Checkmate](https://proceedings.mlsys.org/paper_files/paper/2020/hash/0b816ae8f06f8dd3543dc3d9ef196cab-Abstract.html) 研究训练中的tensor rematerialization；“以计算换内存”本身已有先例，不等于所有推理实例重算都有收益。
- [VTC原文](https://charithmendis.com/assets/pdf/26-osdi-vtc.pdf) 以virtual tensor和index mappings避免算子间物理数据搬运，并选择有收益的virtualization。view/虚拟tensor消除copy不是空白。
- Dato已有物理layout与DMA folding，并用函数跨度保守近似lifetime，见[前一轮调研](orbit-data-layout-related-work-20261201.md)。STREAM也已有片上复用、共享内存、布局和通信约束；Orbit应围绕具体联合选择和执行正确性比较。

## 优先实验

1. **先查Qwen首个失败融合组的真实资源峰值**：复用已存图与诊断，建立每个副本和传输的首次定义、最后读者及同步完成事件；分别报告静态分配需求、可证明的同时活跃峰值和重新编程开销。检查邻居共享/中间物化消除能否减少具体资源。未完成前不承诺能把19降到12。
2. **再做双消费者图**：同一个X送入gate/up，比较两次独立搬运、一个共享buffer、multicast+两份buffer。分别改变消费者开始时间、tile位置和内存预算，验证优化器是否会在共享节省与争用之间选择，而不是永远copy或永远共享。
3. 对照包括现有STREAM映射、单独布局优化、单独生命周期优化和联合选择；测完整数值、端到端耗时、字节、buffer/BD/channel峰值、等待与初始化开销。

“重排成一次DMA”应更准确说成“让目标块以更高效的连续/规则访问方式传输”：一个descriptor也可能执行大量有stride的访问，一段连续数据也可能因长度/维度限制需要多个descriptor。搬运体积、访问形状、命令开销和队列竞争应分开建模，不能把所有架构都概括成一次访问必然更快。
