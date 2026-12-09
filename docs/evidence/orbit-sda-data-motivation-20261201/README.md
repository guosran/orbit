# Orbit：数据决策的 motivation examples

2026-12-01。本目录是可复现的小例子与图，**不是新上板结果，也不是已实现的 Orbit 优化器**。

![Motivation](motivation.png)

## A：同样的逻辑流量，不同的访问形状

复用[已有完整五算子 SwiGLU 板测](../stream-swiglu-board-profile-20261201/README.md)。两个输入分布的热态耗时分别从 23.4913/23.5429 ms 降为 18.4748/18.4766 ms，下降约 21.4%/21.5%。算术、core/FIFO 程序及 down 路径不变，逻辑搬运量均为 793 MiB；改变的是 front 权重外部布局与匹配 DMA。

一个 K512×N64 的 BF16 staging 块，原布局包含 512 个 128-byte 连续段；packed 布局为连续 64 KiB。**这是连续访问段的变化，不是从 512 次 DMA launch 变成一次**：原来的多维 strided DMA 也可能由一个 descriptor 发出。Python 检查真实形状中该 staging 块的全部地址，并用缩小后的整数矩阵验证 packing roundtrip 和矩阵乘结果。

它说明成本需要考虑访问形状，不能只有 bytes/bandwidth。但不证明 STREAM 完全没有形状成本，也不证明物理重排首次出现；准确结论是这次搜索没有包含该 blocked packing 候选。真实 Qwen layer-0 HIGH 已有同类负对照没有显著收益，须保留。数值边界、MEDIUM 的 cancellation-stress 限制及完整计量边界见原报告。

## B：同一份 packed 权重，调用次数改变是否值得生成

图用两个 profile 的代表热态时间的中位数，构造明确的串行简化模型：

`net_saved(N) = N*(23.51709075 - 18.4757285) - setup_ms`。

- 六次 copy-only packing 成本为 35.97–38.59 ms，在该模型里均从第 8 次调用开始获益。
- 若保留实验脚本的 SHA256 验证，packing+hash 为 128.99–141.10 ms，阈值改为 26–28 次。
- 同时保留原布局时，两个 packed 权重额外 payload 为 224 MiB，此外还有临时空间和 BO。

曲线是**实测参数驱动的外推**，不是新的 N 次冷启动实测；假定其它初始化成本相同，未计不同 upload/download、权重版本变化、额外内存限制或跨请求并发。它支撑在图中表达初始化 task、持久副本、版本和使用次数。首轮上板验收应测量 N=1/2/4/8/16/32 完整序列，并把 setup/output delivery 一起计时。

## C：少搬一次数据，可能增加总时间

这是独立的合成资源模型，不声称模拟某款 AIE 的真实端口。X 初始在 bank0；A、B 分别在两个 core 上执行。每个消费者的读取阶段占自己的 core 和读 bank 8 个时间单位，后续计算占自己的 core 2 个单位。bank 是独占服务资源。可选 DMA 将 X 复制到 bank1，耗时 d，同时占 DMA 和两个 bank；复制完成后 B 可从 bank1 读。读阶段可代表多次遍历，d 不要求等于 8。

- **共享**：两次读取必须串行，最短 `Tshare = 2×8+2 = 18`，一个 live copy。
- **复制**：最优先复制，再让两次读取并行，`Treplica = d+8+2`，两个 live copies。
- d=2 时 18→12；d=8 时相同；d>8 时共享更快。
- 没有容纳第二个副本的空间，或不存在合法复制路径时，复制候选不可行，不能仅按预测时间选择。

脚本枚举共享的 6 个、复制的 10 个拓扑优先序，用可插入空闲区间的事件调度生成方案；结果与 bank 工作量和依赖路径给出的下界相等，因而在**声明的有限资源模型**中达到最优。d=1..16 全部验证。

这里必须联合改变 `生成副本 + B 的副本绑定 + 执行顺序`。只添加 copy 而不改变 B 的读源不会获益；只改读源而不生成副本则不合法。该例支持 compound action，不能当作与 TileLoom/Dato 的性能对照：它们也有广播、复制及资源感知能力。

## D：数据最后一次读取结束，可能早于整个 kernel 结束

另一个合成模型：唯一的可复用 SRAM allocation 初始装着 X；A.read 在 [0,1) 将 X 读入单独的寄存器快照，A.compute 在 [1,10) 只用快照。独立的 Y.load、B.read、B.compute 各耗时 1，Y 要复用 X 的 SRAM allocation。

- 若按 A 的整个函数跨度保留 X，Y.load 从 10 开始，完整结束为 13。
- 若契约证明 A.read 后没有 SRAM 读者，Y.load 可在 1 开始，B 在 4 完成；完整结束仍由 A 决定，为 10。

脚本枚举两种依赖图的优先序，校验资源不重叠，并执行带 allocation 覆写的整数数据 oracle；两种输出相同。图保留 A 的寄存器快照，**不是凭空让 X 消失**。如果 kernel 在计算阶段仍读 SRAM，或者 DMA 还在读 X，提前释放就不合法；若后端不能暴露 read-complete 信号，该候选不可用。X/Y 的形状和存储需求相同，未改变总算术工作。

该例说明读完成契约的价值；不证明 OLLA、AIR 或 Dato 无法表达它，也不证明只改一个 lastUsers 字段便能在当前 NPU 上实现。下一步必须提供真实核内 read-complete/锁释放实现，计入同步成本，再上板。

![Model schedules](model-schedules.png)

## 如何组成论文中的论证

A 提供真实存在且足够大的优化机会；B 说明同一优化的收益依赖生命周期和调用场景；C 反驳以最少副本/搬运量作为最终目标，并展示联动动作；D 说明任务粒度与读写完成粒度影响可行并发。A–D 单项均不能独立证明新颖性，组合也不能仅靠这些例子宣布无人做过。

更强的下一步实验：一个源绑定的多消费者子图，至少两个布局实现和两种副本组织；扫描可用 SRAM、消费者映射、调用次数，显示最优策略发生变化。让固定布局、layout-only、reuse-only、staged、alternating 和联合搜索共享相同候选及后端实现。分别报告可执行候选覆盖、搜索预算、端到端时间、实际内存/传输资源峰值，以及模型误排序。

## 复现

```bash
/tmp/orbit-stream-bottlenecks-v2/venv/bin/python docs/evidence/orbit-sda-data-motivation-20261201/examples.py
```

只依赖 Python、NumPy、matplotlib；没有求解器依赖。`results.json` 保存全部小模型参数、最优调度、枚举数、校验结果、测量输入 SHA256 和脚本墙钟。`motivation.pdf`、`model-schedules.pdf` 为可导出图。`source-manifest.json` 是配套实现调研的固定版本来源清单，不表示执行过这些外部系统。
