# STREAM 数据重排决策边界复核（2026-12-01）

结论：**论文 WACO 没有把物理布局/packing 作为独立优化决策；当前官方代码已经有布局推导、局部选择及访问形状成本，不能写“STREAM 完全没有考虑数据重排”。** Orbit 应以更丰富的分块布局候选、转换成本和跨调用副本生命周期联合决策为待验证方向。

## 证据来源与范围

论文为用户提供的 `/home/shiran/.codex/attachments/0ce8a998-5742-421b-a083-dbfcfeccef8b/Stream.pdf`，复核 §III-C/D 与 §V-C/D，尤其印刷页 245 的常量、变量与约束。`paper-extracted.txt` 为本轮提取副本；pdftotext 对 PDF 某个压缩块报格式警告，所引用的正文与变量列表已正常提取，未据图像缺失作否定判断。

代码固定到 `51e444e307a4a3c1b2e49dae9c3088741894edd8`；本轮 `git ls-remote` 返回相同 HEAD。重新从官方 raw GitHub 下载七个关键文件，并逐字节核对实验所用 `/tmp/orbit-stream-bottlenecks-v2/upstream` 副本，全部相同。下载 URL、时间与 SHA256 保存在 `source-manifest.json`，原文件保存在 `source/`。结论不自动覆盖未来提交。

## 论文到底优化什么

§III-C/D 描述 CT 粒度、依赖、ZigZag 核内 spatial dataflow 和 temporal mapping（loop order、tiling）。循环执行顺序不等于选择外部内存中 tensor 元素的物理地址排列。

§V-C 的 p 是 K 维跨核并行度；§V-D 的基础变量是 CT/core/slot assignment、parallelism one-hot、idle-start/end，其成本常量包括 Wip、Cj、依赖、Lijp。没有布局候选变量、显式 pack task、原/packed 权重副本共同保留与跨调用初始化摊销。因此可以写：**论文呈现的 WACO 优化域不包含显式物理布局/packing 决策**。不扩大为作者其它实现或所有内存优化均不支持。

## 当前代码明确包含哪些能力

1. **物理轴顺序和连续访问长度。** `stream/cost_model/layout.py` 的 `Layout.order` 表示原 tensor 的轴排列，`strides`、`access`、`contiguous_bytes` 计算 strides、DMA walk 与连续段字节数。`transfer_stream` 根据两端速率在 gather/scatter 访问顺序中选择较快者。
2. **参数预打包假设与副本布局选择。** `CopyLayouts._choose` 对参数输入使用消费者所需布局；`_wanted` 在消费者冲突时依 first reader；`_copy` 对中间副本比较 source layout 与 desired layout，按入/出传输成本局部取最小；同一内存内不移动则保持原布局。这已经是受限布局选择，不能因为没有独立 MILP layout 变量就说没有选择。
3. **访问形状进入成本。** `space.py:shared_cycles` 使用 `layouts.runs` 和 bandwidth efficiency；`side_rate` 也按连续段长度调整有效带宽。此前“可能只按总字节/带宽估算”的解释不能作为该版本的事实。
4. **后端布局转换。** `convert_stream_to_aie.py` 根据 kernel operand layouts 插入、传播 layout casts，并将 producer/consumer layout 转成 DMA/FIFO 的访问描述。编译器具有 tiled-strided layout 支持；不能以代价模型 `Layout.order` 的限制推断整个后端只能行列转置。
5. **已有测试。** `tests/test_data_layout.py` 包含参数 packing、转换端选择、中间布局、行优先输入/输出、连续段与带宽、multicast 等测试。本轮阅读并保存测试源码，没有另跑全套测试；源码行为证据不等于新的端到端物理验证。

固定提交链接：[布局选择](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/stream/opt/allocation/constraint_optimization/layouts.py#L18)、[布局成本](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/stream/cost_model/layout.py#L18)、[求解变量](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/stream/opt/allocation/constraint_optimization/formulation.py#L22)、[布局测试](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/tests/test_data_layout.py)。

## 与本次 SwiGLU packing 的具体区别

原权重是 rank-2 的 `W[k,N]`。本次变换把 N 分解为 `256*j + 64*c + n`，产生 `P[c,j,k,n]`，物理 offset 为：

```
packed_offset = ((c * 56 + j) * 4096 + k) * 64 + n
c = (N // 64) % 4; j = N // 256; n = N % 64
```

这不是原 rank-2 轴的简单置换。以 k=1、N=0 为例，packed offset=64，原行优先 offset=14336，原列优先 offset=1。对原 rank-2 tensor，`Layout.order` 只能排列现有两个轴；需要引入轴拆分、布局物化与匹配 DMA 的候选，才可能表示并搜索这一全局 blocked packing。已检查的 `CopyLayouts` 候选生成不会自行生成这种轴分解。

`DecisionVariables` 主要是 tensor placement、transfer route、reuse stop/single buffer 与 slot latency，`CopyLayouts` 缓存规则推导的布局，而不是为所有布局建立全局联合选择变量。参数 packing 被假定提前完成，所检查路径未包含 CPU packing task 的初始化时间、原/packed 权重共存选择及 N 次完整调用的摊销目标。这里说的是跨调用 packing 生命周期，不否认现有代码的片上复用层级和容量建模。

所以本次正例说明的是：**已运行的原生候选域未自动产生这种 blocked weight packing，而人工补入后端可执行的布局变换取得约 1.27× 稳态加速。** 它没有证明当前 STREAM 不建模访问形状，也没有定位这次具体校准参数的误差；应将候选覆盖不足、成本校准误差和执行 lowering 分开。

## 写入 Orbit 的候选研究问题

联合选择：计算分块/映射、物理布局（含轴分解与 blocked packing）、转换执行位置与成本、不同布局副本的共存/释放，以及跨调用复用。以完整成本与容量合法性决定是否生成 packed 副本，而不只是描述 data 在哪个 memory。

相对该 STREAM 版本，区别重点是候选表达与联合决策范围；不是“首次考虑布局”或“首次考虑搬运连续性”。是否构成更广泛的新颖性，需要与专门布局优化和预打包工作比较；相关工作由独立 subagent 调研。
