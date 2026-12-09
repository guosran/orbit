# Orbit 与 STREAM 联合搜索调研和实验结论

更新日期：2026 年 12 月 9 日。

**当前结论：固定算子图上的计算分配、计算位置、数据位置和图变换联合搜索，是可继续验证的方向。固定图处理不断更新的 KV cache 已有最小板上验证；联合搜索能否稳定提高完整应用性能，尚未做实。**

STREAM 已经有较完整的分块、放置、融合、存储和通信建模，并有真实 AIE/NPU 代码生成能力。不能以“它不考虑数据驻留”“它不支持异构计算”或“它原则上不能处理 KV cache”作为我们的贡献。当前缺少某个执行接口，也不等于抽象表达不了。

本文汇总本轮对话的研究判断、实测结果、代码审计、已修正的说法和后续判定标准。结果按实际测量范围解释：单算子不等于完整模型，建模支持不等于生成代码，生成代码不等于上板正确，上板正确也不等于更快。

## 1 我们最终要解决什么问题

给定一张固定算子图，在执行之前联合选择四类决策：

| 决策 | 具体含义 |
| --- | --- |
| 图变换 | fusion、fission、tiling、replica、unrolling，以及合法的计算重排 |
| CPU 和 NPU 分工 | 明确某一个算子或合法拆分后的计算块在哪个设备执行 |
| NPU 计算放置 | 分配多少 PE、安排在哪些坐标，以及怎样组织并行与流水 |
| 数据组织 | 数据在哪块 memory、使用什么布局、何时搬运、缓冲多久、何时允许覆盖 |

提交、同步、布局转换和数据搬运必须进入图的依赖和代价模型。用户要求表达“哪个 op 在 CPU 上”，而不只是“把百分之多少工作交给 CPU”。如果允许 fission，也要落实到明确的计算块及其输入输出，不能只有抽象比例。

Qwen 只是目标 workload 之一。最终应检查完整应用，以及更大模型、更长上下文和更复杂的数据流；不能通过选一个有利的小算子就宣布方向成立。

用户不希望把“CPU 承担大量 K/V 投影”或“CPU 跑部分 MoE experts”作为大模型的主要动机。后续 LLM 例子应保持大矩阵投影在 NPU，寻找有实际依据的其他 CPU 工作或数据组织选择。这是研究范围选择，不是声称 CPU 在任何系统中都不能执行推理。

## 2 固定算子图是否足够

**对当前范围，固定图足够，不需要新增一套通用 runtime 管理系统。**

每生成一个 token，仍可以执行同一组操作：QKV 投影、RoPE、追加缓存、attention、输出投影、FFN。变化的是数据内容、当前位置和有效缓存长度。

例如，缓存 backing buffer 始终按最大 512 个位置分配。第一个调用使用前 15 条，下一次使用前 16 条。图、buffer 大小和编译产物都可以不变，由一个运行时数值告诉算子哪些位置有效。

固定图并不自动保证下面这些条件成立：

- 算子必须实际读取长度或位置参数，正确屏蔽未写入的缓存。
- 缓存写入与读取必须有正确依赖，不能在上一轮尚未读完时覆盖数据。
- 搜索出的异步重叠必须由执行接口实际支持；只在模型里重叠不算收益。
- 不同长度的实际计算量、搬运量可能不同，成本不能只由图拓扑决定。

因此需要的是一个把固定计划接到现有 BO、提交和等待接口的执行适配层。该适配层不等于重新开发通用缓存管理、动态请求调度或服务系统。

## 3 STREAM 已经能做什么

本轮源码审计绑定 STREAM 提交 `51e444e307a4a3c1b2e49dae9c3088741894edd8`。该提交在审计时通过 `git ls-remote` 确认为主分支；这里的结论不自动覆盖未来版本。

STREAM 已有融合组分配、分块、计算放置、数据搬运和容量相关建模，并能生成 AIE MLIR，进入真实 NPU 工具链。其通用硬件与映射抽象也不能简单描述成“只会全放 NPU”。[官方入门说明](https://kuleuven-micas.github.io/stream/getting-started/)、[映射说明](https://kuleuven-micas.github.io/stream/mapping/)。

本地实验使用 Ryzen AI 9 HX 370 的 XDNA2 NPU。审计到的 STREAM `whole_array_strix.yaml`、`npu2` 和 4×8 compute tile 路径针对同类 Strix NPU，不能把它当成仅在 FPGA 上做的工作。AIE 这个名字本身不足以判断具体产品，必须看设备配置和后端。[本地硬件及目标审计](evidence/joint-search-conclusions-20261201/hardware-scope.json)。

Softmax、SiLU 等非线性算子也不是因为名字就必须放 CPU。现有 AIE 路径已有相关实现；硬件支持某种指令、具体 kernel 如何近似计算、整段运行是否更快，是不同问题。

### KV cache 支持的准确边界

| 问题 | 当前审计结论 |
| --- | --- |
| 用已有 K/V 做一次 decode attention | 前端工作负载支持，可以只读有效前缀 |
| KV 按 head 或序列分片 | 有建模和测试 |
| KV 放置及通信代价 | 有建模，相关测试包括 TPU 类 HBM 配置 |
| Flash Decoding 的分段及合并 | 有相应建模与测试，不能说完全没有 |
| 每步追加新 K/V 并继续生成 | 内置示例和标准 AIE 路径没有完整接好这一生命周期 |
| 同一 AIE 程序接收动态有效长度 | 被审计的标准 attention 绑定主要由编译形状给出长度，未完整接入外部 valid_len |
| 图边界 KV 跨调用留在片上 SRAM | 当前 AIE codegen 明确拒绝图边界的 on-chip placement |
| 外部 DDR buffer 跨调用复用 | 不被静态 memref ABI 原理性排除，可以由调用端管理 |

内置 `build_kv_cache_decode_step` 输入已有 K cache、V cache 和新 Q，对静态有效前缀计算 attention，输出 context；它没有新 K/V 输入及更新后的 cache 输出。Slice/Gather 有前端表达，但不能直接等同于已提供对应 AIE kernel。Gather 的保守全轴依赖也不能当成精确 paged attention 已执行的证明。[图构建源码](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/stream/workload/models.py#L311)、[缓存测试](https://github.com/KULeuven-MICAS/stream/blob/51e444e307a4a3c1b2e49dae9c3088741894edd8/tests/test_decode_kv.py)。

实际运行了 9 项缓存访问和 attention 参考数值测试，全部通过；这些是软件测试，不是 AIE 板上连续生成验证。[测试日志](evidence/joint-search-conclusions-20261201/stream-kv-tests.log)。

**最重要的修正：这不是“STREAM 不能做 KV cache”，而是“其现成 AIE 实现尚未把某些更新、动态长度和连续执行接口完整接好”。** 可以通过新增绑定、外部调用代码等方式扩展，不能据此宣称抽象存在不可突破的边界。

另外，图边界输入从 DDR 搬到 AIE，不等于每次必须由 CPU 重新复制全部缓存。复用 DDR BO、减少 host 上传，以及跨 token 保留 AIE SRAM 中的数据，是三种不同能力。也不能把边界 placement 限制解读成融合组内部完全没有片上复用。[详细 AIE 审计](evidence/joint-search-conclusions-20261201/stream-kv-codegen.json)。

## 4 我们刚跑通的 KV cache 到底存在哪里

最小验证采用以下固定流程：

```text
CPU 的持久 KV 数组，位于系统 DDR
    ↓ 追加当前 token 的 K/V
CPU 整理成 NPU 所需布局
    ↓ 写入并同步供 NPU 读取的 DDR BO
NPU 搬入片上存储并执行 attention
    ↓ 同步输出
CPU 读取结果
```

缓存没有跨 token 常驻 AIE SRAM。CPU 持久数组、DDR BO 和 NPU 片上临时数据不是同一个存储层级；系统共享 DDR 也不意味着整理、同步和片上 DMA 免费。

当前复用的接口每次都会重新整理并同步整个 512 容量的 K/V，即使有效长度只有 17。kernel 会忽略无效位置，但该接口的传输范围没有随有效长度缩小。两个输入 BO 每次合计 TO_DEVICE 2,162,688 字节；验证接口还上传 10,240 字节的 NaN 输出初始化，再回读 10,240 字节输出。这些是接口调用范围，不是硬件带宽计数器结果。

因此，避免完整缓存的反复整理、减少不必要的传输，是可测量的后续机会；本次并没有完成这种优化，也没有证明它就是整模型主瓶颈。

## 5 固定图可行性的板上证据

验证采用既有 AIR attention 编译产物，使用 Qwen2.5-32B 的完整 attention 几何尺寸：40 个 Q heads、8 个 KV heads、head dimension 128、固定容量 512。输入是合成的、已投影并经过 RoPE 的 BF16 Q/K/V；不包含 QKV 投影、RoPE、FFN 或完整模型权重。

| 检查 | 结果 |
| --- | --- |
| 同一 ELF、同一组 BO、同一个 command 对象 | 全部复用，无需按有效长度重新编译 |
| 连续追加 | 两段分别经过有效长度 15、16、17，以及 510、511、512 |
| 总调用次数 | 8 次，包括复位和无效缓存扰动检查 |
| 输出数值 | 全部 40,960 个元素通过既有 rtol=0.016、atol=0.1 标准，零超差 |
| 非追加位置 | CPU 缓存前缀和未来位置保持不变 |
| 无效缓存扰动 | L=17 时扰动后续位置，输出逐位一致 |
| 状态复位 | 完成长序列调用后重放 L=17，输出逐位一致 |

这些结果证明“固定图、固定容量、变化有效长度”能够在现有 NPU 接口上执行。它们没有证明 32B 完整推理、更长上下文、设备侧 append、跨 token 片上驻留或搜索性能收益。

实验采用 `/tmp/npu.lock` 串行占用设备，结果由主执行者运行并核对；代码审计由其他 agent 独立进行，不应称作独立复跑。[板测结果](evidence/joint-search-conclusions-20261201/fixed-graph-board.json)、[复现脚本源码](evidence/joint-search-conclusions-20261201/fixed-graph-probe.py)。

原环境中的复现命令：

```bash
bash /tmp/orbit-fixed-decode-feasibility-20261201/reproduce.sh
```

仓库保存了脚本副本和小型结果记录；复跑仍依赖脚本注明的原 ELF、interface 和工具链，未把这些大文件打包成可移植部署。

## 6 Orbit 已有表达和缺少的执行连接

源码审计发现，Orbit 并不是完全没有这些表达：

- `ProgramGraph` 和异构映射结构可以表示具体 CPU/NPU task、复制、依赖、提交和完成事件。
- `ProgramStateSequence` 能表达跨调用的持久状态、共享 backing allocation 和交接要求。
- operator variant 可以记录布局、资源形状、驻留策略及具体实现身份。
- 存在依赖就绪的调度表示，但这不等于所有真实后端都已经异步执行。

实际限制是：这些功能尚未在同一条真实 decode 路径中全部接通。已有异构 executor 的被审计路径仍按 region 提交并等待；某些异步证明只来自 fixture。已有联合后端的一部分可执行范围限于静态 pointwise，不能直接套到 attention。完整 decoder ELF 也不能仅根据算子名字被任意拆开，改变其坐标或精度。

本次另存了一份固定流程的 JSON 图，但未找到可用的现成校验二进制，因此该 JSON 明确标为未验证，也没有接入搜索或执行器。

**最小剩余工作是注册真实算子实现、绑定布局与缓存状态契约，再把选定计划接到现有调用代码上。** 搜索只能选择实际存在且通过验证的实现。只有一种真实 KV 存放方式时，不能宣称已完成“KV 位置联合搜索”。[Orbit 源码审计](evidence/joint-search-conclusions-20261201/orbit-source-audit.json)。

Orbit 作为上层图与搜索表示，AIR/AIE MLIR 负责具体降级和执行，是合理分工。降低到 MLIR 本身不构成与 STREAM 的差异，因为 STREAM 也能进入 AIE MLIR 工具链。任何搜索收益都必须最终兑现为真实可运行的 lowering 和调用路径。

## 7 已有应用结果告诉了我们什么

### ELM 有实际收益，但不是抽象独占能力

完整 Pavia University ELM 的正式汇总：207,400 行真实输入、hidden width 16,384，输出全部分数。某个 CPU/NPU 行空间划分使请求中位时间从 **652.091 ms 降至 466.455 ms，下降约 28.47%**。同一划分串行执行为 958.254 ms；串行与并行输出逐位一致。

这里的“完整”边界从归一化 BF16 输入到全部分数，排除原始文件读取、归一化、初始化和 argmax，包含输入输出同步及两端完成等待。

这证明特定任务分配与实际并行有用，但它是手写执行方案，不是 Orbit 自动搜索生成。STREAM 已有异构与放置抽象，不能把该结果解释成其原则上无法表达。早先口头的“约 653→456 ms”不是正式汇总值，本文以 652.091→466.455 ms 为准。[正式记录](evidence/joint-search-conclusions-20261201/elm-final.json)。

### NLM 收益较小，波动重叠

完整 NLM 的已测划分中位时间从 **888.542 ms 降至 838.740 ms，下降约 5.60%**。候选约 789–980 ms，基线约 883–974 ms，范围重叠。

该结果支持“这个划分存在中位改善”，不足以支撑稳定、普遍或不可由 STREAM 表达的优势。[正式记录](evidence/joint-search-conclusions-20261201/nlm-final.json)。

### 少搬数据不一定更快

S1024 单头 attention 的一次调用内 K/V 保留实验，将描述符对应的逻辑 DDR 流量从 **768 KiB 降至 512 KiB**，但普通数据组的配对进程中位 p50 从 **259.799 μs 增至 271.174 μs，慢约 4.38%**。

该实验的候选与基线输出逐位一致，但数学压力测试中双方共同的 8 个失败仍被保留，不能把它们改称全部数学测试通过。实验只覆盖单次调用内重放，不是跨 token 缓存。原生模型也能表达 full-cache 选择；因此它不支持“STREAM 漏掉缓存能力”的说法。等待整块数据填满是待验证解释，而非已确定原因。

[缓存保留实验报告](evidence/joint-search-conclusions-20261201/attention-cache-report.txt)；原始板测记录位于 `/tmp/orbit-stream-attention-cache-physical-v1`。

## 8 QKV 的局部收益与完整模型负结果

### Q K V 是什么，为什么可以并行计算

对同一输入 X，三组投影分别产生 Q、K、V，可简写为 `Q=XWq`、`K=XWk`、`V=XWv`。Q 用来和 K 比较关注程度，attention 再按相应权重组合 V。

**K/V 投影依赖 X，不依赖 Q 的计算结果。** 所以可以在 Q 尚未完成时计算 K/V。KV cache 保存的是供后续 token 使用的历史 K/V，不是 QKV 三个名字的另一种说法。

### 为什么当时说 NPU 工作量减少 20%

Qwen2.5-3B 实验中 Q 输出宽度为 2048，K、V 各 256，总宽度 2560。把完整 K/V 投影移走后，NPU 只计算 Q：

```text
移走的输出宽度比例 = (256 + 256) / 2560 = 20%
```

相同 M、K 下，这对应该投影阶段 NPU 乘加量和相应权重读取量下降 20%；不是整个模型工作量下降 20%，更不是延迟必然下降 20%。

映射还发生了耦合变化：Q-only 的输出宽度允许另一种合法 held-N 分块，每核输入 FIFO acquire 数由 320 降到 128。但这是片上接口计数，不能说输入 DDR 流量减少 60%。[映射分析](evidence/joint-search-conclusions-20261201/qkv-tiling.json)。

### 单阶段确实出现过约 8% 的改善

真实 Qwen2.5-3B layer 0、128 tokens、hidden 2048、实际权重和输入。基线为 STREAM 生成的单次合并 QKV GEMM，使用 32 PE，不是人为做弱的三次独立启动。

| 方案 | 单阶段中位时间 |
| --- | ---: |
| 全 NPU 合并 QKV | 0.443966 ms |
| NPU 算 Q，CPU 同时算完整 K/V | 0.408077 ms |
| 全 NPU 补零到宽度 3072 的对照 | 0.520701 ms |

混合方案相对合并基线约下降 8.08%。统计边界包含输入复制和同步、提交、CPU 工作、等待、输出回读和 bias；排除权重准备、编译和 context 初始化。

但其他批次中，混合方案尾延迟更差。仪器化诊断发现慢调用主要变长在 CPU KV 加复制区间，典型中位约 241 μs，慢调用约 472 μs；尚未证明是操作系统调度、频率或竞争导致。

“CPU 做完之后还等待 NPU 约 85 μs”指剩余等待，不是 NPU 的总计算时间，不能把它当独立阶段相加。上传加提交区间也可能包含复制、同步、运行时提交及不同 DMA 序列，不能仅凭它变长认定硬件传输变慢。各阶段中位数未必来自同一次调用，不能拼成一条真实时间线。[单阶段结果](evidence/joint-search-conclusions-20261201/qkv-stage.json)。

已有直观 profile 图及其原始证据位于 `/home/shiran/.codex/visualizations/2026/11/29/01a2271a-fe63-79b0-9346-b7dd366b0bd0/qkv-profile/`。

### 完整 Qwen 推理没有得到收益

随后检查了 Qwen2.5-3B 的全部 36 层、128 输入 tokens、3 个 prompt。完整请求输出 32 tokens；prefill 使用原生 STREAM GEMM 和 AIR attention 的手工集成，后续 31 步 decode 两组均使用 HF CPU 路径。

这是“使用 STREAM kernels 的完整模型集成”，不能称为上游 STREAM 原生端到端编译完整 Qwen，也不能称为全 NPU decode。

| 完整请求批次 | 合并 QKV 基线 | CPU K/V 并行方案 |
| --- | ---: | ---: |
| 首 token 时间 | 0.752423 s | 0.802828 s |
| 32 输出完整请求 | 4.988428 s | 5.380915 s |

完整请求的差异不能全部归因于 QKV，因为后续 CPU decode 的数值轨迹及运行波动也会影响时间。

更聚焦的 18 轮完整 prefill 对照结果：

| 方案 | prefill 中位时间 |
| --- | ---: |
| NPU 合并 QKV | 693.649 ms |
| NPU Q 与 CPU K/V 并行 | 698.725 ms |
| 同一分工串行执行 | 719.546 ms |

按轮配对后，并行相对合并基线的延迟差中位数为 **+11.77 ms**，仅 **3/18** 轮胜出；相对同分工串行快 **15.21 ms**，**15/18** 轮胜出。这里“差值的中位数”与“两组中位数之差”不是同一统计量。

完整 prefill 中，QKV 累计边界中位时间约为合并 98.20 ms、并行 98.93 ms，原先孤立阶段约 8% 的改善未保留下来。完整集成每次调用需要配置、提交及跨 kernel 数据处理，不能直接沿用孤立阶段时间解释整模型。

6 组 prompt×方案均通过记录中的完整 logits 捕获及首次分歧 mutual-top-5 检查；该检查不等于输出 token 全部相同，也不覆盖首次被接受分歧后的所有独立生成位置。相同分工的串行与并行在 3 个 prompt 上 logits 及全部 36 层缓存逐位一致。

**结论：该 CPU K/V 例子不能作为端到端 motivation，停止围绕它强行寻找正结果。** 它不否定所有异构方案，但不应推广为大模型的主要执行策略。[完整模型结果](evidence/joint-search-conclusions-20261201/qwen-full-inference.json)。

## 9 更大模型已有证据的范围

仓库中已有 Qwen2.5-32B GGUF 的独立验证记录：原始 signed Q4_0 streaming decoder 在已保存的合格 prefill 状态之后，执行 31 个完整 64 层 decode 步，共形成 32 个输出。

原始贪心比较在第 19 行首次分歧处通过 mutual-top-5，实际覆盖 20 行；另外进行了候选前缀重放，32 行比较均通过。不能把这两项合并描述成与原始参考 32 行逐 token 完全相同。

其限制仍然有效：复用保存的 prefill seed，不是刚完成的 live prefill→decode 完整请求；新整理的便携入口尚未得到同范围板测；逐次读权重和 SHA 检查影响该资格验证的耗时，因此不能把它当稳态吞吐基准，更没有与 STREAM 的完整 32B 同条件对比。[32B 验证记录](evidence/joint-search-conclusions-20261201/qwen32b-isolated-qualification.json)。

本次 40-head attention 的 8 次调用是另外一个更小的可行性实验，不继承完整 32B 验证结论，也不替代它。

## 10 性能分析和搜索方法的结论

NPU 有并行计算能力，但某个应用更慢并不矛盾。完整时间还取决于 CPU 准备、布局转换、提交、同步、DDR 到阵列的数据供给、算子间中间结果处理和实际计算。现有阶段 profile 没有给出统一的 PE 利用率，不能用 host 的 wait 时间推算利用率。

需要分别检查三种并行：PE 内及 PE 间计算并行、计算与搬运重叠、CPU/NPU 或不同任务之间重叠。32 个 PE 已分配并不代表所有时刻都在有效计算；CPU 异步提交也不代表数据依赖已经允许下一算子执行。QKV 的并行实验确实有 CPU/NPU 重叠，但它没有转化成完整模型优势。

GPU 是相关比较对象，但本轮没有同条件 GPU 对照，所以不能认定“GPU 没有布局和传输问题”，也不能据此断言某个 NPU 问题无人研究。SOMA、SET、STREAM、DATO 及 GPU 工作曾作为调研对象；本轮可追溯的逐项源码和实验结论主要针对 STREAM，不能把对某项工作的主观评价当作已经证实的缺陷或新颖性证据。

### 解析成本模型可以用，但不是简单除法

replica 的理想计算时间可以从 `T_compute / n` 起步，用于筛选候选；成立需要工作可分、资源足够、负载均衡，并且没有带宽、同步或串行阶段限制。实际收益还要计入复制、合并、容量和数据供给。已有“搬运减少却变慢”的实验说明，字节数与耗时不是固定比例。

若 CPU 与 NPU 能真实重叠，局部临界路径可近似为前处理加 `max(T_CPU, T_NPU)` 再加不可隐藏的后处理。共享带宽和资源冲突会改变两支时间，因此不能直接拿两次独立运行的耗时拼出准确预测。

这些是搜索成本模型的设计原则，尚未形成相对强基线的已验证搜索时间优势。

### e-graph 可以作为工具，不能代替贡献

e-graph 可用于保留等价图变换候选；tiling、replica、放置及状态更新还必须服从形状、精度、资源、布局、别名和依赖约束。数学上相似的变换不保证当前 BF16/BFP/Q4 数值契约相同。

当前没有“用了 e-graph 就优于 STREAM”的结论。需要证明的是同一时间预算下找到更好的可执行方案，或找到同等质量方案明显更快。完整应用性能和优化搜索成本是两条可能的贡献路线，目前均未形成总体优势证据。

## 11 已撤回或需要避免的说法

| 容易误导的说法 | 当前准确表述 |
| --- | --- |
| STREAM 没考虑数据驻留、容量和复用 | 已有相应建模与测试，需要针对具体遗漏举证 |
| STREAM 不能表达 CPU/NPU 静态划分 | 通用异构抽象不能如此否定；执行后端完整度是另一问题 |
| STREAM 不支持 KV cache | 支持已有 cache 的 attention 与映射分析，部分 AIE 生命周期接口尚未接好 |
| STREAM 原理上不能连续更新 KV | 可以补算子或调用接口，不是已证实的表达上限 |
| 我们跑通连续 KV 就超过 STREAM | 仅证明执行可行，尚无同条件性能优势 |
| 固定图意味着长度固定 | 图可固定，长度和位置可作为运行时数据；具体 kernel 必须支持 |
| KV 保留意味着留在 NPU 片上 | 本次持久 KV 在系统 DDR，片上仅为计算期间的数据 |
| NPU 上所有算子放一起必然最快 | 要比较实际临界路径与数据流，没有这一普遍保证 |
| 少搬数据必然更快 | 已有反例；容量、等待、布局和调度会影响时间 |
| QKV 局部快 8% 就能加速完整推理 | 完整 36 层实验没有保留收益 |
| CPU K/V 对大模型有普遍意义 | 用户已排除其作为主要动机，不做该推广 |
| compile 失败就是 STREAM 的运行瓶颈 | 应先区分 harness、编译适配、资源和真实运行问题 |
| 缺少某个公开接口就构成研究贡献 | 通常只能说明工程缺口；还需性能、搜索成本或表达能力的实证 |

## 12 后续如何判断这个方向成立或结束

先选择一个真实固定 workload，明确 shape、有效长度、精度、cache 容量、完整输出和时间边界。起步可以用一层或一个完整子图定位原因，但对外声称整模型收益前必须完成整模型验证。

基线至少包括充分调优的可执行全 NPU 方案，以及适用时的优化 CPU 方案。若声称超过 STREAM，须明确是原生生成映射、使用其 kernel 的集成，还是新扩展的后端，不能互相代称。

在同一任务中比较只改 CPU/NPU 分工、只改布局或放置，以及联合改变这些决策。把实际 launch、重排、同步、搬运和状态维护全部计入，检查收益是否来自此前缺失的联合选择，而不是弱基线或漏算成本。

如果只存在一个合格实现，就先称作可行性验证。存在多个可执行方案后，再接自动搜索，记录搜索用时和最终性能。只有在板上支持异步、缓存放置或特定图变换时，才把这些作为搜索自由度。

当前值得测的具体问题是：固定图下，反复整理与传入完整缓存究竟占多少时间；减少它之后，剩余瓶颈是否转移；该变化是否需要联合调整计算分配、布局或 PE 放置才能获益。这是待验证假设，不是已经成立的论文结论。

用户明确要求无论结论正负都接受，并在得到结论后停止对应探索。QKV CPU offload 例子已得到负结论并停止。联合搜索总体是否构成有吸引力的 motivation 仍未定：若完整性能和搜索成本两方面都没有稳定优势，应结束该假设或换题，而不是继续为现有实现寻找说法。

## 13 证据与版本

本地小型证据副本位于 [evidence/joint-search-conclusions-20261201](evidence/joint-search-conclusions-20261201/manifest.json)。清单记录原路径、字节数和 SHA256。副本保留原报告的实验范围及历史限制；原始 tensors、权重、ELF 和全部计时样本仍按报告中的路径保存，未在此重复归档。

| 项目 | 本轮对应身份 |
| --- | --- |
| STREAM | `51e444e307a4a3c1b2e49dae9c3088741894edd8` |
| AIR checkout | `2a122b38a8311d2537a9993bc46d2a9d67a1af2b`，存在其他未提交工作 |
| Orbit 源码审计 HEAD | `6302bbde073c6e7c3ecd700d36a38904ac9418b9`，能力审计还绑定实际文件 hash |
| Qwen2.5-3B 权重 revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Qwen2.5-32B GGUF revision | `a15e3cc10f8bbb2c0af6f8f1f34a32e3b060c09d` |
| 固定图 attention ELF SHA256 | `ff826cd76817ab4244af4656abff324d2055b4f883ec697ec26b390636f14e0c` |

HEAD 不能单独代表带未提交修改的源码或历史编译产物；复现应使用各记录中的源码、ELF、输入和工具链身份。

## 14 本轮确认的研究主张：任务组织、设备分工与数据生命周期联合优化

本轮讨论后的研究主张是：**以统一的 task-data 时空表示，联合优化计算组织、异构设备分工和数据生命周期，并将选择落实为可执行的全程序计划。** 这是一条待实证的研究路线，尚不是相对 STREAM 的总体性能或新颖性结论。

“粒度更细”需要落到具体决策上。STREAM 论文已有细粒度 CT、核间分配、核内映射、跨层调度以及内存/通信分析；当前源码也已有多种布局、放置与 AIE 执行能力。不能将它概括为只做简单 tensor 变换。Orbit 值得进一步探索的空间如下：

| 优化层面 | 联合选择的对象 | 要验证的作用 |
| --- | --- | --- |
| 全图任务组织 | fusion/fission/tiling、分组边界、执行区域和跨区域数据保留 | 避免固定分组造成额外中间结果物化或全局临界路径变长 |
| CPU/NPU 分工 | 明确任务及合法计算块的设备位置、实现、提交粒度、同步和布局转换 | 将设备边界成本纳入决策，而非只比较孤立 kernel 时间 |
| 数据生命周期 | 版本、副本、布局、分配、保留、驱逐、预取、共享，以及合法的纯计算重算 | 在计算、容量、通信和等待之间权衡 |
| 多消费者与跨调用复用 | fan-out、残差、多分支共享、静态权重与持久状态的重复使用 | 同时计入复用收益、初始化成本、存储占用及状态正确性 |

### 全图语义与求解规模

论文 WACO 先划 layer stacks，再分别优化提取出的 steady-state CT；其重叠目标主要针对 stack 内的重复迭代。Orbit 可以将全图依赖、分组边界和跨区域数据保留纳入共同决策，但**全图优化不要求将全部 CT、所有时刻一次性展开成一个巨大 MILP**。分层求解、结构压缩、增量评估与重复子图复用都可以使用；关键是分解后仍保留跨区域约束与完整成本。

### 数据驻留不是一个位置标签

同一份逻辑数据可能同时存在 DDR 和多个 SRAM 副本，也可能有不同布局。图需要表达逻辑区域和版本、各副本的有效区间、读写者、传输依赖、分配占用，以及何时允许覆盖。时间采用事件与区间表示，不必逐周期展开。“有一个副本”不等于“全部消费者都能零成本读取”。

现有 [ProgramGraph](taskflow-program-graph-v11.md)、[时间评估](taskflow-program-timing-v16.md)和[数据组织动作](taskflow-data-organization-actions-v17.md)已提供若干基础。表达能力、候选生成、实际后端支持和已测收益须分别说明；不能把尚未接通的任意异步执行、跨区域 SRAM 保留或通用布局搜索记为已实现能力。

### 小例子的判定方式

有说服力的例子应展示决策间的相互影响：例如同一中间值被 CPU/NPU 两个消费者使用时，任务放置改变所需副本和转换；保留副本又改变容量、可用并行和后继任务开始时间。只分别优化任务或数据，可能选错完整方案。

对同一完整输出与数值契约，至少比较固定策略、只优化计算/设备选择、只优化数据组织、联合选择；计入转换、提交、同步、搬运、初始化与最终输出交付。若用人工成本或假想硬件，明确只证明模型中的机制；若用已有 STREAM 优化程序，先核实其优化范围，再从 profile 寻找尚未被候选域覆盖的成本，不能用弱基线制造收益。

## 15 支撑例子：STREAM 已优化 SwiGLU 的外部权重布局与复用周期

按本轮“从 STREAM 已优化程序的 profile 找机会”的要求，复核了既有完整五算子 SwiGLU：T=256、D=4096、F=14336。它是小型计算图，大尺寸 tensor；基线为 STREAM 已完成所提供候选域搜索的 MEDIUM 映射，不是未优化 seed。**本轮重新分析已有设备数据，没有新上板测量。**

完整链为 `G=X·Wgate; U=X·Wup; I=SiLU(G)⊙U; Y=I·Wdown`。对照只重排两份静态 front 权重及匹配的 shim DMA 描述；算术 object、计算/FIFO 程序、缓冲与 down 部分一致，逻辑搬运量仍是 793 MiB。原本有跨度的 K512×N64 行片段读取变成连续 64 KiB 数据段。

本轮对 12 个进程的 3,600 次原始计时重算，以及四份原始硬件 trace 的官方重新解码，得到：

| 检查 | STREAM 已选映射 | 外部权重重排 |
| --- | ---: | ---: |
| small-normal，进程 p50 的中位数 | 23.6184 ms | 18.4750 ms（下降 21.78%） |
| signed-sparse，进程 p50 的中位数 | 23.5081 ms | 18.4855 ms（下降 21.37%） |
| 采样 front core 有效窗口 LOCK_STALL 比例，两次 capture | 36.88%、36.66% | 6.36%、1.73% |

基线约 97.4% 的窗口内 closed lock cycles 落在需获取 X/W 的 matmul 前。布局对照支持这里存在可改善的输入供给等待，但单一 core 的 LOCK_STALL 不是全芯片利用率，也不能单独定位 DDR 服务与 FIFO/反压各占多少。时延计量包含 full-reset 和两个配置的完整块 submit/wait，排除上传、下载与一次性 packing。

**该例的上层延伸是把 packing 与跨调用生命周期一并优化。** CPU 一次 `pack(W)` 产生显式布局的持久副本，后续多个调用复用；是否值得做取决于预计复用次数、setup 成本、存储容量和匹配的传输实现。六次原始 packing-copy 为 35.86–117.07 ms；依据稳态节省约 5.0–5.1 ms/调用，条件摊销模型推算需 7–24 次复用。两份 packed payload 为 224 MiB；保留原布局时还须计入额外外部存储和可能的临时副本。该摊销结果是模型推算，不是新测的冷启动请求。

本例证明了一个具体外部布局机会，支持数据组织与复用周期联动；**没有证明任意全图或 CPU/NPU 联合搜索优势，也不是 Orbit 自动搜索的结果。** 原资格检查的 cancellation-stress 失败仍保留；真实 Qwen layer-0 HIGH 的同类布局负对照仅约 0.002%–0.091% 差异，没有显著收益，不能把该五算子正例直接推广到完整模型。

[本轮详细报告、原始输入副本与复核脚本](evidence/stream-optimized-swiglu-profile-20261201/README.md)；[机器可读结果](evidence/stream-optimized-swiglu-profile-20261201/analysis.json)。

### 15.1 新上板复现与 Python profile（2026-12-01）

随后按“上板，然后用 Python 可视化”的要求，在 `RyzenAI-npu4` 重新执行上述完整 SwiGLU 对照。新增 3,600 次稳态计时、120 次 warmup、4 次独立 trace 调用；52 份完整 Y 全部通过原数值门槛和 admitted output 逐位检查。稳态实验墙钟 104.87 s，不包含 STREAM 搜索；这次复用已选映射的编译产物。

新测 small-normal **23.4913→18.4748 ms（−21.35%）**，signed-sparse **23.5429→18.4766 ms（−21.52%）**。同样以三个独立进程 p50 的中位数比较，完整块 submit/wait 包含 reset 和两个配置，packing/upload/download 在外。

两份基线 trace 的采样 core LOCK_STALL 为 **35.76%、35.81%**，packed 为 **1.734%、1.730%**。matmul 标记区间约 17.9M cycles 基本稳定，X/W 获取前间隙 **10.655–10.676M→0.514–0.515M cycles**；基线约 97.28% 的 lock cycles 位于这些间隙。说明布局干预主要减少输入供给等待，不能将其全部直接等同 DDR 传输或全芯片闲置。

本次 packing copy-only 为 35.97–38.59 ms，条件摊销模型均需 8 次调用；实际脚本含 hash 校验的 pack-and-hash 为 128.99–141.10 ms，若计入校验则摊销不同。该结果进一步支撑把布局副本、生成成本与跨调用复用放到上层联合优化，仍是人工对照而非 Orbit 自动发现。保留 §15 中的精度资格、真实 Qwen 负对照和适用范围限制。

[本次新板测报告与复现脚本](evidence/stream-swiglu-board-profile-20261201/README.md)；[性能图](evidence/stream-swiglu-board-profile-20261201/profile.png)；[源位置时间线](evidence/stream-swiglu-board-profile-20261201/timeline.png)。

## 16 物理布局与 packing 的准确对照范围（论文和官方代码复核）

**论文 WACO 没有显式物理布局/packing 决策；当前官方代码已有受限布局选择与访问形状成本。不能写“STREAM 完全不考虑数据重排”。** 本轮重新读取论文 §III-C/D、§V-C/D，并从官方 GitHub 固定提交 `51e444e307a4a3c1b2e49dae9c3088741894edd8` 下载关键源码，确认与实验副本相同；远程 HEAD 仍为该提交。

论文优化 CT 的 core/slot 分配、K 维并行度及核内 loop mapping，没有 packing task、布局副本共同保留与跨调用摊销。较新代码的 `CopyLayouts` 则按消费者需求推导布局，假定参数提前 packed，在中间副本的 source/desired 两种布局间按传输成本局部选择；`transfer_stream` 还会选 gather/scatter，连续访问长度进入 bandwidth efficiency。因此“其模型只看搬运总字节”也不能作为该版本的结论。

本次 FFN 的 `P[c,j,k,n]=W[k,256*j+64*c+n]` 是轴分解后的 blocked packing，不是原 rank-2 tensor 的单纯轴置换。已检查的布局候选生成不会自行引入这类分解；参数 packing 被假定提前完成，未将其 CPU 初始化成本、原/packed 副本共存和跨完整调用复用作为共同选择。后端存在 tiled-strided layout 转换支持，不应将搜索域限制混同于编译器表达能力限制。

Orbit 候选方向据此收窄为：**联合优化计算分块/映射、可物化的分块布局、转换执行成本及跨调用副本生命周期**。当前约 1.27× 板测证明一个候选域外机会，尚不证明 Orbit 自动发现能力，也不证明“布局优化”本身的新颖性。

[源码、论文证据与细化边界](evidence/stream-layout-decision-audit-20261201/README.md)。相关工作调研另行记录，尤其区分设备间 sharding/replication 与单副本内部物理排列。

### 16.1 相关工作初查：Dato 不只有 R/S layout

用户确认所指为 **Dato**。子 agent 调研后，主任务再次读取官方论文 v1：§3.4 的高级 layout type 是 replicated/sharded；但 §5.2 已明确描述 offsets/sizes/strides 物理布局、tile/pack/transpose 组合规范化与 DMA-aware hoisting。因此不能将“Dato 只有 sharding/replication”写入比较。§6 明确其 DMA 调度以源函数跨度保守近似参数 live interval，而非精确逐 tile lifetime；这是可继续验证的具体差异。[Dato 原文 §5.2](https://arxiv.org/html/2509.06794v1#S5.SS2)、[§6](https://arxiv.org/html/2509.06794v1#S6)。

相关工作初查还发现 ALT（EuroSys 2023）的 blocked layout 与 loop 联合调优、PBQP 的 primitive/layout/conversion 联合选择，以及 ONNX Runtime 的预打包权重跨 session 共享。因此物理重排、DMA folding、布局与 loop 联合选择或 pack 一次复用，都不能单独作为 Orbit 首创。板测正例仍然成立，但应与方法新颖性分开。

接下来值得检验的组合是：精确副本生命周期、多布局副本、转换执行位置、DMA 访问形状与 CPU/NPU 任务调度的联合选择。尚未证明已有系统不覆盖该组合；需围绕多消费者、有限内存、短/长期复用和异构转换成本设计对照，而非先宣称空白。[子 agent 相关工作报告及一手来源](evidence/orbit-data-layout-related-work-20261201.md)。

## 17 数据优化的下一步：共享、物化和资源生命周期

本轮确认 STREAM AIE2 的 `shares_memory` 已识别相邻计算 tile，相关 COMPUTE_TO_COMPUTE 非广播路径可免DMA通道与链路搬运成本。邻居共享机制不等于任意operand独立借用邻居SRAM，更不等于descriptor池自动扩大。Qwen的19对12是当前生成映射在资源配置中的失败；12来自 `max_object_fifo_depth`，不应直接称为芯片物理BD总数。已检查的descriptor公式按holdings与reuse-stop累加，不含任意不同tensor间按精确生命周期的BD-ID重分配。尚未验证是否可以通过安全复用解决当前失败。

除packing外，优先考虑：共享副本与多副本复制的选择；按最后读者与DMA完成事件释放/复用buffer和传输资源；view、producer直写或consumer改索引以避免物化；multicast/共享staging；容量约束下的预取时间和buffer深度；保留、spill与合法重算。收益依赖计算映射、bank/端口争用、版本与同步，因此适合在task-data图上共同选择，但这些单项均有先例。

[详细方向、源码证据、相关工作及两个优先实验](evidence/orbit-data-optimization-opportunities-20261201.md)。本轮仅核查和设计实验，没有重新运行Qwen，也没有新增这些优化的板测收益。

## 18 面向 SDA 的表达与搜索设计调研

已核实相关工作后端：OLLA为PyTorch/FX训练内存优化，实验A100 40GB；Checkmate为TensorFlow 2.0/Keras训练重算规划，主要以V100逐层profile估价；VTC接入TorchInductor/Triton，在A100/H100评测推理。它们提供方法基础，但其已核查的优化模型不能直接等同于SDA的分布式SRAM、显式DMA/BD/lock和配置生命周期联合调度。

Orbit当前已有region/version/copy/allocation、consumer/lastUsers、跨调用handoff及有界区域搜索基础；通用图checker仍限制row_major，已有layout字符串不等于通用布局执行能力。建议在同一权威ProgramGraph中补足typed地址映射、视图/物理副本区分、转换实现菜单和异步完成/资源占用契约。

搜索建议为：保留可执行baseline，围绕等待或资源诊断生成有限候选与compound动作，使用重叠窗口进行有界搜索，局部调度后始终做完整图的语义/容量/时间评估；只有证明充分的冲突才泛化剪枝。窗口不是固定执行stack；跨窗口读者、副本和持久状态必须保留。先实现已验证FFN packing与复用，再做双消费者共享/复制，最后验证Qwen失败组的真实生命周期与可执行资源复用。

SDA是有依据的差异方向，但需要证明显式存储/通信/同步/配置约束改变了最优决策；STREAM和Dato仍为直接比较对象。现有v21强staged/alternating结果也要求同候选域、同评估/墙钟预算比较，不能预设联合搜索必胜。

[详细表示、候选规则、搜索流程、源码缺口和验收设计](evidence/orbit-data-expression-search-20261201.md)。本轮为调研设计，未新增实现或硬件结果。

## 19 数据优化的实现借鉴、SDA 先例与 motivation

新增[实现调研与 Orbit 方案](evidence/orbit-sda-data-implementation-proposal-20261201.md)，核对 OLLA/MODel_opt、Checkmate artifact、VTC、Triton Linear Layouts、Dato/Allo、TileLoom 的固定版本源码；Tenon 已读论文方法，但本轮未找到可核查源码，不能称代码审计。

Linear Layouts 可借作规则布局代数/转换推导层，Tenon 的 locality-chain 搜索可借作候选压缩；两者不取代副本版本、生命周期和完整执行时间评价。SDA 已有直接工作：TileLoom 的时空映射/广播/hoisting，AIR 的 channel merging/splitting，Spatial/SARA 的 banking/内存映射。Dato 当前源码还已有 token/liveness 分组与 output guard 后回收 shim BD，不能把“只有 R/S”或“没有 BD 复用”作为区别。

建议以源绑定逻辑值的多个物理实现为核心，联合选择 layout、copy/materialization、consumer binding、read-complete 驱动的生命周期及 CPU/SDA 任务和通信安排。先实现两种真实 FFN 布局和初始化/复用边界，再做多消费者共享/复制，最后扩展精细释放和整图组合。联合搜索需与同候选/同预算 staged、alternating 强基线比较。

已生成[可复现 motivation examples 与 Python 图](evidence/orbit-sda-data-motivation-20261201/README.md)：已有 FFN 实测约21%热态下降；setup 摊销的条件外推；共享/复制的18与12时间单位反例；读完成释放的13与10反例。后两者是经穷举及下界核验的小模型，不是新上板结果，也不是相对上述系统的性能胜出证明。

## 20 数据布局能力的实现与实时进展

已将上述研究推进到代码，详细状态持续记录在[布局实现与验证日志](evidence/orbit-data-layout-implementation-20261201.md)。首批实现包括：保持原始逻辑 shape 的精确 factor/permutation 布局；地址逆映射与 bit-preserving host pack/unpack；有预算的连续地址段分析；将 typed descriptor 接入已注册 packed-input 的源覆盖、物理字节与回放检查；按复用次数、初始化成本、容量与消费者契约选择有限布局候选。

首批整数布局 aggregate 已通过：local planner 26 项、主 ProgramSearch 适配器 13 项、包含真实 graph evaluator 调用的 source/operator 192 项、JSON 注册 25 项、Python host/CLI 12 项和既有回放桥 7 项；另有布局排列/逆映射/地址连续性检查、sanitizer 和原有物理映射回归。新增布局不自动授权原有 Qwen/AIE kernel 使用不同地址格式；本轮没有新增上板测量。后续F₂布局和选择性驻留实现见§21；read-complete和BD复用等仍未以研究方案冒充实现。

新 C++ 搜索器另已运行 [256 个可复现场景并用 Python 作图](evidence/orbit-data-layout-search-20261201/README.md)：在历史 FFN profile 参数和明确串行模型下，copy-only 第8次、含哈希第28次选择 packed；没有额外224 MiB则保留原布局。这是实际搜索代码驱动的条件实验，不是新板测，也不代表完整编译搜索耗时。

## 21 收敛 Task 优化范围并推进表达与图搜索

先提交起点快照 `3975daaa`。按最新范围，Task侧只考虑replica和tiling；跨算子复用通过data驻留/共享/搬运表达，DFG fusion不作为默认搜索动作。本轮实现与测试状态实时记录在[表达与搜索实施记录](evidence/orbit-expression-search-implementation-20261201.md)，包括真实F₂ Linear Layout、M/N/K tiling、compound源图搜索和逐region×memory驻留。

以上能力已完成本轮集成验证：F₂代数689矩阵穷举、59项注册检查、Python16项、M/N/K数值oracle、双归约顺序反例、source搜索与AIR编译/检查、选择性驻留26项及CLI精确回放均通过。搜索预算、取消、baseline与unknown成本边界也有回归。

新增[选择性data驻留例子与Python图](evidence/orbit-selective-data-reuse-20261201.md)：128B SRAM下全部保留不合法，实际搜索只保留Y，搬运256→192B，合成serial成本10.4→9.3ms。此新内层搜索通过whole-task CLI公开；native仍用已有后端residency evaluator。没有新增任意布局kernel生成、跨配置隐式SRAM存活或producer-consumer tile streaming，不能把“整图评价”称为“已证明整图全局最优”。

## 22 Orbit 已自动搜索并上板复现完整 FFN 布局收益

§15–16的人工布局正例已推进为自动搜索。`AccessPatternLayout` 从真实consumer DMA导出整数因子并证明120个排列；每个权重选择baseline+两个连续性提案，由生产ProgramSearch通过完整编译/执行callback评估9个组合。没有硬编码packed winner或读历史性能价格。源绑定、完整地址、八份算术object一致、完整Y与双数学oracle检查均进入实际验证链。

搜索108.171s，其中CP-SAT求解10.714ms，主要成本是地址证明、编译和设备评估。冻结的非对称布局在两profile×三seed新测中为18.368/18.467ms，STREAM baseline为23.543/23.519ms，约1.27–1.28×，达到此前手工packed的性能水平。未观察到相对两权重连续布局的稳定进一步优势；压力精度失败仍两边存在并完整保留。

这是明确ABI上的布局域自动发现及完整FFN执行结果；不是所有Task/data维度联合搜索完成、任意图kernel生成或全局最优证明。候选域为3×3，solver最优只针对本轮观测值。F=14336使用精确整数布局，F₂ LinearLayout已实现但不是此非2次幂例的实际映射分支。

[完整方法、时间分解、Python图和原始证据](evidence/orbit-ffn-automatic-layout-search-20261201.md)。

## 23 继续完成统一 Task/data 图优化

用户明确要求综合搜索全部选定维度，不能在§22布局子问题结束。已将该阶段提交为 `da1f86f5` 并继续实现统一SourceDataSearch、可组合retention域、完整provider评估与重放、FFN真实Task变体。当前设计是每个Task变换后重建data域，按完整组合成本决定外层保留，共用预算和取消；不把单独Task优化、单独data优化顺序跑完称为综合优化。

[实时实施记录](evidence/orbit-unified-task-data-search-20261201.md)。

2026-12-02：统一Task/data核心、真实region/lifetime容量变化、完整重放及预算检查已通过；继承STREAM计算基线的36组合实板诊断完成，但明确不算从零证据。新增raw ONNX原生起点已经实际编译运行：各GEMM单核、kernel最小合法分块、三权重普通布局，完整FFN双数值oracle通过；从该起点的自动联合搜索继续实施。多完整workload已接入原始ResNet50、MLP-Mixer与attention源图检查和有限搜索，目前这些大图结果是明确未校准的分析模型，不是NPU性能。进一步检查逐节点搜索规模和SDA容量约束。

核心已提交检查点 `91e1ce1a`。从零 native 联合搜索已发现约14.1ms完整FFN候选，但这仍是单输入、5 timed calls的搜索样本；最终须以冻结后多输入复测对比强 STREAM 基线。大图另发现798维adaptive提案求解占用586.65s、仅完成10次callback的实际扩展性问题，现正补每提案短限时、SAT fallback和incumbent hints；同域coverage/adaptive重跑及小SRAM M/N/K streaming验证见[实时实施记录](evidence/orbit-unified-task-data-search-20261201.md)。


### 23.1 当前统一实现与大图驱动的搜索改进（2026-12-02）

[统一表达与算法说明](orbit-unified-search-design-20261202.md) 区分实际 Taskflow 源变换入口和原生 FFN 完整计划入口，明确 tiling/replica、条件 layout、data 驻留的联合评价、原始起点与 unknown/预算语义。FFN 从原始 ONNX 的最低合法 kernel 调用开始，五个决策维度同时选择两组 Task 配置与三个权重布局；现已完成冻结多输入上板验收，结果见§23.2。

已在完整 ResNet50、Mixer 的两种输入规模及完整给定 attention 图上完成多轮源覆盖、独立分块/归约账本与搜索对照。大图暴露了提案求解耗尽预算的问题，促成每次 CP-SAT 独立限时及有界 SAT 回退；进一步的 scope 分组提案在 798 维 Mixer 的第 9 个完整候选达到 coverage 搜索 128 次的最好分析成本。保留 adaptive 较差结果和同预算对照，不将该现象推广为所有图必胜。

这批大图使用未校准顺序分析模型，作用是验证表达、容量合法性和搜索扩展性；真实实板性能结论仍以完整 FFN 冻结测量为准。具体源图、参数、35 轮记录、Python 图和局限见[大图实验记录](evidence/orbit-full-workload-campaign-plan-20261202.md)。


### 23.2 从零联合搜索达到完整 FFN 实板验收标准

从原始 ONNX 最低合法化起点搜索126个完整Task/data方案，50可执行，200份完整Y通过独立双oracle检查。冻结四组在6个合格输入、各300calls上的中值为：STREAM23.486ms、此前layout-only18.483ms、winner Task配dense权重20.710ms、联合winner14.847ms。按输入配对，联合方案相对STREAM为1.579–1.585×，相对此前layout-only为1.224–1.248×，已超过此前手工获得的方案；计入一次实际host packing加64calls仍为1.492–1.499×。

搜索完整wall3724.435s，solver0.751s，主要成本在Task生成、完整物化和失败处理。76个unknown没有填零成本，也没有声称有限域穷尽。四组12个压力进程的精度失败全部保留，因此结果不能泛化为任意输入/精度均合格。计时是完整预上传FFN，排除上传/下载；不是完整Qwen或单次冷端到端推理。

完整搜索、固定消融、冻结验证及确切运行binary的无损归档已保留到项目本地。详细数据、每阶段时间、完整源绑定和PNG/SVG/PDF见[最终验收记录](evidence/orbit-ffn-zero-joint-search-20261202.md)。表达与联合搜索实现、五种完整图形状的35轮搜索和相关回归已保存；不把未实现的任意后端kernel生成或全图全局最优包含在此验收内。


### 23.3 更正：完整大任务尚未完成

此前结束的是FFN阶段验收，35轮ResNet/Mixer/attention搜索属于分析模型。用户指出“大任务没有做”，因此不能以FFN成功宣布完整大任务完成。现在继续完整Qwen2.5-3B原BF16/128-token prefill以及ResNet/Mixer的真实完整执行与联合搜索，CPU/NPU、转换和传输均纳入实际运行。旧Qwen r19的Q4_0、5-token prefill+decode不能替代该目标。

[本阶段验收标准、真实入口和实时进展](evidence/orbit-full-workload-real-execution-20261202.md)。

### 23.4 完整实板任务的最新边界

Mixer224 的 192 次固定预算完整模型搜索与独立复测已结束：162 个候选准入、30 个 unknown，搜索中的微小优势没有在冻结三输入复测中复现，不能报告加速。实际总 wall 6219.922597 秒，solver 8.345206 秒；本例瓶颈在候选评估与协议，不在求解器。[完整负结果与耗时](evidence/orbit-mixer-joint-224-final-report-20261202.md)。

Qwen 已转向全 36 层、全部 252 个 Transformer Linear 上 NPU，原拟末层 1–3 个 Linear 的低覆盖搜索没有启动。原生浮点路径已真实完成全模型，但严格 KV 门槛失败；定位到实际硬件 MAC 中点舍入与本机 CPU 不同后，隔离实现了片上整数向量算术。该候选已通过三个最差完整矩阵，且三个完整 128-token 输入的所有 logits/KV 与 CPU 逐位一致；最后一次完整计时及其输出门槛也已通过，根代理独立核对全部 584 份数组。固定配置资格总 wall 为 1450.313 秒，完整 prefill 单样本 348.019 秒，本轮 CPU 单样本 0.793 秒；严格软件算术开销很大，没有性能提升，也尚未完成高覆盖联合搜索。原 attention、RMSNorm、RoPE、激活、残差与分类头仍计入完整调用成本。主要矩阵计算能实际放到 NPU，与整套执行是否更快，是两个需要分别验证的问题。[数值定位、源码和实时状态](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。

这给联合搜索补充了明确边界：Task 切分与物理 data layout 的合法性，还须与实际归约顺序、部分和组织和后端舍入语义一起核对；形状/容量/编译通过不自动满足数值合同。当前 provider 已绑定算术实现与完整数值门槛，通用 IR 的完整 `ArithmeticContract` 仍是设计项。已实现的有界候选池、解析排序、zero-first 和未知结果无价格，以及尚未验证的真实大图搜索质量，均见[统一搜索说明](orbit-unified-search-design-20261202.md)。

后续三组完整角色控制（down留CPU、up留CPU、K/V用严格NPU而其他角色用原生NPU）仍被相同KV合同拒绝。新“正常原生乘积＋整数严格add”候选已通过设备探针、小矩阵和三个最差完整矩阵，原始F32与已验证严格实现一致；同三矩阵设备等待单次对照从8.373降至7.015秒（约16.2%），不代表完整模型加速。其完整模型资格与搜索价格均尚未准入，避免把局部kernel改进当作Orbit全图搜索收益。[完整数值与成本记录](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。


### Qwen 数值政策与快速路径更新（2026-12-02）

用户明确允许放宽原生浮点完整 KV 检查。新版本 `kv-atol-1-v1` 仅将 KV atol 从0.1改为1.0，rtol0.1、每数组相对L2≤5%、logits/top-5及完整输出检查保持。明确属于查看旧结果后的授权调整，冻结于新实验前，增加一个heldout输入；旧失败不改写。新完整36层、252 Transformer Linear的真正原生矩阵路径已通过四输入与计时后检查，独立审计730数组/12,556,160元素通过。warmup1/calls3，中位1.475263秒，CPU0.861120秒，固定配置尚无加速；全资格41.794808秒，没有solver调用。此结果解除后续高覆盖候选的数值准入阻碍，不代表联合搜索完成。政策必须随每个候选身份绑定，禁止用旧失败记录伪造新政策价格。详见[完整证据与profile](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。

### 完整 Qwen 首轮真实联合搜索与后续优化（2026-12-02）

在上述显式放宽政策下，已从原始CPU零点完成24个完整配置评价：CPU和15个all252-native方案通过四输入及计时后门槛，8个全row-major方案因额外host布局拷贝超RAM未定价。CPU840.954ms仍全局领先；最快native的目标1339.642ms（完整call1338.521ms＋实际layout准备摊销），相对本轮原生anchor1516.862ms低11.7%，但尚未独立复测。该点只改变全部36层gate的真实tiling/replica；独立事件核对gate减少约125ms，总差177ms中的其余52ms出现在其他角色和host阶段，不能全归因gate。根代理重新核对最佳点730数组、12,556,160元素，全部通过同一政策。

搜索wall25.239分钟，CP-SAT仅0.130秒；外层依赖检查688.028秒、worker进程826.135秒，worker内部的编译、源检查、模型加载、完整数值验证和推理另有嵌套统计，不能重复相加。全部设备owner已释放。[完整记录](evidence/orbit-qwen-native-policy-next-search-plan-20261202.md)、[搜索profile](evidence/orbit-full-workload-qualification-20261202/qwen-native-policy-search-v2-profile/search-profile.png)、[最佳完整调用profile](evidence/orbit-full-workload-qualification-20261202/qwen-native-policy-search-v2-best-profile/complete-call-profile.png)。

真实trace暴露了两个搜索缺口：CPU中心妨碍积累多个native角色的改进，全局探索又反复选择超RAM的全row-major组合。已实现并测试可选context内实测中心、源码访问量/完整循环排序、按源码计算量安排角色探索、显式host布局拷贝联合预算表，以及尚无可行native中心时的坐标邻域启动。新实现通过59项ProgramSearch、357项独立检查及30项CLI检查。[算法语义与验证](orbit-proposal-context-dimension.md)。

第二轮context-v2已从新CPU零点完成24次评价，wall31.514分钟，solver1.193秒；9个取得价格（CPU加8个native），15个编译/RAM unknown。它成功累积v和down两个角色的真实改进：最佳native完整调用1290.635ms，但down的row-major准备677.192ms按8次摊销后，目标为1375.284ms，仍不及首轮1339.642ms；不能只比较warm调用就宣布新方案胜出。四输入及计时后输出再次独立核对730数组/12,556,160元素通过。运行后半程外部进程占用使MemAvailable明显下降，RAMguard未放宽，覆盖损失完整保留。CPU782.152ms仍领先，后续冻结CPU/anchor/首轮best独立七调用复测。[搜索和耗时图](evidence/orbit-full-workload-qualification-20261202/qwen-native-policy-context-v2-profile/search-profile.png)、[完整调用图](evidence/orbit-full-workload-qualification-20261202/qwen-native-policy-context-v2-best-profile/complete-call-profile.png)。

另发现旧attempt coverage把未知联合方案中的choice也算作曝光，且源码候选顺序没有显式rank代价。这可能延后高排名choice的有效实测。后续已实现默认关闭的`local_coverage_policy="priced-source"`：局部提议只统计同context、有效实测价格对应的changed-choice覆盖，严格最后一级使用source顺序；全局仍统计全部attempt，不修改真实成本、完整域排除或全局winner。原搜索59检查、独立扩展806检查与生产CLI40检查通过，含整数边界、构造中取消、跨context隔离、旧默认行为和真实CLI配置。上述两轮完整Qwen搜索早于此补丁，不能把新策略测试当作已测Qwen收益。[实现、验证与限制](orbit-priced-local-coverage-proposal-20261202.md)。

另一条data优化已取得局部设备证据：独立XRT权重BO复用在实际k_proj形状128×256×2048、同原ELF下交错三份权重，10次结果327,680个F32元素逐位相等，6次命中避免对应上传，额外BO峰值2MiB。它是设备可访问buffer复用，不是AIE片上SRAM全权重驻留；单microcontrol不能代表完整Qwen收益。完整模型对照结果见下节。[实板控制与边界](../experimental/native-weight-residency/README.md)。

### 固定方案七调用复测与完整权重复用控制

CPU、native anchor、首轮最佳方案已在三个独立进程中串行完成新的warmup1/calls7，各自重新生成四个CPU参考并检查全部输出和计时后73数组。原CPU中位859.127ms，anchor1461.906ms，最佳native1365.648ms；计入实际准备除以reuse8后分别859.127、1462.898、1366.691ms。最佳native相对anchor的warm下降6.584%，仍比CPU慢58.958%；搜索样本的11.7%不能直接作为冻结复测收益。根代理对三臂分别重新核对730数组/12,556,160元素通过。所有native timed call均为252次原生BF16 Linear，原attention/norm/RoPE/残差/lm_head及搬运仍在完整timer内。这是单session各7调用，不是跨session置信区间。[完整复测证据](evidence/orbit-qwen-frozen-selected-retest-20261202/summary.json)、[七个样本与摊销对比图](evidence/orbit-full-workload-qualification-20261202/qwen-frozen-retest-profile/fixed-plan-comparison.png)。

同一最佳完整七role计划的权重BO两臂控制已启动，source `1e2f0a5d831d4ee40c55dd98ae7491a21797e1b445b4a7a2252b65eaca76c81e`。零额外BO与每owner256MiB、总1GiB两种模式使用相同已有ELF，两个独立进程，各四输入和七调用；准备时fresh MemAvailable10,510,180,352B高于原guard含预算需求9,556,271,568B，worker仍重新检查。此前微测不代替本次完整结果。为留足空间，33份未绑定旧构建产物已校验后可逆归档，释放364MiB tmpfs，当前执行binary及其完整绑定保留；恢复说明见`experimental/artifacts/program-context-unbound-20261202.restore.txt`。此处记录的是启动事实，尚无完整权重复用收益结论。

完整控制现已完成：上述1GiB尝试的resident臂加载前因内存下降被原guard拒绝；另建source、改为每owner64MiB总256MiB，重新执行两个独立完整进程后通过。实际常驻193MiB/18份权重，每个完整forward上传减少193MiB，252次调用中18hits、234stream。warm中位1317.121→1249.909ms，计入首次准备/分配/上传按reuse8摊销后1318.264→1256.922ms。根代理重新核对1460数组/25,112,320元素、657份跨臂原始NPY字节，全部通过。此为单次串行对照，不能声称跨session稳定4.65%收益；B上传之外的device wait等也变化，不能将全部延迟差归因上传。它是固定常驻策略控制，尚非自动选择pin集合/预算的搜索收益。[完整结果、负结果与Python图](evidence/orbit-qwen-full-residency-control-20261202.md)。

三臂冻结复测与两臂权重复用控制的完整输出已作项目本地无损归档：3285份NPY、168份JSON，压缩35.66MiB，原门槛expected SHA、归档解码SHA和归档后原文件SHA全部通过；原输出未删除。归档不包含外部checkpoint/cache/toolchain，也未将大文件纳入Git。[恢复与验证说明](../artifacts/qwen-complete-controls-20261202/RESTORE.md)。新增可选搜索策略及其验证已分别提交`f9de2b0b`、`d70d6eb2`。

### 固定3B的输入长度对照（已完成，2026-12-02）

固定Qwen2.5-3B BF16、batch1、此前七role最佳映射及streaming权重，完整128/256/512-token prefill已完成六个独立CPU/NPU worker。每个Linear一次执行完整M，未在host拆成128调用；10个新完整shape已编译。warmup1/timed7的CPU/NPU中位分别817.628/1341.393ms、1547.955/2190.532ms、3230.809/3661.421ms。根代理独立检查4380次数组读取、169,708,800个候选元素，全部通过同一放宽政策；设备owner已释放。

NPU相对CPU慢64.06%→41.51%→13.33%，支持更长输入摊薄部分开销，但三个长度均未反超，不能据此断言3B参数量过小。每forward权重copy payload仍为5.549GB，copy/sync中位约0.30秒；它不是硬件DRAM计数。512-token NPU另有16.936秒异常样本，保留在全部七次统计中，其中12.722秒落在权重copy/sync区间，底层原因尚不能确定。单session结果不代表跨session稳定性。实验总观测wall731.197秒，包含协调间隔，无求解器调用；未记录独立编译外层wall。[完整结果与实时阶段记录](evidence/orbit-qwen-prefill-length-control-20261202.md)、[Python profile图](evidence/orbit-full-workload-qualification-20261202/qwen-prefill-length-profile/prefill-length-profile.png)。

磁盘清理已释放约24.3GB根盘缓存/可再生中间物和1.14GiB tmpfs；本轮完成后根盘仍约22GiB可用，原始模型、源码与实验结果保留。[清理明细](evidence/orbit-disk-cleanup-20261202.md)。

### Qwen完整单层FFN的连续设备执行消融（2026-12-02）

固定原Qwen3B权重与HIGH矩阵kernel，使用四个真实prompt在层0/17/35的12份完整FFN输入，验证gate/up→SiLU/乘法→down连续设备执行。显式修正激活BF16舍入模式后，两进程各12例×五模式×七调用全部通过；独立审计合计240项输出对照、90,439,680个候选元素，设备激活的三种搬运/提交路径输出逐位相等。原激活舍入失败轮保留，未放宽数值门槛。

CPU完整FFN约16.3ms；原NPU矩阵＋CPU激活/中转约26.3ms；共享设备BO但四提交约25.5ms；共享BO且一次host提交约23.6ms。按输入/层配对，两次进程的延迟下降中位分别3.20%/3.32%与9.45%/11.22%。因此数据路径与提交联合优化有实际收益，但仍未超过CPU。该实现经过设备可访问BO而非全程片上SRAM，一次host提交内部仍有四配置；135.3MB权重上传计入每次完整调用。尚非自动搜索收益或完整36层Qwen的加速结论。[完整协议、失败与复测](evidence/orbit-qwen-ffn-chain-control-20261202.md)、[Python profile](evidence/orbit-qwen-ffn-chain-repeat-profile-20261202/ffn-chain-profile.png)。

### 完整Qwen的连续FFN与权重复用联合上板（已完成）

固定已选Task tiling/replica/column-major布局，将36层FFN共享BO一次提交与256MiB同集合权重复用组合。完整128-token prefill的CPU/原native/仅权重复用/仅连续FFN/二者联合七调用中位分别858.829/1315.902/1319.362/1209.924/1192.695ms。连续FFN降低8.05%，二者联合降低9.36%，仍比CPU慢38.87%；reuse8摊销后连续FFN1210.083ms优于联合1215.608ms。不能把上传字节减少直接等同于端到端加速，权重复用单独在本轮无收益。

完整host提交252→180，输入/输出payload少526.123MB；联合方案设备提交/等待仍约756ms、权重上传约277ms。共享BO并非AIE片上SRAM，一次host提交内仍有四配置。全部25个完整logits/KV门槛独立重算通过，共62,780,800候选元素；两次RAM准入失败保留，相同冻结协议重试通过。实验进程wall合计394.164秒，独立审计13.37秒，无新solver/编译。本轮是固定候选联合消融，非新全域搜索或跨session稳定性结论。[完整协议、各阶段、失败及结果](evidence/orbit-qwen-joint-chain-20261202.md)、[Python profile](evidence/orbit-qwen-joint-chain-profile-20261202/qwen-joint-chain-profile.png)。

### 完整Qwen联合优化已在三轮热态对照超过CPU（2026-12-02）

固定Qwen2.5-3B BF16、全部36层、batch1、128-token prefill及原数值政策，将gate/up映射与共配置、连续FFN、原权重共享和down消费顺序重排复用联合上板。三轮交错CPU/联合中位分别872.091/559.238、855.164/553.634、846.440/544.880ms，热态加速1.545–1.559×，延迟降低35.3%–35.9%。每臂各21个完整调用，CPU辅助算子及head均在timer内。

额外packeddown权重1,623,195,648B；首次准备7.15–7.57秒，约24–25次复用后才摊销胜出，reuse8仍慢于CPU。共享BO是设备可访问DRAM，不能声称全模型片上驻留。该结果为profile指导的显式联合候选实测，非自动全域搜索。最终campaign253.401秒，六worker的30组完整输出门槛、75,336,960个候选元素，以及计数、来源和释放已独立审计通过，全部原始样本与失败保留。[完整结果与实时记录](evidence/orbit-qwen-beat-cpu-goal-20261202.md)、[Python profile](evidence/orbit-qwen-goal-profile-20261202/joint-optimization.png)。

### 完整生成的decode验证（已完成）

固定原Qwen2.5-3B BF16、36层、batch1及128-token输入，两轮交错CPU/NPU，共24次正式生成。生成128/256个新token的CPU中位18.699/36.317秒，联合NPU41.621/83.257秒，即NPU耗时为CPU的2.226/2.293倍。首token约0.56秒快于CPU约0.83秒，但每token decode约323–324ms慢于CPU约138–140ms；已有prefill收益没有转化为完整生成收益。

2292个正式decode步骤约83.5%时间位于设备提交/等待（含配置、DMA与执行）。当前logical M1补零为physical M64，来自选定tiling而非硬件下限；保持N/K权重打包的M32候选仅经源码核查，未实测。两NPU worker一次性权重存储准备27.914/10.218秒，均在正式计时之外，不能用首次费用未摊销解释warm decode落后。Orbit应针对prefill/decode分别搜索Task tiling，并在Data布局兼容时复用权重表示，目标函数计入完整生成及转换/准备成本。

完整256输出同上下文数值资格和最终独立审计通过。v2在v1结果后澄清KV相对L2按完整返回张量归约，新增行L2仅诊断，原拒绝保留；真实greedy从第5个输出分歧，不声称逐token一致或生成质量等价。所有worker与BO已释放。本轮为固定映射扩展及对照，未调用新solver或完成自动全域搜索。[完整协议、阶段耗时与结果](evidence/orbit-qwen-complete-generation-20261202.md)、[Python profile](evidence/orbit-qwen-generation-profile-20261202/generation.md)。

## 24 仓库清理、独立核心收敛与当前进度（2026-12-09）

在将最新进展同步至 `guosran/orbit` 主分支前，仓库已完成清理收口，并将相对 `origin/main`（`e850af2a`）的清理后完整状态合并为单个提交推送，避免将清理前的中间冗余产物带入公开历史：

- **移除旧版后端与冗余过渡产物**：移除旧版内置 Amoeba/Neura 后端及对应转换/测试目录（`thirdparty/neura`、`include/Backend`、`lib/Backend`、`include/Conversion`、`lib/Conversion`、`tools/mlir-amoeba-opt`、`test/multi-cgra`、`test/TaskflowAmoeba`、`test/TaskflowMapping`）以及已退出的静态/同步/e-graph/transfer 过渡组件；清理 `docs/evidence/` 下 4,407 份原始 JSON/图片/日志中间导出文件及一次性实验脚本目录，仅保留 Markdown 证据结论、`artifacts/` 可恢复清单与整理后的 5 个实验模块（`experimental/{common-npu-matmul,data-layout-search,ffn-layout-search,native-packed-layout,qwen-runtime-search}`）。上文部分旧章节指向已清理原始 JSON/PNG 文件的链接对应清理前本地归档，不改变已记录的实测数据与边界说明。
- **保留的独立核心编译器**：当前 `orbit` 构建仅依赖独立 C++/MLIR 核心，保留 `taskflow-opt`、`orbit-layout-search`、`orbit-graph-search` 及可选的 `ORBIT_ENABLE_AIR`、`ORBIT_ENABLE_ORTOOLS`、`ORBIT_ENABLE_SCIP`，覆盖 Taskflow 源图表示、线性与非二次幂因子物理布局（`LinearLayout` / `AccessPatternLayout` / `PhysicalLayout`）、统一 Task/Data 联合搜索、带实测上下文中心的提案策略与核心回归测试。
- **本轮补充收口的记录与模块**：
  - `experimental/native-packed-layout`（[实现与边界说明](evidence/orbit-native-packed-layout-extension-20261202.md)、[模块 README](../experimental/native-packed-layout/README.md)）：将通用 `AccessPatternLayout` 提案接入静态单核 HIGH BF16 `NativeMatrix` 编译器输入，包含 host bit packing、DMA 地址双射证明与 CPU 单测（属 CPU 性质与实现验证，不声称新 ELF 或实板加速）。
  - 同一完整 FFN 搜索时间对比（[对比摘要](evidence/ffn-search-time-comparison-20261202/README.md)）：基于原始运行记录整理 STREAM 原生 MEDIUM 搜索 wall 280.50 s 与 Orbit 联合 Task/layout 搜索 wall 3724.43 s（其中提案求解器累计 0.75 s，第 31 次 callback / 596.72 s 首次发现最终 winner）的工程耗时拆分。
  - 完整 ResNet50 真实后端准备状态（[状态记录](evidence/orbit-resnet50-real-backend-20261202.md)，当前协议保持 `planned-not-executed`）与完整 Qwen 联合搜索记录（[记录](evidence/orbit-qwen-full-joint-search-20261202.md)）。
- **与上游 Amoeba PR 拆分的关系**：面向 Amoeba 上游的小粒度 PR 拆分（如 `graph-relations`、`target-architecture-core` 等）在各自独立分支/worktree 中推进，与 `orbit` 清理后的主线提交保持解耦。
