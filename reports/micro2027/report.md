# Orbit · MICRO 2027 中文评审报告

Cross-Hierarchy Task-Graph and Physical Data-Layout Co-Optimization for Spatial Accelerators

**盲评给出 Strong Accept。独立核查建议先修复图 8(a) 再投稿。** 图中 40 个点可用脚本的随机公式逐点复现，无法用来验证表 IX 的 64 条实测配置。原始实验统计仍待核对。文末附完整核查清单。

## 盲评结果

P-Accept 估计通过共识门槛的概率为 **74.5%**（90% 区间 56.6%–88.3%），单次投稿估计为 **62.4%**（90% 区间 48.4%–75.9%）。工具使用的历史基准为 21.0%，去噪估计为基准的 3.55 倍。分数没有计入绘图脚本核查结果。

标准流程通过。评审模型为 GPT-6.3-Astra，使用 10 篇 MICRO 2026 同领域录用论文，平均主题相似度 0.072，3 轮匿名置换。视觉、独立维度和双向对照均开启。列表排序信号为 86.4%，两两比较信号为 43.0%，后者权重为 35%。第一组缺少奖项层级对照。

**第二阶段层级校验失败。** 第二组有 1 篇最佳论文、4 篇提名、5 篇普通录用论文。Orbit 的模型得分为 96 分，平均排名 1/11，在 5 篇获奖或提名论文之前。25 组跨层级比较中只有 7 组符合实际奖项顺序（28%，Somers’ D = −0.44，置换 p = 0.155）。请勿据此推断获奖竞争力。

| 维度 | 第一组平均排名 | 第一组百分位 | 第二组平均排名 | 第二组百分位 |
|---|---:|---:|---:|---:|
| 创新性 | 5.67/11 | 53.3% | 1.00/11 | 100.0% |
| 方法严谨度 | 1.00/11 | 100.0% | 1.00/11 | 100.0% |
| 实验充分度 | 1.00/11 | 100.0% | 1.67/11 | 93.3% |
| 表达清晰度 | 1.67/11 | 93.3% | 2.33/11 | 86.7% |
| 抗拒稿能力 | 1.00/11 | 100.0% | 1.00/11 | 100.0% |
| 综合评价 | 1.00/11 | 100.0% | 1.00/11 | 100.0% |

## 盲评意见

### 相对优势

- 图 2 和表 IV 给出了硬件约束如何阻碍顺序优化的实例。每组交错采样 20 次，Qwen down_proj 耗时 8.906 ms，相对先图后布局加速 2.676 倍。
- 表 III 统一了六组实验的缓冲区、常驻上下文和微内核，增强了对加速来源的解释力。
- 表 IX 报告了 8 个未见形状的留出验证，包括非二次幂维度。7 组选择距最优不超过 5%，4 个非法配置均被拦截。
- 表 VIII 和图 5 展示了可在真机运行的编译结果。8 个小例全部通过，四任务 BF16 FFN 相对两种顺序优化分别加速 1.716 和 2.143 倍。

### 修改建议

1. 表 XI 声称全自动编译，第 VI 节却指出整网自动生成尚未验证。清单中的轴序错误还影响了先布局后图优化这组 FFN 对照的复现。
2. 与 Dato/Allo 的 7 个 GEMM 相比，几何平均加速为 1.04 倍。缺少波动统计来判断 1.01–1.03 倍的差异是否显著，也缺少整图对照。
3. Versal 上的解码和预填充收益混合了硬件、精度与运行时改动。另报的 1.22 倍核分配收益缺少同等力度的真机验证。
4. 最优性证据仅覆盖小规模枚举空间。8 起点交替搜索在 5 个图中有 4 个达到最优，在十任务图上快 4.8 倍。6 个 CGRA 分析模型用例上交替搜索均追平 Joint。
5. 冻结模型的留出集 MAPE 为 40.80%，高于仅按字节数估计的 28.82%。调用次数、扇出策略切换与 Qwen 的 6.11 秒准备开销需要实测摊销。

### 委员会讨论

**支持理由**　受控真机消融、独立排序验证和硬件引发的图与布局耦合支持录用。整网自动化程度、相对最强外部基线的有限收益及跨平台实验的归因问题限制了最佳论文竞争力。

**主要风险**　自动编译的主张超出了端到端验证范围。整网依赖单独执行的内核，大型多任务比较依赖模型，一组实测 FFN 基线还需手动调整打包顺序。

## 第一组双向比较与论文清单

**GPU-Tile-Sim: A Tile-Centric GPU Simulation Framework for LLM Hardware-Software Co-Design**　胜（+1.0）  
Orbit 小幅胜出。受控硬件对照、可执行编译结果和留出集选择质量直接支持其核心主张。GPU-Tile-Sim 的抽象很有价值，新架构结论则更依赖尚未验证的资源与执行假设。

**DMA-Latte: Expanding the Reach of DMA Offloads to Latency-Bound ML Communication**　胜（+1.0）  
Orbit 小幅胜出。统一搜索覆盖更多相互依赖的决策，即使不依赖 Versal 的综合加速，真机消融与留出验证仍支持主张。DMA-Latte 的机制较依赖特定平台与工作负载。

**SCOPE: Array-Native Nonlinear Acceleration for LLM Inference via Shape-Constrained Neural Approximation**　胜（+1.5）  
Orbit 获胜。SCOPE 的算法与硬件协同设计有吸引力，但性能收益更多依赖仿真假设。Orbit 有直接真机对照，DMA 建模和收益归因仍需解释。

1. DMA-Latte: Expanding the Reach of DMA Offloads to Latency-Bound ML Communication（普通录用）
2. Sparse by Command: Task-Conditional Compute Skipping for Multi-Task Inference Accelerators（普通录用）
3. HeteroMosaic: Exposing and Exploiting Heterogeneous Opportunities for Energy-Efficient Edge LLM Inference（普通录用）
4. GPU-Tile-Sim: A Tile-Centric GPU Simulation Framework for LLM Hardware-Software Co-Design（普通录用）
5. Enabling Spatially Fine-Grained DVFS in Neural Processing Units for Energy-Efficient LLM Serving（普通录用）
6. The Turbo-Charged Mapper: Fast and Optimal Mapping for Energy-Efficient and Low-Latency Accelerator Design（普通录用）
7. Capstone: Power-Capped Pipelining for Coarse-Grained Reconfigurable Array Compilers（普通录用）
8. AMMA: A Multi-Chiplet Memory-Centric Architecture for Low-Latency 1M Context Attention Serving（普通录用）
9. SCOPE: Array-Native Nonlinear Acceleration for LLM Inference via Shape-Constrained Neural Approximation（普通录用）
10. SystolicAttention: Fusing FlashAttention within a Single Systolic Array（普通录用）

## 第二组双向比较与论文清单

**AIPerf: Meta's Performance Modeling and HW/SW Co-Design Framework for Datacenter-Scale LLM Training**　胜（+1.0）

**EdgeXpert: An Edge Device for Memory-Efficient LLM Inference with Mixture-of-Experts and Speculative Decoding**　胜（+1.5）

**Exploring the Efficiency of 3D-Stacked AI Chip Architecture for LLM Inference with VOXEL**　胜（+1.0）

1. Caerus: Prefetching by Thinking Globally and Acting Locally（Best Paper）
2. SagePTE: Co-Locating Guest and Host PTEs to Accelerate Virtual Memory Translation（Best Paper Nominee）
3. Rebasing and Optimizing Cache Miss Handling: Fetching Beyond MSHR Capacity（Best Paper Nominee）
4. TEMPO: A Tag-Based Framework For Efficient Memory Ordering（Best Paper Nominee）
5. CuLifter: Lifting GPU Binaries to Typed IR（Best Paper Nominee）
6. AIPerf: Meta's Performance Modeling and HW/SW Co-Design Framework for Datacenter-Scale LLM Training（普通录用）
7. Auto-Scaling Heterogeneous Neural Processing Units for Energy and Cost-Efficient LLM Serving（普通录用）
8. EdgeXpert: An Edge Device for Memory-Efficient LLM Inference with Mixture-of-Experts and Speculative Decoding（普通录用）
9. Exploring the Efficiency of 3D-Stacked AI Chip Architecture for LLM Inference with VOXEL（普通录用）
10. DeepStack: Facilitating Co-Design Exploration of 3D DRAM-Stacked Accelerators for Distributed LLM Inference（普通录用）

---

# Orbit 投稿前核查 · MICRO 2027

核查对象为 2026-12-14 19:24 生成的 main.pdf，共 11 页，SHA-256 为 `1f518ddb9f9623286e82891b29b38ce6a5d0e34ce948465d934ff091025b780d`。本核查独立于 P-Accept。盲评器只见经匿名化的论文，未读绘图脚本。以下结论来自稿件、绘图代码和 PDF 内嵌数据，没有重跑硬件。

**建议暂缓提交。先修复图 8(a) 的数据来源，再决定如何表述泛化效果。** 论文最值得保留的主线是一个可被实验检验的机制。改变并行度会让原本可执行的 DMA 描述符失效，改变布局则能重新开放一部分调度选择。Qwen 的 5.375 MiB 步长案例与自动生成的四任务 FFN 能把这一因果关系讲清楚。

## 1　图 8(a) 的 40 个散点无法证明表 IX 的 64 个观测

正文和图注写的是 8 个未见形状、64 条合法配置及 4 条非法配置。图内却将 64 标为形状数。绘图脚本第 424–445 行列出 5 组各 8 个手填的横坐标，并把每个横坐标乘以以 1.38 为均值、0.08 为标准差的随机因子来生成纵坐标。种子为 42。图中的相关系数与 regret 是文本常量。

| 核查项 | 稿件报告 | 从第 9 页图 8(a) 反解 |
|---|---:|---:|
| 合法配置数 | 64 | 40 个标记 |
| 全局 Spearman ρ | 0.9612 | 0.998311 |
| 全局 MAPE | 40.80% | 38.3061% |

复核程序直接解析主稿 PDF 中各组标记的累积平移量，按脚本的对数轴范围还原横纵坐标，再独立复现随机公式。两者最大绝对差小于 10⁻⁹ ms，见输出。这排除了仅由点重叠、图例遮挡或脚本版本差异造成少计的解释。**这些计算只核实了图的来源。不能据此断定表 IX 的原始测量有误，也不能把复算的 0.998311 写回论文。**

建议从实验日志导出每个形状、配置的唯一 ID、合法性及拒绝原因、冻结参数版本、实测重复值、预测值和摊销口径。用同一个数据文件一次生成表 IX、图 8(a) 和摘要数字。对 8 个形状逐一报告所选方案、最快合法方案和 regret，解释最差的 14.66%。若暂时找不到原始日志，先撤下该散点图和无法复核的相关定量主张。

## 2　把能归因于联合优化的收益单独测出来

- **最强基线。** 第 V-G 节写明 8 起点交替搜索在 5 个图中有 4 个达到模型最优，W3 还快 4.8 倍。W1、S=512 是当前最关键的区分样例。对 Joint、8 起点交替、两种顺序方法分别使用相同候选评估次数和相同时间预算，分别画出两组结果。报告各方法最终选中配置的真机延迟、编译用时和搜索开销。增加一个不会出现耦合障碍的负对照，说明何时可以直接使用交替搜索。
- **可部署搜索与穷举的关系。** 算法 1与第 V-D 节给出 beam search 和 64 个状态的限制。图 3(a) 的 Joint 使用 250 次评估，而第 V-G 节提到穷举。请分别定义状态、候选、内层评估和 oracle。列出有限预算的 beam 相对穷举的差距，并说明无损剪枝成立的条件。至少用一个具体算例展开 InnerSolve 如何枚举、剪枝及处理不可行图。
- **公平性。** 表 VII称比较使用相同的 110 个合法配置，同时记录 bytes-only 选中 1 个非法方案。表 IX 也包含额外拒绝项。请分开报告合法集上的排序和 regret、完整候选集上的非法选择率。增加共用合法性过滤器的 bytes-only 版本，展示 P1 单靠排序带来的增益。解释非法选择对 regret 分母和惩罚的影响。

## 3　区分实测范围、自动生成范围和平台端到端收益

| 证据 | 可以支持的结论 | 需要补充 |
|---|---|---|
| 表 II 和 III | 三模型端到端时间与线性层的六路消融分别成立 | 摘要中的 1.19–2.09×、2.47–3.00× 来自纯设备投影总时间。计入相同主机 I/O 后为 1.34–1.64×、2.03–2.29×。给各指标明确命名。 |
| 图 5(b) 和局限性 | S=512 四任务 FFN 的 29.82 ms 对 51.16/63.91 ms 是最直接的自动生成实测 | 说明完整模型的执行路径。修复 manifest 的轴序不一致并用同一个主机打包器重测各组，记录哪些结果依赖修正。 |
| 表 XII | 依据表内时延复算，对 IRON 几何均值 3.3129×，对 Dato/Allo 为 1.0423× | IRON 只有 6 个可运行用例，另 1 个编译失败。Dato/Allo 有 7 个。为接近 1% 的差异给出配对置信区间，核对两边编译计时的起止点。 |
| 表 X | 从 8 核 BF16 到 32 核 Q4 的整套系统演进获得 18.03× | 固定精度、核数、启动方式和 AXI 读取器后再切换布局策略。区分 312.5 MHz 的独立综合与 300 MHz 的板上时钟。95.3 ms 是 GEMM+XRT，383.5 ms 才是完整 TTFT。 |

## 最后一次稿件检查

- 图 4(b)把 100 MiB 下的 2/36 画成实际打包层数。表 VI 与正文把它写成容量上限，统一策略实际选择 36 层均不打包。建议拆成“容量允许”和“实际选择”两列。
- 图 5(a)的标题为十路消融，图中只展示 5 组系列。展开合并的策略，或在图注中列出未展示的项及其是否相同。
- 第 VI 节仍写两个实测平台。摘要包含第三个平台 NPU1，应说明其验证范围仅为 GEMM 对比。首页作者栏留有实名和团队信息，准备匿名稿时清理。压缩摘要，优先保留硬件限制、搜索机制、同条件实测和一个可追溯的泛化指标。
- 第 9 页两处正文跨栏叠字，分别在解码段的“1,700.1 ms/tok”和二维搜索段的长内核名处。引入可断行点或将内核清单移入表格。表 XI 的 “C++ Full Auto” 也需与第 VI 节统一，并避免把精度或布局策略填进带有带宽百分比或每核吞吐量单位的列。

## 评审可能要求的最小 DMA 证据

式 (2)把不连续访问段数直接用于约束描述符池占用。请区分连续段数、经多维编码和合法拆分后需要的描述符总数，以及同一时间占用的槽数。给出一个多段由单个描述符覆盖的合法例子，以及一个超出硬件能力的反例。对 5.375 MiB 的实例列出实际循环顺序、维度、步长和后端拒绝原因。注明改换遍历次序、拆分或分批提交能否恢复合法性，及其代价。若检查器只覆盖受限模板，应将“硬件不可行”收窄为“当前生成器不支持”，分别统计误拒与漏拒。

