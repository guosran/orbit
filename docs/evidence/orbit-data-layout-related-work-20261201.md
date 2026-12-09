# Orbit 数据物理布局与联合优化：相关工作初步核查

日期：2026-12-01。范围：核对一手论文和官方文档，区分分片布局、物理地址布局、转换实现和持久副本决策。本报告是有边界的初步调研，不是穷尽性新颖性证明。用户后续明确名称为 **Dato**，不是 BATO。

## 1. 可直接采用的结论

“支持数据重排”“联合布局与计算实现优化”“预打包后重复使用”均已有明确先例，不能单独作为 Orbit 首创。当前更值得验证的候选是：在同一个 task-data 图中，把外存 blocked packing、转换执行位置、DMA 访问形状、CPU/NPU 任务映射、不同布局副本的精确存活区间和跨调用复用收益联合起来选择，并用真实设备成本验证。是否已有工作完整覆盖这个组合，尚需进一步逐项比对，不能仅依据本次搜索判定没有。

## 2. Dato：存在两层不同的 layout

[Dato 官方论文 v1](https://arxiv.org/html/2509.06794v1) 的 §3.4 确实用 R/S 表示 tensor 轴在 PE 间的复制/分片。但 §5.2 另有细粒度物理布局：以 offsets/sizes/strides 表示 tile、pack、transpose 等变换，组合消除冗余，并将合法变换折入 DMA 描述符。因此“Dato 只有 sharding/replication”不成立。§6 明确其 DMA 调度以函数跨度保守近似参数存活期，而非逐 tile 精确追踪；这是可继续比较的具体边界。

论文链接： [§3.4 Layout Type](https://arxiv.org/html/2509.06794v1#S3.SS4)、[§5.2 Fine-Grained Layout Optimization](https://arxiv.org/html/2509.06794v1#S5.SS2)、[§6 Implementation](https://arxiv.org/html/2509.06794v1#S6)。

官方代码侧的补充证据：[Allo 开发讨论 #351](https://github.com/cornell-zhang/allo/discussions/351) 中，2025-06-29 记录 ViewWithLayoutOp、tile 内 load/store 重排，以及将变换移到 memory-tile DMA 或外存 runtime sequence 的方向；2025-07-05 记录其改名为 TransformLayout。这是维护者的实现记录，不等价于本次已对固定 revision 全部 pass 逐行审计。不能根据高级 R/S 类型推断底层没有 packing。

## 3. 与物理重排直接相关的先例

| 工作 | 已明确覆盖 | 对 Orbit 的含义／尚待核查范围 |
|---|---|---|
| [Optimal DNN Primitive Selection with PBQP，2017/2018](https://arxiv.org/abs/1710.01079) | 将 DNN primitive 选择、特定物理数据格式及格式转换成本作为联合优化问题；用 PBQP 求解 | “kernel 实现 + layout + conversion cost 联合选择”已有先例；不能把这一组合本身作为首创 |
| [TASO: Time and Space Optimization for Memory-Constrained DNN Inference，2020](https://arxiv.org/abs/2005.10709) | 用 ILP 为全网选择 primitive 与 layout，并约束／权衡 workspace 内存及延迟 | “全图 layout 联合内存约束”也不是空白。这里是该同名论文，勿与其他 TASO 项目混淆 |
| [ALT，EuroSys 2023](https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf) | §4 的 split/reorder/fuse/unfold/pad/store_at；§5 联合图级布局与算子级 loop 调优，包含 blocked GEMM 布局；传播布局以减少转换和 fusion 冲突 | 与“先定 tile 再重排权重”高度相关，应列为主要比较对象。自动搜索 blocked layout 与 loop 的联合空间本身已有明确先例 |
| [Tensor Seeks Layout，2026-08](https://arxiv.org/abs/2608.21555) | 将数据流图上的 layout 选择形式化为算子成本 + tensor 转换成本；给出 bounded-treewidth 算法与一般图 MaxSAT，并在 AI accelerator 编译器中评价 | 图表示、全图选择和求解器最优不自动构成创新；该文也指出复杂搬运的成本模型误差会影响最优解的真实收益 |
| [CuTe 官方布局文档](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) 与 [布局代数](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html) | 分层 shape/stride 映射及 composition、division、tiling 等操作 | 用布局映射表达 blocked/interleaved 数据组织已有成熟抽象。Orbit 的贡献应体现为决策与执行模型，而非重新发明地址映射 |
| [ONNX Runtime 官方 C 使用文档](https://onnxruntime.ai/docs/get-started/with-c.html) 的共享 pre-packed initializer 部分 | 初始化器预处理后重复使用；可用 PrepackedWeightsContainer 在 session 间共享预打包权重，避免重复副本 | “pack 一次、多次调用复用／共享副本”已有生产系统先例；需要进一步比较自动决定何时生成、淘汰及保留多种布局的策略 |

ALT 是本轮最接近 blocked-layout 联合搜索的工作。其 §4.1 明确给出物理布局 primitive；§5.1 的 GEMM 模板同时切分 M/K/N，形成分块存储，并与 loop 空间一起调优。论文覆盖布局传播和转换消除。因此不能把 split + reorder 权重本身称为 Orbit 新算法。[作者论文](https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf)

## 4. 用现有 SwiGLU 例子检验实际差异

本地板测已经验证外存权重重排使完整 FFN 热态耗时下降约 21%，且采样 front core 的输入等待下降；它证明一个有价值的优化机会，尚不能证明自动优化方法的新颖性。建议将下一步系统能力写为待实现、待验证的联合决策：

1. 同一逻辑 tensor 可以有多个物理副本，每个副本记录 layout、存储层级、版本、容量和生存区间。
2. packing 既可以是 CPU/NPU 上的显式 task，也可能折入 DMA 或 producer；不同实现有不同 CPU、DMA、SRAM 和外存成本。
3. 随调用次数、内存预算、tile 参数和并发任务变化，自动决定是否生成 packed 副本、生成时间与释放时间。
4. 用访问形状而非仅搬运总字节数估计 DMA 服务时间；同时计入转换、上传、配置、同步和容量竞争。

最有辨识度的实验不只是重现长期复用收益，还包括：一次调用时放弃昂贵预打包；内存不足时不保留冗余副本；多个消费者偏好不同布局时在转换、复制和重算／映射变化间作出选择。对照应至少包含固定布局 STREAM、本地 packing 策略、类似 ALT 的布局／loop 联合选择以及只按字节数建模的消融。这里提出的是实验设计，不声称这些能力已实现。

## 5. 取证范围和未解决项

- 以上正面能力均来自原始论文或官方项目材料；没有把搜索结果未命中作为“不存在”的证据。
- Dato v1 已足以推翻“只有 R/S”这一全面断言。其当前代码中物理布局 pass 的确切实现状态和固定 commit 行号，应另做代码审计。
- 尚未完成对各系统跨调用多布局副本策略、在线 eviction、异构调度和精确 lifetime 的全文／代码交叉审计；不能把“未在本轮段落中看到”升级为“不支持”。
- STREAM 本身的论文／固定代码核查由主任务独立记录，应优先采用该结果，不能用本报告替代。
