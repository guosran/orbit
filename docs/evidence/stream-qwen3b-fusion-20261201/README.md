# Qwen2.5-3B 完整图的 STREAM 自动融合分析

状态：完整图冷启动分析失败，共耗时 **2566.267 秒（42 分 46 秒）**，尚未进入求解器。399 个自动融合组及 mapping 已保留；复用 mapping 修复重复操作数后，默认求解器返回 INFEASIBLE。所有实验已结束，无后台运行。续跑时间与冷启动分开记录。

用户要求：batch=1、128-token prefill、全部 36 层，使用 STREAM 的跨层融合流程，记录完整分析和各阶段耗时；若求出结果则进行 Python 可视化。

## 实验范围

- 模型配置：本地 Qwen2.5-3B-Instruct，hidden=2048、FFN=11008、16 query heads、2 KV heads、词表 151936。
- 计算覆盖：全部 36 层、最后一个 token 的全词表 logits、72 个 K/V 输出，共 73 个输出。
- 展开图有 1637 个计算节点；STREAM 展开 Softmax 后共 1745 个计算节点。模型参数不加载数值，只做结构、映射与成本分析。
- RMSNorm、RoPE 等用显式基础操作和仿射索引表达；小尺寸 2 层模型与 HF BF16 eager 对照通过容差检查，不是完整 3B 权重的数值验证，也不保证 bitwise 一致。
- 当前完整实验使用自动 fusion cuts，未强制逐算子切开，未限制非矩阵算子只能单核。初始候选有 109 个多算子组，容量细化后有 **399 个组，其中 361 个是多算子组**。
- 默认 OR-Tools/GSCIP；每个优化目标配置 60 秒限制，整个观测运行配置 3600 秒外层限制。实际结束原因将单独记录。

## 适配与时间边界

这不是未修改的 Torch frontend 端到端运行，也不是 NPU 真实推理：

1. 用完整展开的 native Workload 绕过原 Torch frontend 不支持的操作表示。
2. 对 Cast/Gather 补充分析成本接口，沿用 AIE 输出类型的理想吞吐率。没有实现或校准设备 kernel。
3. Gather 的动态索引以完整词表的保守源访问范围建模，流量和运行周期可能严重高估。
4. 多输出分组适配确保 K/V 输出留在真正产生它的组，且跨组依赖保留。
5. 为完成全图预处理，提供等价的仿射系数提取、稀疏增广 RREF。随机表达式、全部局部 operand maps、0/1/2 层完整图和逐算子组进行了等价检查。这两项改变实现效率，不改变自动切点、约束或求解目标。原始耗时与加速后耗时会分开记录。
6. 原始 AllocationIR 中的通用 `cost_models.intra_core` 标签可能写作 ZigZag；本实验实际走 AIECostEstimator 及 Cast/Gather 扩展，不能用那个通用标签判断后端。

计时起点位于分析 runner 导入 STREAM 之前，覆盖建图、审计、STREAM 分析和结果导出；不包括下载、安装依赖、开发适配代码和事后的绘图。使用原生 span profiler，没有开启 cProfile。阶段明细同时保留 inclusive 与 exclusive 值，汇总使用 exclusive 避免嵌套重复计算。求解器内部时间属于求解调用墙钟时间的一部分。

原先逐算子基线已按用户要求中止，不作为完整跨层融合优化结果。小规模校验、原始预处理诊断和绘图耗时不并入完整运行的总时间。完整运行期间执行过约 12 秒的独立初始分组诊断，主机没有做 CPU 独占隔离；这是单次观测，不是统计性能基准。

## 文件

- `scripts/`：工作负载展开、分组适配、预处理等价加速、计时和绘图脚本。
- `hf_config.json`：本地模型配置。
- `numeric-validation.json`：小尺寸数值验证。
- `fast_affine_validation.json`、`sparse_dimensions_validation.json`：等价预处理验证。
- `initial_groups.json`：容量细化前的初始候选，不能视为最终映射。

本机完整运行目录：`/tmp/orbit-stream-qwen3b-native-20261201/full36-auto-fusion-sparse`。
STREAM 源码目录：`/tmp/orbit-stream-bottlenecks-v2/upstream`。
Python 环境：`/tmp/orbit-stream-bottlenecks-v2/venv/bin/python`。

## 首次完整尝试结果

失败于第一组的 steady-state transfer lowering：`Currently only support single destination for constant output transfer.` 求解器调用数为 **0**，因此目前没有完整 Qwen 的求解结果或预测推理时延。

| 阶段 | exclusive 墙钟秒 |
|---|---:|
| 融合容量与 tile 搜索 | 2481.796 |
| Fusion-fit 额外开销 | 50.379 |
| 初始融合切点 | 11.719 |
| Mapping 构造与 YAML | 12.788 |
| 其余（含建图与导入导出） | 9.584 |
| **总计** | **2566.267** |

详细记录见 `full36-auto-fusion-sparse/result.json`、`timing_summary.json`、`stages.csv`、`wall_breakdown.csv`、`traceback.txt` 和 `run.log`；`fusion_timing.png/pdf` 是实际失败前阶段耗时图。未将失败前耗时称为完整求解耗时。

## 复用 mapping 后的诊断与真实求解

`full36-resume-diagnostic/` 在 5.904 秒内精确复现原错误：全部 399 组计算节点顺序与原 run 完全相同，没有重做容量细化。实际触发节点为 `L0_input_norm_square`（`Mul(f,f)`）。原生 `update_destination_node_inputs` 只改写同 tensor 的第一次引用，第二次旧引用被误接到用于跨组导出的 transfer；其同时连接计算节点和 OutEdge，触发上述断言。

`scripts/repeated_operands.py` 对访问映射相同的重复输入一次性改写全部引用；不同映射明确拒绝，所有 lowering assert 与求解约束保留。`repeated_operands_validation.json` 包含修复前后最小复现及单输入路径检查。

`full36-resume-repeated-fix/`：续跑 **7.524 秒**，STREAM API 5.791 秒；默认 GSCIP 调用 **1 次**，墙钟 **0.151 秒**、内部 **0.070611 秒**，状态 **INFEASIBLE**。首组模型含 **14,994 个变量、37,487 条线性约束**。原生不可行报告：Memory tile_7_5 需要 **19** 个 buffer descriptors，当前硬件模型预算为 **12**。没有完成任何融合组，也没有完整模型预测时延。该续跑时间不与冷启动合并成成功求解耗时。

额外启用原生 `tile_search=True` 的尝试也已结束：**7.383 秒**、1 次 GSCIP（墙钟 **0.149 秒**，内部 **0.069173 秒**），返回 INFEASIBLE，最终报告 `No tile candidate was priced: none is feasible.`。没有修改资源约束、预算或融合组切点。其输出在 `full36-resume-tile-search/`。

`tile_7_5` 是计算 core 47 的 64KB 本地 memory，不是专用 memory tile。原生报告列出了全部 32 个计算 core 的同类 descriptor 限制。这里的 12 来自当前硬件模型配置，不能据此断言真实 NPU 无法执行 RMSNorm 或 Qwen；也不能从一个生成映射推断完整映射空间均不可行。

失败边界和后续可验证方案见 `diagnosis.md`；机器可读总结果见 `experiment_outcome.json`。目前没有成功求出任何融合组，未产生可用于宣称完整模型推理性能的结果。
