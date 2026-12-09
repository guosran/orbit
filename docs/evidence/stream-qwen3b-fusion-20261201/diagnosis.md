# 完整 Qwen 自动融合分析的失败边界

结论：已将完整 36 层、B1/S128 图送入自动融合分析，获得 399 个组（361 个多算子组），但没有完成任何融合组的可行 allocation，因此没有完整模型映射或推理时延结果。所有实验已结束。

| 尝试 | 总墙钟秒 | STREAM API 秒 | 求解调用 | 求解墙钟秒 | 内部求解秒 | 结果 |
|---|---:|---:|---:|---:|---:|---|
| 冷启动，自动融合 | 2566.267 | 2564.411 | 0 | 0 | 0 | lowering 重复操作数重写错误 |
| 缓存复现诊断 | 5.904 | 4.010 | 0 | 0 | 0 | 同一断言，已记录实际传输 |
| 缓存续跑，重复操作数修复 | 7.524 | 5.791 | 1 | 0.150568 | 0.070611 | INFEASIBLE |
| 缓存续跑，启用原生 tile search | 7.383 | 5.552 | 1 | 0.149140 | 0.069173 | INFEASIBLE，无候选被成功估价 |

这些是不同尝试，不能相加称为一次成功的完整分析耗时。两次真实求解采用默认 OR-Tools/GSCIP，单目标 60 秒限制；它们因不可行提前终止，未触及限制。

## 重复操作数错误及修复

首组包含 embedding 与部分 RMSNorm。`L0_input_norm_square` 是 `Mul(f,f)`；`f` 还要被后续融合组使用，因而同时需要组内读取和组间导出。

原生 `stream/allocation/lowering.py:update_destination_node_inputs` 使用 `inputs.index(tensor)`，只替换第一次使用。第二个输入仍指向旧 tensor，并误连到用于导出的 `Transfer(L0_input_norm_f32_3)`。该 transfer 因而同时有 `L0_input_norm_square` 与 `L0_input_norm_f32_bridge_out` 两个目的地，触发第 464 行 `Currently only support single destination for constant output transfer.`。它不是模型中必须存在的多目的地常量传输。

修复在进程内替换该方法：同一个 reader 重复引用同 tensor，且各 operand access map 一致时，一次替换全部引用。保持 operand 数量、全部访问映射和计算类型；不同访问映射明确拒绝处理。单引用走原生方法。没有移除断言、约束、计算节点或输出。最小复现显示原方法产生 `[new, old]`，修复后产生 `[new, new]`，见 `repeated_operands_validation.json`。完整缓存续跑通过原错误位置并实际进入求解器。

## 缓存复用边界

没有重新做 42 分钟容量细化。根据已保存的每组最后一个计算节点重建分组，并逐组断言所有计算节点名称及顺序与之前完全相同；使用原来的 399 个 YAML。完整图仍有 1745 个展开后的计算节点和全部 73 个模型输出。源 mapping 的切点、core 分配及 tiling 均保留。

## 当前生成映射不可行

第一组的 MILP 有 14,994 个变量、37,487 条线性约束。GSCIP 返回 INFEASIBLE。原生报告列出 32 个计算 core 本地 memory 的 buffer descriptor 限制；每个至少需要 19，当前硬件模型预算为 12，缺少 7。

例如 `tile_7_5` 属于计算 core 47，本地 memory 为 64KB；它不是专用 memory tile。当前 `aie_tile.yaml` 的配置包含 `max_object_fifo_depth: 12`。报告的最小需求项包括 embedding 权重、输入、各个 RMSNorm 中间 tensor，以及组间导出所需的副本。详细项见 `full36-resume-tile-search/infeasibility_report.json`。

生成器的 `_fits/_capacity_refine` 主要通过 CapacityTiler 细化操作数内存容量；descriptor 限制在后续 allocation 建模时暴露。启用现有 `TileSearchStage` 后，该配置也未找到可行候选。这里证明的是这些生成映射在当前资源模型下不可行，不能推出 Qwen 不能在真实 NPU 上执行，不能推出整个映射空间无解，更不能用它衡量完整模型的求解复杂度。

## 后续可验证的改进方案（未实现）

1. 将 descriptor 的保守需求检查反馈给融合分组，遇到明确超预算的组只细化该组，再验证完整图节点、跨组依赖和 73 个输出仍覆盖。保留其他组的缓存，并保留多算子融合。
2. 扩展 core 分配候选，让融合组内不同操作占用不同 core 子集，减少同一计算 core 所需的独立传输缓冲；每个候选仍经过全部原生 DMA、内存与 descriptor 约束。
3. 若要复用 descriptor 或消除同 core 中间搬运，需要显式增加生命周期或设备 kernel 语义，并通过实际 codegen/运行验证。直接增大预算或删除资源约束不能作为有效修复。

成本模型依旧含未校准 Cast/Gather 理想吞吐接口，Gather 访问范围为保守完整词表。即便后续找到可行映射，也需单独验证真实访存和设备执行，不能把当前分析直接解释为 NPU 实测性能。
