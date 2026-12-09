# Orbit 表达与搜索：本轮实施记录

起点快照：`3975daaa`（2026-12-01）。用户收敛后的范围：Task 优化只考虑 replica 与 tiling；tiling 覆盖输入、中间、输出坐标及必要的有序归约切分；跨算子层间复用由 data 驻留、共享和搬运表达，不增加 DFG 算子融合要求。

本文随代码和测试更新。未列为通过的项不能当成已验证能力；不以任意源程序、任意后端或无界全局最优为完成标准。

| 部分 | 当前进展 | 验证状态 |
| --- | --- | --- |
| F₂ Linear Layout | 位线性映射、XOR、rank、复合、逆与 preimage；接入 dense PhysicalLayout、注册JSON、host pack与回放 | 集成689小矩阵穷举、59项注册检查通过；Python16项通过；独立ASan/UBSan通过 |
| 整数布局 | 保留非2次幂 exact factor/permutation | 既有720排列和FFN地址测试通过 |
| Task tiling/replica | 扩展 M/N/K 投影坐标、有序K分块；候选生成时排除归约轴replica | 不整除M5/N7/K9、K累积顺序及中间结果fanout数值oracle集成通过 |
| 源图搜索 | 默认 replica+tiling；保留baseline；task变换后重新生成data选择；compound完整评价 | compound、fairness、取消/截止、既有search与source pipeline均通过；identity动作重复枚举已修复 |
| Data驻留 | 默认策略外增加逻辑region×memory的显式覆盖；版本和消费者保持原图 | builder/checker/rebind/JSON已接入；数据组织87项检查通过 |
| Data复用搜索 | 从同版本重复消费者提出有限保留/重导入选择，调用现有region搜索与完整whole-task调度 | 26项选择性驻留检查和端到端CLI通过；精确重放恢复相同图与指纹 |
| 新上板性能 | 已完成访问驱动自动布局搜索→完整FFN编译→板测 | 9候选108.171s；两合格profile约1.27–1.28×；详见[自动搜索验收](orbit-ffn-automatic-layout-search-20261201.md) |

## 明确语义

- LinearLayout 的方向是 **physical coordinates → logical coordinates**，按二进制位在 F₂ 上映射。密集物理副本只接受双射；有复制的映射可在代数层分析，不自动赋予后端复制能力。
- `56` 等非2次幂仍由整数布局表达；没有把域补齐和无效元素成本藏起来。
- K维tiling保留前一片的累积状态，顺序执行；不能把它误称可无依赖并行的replica。
- Data驻留选择匹配已有源区域原子，不能任意切开未被证明的访问区域。重配置销毁local memory的后端边界不能被保留策略绕过。
- 所有搜索候选最终按完整图合法性、内存、资源和时间评价；未知成本、预算耗尽与不可行严格区分。

分项记录：[Linear Layout](orbit-linear-layout-20261201.md)、[Task维度](orbit-task-tiling-replica-20261201.md)、[源图搜索](orbit-graph-search-scope-20261201.md)。

## 实现边界与搜索分工

1. 外层 `searchTaskflowSource` 在实际Taskflow源图上改replica/tiling/placement，并在改动后的图重新提出data策略。每个完整候选经过replay、normalization、后端能力和整图评价；不把局部收益直接相加。既有native residency/grouping evaluator继续负责设备配置与实际后端成本。
2. 新 `searchProgramDataReuse` 是whole-task图的data内层问题：从同一version在同一memory的多个消费者识别复用，用已有region-memo有限邻域搜索选择region×memory的保留策略。它通过完整builder与独立checker重新建立搬运、生命周期、容量及serial schedule。native invocation图由此API显式拒绝，不能用dependency-order witness冒充已知耗时。
3. 既有layout search接受整数或F₂布局候选，通过注册实现或complete-plan callback估价；任意XOR映射不会自动生成匹配的AIE kernel。
4. Taskflow counter域中的K切分已实现；hyperblock内部保留的nested affine K尚未自动提升成可切分域。不能据当前M/N/K测试宣称支持任意循环程序。

源图baseline始终保留为扩展起点；已评价可行的baseline不会因搜索预算耗尽而丢失。输入不合法、准备阶段超限或在首次评价前取消时可以没有结果；未知成本不当作0。选择性驻留搜索的`maxVariables`按二选一alternatives计数，`maxTupleCells`另约束selector展开与比较规模，准备阶段计入wall预算。编译/校验callback仍是同步不可抢占的软截止。

## 表达如何承载优化

| 对象 | 表达什么 | 搜索改变什么 | 必须证明什么 |
| --- | --- | --- | --- |
| Task与counter域 | 实际算术、输入/输出索引、迭代范围 | replica、tiling、已有合法placement | 输出覆盖不重不漏；归约顺序与状态传递正确 |
| Region + Version | 一块逻辑数据及某次写入产生的值 | 只使用已分析的准确区域 | 消费者读取正确版本，不能因重用而拿到旧值 |
| Copy + Allocation | 此版本在哪块memory拥有实体副本 | 保留、重导入、已有合法搬运路径 | producer先于consumer、release晚于所有users、峰值容量合法 |
| PhysicalLayout | 副本内坐标如何对应物理地址 | 已注册整数布局或F₂布局候选 | layout双射、packing逐字节正确、consumer artifact匹配 |
| Event + Schedule | 计算、搬运及资源占用发生顺序 | 由完整图评估器为选中候选重建 | 依赖、资源与成本口径一致；未知成本明确保留 |

位置不是一张额外的逐时刻表：copy的memory与生存区间共同回答“这个版本在这一时刻存在哪里”。同版本可以有多个copy。跨层复用体现为后续Task读取同一copy，减少重新创建和搬运；无需把Task算术拼成一个新DFG。

搜索流程可以读成：

```text
已认证源Task图
  → 合法 replica / tiling / placement 候选
  → 在变换后的真实图重新提出 data 候选
  → 原子候选和有界 task+data 组合候选
  → replay + normalize + capability
  → 完整图的副本、搬运、资源、内存、时间评价
  → 保留最好可行解和baseline，输出可重放选择
```

这里借鉴的是已有工作的通用方法：把layout作为精确映射（Triton Linear Layouts），把存活区间纳入资源约束（OLLA等），用有限候选/局部邻域搜索后交完整评估器决定收益。实现没有照搬这些系统，也没有声称这些思想本身是Orbit首创。详见已有[实现调研与SDA方案](orbit-sda-data-implementation-proposal-20261201.md)。

`source_auto_candidates`的具体搜索不会穷举所有布局、位置和调度的笛卡尔积；native data scope仍由后端提供。新的选择性驻留内层通过whole-task CLI公开，未自动接入任意native执行器。原生copy的`row_major`合法性限制仍在；注册packed-input路径可使用F₂布局。

## Motivation与复现

六个真实Task，CPU产生X/Y，NPU按X、Y、Y、X使用。每块64B、SRAM128B：全部重导入为256B搬运；全部保留需192B峰值而非法；搜索选择只保留Y，搬运降为192B、峰值仍128B。相同算术和源Task下，合成完整serial成本10.4→9.3ms。这个例子展示“保留哪块data”的选择，不能当成新板测结果。

![选择性驻留的完整图权衡](orbit-selective-data-reuse-20261201/reuse-tradeoff.png)

[详细说明与CLI回放](orbit-selective-data-reuse-20261201.md)、[实际结果JSON](orbit-selective-data-reuse-20261201/results.json)、[PDF图](orbit-selective-data-reuse-20261201/reuse-tradeoff.pdf)。

本机已通过：

```sh
cmake --build /tmp/orbit-review-full-build --target \
  check-taskflow-expression-search check-taskflow-data-layout \
  check-taskflow-source-tiling check-taskflow-source-replica \
  check-taskflow-source-search check-taskflow-source-mapping-actions \
  check-taskflow-source-pipeline check-taskflow-source-pipeline-air -j 3

cmake --build /tmp/orbit-review-full-build --target \
  check-taskflow-public-search check-taskflow-region-search -j 3
```

具体证据包括：689个F₂小矩阵穷举、720种整数排列、59项注册检查、16项host/CLI+7项旧bridge、27项layout search、13项production adapter、26项选择性驻留、87项data organization。公共搜索29/61/192/27/42/77项和30/8/10/5个CLI用例通过；region search24项及CLI通过。AIR项是编译/检查，device submissions为0。

原始成功日志、汇总和本轮实现文件哈希保存在[验证目录](orbit-expression-search-20261201/checks.json)。

保留的边界：没有新增任意布局kernel codegen、producer-consumer tile streaming、partial-reduction reassociation、任意内嵌循环切分、跨硬件重配置的隐式SRAM存活；也没有证明全局最优。多归约维度仅允许保持每个输出原累加序的最外层有效归约轴切分，错误内层切分有3.5→7.0的数值反例回归。
