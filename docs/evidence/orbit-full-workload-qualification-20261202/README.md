# 完整模型资格与独立审计（尚非正式搜索完成）

- `orbit-qwen-high-cpu-independent-audit.json`：新CPU零点的3个prompt，加最后一次计时forward输出，共584份绑定数组全部逐位通过。HIGH NPU方案在第一层FFN的DMA编译失败，未跑完36层，不能当成NPU完整执行。
- `orbit-mixer224-native-independent-audit.json`：完整399节点、49MatMul NPU、5次完整调用的所有1000 logits，逐一验证双oracle、source ordinal/name/backend与980次四乘提交计数。
- `orbit-mixer512-native-independent-audit.json`：完整512输入、全部399节点/49MatMul NPU、5次调用和980提交；三个seed全logits双oracle通过。单次资格2223.819154 ms，仍非正式复测。
- `qwen-role-high-independent-rejection.json`：新7角色HIGH方案完整跑完36层/252Linear，三个prompt全部73输出重算；严格KV仍拒绝，保留负结果，不给NPU性能价格。`qwen-role-high-accounting.json`记录这轮真实时间。
- `orbit-resnet224-native-independent-audit.json`：完整123节点、53Conv NPU、单context显式切换策略；seed20261202的三份完整输出通过双oracle，计时样本只有1次。
- `qwen-high-first-accounting.json` 与 `search-profile.{png,svg,pdf}`：Qwen第一次HIGH资格的两个完整**计划**评价（CPU成功、NPU编译unknown）。图中唯一价格是CPU控制；没有优化后加速结果。阶段相互不重叠，worker内部计时另存于嵌套字段。

这些审计独立重算已留存的源图、数组和时间。它们不能替代工具链与设备执行证明，也不能把一次资格计时当正式多次冻结性能复测。原始大数组在 JSON 绑定的本机路径。Mixer224 的固定预算搜索与独立复测已经结束，没有复现加速，见[最终报告](../orbit-mixer-joint-224-final-report-20261202.md)；Mixer512 与 ResNet 的资格记录不能当成已完成的联合搜索。

Qwen 当前重点是全 36 层、全部 252 个 Transformer Linear 的真实 NPU 执行。原生浮点路径的完整模型 KV 门槛失败已独立复核；新严格整数 NPU 路径已通过三个最差完整矩阵及三个完整输入、计时后所有 logits/KV 逐位检查。独立审计 584 份数组全部通过；完整调用单样本 348.019 秒，资格全过程 1450.313 秒。完整状态、舍入诊断与证据入口见[数值报告](../orbit-qwen-high-coverage-numerics-20261202.md)。它仍不是已验证的高覆盖加速结果。

[Mixer512完整调用profile](mixer512-profile/complete-call-profile.png)读取已经保留的实际全图时间区间。唯一正式标记timed的资格调用2223.819154 ms中，native MatMul路径（含host工作）2011.410887 ms、CPU布局算子68.690894 ms、其余CPU算子111.254896 ms、图/输出开销32.462477 ms。右图是全部5次调用的native阶段合计，**包含冷编译24.106429秒**；它不能与左图相加，也不能假装成同一次warm调用的阶段分解。上下文/BO创建3.398655秒和close切换1.603458秒是真实累计开销；device submit+wait3.014385秒包含提交/等待，不是纯算术时间。该profile用于发现后端瓶颈，仍不是冻结性能对照。

[Qwen 严格整数完整调用图](qwen-integer-full-profile/complete-call-profile.png)与[资格全过程图](qwen-integer-full-profile/qualification-wall-profile.png)分别展示不同时间边界。此次没有求解器调用，不是已完成的联合搜索。原生 mul+add 与两组高覆盖 CPU/NPU 角色控制的数值负结果也已保留。

Hybrid算术后续通过128-lane探针、2048个小矩阵F32输出、三个最差矩阵786432个F32/BF16输出。其[三矩阵对照图](qwen-hybrid-worst-comparison/captured-matrix-device-wait.png)显示本次设备等待减少16.2%，不是完整模型速度；该候选未做完整模型资格、没有搜索价格。[分阶段记录](qwen-hybrid-ieee-staged-qualification.json)保留solver=0及资格/编译/实际矩阵边界；[本地无损归档索引](qwen-hybrid-arithmetic-local-archive.json)保留绑定输入、原始数组和receipt。

用户授权放宽 KV atol=1.0 后，新快速原生完整模型资格已通过四输入（含新增 heldout）及计时后检查，默认旧审计政策保持。[独立数组审计](qwen-fast-native-relaxed-independent-audit.json)重算730数组/12,556,160元素通过；[完整调用图](qwen-fast-native-relaxed-profile/complete-call-profile.png)显示warmup1/calls3中位1.475263秒，CPU0.861120秒，仍无加速。[全流程图](qwen-fast-native-relaxed-profile/qualification-wall-profile.png)总wall41.794808秒，solver=0；[本地归档索引](qwen-fast-native-relaxed-archive-index.json)保留完整数值证据和源快照。该放宽发生在旧结果之后、冻结在新实验之前，不能表述为原门槛通过或生成质量不变。
