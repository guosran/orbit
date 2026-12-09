# 有限 Task/data 域的解析预测排序

日期：2026-12-02。来源：[搜索调研](orbit-search-literature-scaling-20261202.md)。状态：核心、解析表达式模型、CLI 已构建，C++ / CLI / Python 回归通过。已完成的 Mixer 搜索保持原冻结 CLI 与 source identity，未中途切换新算法。

## 实际改动

`ProgramSearch` 增加一个有界的合法候选池。CP-SAT 生成候选后先放入池中，解析预测决定哪个优先交给完整 evaluator。默认 `candidatePoolSize=1` 禁用预测，保留原始顺序。开启时范围为 2–64；每 N 次选择取最早进入池的方案，保留探索机会，其余选择已知预测成本最低者。所有预测未知时按入池顺序继续。

baseline 仍先完整评价。预测不能填写 `ProgramSearchEvaluation.costMs`，不能声明硬件合法，不能更新真实 incumbent。无效、负数、非有限预测退化为 unknown；不会把方案删除。被求解器排除的已提议方案仍保留在 pending 队列，只有真实 callback 执行后才算已评价。存在 pending 时，即使 solver 已无法再提出候选，也不能宣称有限域穷尽/最优。

候选池大小、assignment cells、表达式节点/深度/choice 数值负载均有限。提案、预测和完整 callback 使用同一个内部 soft wall，均记录各自耗时；同步调用不可抢占。CLI 的解析模型准备时间另计在外层 wall。整个池的 lookahead 可能多于剩余完整评价配额，这是明确的排序开销，不能算作廉价零成本搜索。

## 解析模型的范围

新 `AnalyticalCostModel` 是一个受限表达式解释器。支持 `constant`、按完整 assignment 取值的 `choice`，以及 `add`、`mul`、`div`、`max`，允许表达一次 packing、复用次数、Task/data 交互等非可加项。输入值必须有限非负，除零和溢出返回 unknown。`max` 只是调用者明确写出的数学假设，不证明两个物理事件可以重叠。

它还不是自动校准的 SDA 性能模型，也没有学习训练。模型必须绑定当前有限域的索引/choice 基数；CLI 把完整模型纳入 provider identity，并记录模型 SHA。完整 source-data 重写会改变域，因此 CLI 目前明确拒绝把一个静态模型套到 source-data 模式，而非静默用错索引。

配置入口：

```json
{
  "candidate_pool_size": 8,
  "prediction_exploration_period": 5,
  "prediction_model": {
    "schema": "orbit.analytical-cost-model.v1",
    "id": "example-only-not-calibrated",
    "description": "Illustrative arithmetic, not a measured price",
    "expression": {
      "op": "add",
      "args": [
        {"op": "choice", "dimension": 0, "values": [10, 4]},
        {"op": "choice", "dimension": 1, "values": [0, 2]}
      ]
    }
  }
}
```

上述数字仅演示配置；不能用于声称任何设备性能。维度 cardinality 必须与实际 space 一致。`pool_size=1` 的 typed 路径忽略预测 callback，可用于保留原始算法对照。

## 回归与审计计划

- 故意错误排序：预测认为某方案为 0，但完整 evaluator 测得 25，不能替换成本 10 的已验证 baseline。
- 仅允许两个 callback 时，zero 加一个入选候选结束；其他已预测方案保持 pending，无最优声明。
- 完整有限小域全部测完后，仍可在所有可行性/成本已知时证明域内最优。
- 预测 unknown、NaN、负数、除零、溢出不能变成 infeasible 或实测价格。
- CPU CLI 测试核对精确请求绑定、未知数值结果、错误模型基数及 source-data 未绑定模型的拒绝。
- 独立 `campaign.py` 核对每条 prediction 与真实 evaluation 的链接、待测数量、价格隔离、预测阶段时间守恒，并在 Python 图上单列 prediction time。

已执行的轻量检查：Python CLI 语法检查通过；独立 campaign 审计的 16 项反例测试通过（0.004 秒）。2026-12-02 03:14 UTC 已完成串行增量构建及回归：ProgramSearch 59 项、解析模型 20 项、真实 source-data fixture 集成、CLI 19 项均通过；纯 Python 模型生成器另有 6 项通过。首轮构建发现 CLI 格式化 `llvm::json::Object` 的接口错误，改为格式化原有 `json::Value` 后重建通过，前后日志均保留。准确命令、结果与源码 SHA 见[回归记录](orbit-prediction-ranking-regression-20261202.json)。

## 后续仍需验证

真实完整工作负载的吞吐、数据搬运和 host 开销参数需要来源明确的校准。需要用同域、同 zero、同 wall 预算比较原 multiscale 与预测排序，保留完整数值门槛。当前改动不构成已验证的搜索加速，也没有实现任意图的边界状态 DP、学习排序或全部驻留优化。

## 完整 Mixer 静态规模检查

对冻结的 224 Mixer 元数据实际生成了解析表达式：399 个源算子、49 个 MatMul、98 个决策维度，表达式共 1871 个节点、10592 个参数/子节点引用、深度 3，均低于当前解释器的默认上限（4096 / 65536 / 64）。本次仅用明确标注的合成系数检查结构和规模，没有生成可用于板测结论的校准模型，也没有从该检查推断预测准确率或性能收益。

## 原始排序算法的完整 Mixer 反馈

同日冻结的原始 Mixer224 搜索已完成 192 次评价（162 admitted、30 unknown），求解器 8.345206 秒，总 wall 6219.922597 秒（含两段独立记录的外部协调等待）；不是求解器主导。搜索 incumbent 的一次准备加 20 次调用目标为 4503.058535 ms，相对该轮 CPU zero 4528.221140 ms 的微小优势没有在独立复测中复现。独立三输入及计时输出门槛均通过后，CPU 目标 4510.741800 ms，选中方案 4767.393308 ms（慢约 5.69%）；全 49 MatMul native 控制为 22572.579982 ms。原搜索输出保留不改，复测不会回填成搜索过程中已知的价格。

这说明下一轮不仅要减少昂贵评价，还要比较经过冻结复测的结果。仅用搜索观测最小值评判预测排序容易把计时噪声当作算法收益。此处尚未实现统计鲁棒的 incumbent 或自适应重复测量；现有独立最终复测是结论门槛。原始证据：`/dev/shm/orbit-mixer-native-joint-224-v1/search/search.json`、`/dev/shm/orbit-mixer-native-joint-224-v1/frozen-final-validation-v2/controls.json`、`resource-handoff.json`。

## 模型与真实域的接入绑定

新增 Mixer 专用 `attach_model.py`，在另存新搜索配置前核对 source/space/source metadata/calibration/manifest 的 canonical SHA，并用原始元数据重建完整表达式逐项比较。因此即使维度和 choice 数量相同，调换 choice 语义也不能套用旧预测器。原 provider、zero、wall 与评价配额保持；只开启预测并换到新的输出目录，不启动搜索、不引入历史价格。新配置通过 exclusive create 写入，拒绝占用或与旧/新输出树重叠的路径，包括解析后的 symlink 别名。

20 项接入反例/正例及原生成器 6 项测试全部通过。该工具核实的是所提供模型与数据的一致性，不认证校准真实性，也不改变通用 C++ 解释器只核对索引和基数的边界。用法见[模型工具说明](../../experimental/analytical-search-policy/README.md)。
