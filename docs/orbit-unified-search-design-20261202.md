# Orbit 当前的表达、联合搜索与验证边界

本文描述已实现的接口和搜索路径。实验进展与数值见[实时记录](evidence/orbit-unified-task-data-search-20261201.md)；不将尚未接入物理后端的能力写成实板支持。

## 优化对象

Task 侧保留两类动作：tiling 与 replica。输入、归约/中间计算和输出维度均可分块；归约分块必须保持完整覆盖、合法累加顺序和 accumulator 生命周期，不能把各个 partial result 当成已完成输出。输出 replica 按已验证的输出区域划分独立工作，不意味着复制计算后重复写同一结果。

Data 侧分别描述逻辑值/版本、区域、物理位置、布局、物化副本和存活区间。多个消费者可以共享一个仍有效的驻留副本；换布局可能引入另一个物理副本与转换任务，需要同时计算容量、依赖和转换成本。跨算子的片上复用由这些数据边和生命周期表达，默认动作集合没有额外的 DFG-fusion 重写。

布局有两种实际表示：适用于相应域的 F₂ LinearLayout，以及支持非二次幂维度的整数 factor/permutation。后者用于当前 FFN 的 14336 隐藏维度。不能把 F₂ 类型的存在写成这次 FFN 使用了 F₂ 映射。位置或布局可表达，并不自动意味着某个既有 kernel/DMA 接受该物理格式；消费者实现合同与后端编码仍须检查。

## 两条联合搜索入口

```mermaid
flowchart TD
  A[输入原始 Taskflow 源图] --> B[实际 tiling / replica 重写]
  B --> C[normalize 与源变换证据]
  C --> D[针对当前图重新生成 data 域]
  D --> E[兼容约束下提出完整组合]
  E --> F[物化完整 Task/data 图]
  F --> G[语义、依赖、区域、容量、实现检查]
  G --> H[完整方案成本或 unknown]
  H --> I[按完整组合成本更新 incumbent / beam]
  I --> B
  J[原始 ONNX + 目标原生适配器] --> K[未定价局部 Task 选择]
  K --> E
```

`SourceDataSearch` 对真实 Taskflow 源图做变换，每个变换后都重新构建绑定当前 source/normalized fingerprint 的 data domain。数据域内部用 `ProgramSearch` 检查完整组合，外层 beam 使用组合后的完整成本。不能先按 Task 单独价格丢弃候选，再声称做过联合优化。域兼容表只做精确去重和经基数证明的恒真消除。

原生 FFN 使用 `finite-task-data` 适配器：两个局部 Task 域分别包含 front、down 的实际 call tiling、输出 replica、M hold 和 K staging；三个 data 维度是根据当前 Task 的真实 DMA 访问重新生成的条件布局 rank。一次 callback 同时决定这些参数，生成新的 native IR/算术对象、证明地址、编译完整程序并测量完整输出。候选定义不含历史价格，搜索不读取旧 winner。

这两个入口共享完整计划评价与预算语义，但不是同一种底层代码生成。FFN 原生 ABI 的两个配置、post-op 实现和跨配置数据边界仍是明确约束；通用驻留图能力不能自动升级为该 ABI 已支持任意跨配置 SRAM 存活。

## 实际搜索算法

有限域中的变量选择本地未定价选项，兼容表约束允许的组合。流程如下：

```text
检查输入域与资源上界
完整评价 all-zero 起点
while 全局预算允许:
    提出一个尚未完整评价过的兼容 assignment
    完整物化、检查、估价/测量 assignment
    若可行且价格已知：更新最佳完整方案
    排除这个已评价 assignment，保留所有其他组合
输出最佳完整方案、完整 trace、是否真实穷尽以及重放绑定
```

提案排序支持 `coverage`、`adaptive-neighborhood` 和 `multiscale-neighborhood`。后者周期性做全域 choice coverage，其余步骤优先距已验证 incumbent 较近的未测组合。距离只是顺序偏好，没有“只能改一个维度”的硬约束；多个维度必须同时变化才合法的方案仍能被提出。提案目标不是 latency surrogate，最终比较只用完整 callback 的成本。

`multiscale-neighborhood` 保留全域 coverage，并把局部提案交替分成坐标距离与 scope 分组两种：轮流偏好一组 Task 或 data 决策共同改变，组外仍允许变化，只增加距离惩罚。没有硬性锁定组外变量，也不使用局部性能价格。798 维 Mixer 的相同 128 次完整评价预算下，它在第 9 个候选达到 coverage 的最好值 284.586 modeled ms；普通限时 adaptive 最好为 307.935 modeled ms。这是当前实例的搜索质量证据，不是全局最优或任意 workload 上更好的保证。

798 维 Mixer 实验表明，提案排序本身也会成为瓶颈。因此每次 CP-SAT 调用有独立短时间上限，默认 1 秒，且共享整轮剩余 wall。找到 FEASIBLE 候选即可继续；若没有候选，再清掉排序目标做一次有界 SAT。仍无候选则保留已验证结果并返回 unknown。不会为了证明“下一步最值得先试谁”耗掉整轮时间。源图外层还有 beam/轮数/展开上限，每个图的数据内层有公平配额。

这是一种有预算的完整计划搜索，不是全图全局最优保证。穷尽一个有限提案前缀只能证明该有限域内、已知可行性与已知成本条件下的最优；有 unknown、未测组合或预算终止时不作此声明。

## 从零的可核查含义

通用接口保证 baseline first，不能自动撤销调用者已经做过的优化。传入旧优化图，得到的仍是旧图起点。

当前原生 FFN 的原始起点由 ONNX、硬件和 kernel 库直接导出：每个 GEMM 一个输出 replica，最小合法 call `16×8×16`，没有额外 M hold/K staging，三权重 dense。kernel 最小 call 是可执行合法化；不能将其描述为完全不分块的整张张量。记录明确证明没有继承旧 mapping 或算术对象。首次 all-zero 完整板测后才进入自动提案。

大图路径相对于提供的完整 ONNX 原图开始：每算子一个 Task、row-major、phase-local。ResNet ONNX 本身已经做过 BN folding；这不等于从训练框架所有可能图重写之前开始。小容量下该 baseline 可以不可行，这一结果仍需记录，后续搜索才能通过分块使它合法。

## 证据分层

| 路径 | 实际检查/成本 | 可以证明的范围 |
|---|---|---|
| 通用 Taskflow 源图 | 实际 source rewrite、normalize、区域/copy/allocation/lifetime、CPU 数值与精确重放 | 表达和联合搜索实现、非可加组合收益、容量及预算语义 |
| 五算子 FFN 原生后端 | 当前 Task 对象、完整地址证明、实际编译与 NPU 完整输出、双数学 oracle、原始计时 | 该 shape/ABI/数值合同下的实板联合优化收益 |
| 完整 ResNet/Mixer/attention 图 | 实际每算子 CPU 注册与 C++ 完整图证书；独立分块/归约/生命周期账本；显式分析成本 | 完整源覆盖、容量合法性、搜索扩展性和算法对照 |

大图的分析吞吐和带宽尚未校准，没有真实拓扑或重叠执行，也没有 replica 并行加速模型。其 modeled milliseconds 不是 NPU 性能。小 SRAM streaming 的作用包括容量合法化，即使它因额外 setup/重复读而比大内存整算子模型更慢，也不能删掉这个结果。

最终 FFN 冻结比较包含优化过的 STREAM、其 layout-only 控制、winner Task 配置配 dense 权重的消融，以及完整联合 winner。消融发生在选择结束后，不回写搜索历史或预算。合格输入与压力输入分别报告；unknown 编译方案不填零、数值失败不靠替换输入移除。

四组控制的具体含义：STREAM 使用既有优化映射与原布局；layout-only 使用该 Task 映射及此前两权重布局优化结果；Task-only 固定本次从零搜索胜出的 Task，三权重都为 dense；joint 使用本次胜出的 Task 与三个条件布局。后两组不会在复测中重新调参。布局访问域随 Task 改变，因此这不是同一固定布局因素的严格 2×2 因子实验，也不是穷尽所有 staged 优化算法的最强结果；它回答的是从零联合搜索能否达到/超过此前实板方案，并通过固定 Task 的 dense 消融检查数据决策的作用。


## 原生 DMA 编码的提前检查

新增 checked provider 在 typed layout/walk 已生成、完整地址枚举和 ELF 编译之前，调用已安装 MLIR-AIE 的真实 `dma_bd_fits` API，检查当前 npu2 shim 的静态 descriptor。配置绑定实际执行的动态库、Python 导出/IR 包装、编译工具、源码合同和候选/IR hash；仅当合同一致且原生 API 明确拒绝时，才把当前“一条 walk 对应一条 BD”的实现记为不可行。unknown 继续走原有完整后端，编码通过也仍须完成地址证明、编译和完整输出验证。

实际失败候选的 8 个 Wdown descriptor 可在完整编译前检出；原始起点与当前胜出候选均能通过预检查。该能力没有扩大 BD 池、做任意拆分修复或分配跨 tile descriptor。新适配器与旧冻结搜索有不同身份，不能把新预检查节省的时间补算到旧实验。入口和验证见[checked provider](../experimental/ffn-joint-search/README-checked-provider.md)。

新增适配器还完成了最终 winner 的真实完整贯通：264 个 descriptor 编码检查、24 个地址 walk 证明、8 个算术 kernel 非缓存编译和新 ELF 生成均通过；新 ELF 与原冻结 winner 相同，4 份完整输出独立检查通过。该单次集成验证不参与原搜索或性能择优，性能结论仍取四组冻结复测。[贯通证据](evidence/orbit-ffn-checked-positive-integration-20261202.json)。

## 后续扩展的准确位置

完整 workload 的任意后端执行仍需要实际 operator 注册、合法 kernel/layout、资源检查和整个应用的数值验证。更丰富的数据域可以继续加入转换执行位置、多布局副本、DMA 拆分修复/descriptor 资源分配与重叠调度，但每个新增动作都要落到可验证的完整物理计划，不能只增加一个图标签就宣称支持。这些扩展不属于当前有限原生 FFN ABI 已通过的能力。

## 完整模型实际执行后的协议计时与生命周期修正

完整Qwen首轮实际运行发现：379.934秒总wall中，solver仅0.012753秒，worker自身合计187.311秒；仅汇报solver/worker会漏掉大checkpoint完整依赖校验、子进程和协议边界。CLI现为每个callback保存 `protocol-profile.json`，分别记录dependencies_before、request_preparation、worker_process、dependencies_after、response_validation和总时间、实际哈希字节/次数。成功、数值unknown、worker非零退出、request/source/dependency篡改均保留receipt；数值成本合同不变，强校验没有跳过。

默认callback硬限时仍为180秒。原生NPU provider可以显式设置 `callback_timeout_seconds=0`，由provider持有设备操作和drain责任，外层不在设备仍active时强杀并释放lease；compile子进程仍独立限时。全局搜索wall在同步callback之间检查，因此这类callback不可承诺硬wall上限，结束预算不等于设备操作已可取消。强制SIGKILL不在协作式清理保证范围内。receipt记录实际timeout和termination模式，避免混淆。

9项CLI协议回归已通过，包括完整依赖篡改后停止新worker、非零worker退出仍unknown、阶段总和核对，以及显式0配置仍得到同一合成联合最优结果。冻结搜索器为 `/tmp/orbit-graph-cli-protocol-v2/orbit-graph-search`，SHA256 `f2e4e83b45bd5cf566791a7a4d42a7813b6e31f001ab755f3a73ff2e34e7b2ce`。这是实测暴露的流程改进，不声称尚未重跑的完整模型耗时已下降。

## 大模型反馈：精确关闭未生效的选择

ResNet完整执行域中，53个Conv可以各选CPU/NPU；另有5个全局native参数（M/N/K tile、right layout、replica pair）。若53个Conv全在CPU，这5个native参数不会被执行器使用。旧178维有限域仍会将它们的270个组合当成不同方案重新测量。这里的等价关系来自明确的执行条件，不来自测得价格接近。

当前新增 `ProgramSearchSpace.activations` / JSON `activation_constraints`：

```json
{
  "dimension": 173,
  "any_of": [
    {"dimension": 0, "choices": [5, 6, 7]},
    {"dimension": 4, "choices": [5, 6, 7]}
  ]
}
```

示例仅列两个trigger；实际ResNet每个native参数有53个trigger。它表达：至少一个trigger选中时目标维可自由选；否则目标维固定到0。CP-SAT复用现有choice等值布尔量，直接生成 `target==0 OR trigger1 OR ...`，不展开53个placement的笛卡尔积，也不新增传给后端的决策维度。全CPU零点始终合法；一旦探索native参数，约束会要求同时启用至少一个实际NPU Task。

该规则是provider声明的源语义合同。它仅适用于明确未生效的参数，不能用于删除仅仅“看起来比较慢”的候选。所有剩余完整方案仍重新执行和定价；没有缓存/拼接局部价格。合法性验证拒绝重复目标、自依赖、越界choice和非法trigger，literal量与兼容表共享有界资源预算。source-data域fingerprint及简化过程保留activation；尚未实现该约束的老beam/region入口明确拒绝，避免静默遗漏。

构建和回归已通过：ProgramSearch 39项、beam 61项、region 24项、真实source tiling/data集成，以及11项CLI检查（含finite/source activation与unknown无价格）。冻结新binary为 `/tmp/orbit-graph-cli-activation-v3/orbit-graph-search`，SHA256 `22b62ee9bb57d4f8b2d04f6df9a8adefff7a202d47b272c0cfa3e6378c447bf8`；manifest记录8份源码/测试快照和105个linked runtime文件hash。正在执行的Mixer继续使用旧f2e4冻结CLI，未替换实验版本。其原父进程已恢复，独立receipt保留674.588351秒总暂停wall，其中576.456865秒为已确认provider结束后的外部协调等待；该时间保留在实际总wall，不能当作模型执行。


### raw域资源预算的回归修正

独立review补齐raw兼容表与activation共用的literal/constraint上限，避免先删除恒真表再把原本超限的输入放进求解器。payload扫描在空trigger时即时拒绝，逐term响应取消/期限，避免大量非法零literal项拖延预检。ProgramSearch41项、source真实集成（raw cell9/10、constraint10/11边界）、beam61、region24、CLI11全部通过。

当前验证冻结CLI为 `/tmp/orbit-graph-cli-activation-v4/orbit-graph-search`，SHA256 `b124571138a6aeb9224f233b05ef51c1e8e926e79c1bde0311ba9bcd89ac1ed3`。9份源码/测试快照和105个linked runtime hash随manifest保存。v3及运行中的Mixer f2e4冻结版本保持原字节；新Qwen资格和后续ResNet使用v4。

## 是否全部交给求解器，以及搜索时间风险

当前完整模型原生路径采用“启发式候选排序 + CP-SAT 合法组合提案 + 完整模型实测反馈”。不是把所有 CT 的逐周期开始时间、每块数据每时刻的位置和完整硬件资源调度一次性放入一个全局最优求解模型。通用源图路径还包含外层 beam；完整模型适配器的实际选择范围以各自冻结的 Task/data 域为准，不能把表达层能力当成已经参与当前板测搜索的决策。

CP-SAT 的目标是下一候选的 coverage / 距离 / scope 分组偏好，不是预测实际 latency；完整候选经实现、编译和整模型数值验证后才有测量价格。因而“使用求解器”不等于“由求解器直接求出最快完整执行方案”。

搜索有三种不同的膨胀风险：

1. 组合数随维度增加指数增长。当前采用明确的候选次数与 wall 预算，保持已验证最优候选，不承诺穷尽或全局最优；限时不消除组合复杂度，也不保证搜索质量。
2. 单次提案求解过慢。旧 798 维分析 Mixer 的 600.084831 秒中，586.653679 秒耗在求解器，仅完成 10 次 callback。这是实际反例。当前每次提案求解默认限 1 秒，无候选再用至多 1 秒做无排序目标的 SAT 回退，并受剩余全局预算约束。建模/预处理仍须单独计时和资源上界，不能把这个 solver 限时当成整个步骤的硬限时。
3. 完整候选评估昂贵。实际 FFN 从零搜索 126 次 callback 共 3724.434790 秒，solver 仅 0.751106 秒；完整 Qwen 首轮 379.933516 秒中 solver 为 0.012753 秒。编译、完整模型执行、数值检查、依赖哈希与进程协议均须计入搜索成本。两例不能推出所有模型求解器开销都小。

Mixer224 的固定 192 次评估现已完成：162 个已准入、30 个 unknown，实际 wall 6219.922597 秒，其中 CP-SAT 8.345206 秒，callback 协议 6211.549972 秒；确认的协调空闲 1380.626255 秒保留在总 wall。搜索中的 0.56% 优势未在独立三输入复测中复现：选中方案的目标比原始 CPU 高 5.69%，因此没有已验证的加速。详细计时边界及完整数值审计见[最终报告](evidence/orbit-mixer-joint-224-final-report-20261202.md)。callback 使用协作式设备清理，不强杀 active NPU；不能把协调等待算作 solver 或 kernel 时间。后续评价算法应同时比较固定总 wall 下的可行率、完整候选数量和最佳全模型价格，而非仅比较 solver 秒数。

已经实现的缩减仅使用可证明的合法性/等价关系：条件 activation 关闭执行器不读取的参数，精确兼容约束排除非法组合，原生编译预检和数值 fail-fast 提前结束当前无价格候选。下文可选解析排序已经实现，但成本学习、真实硬件校准后的搜索质量、跨候选统一子图性能复用仍未完成验证。

## 文献调研后的搜索改进方向（设计，未切换冻结实验）

2026-12-02 对 STREAM、CoSA、SALSA、Dato、TVM 系列、ALT、Alpa、Unity、OLLA、Tensor Seeks Layout 和 Tenon 核对后，建议保留 CP-SAT 的合法性作用，优先补廉价性能排序与分阶段评价。用边界状态保留跨算子的布局、驻留副本和资源耦合，在可分解处采用子问题缓存/DP，在强耦合处进行有预算的联合搜索。预测只筛选，完整模型门槛和实测决定 winner；从零起点、冻结对照和 unknown 无价格的语义保持。

详细论文方法、计时口径、适用边界和实施顺序见[搜索扩展性调研](evidence/orbit-search-literature-scaling-20261202.md)，TVM 固定版本实现与 Tenon 原文证据见[自动调优证据](evidence/orbit-search-literature-autotuning-20261202.md)。此节保留调研后的设计范围；当前可选解析排序实现见下一节，增量估价、全图精确 DP 和真实搜索质量收益仍不能视为已实现或已验证。

## 解析预测排序的实现进展

新增可选候选池与解析表达式预测器，预测和完整 evaluator 成本分开；保留 zero-first、探索配额、unknown 无价格与 pending 不可冒充穷尽的约束。默认路径仍禁用预测。ProgramSearch 59 项、解析模型 20 项、真实 source-data 集成、CLI 19 项及纯 Python 模型/审计回归均通过。真实完整模型上的搜索质量还未验证，见[实现与验证记录](evidence/orbit-prediction-ranking-20261202.md)。

## 用户校正目标：完整 Qwen 的高 NPU 覆盖率

用户明确指出，末层少量 Linear 上 NPU、其余 CPU 的方案不足以体现目标加速能力。末层七控制虽全部通过完整 36 层 / 252 Linear、三 prompt 与计时后输出门槛，但每个 native 方案实际只有 1–3/252 个 Linear 在 NPU，涉及 1/36 层；它们仅是数值资格，不能作为全模型 NPU 优化完成或加速成果。原拟低覆盖 96 次正式搜索没有启动，已暂停该路线。

下一步优先诊断并修复高覆盖实现，使重计算的 Linear 覆盖所有或大部分层，同时报告 NPU 实际工作量、CPU 剩余算子和完整 CPU/NPU 搬运开销。当前全 36 层 HIGH 原生方案的严格 KV 失败从第 20 层出现，完整 logits 仍在原门槛内；CPU F32 单次舍入替代控制也出现相似 KV 失败。因此尚不能归因于 NPU 不支持，也不能未经逐算子对齐就称为硬件 kernel 错误。Qwen 当前走 BF16 输入/权重的单次乘法、F32 累加及出口 BF16 舍入，不能把 Mixer 的四项 BF16 近似路径混为一谈。后续用相同真实输入对照原 CPU BF16 Linear、CPU F32/F64 与 NPU 输出，定位首次偏离、bias/累加/舍入语义；保持原模型和全部数值门槛，变更实现另建身份。

756 个真实 Linear 边界的旁路对照已定位长 K 累加与 CPU BF16 分组舍入的差异，见[高 NPU 覆盖率数值诊断与图](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。旁路调用没有替换模型数据流，不计为高覆盖全图通过；正在以独立实现修复原生归约。

本机实际 BF16 指令按 JIT 的 K1024 分组复现后，756 份完整输出、396,361,728 个元素均与原 CPU 一致。该 CPU 诊断只确定归约语义；新的片上归约内核仍须通过实际 NPU 边界及全模型传播验证，详见上述数值报告。

## 高覆盖 Qwen 暴露的算术合法性边界

完整 36 层、全部 252 个 Transformer Linear 的新原生归约已实际执行，但三个输入的原始 KV 门槛均未通过；完整数组独立审计和误差图见[数值报告](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。实际单步对照还发现某正常数输入的 NPU MAC 中点舍入与 CPU RNE 相差 1 ULP。它说明形状合法、资源可放置、完整编译通过和实际 dispatch 都不能替代数值准入。

对 Orbit 表达与搜索，后端算术合同至少需要区分输入/乘积/累加类型、归约顺序和分组、舍入与 DAZ/FTZ、bias 和出口转换的位置、允许误差及验证范围。K tiling 改变部分和组织时，不能仅以实数代数的结合律宣称与源程序等价；物理 layout 改写也不能未经许可改变逻辑 K 的归约次序。实际数据布局与 Task 候选仍可生成，但必须经过其绑定数值合同的验证；预测价格不能代替这一步。

当前已经落实的是实验 provider 的冻结源/算术身份、真实完整输出门槛以及失败候选不提供性能价格；**尚未把上述全部字段统一实现成通用 Orbit IR 的 `ArithmeticContract`**。严格整数 FMA 的隔离 NPU 实现已通过三个完整输入和计时后全部 logits/KV 的逐位检查，但单次完整 prefill 为 348.019 秒，远慢于本轮 CPU 单样本 0.793 秒。它给出了可执行的正确性对照，没有产生更快的优化结果。CPU 辅助算子及分类头仍需计入完整调用，不以“全部 Transformer Linear 上 NPU”冒充“所有算子都在 NPU”。

此例还限定了搜索下一步的收益：固定严格后端的资格用时 1450.313 秒，其中没有求解器调用；当前瓶颈是候选设备实现，而非搜索组合本身。应先以小规模设备证据筛选保持同一算术合同的后端实现，再进行完整三输入准入及联合 Task/data 搜索。两组覆盖全部 36 层、216/252 原生 Linear 的混合角色控制仍被 KV 门槛拒绝；失败不能转化成更低价格。后端快速筛选属于候选准入，不是从源图搜索的优化结果。


### Qwen 数值政策与快速路径更新（2026-12-02）

用户明确允许放宽原生浮点完整 KV 检查。新版本 `kv-atol-1-v1` 仅将 KV atol 从0.1改为1.0，rtol0.1、每数组相对L2≤5%、logits/top-5及完整输出检查保持。明确属于查看旧结果后的授权调整，冻结于新实验前，增加一个heldout输入；旧失败不改写。新完整36层、252 Transformer Linear的真正原生矩阵路径已通过四输入与计时后检查，独立审计730数组/12,556,160元素通过。warmup1/calls3，中位1.475263秒，CPU0.861120秒，固定配置尚无加速；全资格41.794808秒，没有solver调用。此结果解除后续高覆盖候选的数值准入阻碍，不代表联合搜索完成。政策必须随每个候选身份绑定，禁止用旧失败记录伪造新政策价格。详见[完整证据与profile](evidence/orbit-qwen-high-coverage-numerics-20261202.md)。
