# 从原始起点联合搜索：完整 FFN 实板验收

本轮达到既定验收标准：Orbit 从原始 ONNX 的最低合法化起点出发，联合选择 Task tiling/replica 与三个权重布局；冻结后实板延迟约 **14.85ms**，超过 STREAM 的 **23.49ms**，也超过此前仅布局优化的 **18.48ms**。以下时间来自本次冻结复测，没有将调优输入的 14.11ms 当成最终稳定结果。

## 工作负载与起点

这是 T=256、D=4096、F=14336 的完整五算子 SwiGLU FFN：`G=X@Wgate; U=X@Wup; I=SiLU(G)*U; Y=I@Wdown`。它不是完整 Qwen 模型。采用当前 MEDIUM BFP16 乘法、FP32 累加及 BF16 边界的原生实现；结论限于明确数值合同和已验证输入。

起点由原始 ONNX、目标硬件和 kernel 库直接生成：每 GEMM 单输出 replica，最小合法 call 为 m16/k8/n16，无额外 M hold/K staging，三个权重 dense。首次五维全零方案经过真实编译和板测，5 次调用的中位数为 3301.700933ms。最小 kernel 分块是执行合法化；不是把已有 STREAM 优化映射伪装成零起点。独立审计确认未导入旧 winner、映射或价格。

两个 Task 维度分别选择 front/down 的 call M/N/K、输出 replica、M hold 和 K staging；三个 data 维度从当前 Task 的真实 DMA 访问重新生成条件布局。每次评价完整组合，没有先按 Task 单独价格筛掉组合。本轮有限前缀为 96×96×3×3×3，共248832个组合；不是完整原生语法域的穷举。

F=14336 使用精确整数 factor/permutation 布局。项目已实现 F₂ LinearLayout，但不能声称本例使用了 F₂ 分支。

## 冻结实板结果

两个合格 profile（small-normal、signed-sparse-noncancelling-routing），各3个seed；四组固定程序，每个输入300次调用。下表中值是六个进程中位数的中位数；范围也是这六个进程中位数的范围。

| 固定程序 | 中值 ms | 范围 ms |
|---|---:|---:|
| 优化过的 STREAM 映射、原布局 | 23.485619 | 23.437609–23.546805 |
| 此前 layout-only 控制 | 18.482904 | 18.183671–18.522016 |
| 本次 winner Task、三权重 dense | 20.710337 | 20.683202–20.866108 |
| 本次联合 winner | **14.847036** | **14.835596–14.862966** |

按同输入逐一配对，STREAM/Orbit为 **1.579–1.585×**，此前layout-only/Orbit为 **1.224–1.248×**。计时范围是完整预上传 FFN 的 host:sequence，排除上传/下载和初始化 packing，不能称为单次冷端到端推理。

本轮另保留实际 packing 时间：联合方案为53.01–57.12ms。一次实际 host packing 加64次冻结调用的成本为1002.98–1008.18ms，相对STREAM仍为 **1.492–1.499×**；在该成本边界与这些实测值下，约7次调用可摊平 packing。上传、设备缓存建立等边界未被这些数字覆盖。

![冻结四组比较](orbit-ffn-zero-joint-search-20261202/zero-frozen-comparison.png)

layout-only是此前STREAM Task映射上的两权重优化；Task-only固定本次winner Task、恢复三dense权重；joint采用本次三个条件布局。这不是固定布局因素的严格2×2实验，也不声称穷尽所有staged优化算法。消融发生在选择之后，验证过没有改写搜索文件、预算或winner。

24个合格进程共7200次计时调用，96份完整Y均通过独立双oracle逐元素检查。另12个压力进程（3个stress seed×4组）都未通过当前数值合同，失败完整保留、不纳入性能对照、未替换输入。审计通过表示记录准确，不表示压力精度通过。

## 实际搜索与耗时

本轮126次完整callback：50可执行、76 unknown、0数值拒绝。200份搜索阶段完整Y通过独立双oracle检查。unknown包括68 allocation、5 assertion、2 runtime compile和1 codegen timeout；不赋零成本，不证明这些方案在任意后端都不可能实现。

总wall为**3724.434790s**，其中CP-SAT提案求解**0.751106s**。3600s是同步callback之间检查的软配额，最后codegen按原有180s超时收束后停止，未发起第127次。没有有限域穷尽或全局最优声明。

最终winner首次出现在第31次callback（provider30），当时累计596.720491s。之后在剩余预算中没有找到更好方案；这不是可安全提前停止的证明。调优目标是一次host packing加64次完整调用，本轮观测最优为968.662136ms。

| 阶段 | 秒 |
|---|---:|
| 已记录的Task codegen/binding | 1510.966 |
| 条件data提案 | 1.939 |
| 已记录的完整物化、证明和编译 | 691.125 |
| 板测与输入检查 | 232.177 |
| 失败及其他worker时间 | 1260.694 |
| 进程与搜索调度 | 27.534 |

solver包含在最后一项，不能重复相加。未形成完整阶段receipt的失败开销保留为残差，没有伪装成已精确分解到编译pass。这个FFN的瓶颈是候选实现与验证；798维大图曾出现的提案求解瓶颈是另一种情况。

![搜索进度](orbit-ffn-zero-joint-search-20261202/zero-search-progress.png)

![阶段时间](orbit-ffn-zero-joint-search-20261202/zero-search-stages.png)

最终Task为front `call=(32,64,64), replica=(2,4), hold_m=64, stage_k=512`，down `call=(64,56,64), replica=(4,8), hold_m=64, stage_k=896`；三权重条件layout rank均为1。参数来自冻结的source-divisor候选生成器；rank只在对应Task的数据域中有意义，不能直接移植为另一Task的物理布局。

## 代码版本、检查与证据

这轮FFN运行的是当时冻结的adaptive搜索映像，确切binary SHA为`d23138ea2e68fbd9c4b039fcbb8a2b7fc4ae66895bfc85ecddddd3a1edb4b562`。后续大图驱动的单提案限时及multiscale改进，不能倒算为这轮FFN的运行算法或收益。最新策略的同预算对照见[35轮大图实验](orbit-full-workload-campaign-plan-20261202.md)。

独立审计核对request SHA、配置/源/Task/条件layout/对象/ELF身份、区域所有权、完整地址证明、原始计时和完整Y；不信任provider的pass字段。冻结验证还绑定runner、9个输入manifest和最终选中程序；压力失败独立重算。11个CPU对抗测试覆盖stale audit、错误seed/output路径、缺失capture、伪造压力成功与消融修改搜索等情况。

- [图表、完整126行CSV与紧凑JSON](orbit-ffn-zero-joint-search-20261202/README.md)，提供PNG/SVG/PDF。
- [独立搜索审计](orbit-ffn-zero-joint-search-20261202/independent-search-audit.json)、[独立冻结验证审计](orbit-ffn-zero-joint-search-20261202/independent-validation-audit.json)。
- [完整归档摘要](orbit-ffn-zero-joint-search-20261202/archive.json)：12239文件、6117个去重blob、106682049字节，gzip无损校验通过，包含实际运行的旧binary。
- 完整归档保留在项目本地`artifacts/ffn-zero-joint-20261202/`，不将大型二进制加入Git；原始外部输入/参考数组继续由manifest绑定。紧凑审计与图表进入Git。

当前验收证明的是指定完整FFN上的自动联合优化及强实板对照。任意SDA后端、任意算子执行绑定、完整Qwen上板、任意BD拆分修复和全图全局最优均不包含在此结果内。

新增DMAchecked适配器完成了相同winner的真实贯通验证，预检查通过后仍执行完整地址证明、非缓存算术编译、ELF生成及4份完整输出检查；ELF与冻结winner一致。这是搜索完成后的集成验证，不参与择优、原预算或上表性能统计。见[独立贯通审计](orbit-ffn-checked-positive-integration-20261202.json)。

该贯通验证的独立无损归档另存于项目本地`artifacts/ffn-checked-positive-20261202/`，483条源记录、452个唯一blob、236800027字节。[归档摘要](orbit-ffn-zero-joint-search-20261202/checked-positive-archive.json)。
