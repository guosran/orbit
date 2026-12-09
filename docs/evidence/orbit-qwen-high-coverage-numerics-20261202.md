# Qwen 高 NPU 覆盖率：逐算子数值诊断

2026-12-02。目标是完整 36 层的主要计算由 NPU 执行。末层 1–3 个 Linear 的通过仅为局部资格，原拟低覆盖 96 次搜索没有启动。以下结果定位实现问题，尚不是高覆盖方案通过或性能收益。

## 已完成的实际检查

在三个原始 128-token prompt 上，捕获完整 Qwen2.5-3B 每层七个 Linear 的真实输入，共 756 个算子边界。每份输入分别进行原始 CPU BF16 运算、NPU BF16 乘法/F32 累加、CPU F32 及 F64 参考比较，保留全部输出比较统计及差异坐标。模型继续接收原始 CPU 输出；NPU 结果是旁路诊断，不能计为全模型已在 NPU 替换执行。

诊断身份为 `d9418c40df36acb8d33f6344921b1b6f7be553d67cf23af119339604636bb457`，原始证据位于 `/dev/shm/orbit-qwen-high-coverage-boundary-diagnostic-v1`。完整计算约 74.46 秒，结束时原生 context 全部关闭。独立 NumPy F64 重算了最差算子的全部 262144 个输出、覆盖三个 prompt，而非只检查抽样坐标。

[误差图](orbit-full-workload-qualification-20261202/qwen-boundaries/boundary-errors.png)及[带原始汇总 SHA 的 JSON](orbit-full-workload-qualification-20261202/qwen-boundary-summary.json)保留原始统计；SVG/PDF 同目录。两幅热图使用相同对数色标，每个格子取三个 prompt 的最大相对 L2。下图是按每种角色全部输出数归一化后的 BF16 不同元素比例，避免把较大输出张量误判为较差内核；不同元素不等同于违反容差。

## 两个需要分开的事实

**长 K 的 NPU 累加精度确有改进空间。** `down_proj` 的 K=11008，误差明显高于其他角色。源层索引 2（第三层）在三个 prompt 上相对 F64 的相对 L2 约 2.27e-5–2.66e-5、最大绝对误差约 0.046–0.055；对应 CPU F32 的相对 L2 约 2e-7–3e-7。对 urban_water 的最差输出坐标 `[1,318]`，NPU 为 -2256.645751953125，独立 F64 为 -2256.6955624107545；输入最大值为 3808。顺序 F32 累加在该坐标精确复现 NPU 数值。将乘积先按 32 项分组再归约的 CPU 诊断模拟得到 -2256.69287109375，说明分组累加值得实现验证；单坐标模拟不是新内核通过的证据。

**更接近 F64 不自动等于复现原 CPU BF16 行为。** 每个 prompt 的 252 个边界中，F64 结果舍入到 BF16 后仍约有 2.7 万个元素与原 CPU BF16 输出不同。此前全 36 层的 CPU F32 单次出口舍入控制同样未通过最终严格 KV 门槛。因此不能把所有端到端失败简单归为 NPU kernel 错误，也不能只凭局部 F64 误差下降宣布修复成功。

当前 Qwen 是 BF16 原始输入和权重的单乘法路径，F32 累加/加 bias 后出口 BF16 舍入；与 Mixer F32 的四次 BF16 乘法重建路径不同。实际 oneDNN verbose 表明 CPU 使用 `brg_matmul:avx512_core_bf16`；以下完整边界检查已确认本机 JIT 的 K 分组、累加顺序和 bias post-op。

## 文献与本机测量的边界

oneDNN 的 `strict` 浮点模式禁止隐式降低计算类型，不保证不同算法、后端或归约顺序逐位相同。[oneDNN 官方说明](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_fpmath_mode.html)。Intel 对 `VDPBF16PS` 的伪码规定每对先高半部再低半部累加，每步采用 F32 的 nearest-even 舍入，并采用 DAZ/FTZ 语义。[Intel SDM Vol.2C，5-160–161](https://cdrdv2-public.intel.com/929355/326018-093-sdm-vol-2c.pdf#page=166)。本机是 AMD Ryzen AI 9 HX 370；该手册是指令语义参考，不能替代本机实际指令及 oneDNN JIT 的实测。

## 正在实施的修复验证路线

先用本机实际 BF16 指令与捕获的原始输入，核对 CPU 的累加和舍入行为。随后采用新身份的原生内核验证 K 分组及片上 F32 归约，全部乘加和部分和归约仍在 NPU，旧冻结后端与证据保持不变。修复必须重新通过完整 36 层、三个 prompt、全部 logits/KV 及计时后输出门槛，才进入高覆盖性能搜索。模型权重、精度合同和数值门槛保持。

可复现绘图脚本为 `experimental/full-workload-real-audit/qwen_boundaries.py`，3 项回归检查覆盖缺失/重复边界、不完整输出、错误反馈语义及非有限误差的拒绝。该汇总器只验证记录范围与统计结构，不替代逐元素独立数值审计。

### 实际 JIT 与完整矩阵验证

本机 JIT 的全部七种 Linear 角色均已检查：按 K=1024 生成部分累加，每段将 accumulator 重置为零；每对 BF16 按 K 的奇数项、偶数项顺序累加，并保留逐步 F32 舍入。第一段直接复制，之后以 F32 `partial + previous_total` 合并，最后应用 bias 并只在出口舍入到 BF16。`down_proj` 的 K=11008 最后一段为 768。

使用本机实际 `VDPBF16PS` 指令复现这套规则后，**全部 756 份完整矩阵、396,361,728 个 BF16 输出元素，与捕获的原 CPU 输出零差异**，验证耗时 22.535603 秒。它把此前只检查差异坐标的定位推进到了完整矩阵。原始 `CPU-BF16-all756-fullmatrix-oracle.json` 和源码、驱动、编译器、编译参数、动态库 SHA 已绑定在[不可变来源记录](orbit-full-workload-qualification-20261202/qwen-CPU-BF16-oracle-provenance.json)，[紧凑验证摘要](orbit-full-workload-qualification-20261202/qwen-CPU-BF16-oracle-summary.json)保留完整覆盖检查。

这是本机冻结 oneDNN 行为的 CPU 诊断参考，**不是 NPU 执行通过或性能证据**，也不保证其他 CPU/JIT 选择采用相同顺序。正在隔离实现相同归约语义的 NPU 内核；部分和归约必须在片上完成，不能由 host 代算。验证顺序为最差完整矩阵、全部 756 个原始输入边界、最后由 NPU 结果向后传播的完整 36 层。只有最后一项通过原始三个 prompt 的完整 logits/KV 门槛，才开展高覆盖性能评价。

### 高覆盖目标的工作量口径

按冻结配置及 756 份边界的真实形状计算，batch=1、128-token prefill 的全部 252 个 Transformer Linear 共约 710.28 GFLOPs；attention 的 QK/AV 稠密逻辑计算约 4.83 GFLOPs，当前仅最后一个 token 的分类头约 0.62 GFLOPs。若全部 252 个 Linear 真正在 NPU 执行，就覆盖这三类矩阵运算逻辑 FLOPs 的约 99.24%，并贯穿全部 36 层。这里不包含 elementwise/norm/RoPE 等、padding、数据搬运和实际 causal kernel 跳过的工作，不能当作 NPU 时间占比或加速预测；它定义了目标计算覆盖率，严格整数实现现已通过全 NPU Linear 替换验证，但未取得加速。[准确计数与限制](orbit-full-workload-qualification-20261202/qwen-logical-work-coverage.json)。

### 数值通过后必须检查的搬运瓶颈

现有 `common-npu-matmul/native.py::_raw` 每次调用都把 A、B 拷到 BO 并同步，再将 F32 输出同步/复制回 CPU；`weights` 缓存的是 host 侧排布结果，并不跳过每次 B 上传。`role_adapter.py` 随后在 CPU 加 bias、转换 BF16，原 HF 的 attention、RMSNorm、RoPE、SiLU、残差及分类头仍在 CPU。新的归约实现首先解决正确性，不能据此称整个模型已片上流水执行。

按捕获的原始形状，252 次 Linear 每次完整 prefill 的逻辑 ABI payload 为：输入 BF16 214,695,936 字节、权重 BF16 5,549,064,192 字节、输出 F32 528,482,304 字节。三组输入的每层 Q/K/V 输入内容相同，gate/up 输入内容也相同（216 组共享关系均以捕获文件 SHA 核对）；若能共享输入存储及生命周期，每个 prefill 最多可避免这两类重复输入提交的 56,623,104 字节逻辑 payload。将 bias/BF16 出口移到设备还可能减少结果返回体积，但必须保持当前舍入语义。

这些是从接口和形状得到的候选机会，不是实测 PCIe/DRAM 流量或已实现收益。它们排除了 padding、内部 multicast、重复 DMA 读取；统一内存平台的 BO sync 也不能直接换算为总线传输。持久权重 BO 不等于权重驻留 AIE SRAM，跨调用保留仍受容量、映射和同步约束。[静态计数与共享输入证据](orbit-full-workload-qualification-20261202/qwen-host-boundary-payload.json)。后续完整 profile 要分别计入 host packing、A/B copy/sync、submit/wait、结果同步/物化及剩余 CPU 算子，才能判断 Orbit 的 data 生命周期/位置搜索该优化哪里。

### 隔离归约实现与编译进展

实现位于 `experimental/qwen-native-reduction/`（初版提交 `08a8e931`，紧凑循环修复 `62f84ede`），复用原 FIFO/DMA 生成结构，仅替换 core 算术及部分和生命周期。适配器限定实际 NPU、原 BF16 输入和不补零的逻辑 K；保留原 device drain，并增加实际 padded ABI payload 计数。7 项静态测试通过，包含完整上游 AST 逆撤比较与 K 分段/FIFO 消费顺序检查；这些不能替代编译和设备数值验证。

首轮编译发现二维 scratch 与一维外部函数 ABI 不符，已改为 flat buffer。第二轮已通过实际 LLVM 的直接 BF16 MAC 依赖链及 F32 merge 检查，但 full ELF 链接报告每 core 程序 `.text` 超限 7,584 字节；失败快照/日志保存在 `/dev/shm/orbit-qwen-native-reduction-compile-worst-v2`。现已把 11 段重复 worker 代码压为首段、重复整段循环、尾段，独立模拟验证 K11008 仍为首1024、9段1024、尾768，未改变累加顺序。第三轮完整 ELF 已编译通过，用时 12.942391375 秒，证据位于 `/dev/shm/orbit-qwen-native-reduction-compile-worst-v3`，保留实际 LLVM MAC SSA 链与原生 F32 merge 的正证据。接下来冻结完整 runtime 及依赖并做实际设备验证；截至此记录，新内核尚无 NPU 数值通过或性能价格。

### 首次实际 NPU 结果：边界逐位目标尚未达到

冻结新执行实现身份为 `bfd5587a90abb867855fa159ad11fe5f79ae909e4ac33d6d858e438eb0493ddf`。三个真实设备 sparse goldens（pair 顺序、K1024 reset、尾768）均通过。三个真实第三层 `down_proj` 完整矩阵各 262144 个输出，BF16 不同元素分别为 75、88、71；该次 `worst-v1` 记录为 `known-numerical-rejection`，耗时约 23.8226 秒，全部 context 已 drain。证据为 `/dev/shm/orbit-qwen-native-reduction-worst-v1`，未提供搜索价格。

因此不能宣称逐位复现 CPU，原“先边界 exact，再下一阶段”的诊断链没有继续。后续需直接核对本机实际 VDPBF16PS 与两次独立 F32 FMA，不能把 Intel 的伪码当成本机 AMD 指令内部归约已经实测。

边界逐位一致是此次定位新增的更强目标，并非原始完整模型准入条件。原准入一直是全 logits、72 个 KV 数组每个元素、relative L2、mutual top5 与计时后输出门槛。新的独立完整模型诊断可以在明确保留此 exact 失败的前提下，检查原有正式门槛；不得修改原 receipt、冒充 exact 通过或放宽原模型门槛。通过某一层级的测试也不能替代其他层级的证据。

本机 VDPBF16PS 的独立核对已完成：三个相同 sparse goldens 以及三个最差完整矩阵上，实际 VDP 与两次独立 AVX512 F32 FMA upper→lower 的全部 786,432 个 F32 输出逐位一致，最终 BF16 也均精确匹配原 CPU。新 NPU 的 F32 不同元素分别为 232171、232236、232107，最大绝对差分别约 3.0518e-5、2.4414e-4、6.1035e-5；BF16 不同元素仍为 75、88、71。证据为 `/dev/shm/orbit-qwen-native-pair-fma-diagnostic-v1/complete.json`。因此 CPU pair 分解假设现已获本机完整矩阵支持；剩余差异需要从实际 NPU 浮点行为继续核对。源码/LLVM 的依赖链和 `float` 类型本身不证明每个硬件步骤逐位相同。

AMD 一手资料 [XAPP1406：Effect of Hardware Accumulator](https://docs.amd.com/r/en-US/xapp1406-aie-ml-fp-computation/Effect-of-Hardware-Accumulator)（2026-01-28）说明 AIE-ML accumulator 加法可与标准 F32 有低位差异，在部分接近指数的输入上达到 8 LSB；特定异号相邻幅值的强消去情形可能被归零。该文献针对 **AIE-ML**，不能直接证明当前 AIE2p/XDNA2 运行的根因；它为后续实际硬件消去/舍入测试提供线索。当前已检查的 LLVM 保留逐 MAC 的 loop-carried SSA 和 `partial + old`，未发现此边界被重关联，但这不保证其硬件浮点实现与 CPU 逐位相同。

### 完整传播负结果与独立复核

`/dev/shm/orbit-qwen-native-reduction-full-diagnostic-v3` 实际完成全 36 层、全部 252 个 Transformer Linear × 三个 prompt 的 NPU 运算，身份 `e9606926f72490fa2a7c68b6a244476f756516ea6e6d97930066a1bd4f5f0478`，总诊断 wall 66.783160 秒。原 CPU 辅助算子与 lm_head 保留。三个输入的 logits 均通过，但 KV 分别有 13/12/23 个数组、187/250/807 个元素违反原门槛，首次失败分别为层索引 20/20/19。全部 context 已 drain；未进入正式 NPU 计时或计时后门槛，没有搜索价格或加速结果。先前 v1/v2 在输出归档路径检查退出，均未执行 NPU；它们以 unknown 保留，不能当成算术失败。

根代理独立重读并验证全部 438 份 candidate/reference 数组及 SHA，重算 7,533,696 个 candidate 元素，确认相同 KV 拒绝结果，见[独立完整数组审计](orbit-full-workload-qualification-20261202/qwen-ordered-full-independent-audit.json)。审计器已支持“数值拒绝、无正式计时”的记录，不能因此给出性能价格。新的 `experimental/full-workload-real-audit/qwen_profile.py` 仅接受完整三输入及计时后门槛通过的记录；3 项测试覆盖失败/错身份拒绝、禁止用聚合或重叠时钟冒充单次调用、保留未分类主机开销。本次拒绝结果确实被该性能绘图入口拒绝。

实际 NPU prefix 对照已在一个原始错误坐标上观察到：prefix104/105 与实际 CPU VDP/FMA 一致，prefix106 出现 1 ULP 差异（NPU bits1020863841，CPU bits1020863842）。它发生于首个 K1024 内，排除了“差异仅由分段合并产生”的解释；这不是全序所有 prefix 的最早差异证明。证据根为 `/dev/shm/orbit-qwen-native-prefix-diagnostic-v1`。后续以新隔离实现探索 NPU 整数位运算的严格 F32 加法，先验证向量实现可行性和真实设备正确性，不假设其有性能收益；冻结的现有失败实现不变。

对该坐标继续完成 prefix1..128 的逐项扫描后，首次差异确认为 prefix106（仅针对这一坐标及此扫描范围）。隔离该步的真实乘积与之前 partial 均匹配 CPU，但二者精确和落在两个 F32 数的中点：CPU ties-to-even 给出 bits1020863842，NPU 给出 bits1020863841，相差 1 ULP。证据为 `/dev/shm/orbit-qwen-native-mac-step-diagnostic-v1/{complete,isolated-operands,isolated-exact-add}.json`。这直接证明该实际正常数输入的 NPU FMA 不符合本 CPU 的 RNE 结果，不再仅依赖 AIE-ML 文献类比；还不能据单例推出所有输入上的统一舍入规律。

[完整传播 KV 超限分布图](orbit-full-workload-qualification-20261202/qwen-ordered-full-failures/kv-gate-failures.png)由上述独立审计生成（同目录提供 SVG/PDF 和来源 SHA）。灰色表示零个元素超出 per-value 容差，不表示逐位相同；彩色格数字为该层 keys/values 的超限元素数。脚本为 `experimental/full-workload-real-audit/qwen_failures.py`，只呈现数值诊断，不使用失败候选的执行时间作性能对比。

### 整数向量算术候选：微型设备验证通过，完整矩阵验证进行中

补充的 32 例实际 NPU 舍入检查中，16 个精确中点用例有 8 个与 CPU RNE 不同，16 个偏离中点的用例全部一致。奇数 anchor 加 1.5 ULP 的结果还排除了简单向零截断的解释；这些有限输入不能证明整个指令的统一舍入模型。原始记录为 `/dev/shm/orbit-qwen-native-rounding-diagnostic-v1/complete.json`，实际运行 1.404660 秒，设备已 drain。

新实现位于 `experimental/qwen-native-ieee-reduction/`，保留原矩阵 DMA/FIFO 和 K1024 分组，以 16 个独立整数 lane 显式计算 BF16 乘积、对齐、sticky bits、相加及 RNE 舍入。乘积保留到最终加法后才舍入，避免提前下溢或上溢破坏可被 accumulator 挽救的结果。MAC 的 DAZ/FTZ 与 K 分段合并的渐进下溢分别处理；全部部分和仍在 NPU，未引入主机修正。标量实现仅用于 CPU 属性测试和微型参考，不作为完整 Qwen 后端。

作者已报告共享算术模板的随机、零值、消去、上下溢挽救及混合 lane CPU 测试通过。实际 16-lane probe **目标文件编译通过**（5.008195 秒），记录为 `/dev/shm/orbit-qwen-native-ieee-vector-compile-v2/compiled/probe-compile.json`；该记录明确 `device_loaded=false`。在该次目标文件编译完成时，静态审查和真实设备验证仍未完成，不能据编译结果宣称数值通过；软件整数舍入可能带来显著指令开销，须由后续完整 profile 量化。

后续 `/dev/shm/orbit-qwen-integer-vector-device-v2/complete.json` 已完成三个真实 ELF 的混合 lane 板测：add/mac/jam 各 16 个 lane 全部逐位匹配参考，3 次设备启动，总 wall 2.530642 秒，设备已 drain。测试包含实际中点因素、MAC DAZ/FTZ、乘积上下溢挽救、signed zero、merge 渐进下溢及大距离 sticky 移位。v1 唯一的 -0 差异来自 CPU 参考 harness 的 dummy upper +0 改变 seed 符号；v2 改用 -0×1，保留失败记录且未修改设备 kernel。身份为 `6be1104c06f87f71e884e5f62826b5b8c02aabb3967c4d2b1c1dfb005394acb4`。[原始通过 receipt](orbit-full-workload-qualification-20261202/qwen-integer-vector-device-v2.json)、[来源与 SHA](orbit-full-workload-qualification-20261202/qwen-integer-probe-provenance.json)已持久保存。

完整 kernel/wrapper 静态审查已完成，修复了拒绝路径 receipt 错标旧后端身份的问题，并加强浮点 IR 拒绝检查；根代理独立运行 3 项 Python 检查通过。这仍只是小规模设备算术验证，完整矩阵的 lane 排列、FIFO 消费、K 分组与完整模型仍需实际验证。后续 profile 已加入 `finite_source_validation_ns`，单独保留有限值检查的 CPU 成本。

### 严格整数实现的最差完整矩阵通过

小矩阵 32×32×2048 的完整 ELF 编译已通过（6.022683 秒），保留实际整数调用/运算及零浮点算术证据；随后冻结 28 份依赖，身份为 `cb7d124d3b81e5981dc3a23ac0bacca6725088c0946760b8c3d6aea37667eefe`。首轮小矩阵检查器漏识别 LLVM `invoke` 的失败仍保留；修正仅扩展调用语法识别，没有放松浮点拒绝或修改算术。

真实 NPU 最差完整矩阵检查已通过：三个原始输入的 128×2048×11008 矩阵，全部 786,432 个 BF16 输出与原 CPU 零差异。[完整 receipt](orbit-full-workload-qualification-20261202/qwen-integer-worst-v1.json)保留原始 `/dev/shm/orbit-qwen-native-ieee-worst-v1/complete.json`；总 wall 30.051464 秒，包含编译及 sparse 资格，设备全部 drain。三个实际矩阵的 submit/wait 合计约 8.37294 秒，仅为诊断阶段分项，不能用作完整模型价格或加速结果。

这建立了正确性候选，同时显示软件舍入有显著开销。下一步优先完整 36 层三输入的原始模型资格及通过后的 profile；全部 756 个边界逐位复核属于额外诊断，并非原始模型准入条件，不能让更强的诊断替代原门槛或阻止直接完整验证。[低成本算术备选调查](orbit-qwen-aie-arithmetic-alternatives-20261202.md)记录 native mul+独立 add 等待测路径；当前没有已验证的更快替代，也没有高覆盖加速声明。

额外独立对照证明，上述三个矩阵的全部 786,432 个原始 F32 输出也逐位匹配本机 actual VDP 和两个独立 F32 FMA 参考，并非仅 BF16 出口舍入掩盖差异。根代理重新核对了九份完整数组的字节数与 SHA，确认三组三方文件完全相同，见[F32 对照证据](orbit-full-workload-qualification-20261202/qwen-integer-worst-independent-F32.json)。

额外全边界诊断开始后，为优先完成原始模型门槛，在受控异常及安全 drain 后结束：18/756 个边界、10,223,616 个 BF16 输出已验证零差异，其余未验证，整体状态保留 `unknown`，不能记为 all756 通过。[部分范围 receipt](orbit-full-workload-qualification-20261202/qwen-integer-partial-boundaries.json)记录实际 85.7383 秒与 drain 状态。独立完整模型入口 `/dev/shm/orbit-qwen-native-ieee-full-qualification-v1` 使用三个不同 prompt、一次完整计时及其全部输出检查，`calls=1,warmup=0`；它是完整数值资格与单次 profile，不足以支持稳定性能或独立复现的加速结论。

进行中的完整模型验证已完成第一个输入 `urban_water`：全 36 层、252 个 Transformer Linear 实际 NPU 执行，全部 151,936 个 logits 与 72 个 KV 数组逐位一致，原门槛通过。该输入的捕获阶段为 368.125865 秒，包含首次形状编译、dispatch 证明及 CAS 归档，不是正式 latency。第二个输入 `historical_navigation` 随后也在全部 logits 与 72 个 KV 数组上逐位一致，捕获阶段为 348.941915 秒。第三个输入 `community_garden` 也已在全部 logits 与 72 个 KV 数组上逐位通过，三个输入门槛现均通过。最后一次完整计时及其 73 输出门槛随后也已通过，所有输出逐位一致，设备已正常 drain。实时记录为上述根目录的 `numerical-gates.json`；代码静态审查已确认三输入互异、原政策不变、唯一计时调用后仍验证完整 73 输出。


### 完整严格整数路径：数值通过，但性能不合格

原始 Qwen2.5-3B、36 层、batch=1、128-token prefill 的三个不同输入及计时后检查均通过。每个 forward 的全部 252 个 Transformer Linear 实际由 NPU 执行；attention、RMSNorm、RoPE、激活、残差、bias/BF16 出口和 lm_head 仍在 CPU，并计入完整调用时间。根代理独立核对 584 份绑定数组、重算 10,044,928 个 candidate 元素，全部 logits/KV 逐位一致。[独立审计](orbit-full-workload-qualification-20261202/qwen-integer-full-independent-audit.json)、[完成记录](orbit-full-workload-qualification-20261202/qwen-integer-full-complete.json)。

固定配置资格总 wall 为 **1450.313351 秒**；唯一正式完整 prefill 样本为 **348.019131 秒**，新捕获 CPU 样本为 **0.793230 秒**。这是 calls=1、warmup=0 的资格/profile，不是稳定 benchmark，更不是搜索 winner。没有启动求解器，不能把这 24 分钟记为优化器求解时间。[完整调用分解图](orbit-full-workload-qualification-20261202/qwen-integer-full-profile/complete-call-profile.png)、[资格全过程耗时图](orbit-full-workload-qualification-20261202/qwen-integer-full-profile/qualification-wall-profile.png)。

其中设备提交与等待 **343.379831 秒，占完整调用约 98.67%**；有限值检查 3.394149 秒；A/B 上传及输出下载合计约 0.417523 秒；其余主机成本约 0.827242 秒。submit/wait 包含运行时等待，不能直接称纯 kernel 时间；结合软件整数算术实现，它显示当前优先瓶颈在设备路径。即使假设设备等待及有限值检查免费，其他实测成本仍约 1.245 秒，高于本轮 CPU 单样本。因此只减少数据搬运也不能据此保证加速，后续还需减少 host 边界和运行时成本。

原始 source、三个 gate、post gate 和全部唯一输出数组已无损保存到本地 `artifacts/qwen-integer-full-qualification-20261202/`；[归档索引](orbit-full-workload-qualification-20261202/qwen-integer-full-archive-index.json)记录每份原始文件与 SHA，原 receipt 的绝对路径未改。图与紧凑 receipt 纳入版本管理，数组不纳入 Git。

原生独立 mul+add 探针随后完成 8 个真实批次，1.484540 秒且安全 drain；仍在 32 个正常乘积舍入用例中的 8 个与 CPU 不同，真实 midpoint 也仍差 1 ULP，不能替代严格实现。[探针结果](orbit-full-workload-qualification-20261202/qwen-native-arithmetic-observations.json)。两组各 216/252 原生 Linear 的完整混合控制（分别仅 down 或 up 保留 CPU，覆盖全部 36 层和 70.7483% Transformer Linear 逻辑 FLOPs）也都未通过三输入 KV 门槛，未正式计价。[完整混合负结果](orbit-full-workload-qualification-20261202/qwen-ordered-high-coverage-controls.json)。

下一候选为正常 BF16 原生乘积接片上严格整数 add，特殊 lane 保留严格 FMA；先检查小规模正确性和最差完整矩阵成本，再决定是否值得重新完整验证。它尚未实现验证或取得性能收益；冻结的已通过实现不变。

两组混合控制的全部 438 份数组/每组 7,533,696 个 candidate 元素随后也已由根代理独立重算。down-CPU 三输入超限元素为 226/280/770，up-CPU 为 198/269/921；logits 均通过，但 KV 仍拒绝。[独立数值对照图](orbit-full-workload-qualification-20261202/qwen-control-comparison/complete-kv-control-comparison.png)同时展示原生全 252、两组混合及严格整数全 252 的结果，不使用被拒绝候选的时间作速度比较。

后续静态审查还修复了新角色控制入口的异常清理：某 owner 的 receipt 写入失败时，必须继续确认所有 owner 已结束，才能释放设备 lease，并保留原模型错误。5 项纯 Python 测试覆盖多 owner、未知状态、重复取消及异常优先级。该修复不改变先前已成功 drain 的两次负结果，也未改冻结后端；后续运行将绑定新 driver/helper 身份。

### 全 NPU 的双算术控制：仅 K/V 严格仍被拒绝

新隔离入口把 K/V 的 72 次调用绑定已冻结严格整数后端，其余 180 次绑定已冻结 ordered 原生后端；每个完整 forward 的全部 252 个 Transformer Linear 都在 NPU。严格角色仅占这些 Linear 原始逻辑 FLOPs 的 1.360544%，不代表其实际时间占比。三输入实际共 216 次 strict、540 次 ordered 模型调用，另有独立 qualification 调用；按每个模块身份核对，不能靠相同总数掩盖错绑。

该控制在 41.131986 秒后完成并安全 drain，但三个输入分别有 11/12/24 个 KV 数组、194/209/784 个元素违反原门槛，均首次出现在层索引 20 的 keys；logits 均通过。根代理独立重算全部 438 份数组、7,533,696 个 candidate 元素，确认拒绝。没有正式 NPU latency、post-timing gate 或性能价格；26.814253 秒捕获阶段包含三个 forward 与证明检查，不能冒充一次调用延迟。[绑定与执行记录](orbit-full-workload-qualification-20261202/qwen-dual-kvStrict-control.json)、[独立数值审计](orbit-full-workload-qualification-20261202/qwen-dual-kvStrict-independent-audit.json)。

这排除了在该配置与三个输入上“只修 K/V 出口就能通过”的假设。K/V 接收到的上游激活已由其他原生算子计算，正确的 K/V 局部算术不能保证完整传播与参考足够接近；结果不用于推断某一个上游角色必然是唯一根因。暂不扩大角色组合扫描，优先检验低开销严格算术实现。

### 正常原生乘积＋严格整数 add：微型设备通过

隔离实现 `experimental/qwen-native-hybrid-ieee/` 已冻结（准备 manifest SHA `e8f83efad591b5bd10046045e4294559314c1e00ac49bf7fe2c201c27ac9bf5c`，提交 `3ce7a334`）。正常有限 BF16 乘积走原生 MUL；整 16-lane half 含不安全乘积时走旧严格 FMA，DAZ 零的符号显式修复。每次 MAC 的最终 FTZ 舍入路径简化，但保留能舍入至最小正规数的边界；K1024 部分和之间仍为渐进下溢 add。全部运算在 NPU，不改源模型或数值门槛。

实际四批探针 rounding32/edge32/unsafe_lo32/unsafe_hi32 的全部 128 个 F32 lane 与本机实际 CPU VDP oracle 逐位一致，4 次启动、总 wall 1.331141 秒，设备已 drain。根代理独立核对 20 份数组的 SHA/字节数并比较全部原始 F32 bits，也全部通过。[设备 receipt](orbit-full-workload-qualification-20261202/qwen-hybrid-probe-complete.json)、[独立复核](orbit-full-workload-qualification-20261202/qwen-hybrid-probe-independent-audit.json)。这只证明指定微型输入，完整小矩阵、三个最差矩阵与完整模型尚需分别验证。

源模板计数从严格 FMA 的 420 次 Ops 调用，变为快速 add 加 guard/修复的 335 次，尚未计原生 MUL、packing、branch 和调用 ABI。这约 20% 的源级减少不是机器指令或周期减少，更不能推断弥合当前约 439 倍端到端差距。以同一最差矩阵的实际成本决定后续，而非凭源代码计数再次启动完整模型。

### Hybrid 完整矩阵通过：局部节省 16.2%，未取得完整模型加速

完整 32×32×2048 小矩阵的随机输入与专门的 gradual-merge 用例均与实际 CPU VDP/独立 FMA 原始 F32 逐位一致，共 2048 个输出。后者的 1024 个 F32 结果均保留 bits=1 的最小非正规数，证明没有把段间 merge 错误改成 FTZ。小矩阵全过程 20.234746 秒，其中完整小形状编译 7.484726 秒；另含独立资格，不能把累计 backend compile 再加到总 wall。

随后三个原始最差 128×2048×11008 矩阵全部通过：786,432 个 BF16 输出与原 CPU 一致，786,432 个原始 F32 的文件 SHA 也与此前已验证的严格实现完全相同。根代理独立核对共同原始 capture、输入/输出哈希、三个实际 dispatch、原生 BF16 出口以及两个后端的原始 F32 数组，确认相同数据与输出。[独立对照及来源](orbit-full-workload-qualification-20261202/qwen-hybrid-worst-comparison/summary.json)。

三个实际矩阵的设备 submit/wait 合计从严格整数 **8.372939680 秒**变为 hybrid **7.015390176 秒**，本次观察减少 **16.2135%**。这是每个输入一次、三个矩阵的局部比较，不是稳定重复 benchmark，也不含完整模型其他层、编译、主机工作或资格步骤。hybrid 该阶段总 wall 28.669115 秒，三个矩阵实际形状编译 5.423710 秒，另有资格编译 10.949458 秒；本阶段 solver 调用为零。[Python 对照图](orbit-full-workload-qualification-20261202/qwen-hybrid-worst-comparison/captured-matrix-device-wait.png)、[各阶段与限制](orbit-full-workload-qualification-20261202/qwen-hybrid-ieee-staged-qualification.json)。

该改进仍不足以改变已测完整严格模型 348.019 秒、本轮 CPU 单样本 0.793 秒的数量级差距，因此没有再运行二十多分钟的 hybrid 完整模型资格。`full_model_qualified=false`，`candidate_price=null`；不能把它加入已合格价格或把局部 16.2% 外推为完整模型速度。设备已安全释放，以上实际实验全部结束。当前已完成高覆盖正确性对照与数值/成本定位，**完整 Qwen 的高覆盖联合搜索及加速验收仍未完成**。

### 用户授权放宽 KV 门槛：快速原生完整模型已通过

2026-12-02，用户针对“普通原生浮点实现没通过完整 KV 精度检查”明确允许放宽。新政策文件为 `experimental/qwen-full-joint-search/policies/relaxed-kv-v1.json`：KV 逐元素 `atol` 从 0.1 改为 1.0，`rtol=0.1`、每数组相对 L2≤5%、logits 最大绝对误差≤1/相对 L2≤5%、mutual top-5、有限值及完整输出检查保持。它是在查看旧结果之后选择的工程探索门槛，不能写成原始预注册政策，也不能直接推出生成质量不变。旧失败记录不改。

选择依据：旧快速原生全 252 Linear 的三个输入，最大逐数组 KV 相对 L2 约 2.50%/2.64%/3.09%，最大绝对误差为 0.375/0.34375/0.9375；原门槛主要因少量逐元素超限失败。新政策在新一轮实验前冻结，加入一个未用于选择阈值的 heldout 输入。新实验使用真正的 common-native HIGH BF16 矩阵硬件路径，不使用严格整数软件 IEEE 或 ordered scalar-MAC 后端。

新入口 `qualify_fast_native_policy.py` 将重新捕获四个完整 CPU 参考与四个完整 NPU 输出，全部 36 层、252 个 Transformer Linear，每个输入验证 151,936 个 logits 与 72 个 KV 数组；通过后 warmup=1/calls=3，计时后再次验证全部输出。attention、norm、RoPE、激活及最终 head 仍计入完整 CPU/NPU 调用成本。固定配置资格不是联合搜索，也不借用旧候选价格。审计器只有显式指定绑定政策文件才接受修订，默认继续使用旧门槛。

profile 同时区分实测阶段时钟与逻辑字节推导：快速后端没有 payload 运行时计数器，不能补零或冒称已测流量；原始 M/K/N 推导的逻辑输入/权重/输出字节单独标为不含 padding、不代表物理总线流量。新完整结果如下。


新实验 `/dev/shm/orbit-qwen-fast-native-relaxed-qualification-v1` 已完成，身份 `ed688946073160938618b3462ac8db4e094d25fbf402db4e70ff8199e28a6fba`。四输入、计时后完整输出均通过，根代理独立重算 **730 份数组、12,556,160 个 candidate 元素**，不调用 provider 判定函数。新增 `mountain_pollinator_survey` 的最大逐数组 KV 相对 L2 为 2.6442%；其按旧门槛仍有 299 个超限元素，旧三个输入仍为 200/249/615 个。这说明通过源于公开修订的容差，而非算术输出被修正。[独立审计](orbit-full-workload-qualification-20261202/qwen-fast-native-relaxed-independent-audit.json)。

完整 prefill 三次实测为 **1.479928 / 1.475263 / 1.474483 秒**，中位 **1.475263 秒**；新 CPU 三次中位 **0.861120 秒**，原生路径仍是 CPU 的 **1.7132 倍延迟**。warmup=1，没有正式联合搜索或 winner。全资格 wall **41.794808 秒**，包含源/边界验证 11.777710 秒、shape 编译预检 2.330739 秒、四输入捕获 10.660889 秒及正式调用 4.445978 秒；solver 调用为零。真实模型调用为 8×252=2016 次，额外 54 次后端资格调用单列，设备已 drain。

以中位 latency 对应的第二次调用分解：设备 submit/wait **0.868607 秒（58.88%）**、权重上传 **0.296534 秒（20.10%）**、输入上传和结果下载合计 **0.054106 秒（3.67%）**、输入 packing 0.000400 秒、其余主机 **0.255615 秒（17.33%）**。submit/wait 包含 launch/runtime，不能称纯 kernel 时间。实际没有运行时 payload 字节计数；源形状推导每 forward 逻辑权重约 5.549 GB，仅表示逻辑 ABI 输入量。

这给出可执行优化重点：减少反复权重上传、减小252个主机/设备边界以及优化矩阵执行。即使把当前全部权重上传成本完全去掉，这次完整调用仍约1.179秒，大于CPU中位0.861秒；不能只凭“消除搬运”承诺全模型加速。如何通过驻留、数据布局和 Task 切分取得收益，仍需真实候选联合搜索及完整复测。

[Python 完整调用分解图](orbit-full-workload-qualification-20261202/qwen-fast-native-relaxed-profile/complete-call-profile.png)、[资格全流程耗时图](orbit-full-workload-qualification-20261202/qwen-fast-native-relaxed-profile/qualification-wall-profile.png)、[实测分项](orbit-full-workload-qualification-20261202/qwen-fast-native-relaxed-profile/summary.json)。全输出、源快照和顶层 receipt 已归档至本地 `artifacts/qwen-integer-full-qualification-20261202/fast-native-relaxed/complete-numeric-evidence.tar.gz`（32,769,026 bytes），683 个文件逐项解包读取核对哈希通过；[恢复索引](orbit-full-workload-qualification-20261202/qwen-fast-native-relaxed-archive-index.json)不包含外部 checkpoint 或编译工具链。

### 后续优化定位：完整调用中的角色成本

从同一新资格记录的原始 Linear events 独立截取四次capture与一次warmup之后的三次正式调用，逐组核对全部36×7角色，冷启动不混入暖调用。中位完整调用1.475263秒中，gate/up/down分别341.024/360.192/402.603毫秒，合计1103.819毫秒（74.82%）；q/k/v/o分别98.408/36.737/33.835/83.637毫秒；Linear以外主机118.826毫秒。此为同一次实际完整调用的inclusive事件区间，包含该Linear的数据搬运、设备等待、bias和cast，不能再与backend分项相加。

[Python角色分解与全部252次调用热图](orbit-full-workload-qualification-20261202/qwen-fast-native-role-profile/role-profile.png)据此定位MLP几何/并行配置为重要搜索方向，不以分项加和替代候选完整执行价格。新审计器对额外forward、缺失/重复角色、身份不一致和事件时钟超出完整调用拒绝。

现有`native-packed-layout`进一步核查仍只有单核静态/小CPU证据，且没有消除每次权重上传；当前暖调用right_preparation与context_setup均为零，不能将已有主机缓存当新收益。新的有预算静态权重BO保留扩展正隔离实现，目标减少host→BO重复copy/sync；它不是片上权重驻留，也不减少原kernel内的DMA。需独立设备验证后才能进入实际候选。
