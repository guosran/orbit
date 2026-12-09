# Qwen：AIE2p 严格 FMA 的低成本备选调查

日期：2026-12-02。范围：只读检查本机安装 headers、AMD 官方文档和 graph 已保存的诊断结果。本调查**未编译、未上板、未计时**，未修改冻结 backend。当前先完成整数严格实现的实际 full-matrix gate；下述备选不替代该主线，也没有资格或性能通过声明。

## 结论与架构边界

**未找到公开支持的、能将本机原生 BF16 MAC 切换到实际 CPU RNE 语义的控制。** 这是对已检查接口的结论，不是对所有未公开硬件能力的证明。

本机 [arch 定义](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/include/aie_api/detail/config.hpp:127) 区分 `XDNA2=21` 与 `AIE_MLv2=22`；本轮目标是 AIE2p/XDNA2。官方 [Basic Types 支持表](https://xilinx.github.io/aie_api/group__group__basic__types.html) 同样分别列出这两种架构；例如 float16 vector 支持不能从 AIE-MLv2 推断到 XDNA2。以下判断以本机 `aie2p` 实现为依据，不借用泛 AIE-ML 或别的型号保证。

| 检查项 | 本机证据 | 支持的判断 |
|---|---|---|
| 原生 FP32 路径 | [aie2p/config.hpp:22](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/include/aie_api/detail/aie2p/config.hpp:22)：`FP32_EMULATION`；同文件第24行为 `FP32_SUPPORT=0` | `float` API 的名称或类型不是原生 IEEE FMA 的证据。 |
| BF16 MAC 控制 | [aie2p_compute_control:15](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_vmult.h:15)、[mac_elem_32_conf:38438](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_vmult.h:38438) | 已暴露字段为 sign、mode/variant、zero、shift16 和 negation；没有显式 FP 舍入字段。 |
| 模式寄存器 | [get/set_rnd:35](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_set_mode.h:35)、[FPMask:42](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_set_mode.h:42) | 未发现独立 FP MAC rounding register。官方 [控制寄存器说明](https://download.amd.com/docnav/aiengine/xilinx2026_1/aiengine_ml_v2_intrinsics/intrinsics/group__intr__gpvectorop__mode__control.html) 将 `crRnd` 描述为 SRS 控制，`FPMask` 描述为异常掩码；该文档型号不是本机能力证明，须与本机 headers 分开读。 |
| accumulator/vector 转换 | [aie.hpp:930](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/include/aie_api/aie.hpp:930)、[aie2p/accum.hpp:1117](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/mlir_aie/include/aie_api/detail/aie2p/accum.hpp:1117) | FP32 accumulator 转 float vector 是同表示 cast；插入该 cast 不能制造 RNE 屏障。[官方转换说明](https://xilinx.github.io/aie_api/group__group__basic__types__conversion.html) 也排除了对浮点 accumulator 应用普通 shift/round/saturate。 |

## 已有实测所排除的假设

既有 [32-case 舍入结果](/dev/shm/orbit-qwen-native-rounding-diagnostic-v1/complete.json) 及其 [source receipt](/dev/shm/orbit-qwen-native-rounding-diagnostic-v1/source.json) 表明：部分 odd-anchor halfway case 的 native 结果与 CPU ties-to-even 不同；even-anchor、above/below-halfway case 的结果不能推广成全部输入正确。这里不将结果简化命名为固定向零或 round-to-odd 模式。

真实源的 [isolated exact-add 诊断](/dev/shm/orbit-qwen-native-mac-step-diagnostic-v1/isolated-exact-add.json) 给出精确 midpoint：native 为 `0x3cd92561`，CPU RNE 为 `0x3cd92562`。这是既有 native MAC 路径的反例，**不是对独立 accumulator add 指令的测量**。本调查没有执行 `crRnd` 或控制字 sweep，不能把未测控制组合说成实测失败。

## 待测备选：独立 mul，再 add

AMD [Multiply Accumulate 文档的 FP32 emulation 说明](https://download.amd.com/docnav/aiengine/xilinx2026_1/aiengine_ml_v2_intrinsics/intrinsics/group__intr__gpvectorop__mul.html) 说明 `accuracy_safe` 为避开 MAC 的 ULP 误差，使用独立乘法和加法。它是相关算法动机，**不是本机型号的 IEEE/RNE 保证**。本机 [mac_elem_32_accuracy_safe_inner:54316](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_vmult.h:54316) 确实展开为 BF16 分解、独立 mul 和 add；`safe` 不等于 CPU RNE，更不等于一次正确舍入的 fused operation。

一个较窄的待测设计是：对**精确乘积可正常表示为 F32**的 BF16 lane，执行 native BF16 mul，再执行独立 native accumulator add。BF16 乘积最多16位有效二进制位，正常有限乘积不需先做 F32 精度舍入；因此，若独立 add 的 RNE/异常语义通过验证，可能避开现有 MAC 的 halfway 问题。本机分别有 [BF16 mul:38359](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_vmult.h:38359) 和 [accfloat add:39306](/home/shiran/project/aie-toy/.venv/lib/python3.12/site-packages/llvm-aie/lib/clang/22/include/aie2p/aie2p_vmult.h:39306) 接口。**两者组合尚未板测，正确性与成本均未知。**

若原生 add 仍不符，可另测 native 正常乘积接现有整数 IEEE add，再按 CPU FMA 合同实施 FTZ；这仍是混合实现提案，没有速度保证。

### 必须保留的慢路与验证边界

不能把所有有限 BF16 乘积先 round/flush 成 F32 后再相加。乘积非正规或溢出时，normal partial 可能救回有限正常结果：

- `2^-126 × 0.5 + 2^-126 = 1.5 × 2^-126`：先将 subnormal product FTZ 会丢掉贡献。
- `2^64 × 2^64 - max_F32 = 2^104`：先将 product 舍入成 Inf 会丢掉可抵消的有限结果。

这些 lane 以及尚未证明的特殊值/边界必须由**片上严格 FMA fallback**处理；不得 CPU 修正、放宽门槛或改变权重精度。BF16 输入与 partial 的 DAZ、每次最终 FMA 结果的 FTZ、signed zero/异常传播均须维持原合同；K1024 段间 merge 仍须普通 IEEE 渐进下溢，不能套用 FMA 的 FTZ。

最小后续验证应先复用真实 midpoint 与32-case halfway/above/below-halfway数据，单独比较 mul+add 和 native MAC，再覆盖混合 lane、抵消、DAZ/FTZ、上述两种 rescue 和 signed zero。只有实际 LLVM 绑定、设备探针、完整矩阵及原完整模型门槛全部通过，才可把候选纳入性能比较。本调查不启动这些实验。


## 后续实际探针：独立 mul+add 未解决差异

以上为先前只读调查。后续隔离实现 `experimental/qwen-native-arithmetic-probes/` 已实际上板：8 个批次共 1.484540259 秒，owner 全部 drain。独立 translation unit、noinline、无 LTO，以及实际编译调用/产品 buffer 证明乘法与加法没有重新融合。[紧凑观察与原始 SHA](orbit-full-workload-qualification-20261202/qwen-native-arithmetic-observations.json)。

正常乘积 rounding32 中，native MAC、native mul+add、native add 各有 8/32 与 CPU RNE 不同；真实 midpoint 都返回 `0x3cd92561`，CPU FMA 与普通 CPU add 均为 `0x3cd92562`。edge32 的正常乘积子集 23 例中，mul+add/add 与普通 CPU add 有 5 例不同，包含消去后非正规数行为。因此原生 add 不能当作严格实现的直接替换。

单独 native product 在两组正常有限乘积子集 32/32、23/23 均精确。这仅支持继续评估“正常乘积走 native，最终加法走整数 IEEE”的混合候选；乘积上下溢挽救及 DAZ/FTZ 仍必须保留严格分支。探针 completed 仅表示执行完成，不表示模型数值准入或性能通过。
