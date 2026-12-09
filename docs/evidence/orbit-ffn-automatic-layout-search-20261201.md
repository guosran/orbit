# Orbit 自动布局搜索与完整 FFN 验收

**已经自动搜到、编译并上板验证与此前手工 packed 方案同等级的方案。** 两类合格输入上的完整 FFN 比 STREAM 已完成原生搜索的基线快约1.27–1.28×。这次成本来自新执行，而非历史性能表。起点实现提交为 `e7cebdc4`，之前快照为 `3975daaa`。

## 搜索实际做了什么

1. 从原生搜索选出的两配置 FFN recipe/AIE IR 读取 gate、up 的真实 static DMA walks。绑定源IR、八份算术对象、kernel manifest、compose/compiler helper、不可变输入版本。
2. 通用 `AccessPatternLayout` 从 offset/sizes/strides 推导 K=[64,64]、N=[56,4,64]，枚举120个轴排列。全部得到完整符号地址证明，没有FFN形状、stride或winner特判。
3. 每个权重保留baseline和完整访问流连续段数最少的两个提案，形成3×3域。连续段数仅筛选提案，不能给完整计划定价。
4. `searchProgramDataLayouts` 经生产 `ProgramSearch` 的 CP-SAT branch-and-check 选择完整权重布局组合，callback完整证明、编译、执行五算子FFN。每份唯一DMA地址流另用独立Python映射全域枚举；每候选至少58,720,256个唯一地址比较。所有runtime改写限于目标权重DMA的offset/stride；sizes、length和其余源字节保持。
5. 编译后的八份算术object与baseline逐字节相同；每候选完整Y通过双数学oracle，并与本轮baseline逐位相同。布局numpy packing由typed factors/order生成。
6. 目标为一次copy-only packing + 64×实测完整调用p50，保留原数据之外的packed容量上限512MiB；实际两份packed共224MiB。baseline不产生额外copy且setup=0。上传/下载、审计hash不属于该目标，不能称冷请求实测时间。

候选定义：canonical axes=[K_hi,K_lo,N_group,N_column,N_inner]。

| 候选 | axis order | 每个权重8个完整DMA walk的连续段总数 |
| --- | --- | ---: |
| 原布局 | [0,1,2,3,4] | 1,835,008 |
| 连续布局 | [3,2,0,1,4] | 8 |
| 次选布局 | [2,3,0,1,4] | 448 |

“连续布局”是从访问推导而来，与此前手工 `[column,group,K,inner]` packing的地址映射等价。最佳短探测组合为 **gate次选、up连续**；独立复测与两权重都连续的方案处于同一水平，不能声称稳定优于后者。

## 完整新板测

五算子是 `G=X@Wgate; U=X@Wup; I=SiLU(G)*U; Y=I@Wdown`，T=256、D=4096、F=14336。采用原STREAM默认MEDIUM BFP16乘法仿真、FP32累加、BF16边界；不是HIGH，也不是完整Qwen模型。

计时为一次完整 `host:sequence` start+wait，包含full reset、配置和两次设备调用；无host中间算术。输入/权重预上传，packing、输出下载和oracle在计时之外。所有设备调用在 `/tmp/npu.lock` 内。每个合格profile的三个种子各启动一个新进程、1次priming+10次warmup+300次计时；下表是三个进程p50的中位数。图中误差线为进程p50的min/max，不是置信区间。CPU亲和性固定；未改变时钟/电源设置，未声称排除所有系统噪声。

| 输入 | STREAM baseline | Orbit自动选择 | 两权重连续对照 | Orbit降低延迟 |
| --- | ---: | ---: | ---: | ---: |
| small-normal | 23.5427 ms | 18.3682 ms | 18.4784 ms | 21.98%，1.282× |
| signed-sparse-noncancelling | 23.5193 ms | 18.4670 ms | 18.3840 ms | 21.48%，1.274× |

![实际完整FFN比较与候选组合](orbit-ffn-automatic-layout-search-20261201/ffn-layout-comparison.png)

正式复测共27个进程：18个合格输入计时进程和9个精度诊断进程。合格输入共5,400次计时、72份完整Y capture全部通过双oracle；所有布局输出与相同种子的baseline逐位一致。搜索另有9×20=180次计时、36份完整Y通过。两个数学oracle分别为canonical FP32和staged BF16，门槛为finite、逐元素atol=0.05/rtol=0.05、relative L2≤0.03。

**保留的精度失败：** balanced-four-branch-cancellation-stress三个种子，在baseline、Orbit和连续布局上都失败；每进程在第一次完整输出后停止计时并保留Y。新布局仍与baseline逐位相同。这是原MEDIUM算术的资格边界，不计入通过或性能平均。不能据此推广到任意Qwen权重/完整模型；已有真实Qwen HIGH布局负对照仍然有效。

## 搜索时间与范围

- 整个生成/搜索：**108.171 s**；9次完整候选评估，全部已知可行且有价格。
- CP-SAT solve：**10.714 ms**；模型构建约0.280 ms。
- 证明/绑定31.855 s，AIE验证12.948 s，组合3.288 s，编译44.623 s，测量及callback其它处理15.441 s。
- 冻结结果后的完整验证：147.148 s；不属于搜索时间。

![搜索时间分解](orbit-ffn-automatic-layout-search-20261201/search-time-breakdown.png)

报告中的finite-domain optimum只针对**3×3域及当次观测成本**，既不是120×120全域最优，也不是无噪声物理性能最优。全120个排列都被合法性证明，但只选择前述3个提案进入成本评估。热图还显示不同布局组合存在整方案性能差异，不能直接把各权重的局部指标相加。根因级别的bank/DDR争用归因尚未做，不能将这张热图冒充硬件trace。

## 与 Orbit 表达/搜索的关系

- `LinearLayout` 的真实F₂代数已实现。本例N含56这一非2次幂因子，使用同一PhysicalLayout中的精确整数factor/permutation分支；没有padding隐藏成本，也没有声称此例执行了F₂ XOR swizzle。
- 这是实际生产ProgramSearch+完整可执行计划callback的新客户端，不是模拟局部成本表。core候选生成、baseline保留、版本/容量门槛、unknown语义可复用。
- 后端当前明确支持这个冻结front/down ABI的static DMA改写。没有自动接入任意源图、任意算子、任意layout kernel；本轮也没有重新联合搜索FFN Task tiling/replica/placement。
- 前一提交已实现Task replica、输入/中间/输出投影维度tiling、有序归约、compound task/data搜索与选择性data驻留；跨层复用仍由data copy/lifetime表示。详见[表达与搜索实施记录](orbit-expression-search-implementation-20261201.md)。

## 检查与证据

- core：32项独立检查，含所有小域排列的独立地址/连续段oracle、FFN120排列、越界/overflow/carry和预算；ASan/UBSan通过。
- CLI：5组集成，包含非加性完整计划最优组合、unknown/unpriced、baseline优先、预算与容量。
- Python测量器：8组CPU mock，验证正确上传、完整入口、identity零拷贝、数值/哈希/expected及失败证据。
- 后端：3组CPU合同检查，含篡改源对象与错误DMA拒绝；实际9候选完整编译及上板通过上述资格范围。
- [独立审计](orbit-ffn-automatic-layout-audit-20261201.json)不替代原始结果。

[统计JSON](orbit-ffn-automatic-layout-search-20261201/results.json)；[PDF性能图](orbit-ffn-automatic-layout-search-20261201/ffn-layout-comparison.pdf)；[归档索引](orbit-ffn-automatic-layout-search-20261201/archive/index.json)。索引将原 `/dev/shm` 路径映射至持久文件；全部完整Y按内容去重gzip，保存原字节hash并做无损解压核验。ELF、所有候选、源码绑定、原始计时、数学错误指标、失败结果均保留。大体积原始输入不重复复制，保留其manifest和哈希。

复现入口见 [实验README](../../experimental/ffn-layout-search/README.md)。
