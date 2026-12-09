# Qwen 3B prefill 长度对照（已完成，2026-12-02）

用户同意固定 Qwen2.5-3B、batch=1，对比128、256、512-token完整prefill的CPU/NPU实际耗时。随后要求先清理磁盘；当前先清理可重建缓存和构建中间产物，保留原始模型、源码、实测结果与运行工具链。

## 冻结实验设计

- 同一原始BF16 checkpoint、36层，CPU线程数4；NPU使用此前固定七role最佳Task/layout映射，不按新长度重新搜索。
- 每个长度必须实际执行完整M=length的252个Linear，不能在host拆成多个128-token调用，也不能用128-token时间外推。
- 为隔离长度效应，三个长度均使用每次上传权重的streaming路径；这组结果不与之前resident模式混为同一实验。
- 每长度CPU/NPU各独立进程；四份输入的全部logits和72份KV数组与新CPU参考比较，warmup1、timed7及最后timed输出门槛。延用用户授权的kv-atol-1-v1，长度变化不自动放宽门槛。
- 四份512-token输入先冻结，较短输入取相同序列前缀；保留原128-token IDs以及前三份已存在的256-token前缀。新增自然续文和tokenizer来源单独记录，不把新512输入说成旧实验已验收输入。
- 计时包含CPU剩余算子、搬运及设备提交/等待；分别报告完整latency、tokens/s、权重上传字节与每token成本。device submit/wait不是纯AIE计算周期。
- 结论只针对本checkpoint、batch1、固定映射及这些输入；不能仅从更长输入的结果推断更大参数模型一定更快。

## 当前状态

底层NativeMatrix可表达完整M=256/512，但旧模型adapter/KV检查固定128。因此新增独立变长driver，不修改旧冻结源码。新长度须编译新的整形ELF，预计10个新full-shape、复用已有tiny资格实现。

六臂均已完成，根代理独立审计全部通过：4380次数组读取/检查、169,708,800个候选元素。全部设备owner已释放，设备锁重新取得验证通过。模型加载仍须通过原内存guard；预估CPU约8.32GB、NPU各长度约8.48–8.54GB可用内存，不下调原2GiB reserve。输出置于持久磁盘，避免新结果继续占用tmpfs。

## 清理完成与实现检查

磁盘清理已完成，根盘恢复约22.8GiB可用，tmpfs释放1.14GiB，详细见[清理记录](orbit-disk-cleanup-20261202.md)。旧诊断目录和原冻结canonical路径保持不变。

新增独立driver的13项小测试通过，另一代理完成静态审查；包括实际adapter构造、完整512行callback、完成后的copy payload计数、失败/取消/释放和source边界。四份自然续文tokenize后长度601/614/621/524，全部旧128以及前三份旧256 IDs保留。已有原128/tiny cache不用于冒充新256/512资格。

独立数组审计器使用直接BF16 bit解码和F64误差计算，另核对request/arm身份、路径、全36层252次事件和门槛绑定。其数值函数在保留的旧128实测146数组上自检通过，并拒绝交叉长度；这是审计器检查，不是新的256/512结果。

已授权进入独立编译及顺序完整模型执行；每个新worker重新做原RAMguard。若数值或编译失败，保留失败且不填性能价格。完整层数固定，但attention随长度增长，不能预设全部耗时线性增长或NPU一定反超。

## 分阶段执行记录（保留历史状态）

独立实现已提交`aaeeb2a6`，13项stdlib/fake测试通过。以下保留逐阶段记录，最新数值见表格与后续追加。编译前冻结intent source为`7217c8ece3373da71caf9616a2c46479ab8cc2341447a5ad928417ce775db7c0`，目录`artifacts/qwen-prefill-length-control-v1/`。冻结后不再修改执行闭包源码。

所需19个精确几何为15个完整shape加4个tiny资格shape；其中10个新256/512完整shape进入独立编译，128/tiny复用经过绑定的已有产物。编译阶段不加载模型、不访问设备。编译成功后会产生包含新ELF/proof的最终request，其source identity与intent不同；不得将intent误称最终可执行request。

编译启动前可用内存8,724,029,440B，接近原NPUguard，所有真实worker仍会在导入/加载阶段重新检查；若不足则保留unknown，不削减原reserve。长任务由子代理等待，主代理维护文档及独立分析脚本。

编译阶段已完成（exit0）：10个新whole-shape全部生成，最终ready request为`47cf3f98b119e68d55af76fbb9bf78ea4c5401b4940c1818c0f46dbdf9d16335`，含19份proof、3935份完整source/artifact绑定。已启动128-token CPU/NPU两个独立worker；尚未报告通过或计时结果。

128-token CPU臂已完成：四输入及计时后全部73输出检查通过，7次完整调用中位817.628279ms，native调用0且无Orbit hooks；source前后验证完成。该臂加载前MemAvailable9,317,781,504B高于原需求8,319,410,640B。NPU128同一最终request的独立worker正在执行。当前数字是worker结果，根代理全数组独立审计尚待所有臂释放设备后执行。

128-token NPU臂亦通过：7次完整调用中位1341.392834ms；四输入加post gate通过。每timed forward均252次原生调用、252次已完成B拷贝，payload5,549,064,192B；timed compile/context setup为0。模型调用共3024次，tiny资格72次另列。3935份绑定文件在前后验证通过，4owner已释放且设备租约已重新取得验证。原RAMguard实际9,390,153,728B≥8,482,529,744B。128阶段结束，256-token CPU/NPU同一source开始执行。

| 长度 | CPU中位(ms) | NPU中位(ms) | 状态 |
|---:|---:|---:|---|
| 128 | 817.628279 | 1341.392834 | 两臂及独立审计全部通过 |
| 256 | 1547.954681 | 2190.532369 | 两臂及独立审计全部通过 |
| 512 | 3230.809264 | 3661.420558 | 两臂及独立审计全部通过；保留16.94s异常样本 |

256-token CPU臂已完成：7call中位1547.954681ms，四输入及post gate全部通过，无Orbit hooks/native0。实际内存准入8,666,750,976B≥8,319,410,640B，source前后验证完成。NPU256独立worker继续。

256-token NPU臂已完成：7call中位2190.532369ms，四输入加post gate、3024次model native调用全部通过，4owner已释放且租约重新取得。实际内存准入8,914,751,488B≥8,500,945,360B。128/256四臂均通过同一source，512两臂开始执行。当前NPU/CPU耗时比约1.64→1.42，尚未反超；这是worker阶段结果，完整独立审计和阶段图尚待全部执行释放后完成。

512-token CPU臂已完成：7call中位3230.809264ms，四输入及post gate通过，source前后完整验证。内存准入9,450,663,936B≥8,319,410,640B。最后512 NPU同request worker正在执行。

## 最终结果与解释

六臂均执行warmup1、timed7，并通过四输入及最后计时输出的完整73数组门槛。独立审计直接解码保存的BF16数组，以F64计算误差，重新核对request身份、四输入、全部36层252个Linear事件及计时记录。共4380次数组读取/检查、169,708,800个候选元素全部通过；这里不是4380个互不重复的文件。政策仍为用户授权的`kv-atol-1-v1`，不能解释为与CPU逐位相等。

| 输入长度 | CPU tokens/s | NPU tokens/s | NPU比CPU慢 |
|---:|---:|---:|---:|
| 128 | 156.550 | 95.423 | 64.06% |
| 256 | 165.380 | 116.867 | 41.51% |
| 512 | 158.474 | 139.836 | 13.33% |

增大token数能摊薄部分开销，与实测差距缩小一致。但三个长度均未反超CPU，不能据此判定“3B参数量太小”，也不能推断更大参数模型必然获益。本实验固定模型与映射，只改变输入长度；不是新一轮搜索。NPU臂执行全部252个Transformer Linear，attention、norm、RoPE、激活、残差和lm_head仍由原CPU路径完成，其成本计入完整调用。

### Profile与异常样本

每个完整NPU forward始终252次launch和252次已完成权重拷贝，padded B payload为5,549,064,192B；每token从43,352,064B降到10,838,016B。这是已完成调用与冻结copy/sync实现对应的buffer payload，不是硬件DRAM流量计数，更不是AIE片上权重驻留。

| 嵌套阶段中位(ms) | 128 | 256 | 512 |
|---|---:|---:|---:|
| Device submit/wait | 745.514 | 1384.826 | 2559.925 |
| 权重copy/sync | 295.508 | 311.273 | 304.722 |
| 输入上传 | 14.020 | 31.434 | 57.198 |
| 输出下载 | 75.405 | 91.874 | 143.119 |

权重copy/sync中位约0.30秒，随长度变化较小；device submit/wait明显增加。各阶段中位不能直接相加为完整调用中位，submit/wait也不是纯AIE计算时间。

**512-token NPU最后一次计时为16,936.244454ms，未剔除。**其余六次为3586.517–3695.727ms；最后一次权重copy/sync为12,721.673279ms，前六次为302.346–334.019ms，device submit/wait为2643.516ms。异常主要落在权重copy/sync计时区间，但没有OS/驱动级trace，不能确定是内存压力、调度或同步等哪一种底层原因。最后一次输出门槛通过。CPU512也保留3624.487ms的较慢样本。单session各7次的中位只能描述本轮，不能保证稳定13.33%的差距或给出跨session置信区间。

### 实验成本与证据

从编译前资源快照到全部六臂及设备释放验证，观测wall为731.197365秒（约12.19分钟），包含协调和间隔，排除此前代码/输入准备；不是纯编译加推理时间。10份新compile proof含各自编译计时，但未独立记录编译进程外层wall，因此不从文件时间戳补造。固定映射实验没有求解器调用。

| 长度/后端 | 阶段记录总耗时(s) | 源检查前后(s) | 原模型加载(s) | 新CPU参考(s) | 四输入候选(s) | 七次正式forward(s) |
|---|---:|---:|---:|---:|---:|---:|
| 128/cpu | 61.107 | 36.095 | 2.666 | 10.614 | 4.207 | 5.707 |
| 128/npu | 47.755 | 20.050 | 2.849 | 3.666 | 8.529 | 9.483 |
| 256/cpu | 58.393 | 21.990 | 2.853 | 12.584 | 7.183 | 10.760 |
| 256/npu | 89.943 | 44.126 | 2.981 | 6.262 | 12.118 | 15.485 |
| 512/cpu | 78.830 | 20.238 | 2.692 | 14.033 | 14.045 | 23.115 |
| 512/npu | 108.974 | 23.818 | 3.010 | 13.571 | 23.756 | 38.842 |

阶段记录总耗时与全流程wall口径不同；其余adapter资格、warmup、post gate在原始handoff中完整保留，不将嵌套计时重复相加。

- [Python图（全部样本保留）](orbit-full-workload-qualification-20261202/qwen-prefill-length-profile/prefill-length-profile.png)，同目录另有SVG/PDF。
- [独立审计及全部42次计时](orbit-full-workload-qualification-20261202/qwen-prefill-length-profile/summary.json)。
- [原始执行交接及各阶段计时](../../artifacts/qwen-prefill-length-control-v1/execution-handoff.json)。其中`independent_array_audit_pending`是交接时历史状态，审计完成以本节及summary为准。
- [独立审计和绘图源码](../../experimental/full-workload-real-audit/qwen_prefill_length.py)。
- [本地完整输出保存说明](../../artifacts/qwen-prefill-length-control-v1/README.md)。

清理后新增本轮输出，根盘当前约22GiB可用、tmpfs约2.2GiB可用；原始模型、冻结实现和完整实验数据保留。
