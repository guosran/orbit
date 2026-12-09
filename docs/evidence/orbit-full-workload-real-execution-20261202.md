# 大任务真实执行：待完成项与实时记录

用户指出此前“大任务没有做完”，该纠正成立。先前完成的是指定五算子FFN的联合搜索与实板验收，以及ResNet/Mixer/attention的分析模型搜索；不能据此宣布完整大模型的真实后端工作完成。

## 当前验收状态（仍未完成大任务）

最新状态以本表及[Qwen数值/算术报告](orbit-qwen-high-coverage-numerics-20261202.md)、[Mixer224最终报告](orbit-mixer-joint-224-final-report-20261202.md)为准。下方 checkpoint 为历史过程记录。用户现已授权放宽 KV 绝对容差至 1.0（其余数值门槛保持）；真正的快速原生矩阵后端新跑四输入及计时后完整检查全部通过，warmup=1/calls=3 的完整 prefill 中位数 1.475263 秒，CPU 0.861120 秒，仍未取得加速。此前原门槛的失败与严格整数 348 秒对照全部保留。

| 完整 workload | 真实设备资格 | 正式联合搜索与冻结复测 |
|---|---|---|
| Qwen2.5-3B /128prefill/36层 | 快速原生全部252 Linear NPU，新 KV atol=1.0 政策下四输入及计时后完整检查通过；完整调用中位1.475263秒（CPU 0.861120秒） | 高覆盖联合搜索未完成；已有正确性/profile对照，尚无加速 |
| Mixer224 /399节点 | 全49MatMul NPU、3输入全部logits通过 | 192评价完成，162准入/30unknown；独立冻结三输入复测未复现加速 |
| Mixer512 /399节点 | 全49MatMul NPU、3输入全部logits通过；显式单context与延后诊断输出 | 未完成 |
| ResNet224 /123节点 | 全53Conv NPU、3输入全部logits通过；显式受限context | 178维/最多768评价准备中，未冻结复测 |
| ResNet512 /123节点 | CPU三输入通过；NPU资格待执行 | 未完成 |

以上使用完整源图和真实全模型调用。资格通过、编译通过、CPU控制通过均不等于搜索或最终实板比较完成。

## 本阶段验收口径

1. 使用完整源模型、原始权重和全部输出；Qwen为Qwen2.5-3B原BF16权重、batch1、完整128-token prefill、36层。ResNet50和Mixer至少完整224输入模型，随后扩展512。
2. 每个候选实际物化并执行整个模型。CPU辅助算子、数据转换、padding、packing、上传/下载和同步均明确归属，完整请求计时必须覆盖实际CPU/NPU路径，不能相加逐算子价格或将抽样层乘层数。
3. 从未经Orbit优化的原始完整图开始，单独执行并记录baseline。固定内核库、内部映射和必要ABI合法化明确列出；调用既有优化内核不等同于已经从核内最小映射联合搜索全部资源维度。
4. 实际Task tiling/replica和data动作要落到可执行参数/搬运/副本。没有对应lowering的动作不能只改JSON标签。source cover、归约/输出覆盖、完整输出oracle和成本共同决定可行性。
5. 使用当前ProgramSearch的完整计划评价与预算协议。所有候选的价格来自新完整执行；旧winner、旧价格表和分析模型不作为实际性能结果。unknown和数值失败不补价格。
6. 搜索后冻结winner及真实baseline，在相同运行条件下复测完整模型，保留未改善/失败结果；记录总分析、编译、准备、求解、执行和验证时间，Python生成真实结果图。

## 初始核查（2026-12-02）

| 路径 | 已存在的真实能力 | 尚需完成 |
|---|---|---|
| Qwen r19 | Q4_0、5-token prefill+127 recurrent decode，完整请求真实执行 | 不是本阶段原BF16/128-token prefill，不能复用其价格/完成标签 |
| Qwen full-inference-v6 | 本地原BF16 checkpoint和36层128-token执行适配器，固定STREAM/AIR ABI | 将原始图和完整请求接入当前Task/data联合搜索；重新确认数值合同/零起点，实际冻结复测 |
| ResNet50-224/512 | 完整123节点原始ONNX、官方FP32权重、CPU校验 | 实际完整执行provider，Conv真实分块/布局；CPU im2col+通用NPU GEMM等明确混合路径 |
| Mixer-B16-224/512 | 完整399节点原始FP32 ONNX与CPU oracle；权重为确定性随机权重 | 完整执行provider及真正NPU MatMul；LN/GELU等CPU工作明确计入；不能把F32源悄悄降成BF16 |

当前分工：Qwen、ResNet、Mixer分别由subagent负责实现、长编译和运行等待；主agent负责接口/资源协调、独立审查和文档。NPU按事件交接串行使用，正式设备计时期间不并发重CPU编译。Qwen优先；ResNet/Mixer先做CPU完整源执行和可共享NPU矩阵后端准备。纯CPU全图结果可以验证语义与搜索接口，但不能单独作为SDA大任务的完成依据。

### 空间准备

本机23GiB RAM。已为三个已完成的FFN generated tmpfs root另制作完整tar，包含全部后缀与目录，不使用旧归档的后缀过滤；GNU tar --compare 全树返回0后才移除这三个root。27672个tar成员与原树条目一致（20667个文件、7005个目录），释放约3GiB，available RAM从14提升至17GiB。外部原始输入、参考数组与其他root未删除。

完整归档：`artifacts/ffn-zero-joint-20261202/tmpfs-complete.tar.gz`，622953667 bytes，SHA256 `ad550003ee85479549e3f3e770124e0e97a0c651bb51d304245a37ec135b9867`。版本化[恢复清单](orbit-ffn-zero-joint-search-20261202/tmpfs-complete-manifest.json)记录精确三个路径。回放旧receipt前执行：

```sh
tar -xzf artifacts/ffn-zero-joint-20261202/tmpfs-complete.tar.gz -C /dev/shm
```

原始无损去重归档及其索引保持不变。

## 完整执行器进展（尚未完成设备验收）

- Mixer已实际执行224与512完整399节点CPU图，各1次warmup、3次计时；全部1000 logits分别对原Torch和ORT输出通过 `1e-4 + 1e-4*abs(reference)`。CPU中位239.913322 ms和1219.640090 ms，仅验证执行器，不能称NPU性能。
- ResNet新执行器具备原123节点全图、真实Cin/Cout/空间分块和channels-last物化；6项数值测试通过。完整模型原ONNX双oracle生成中。
- 两个视觉模型共享实际NPU矩阵后端，CPU im2col/LayerNorm/GELU/残差等均显式进入完整请求；F32源通过BF16高低位分解的四次真实乘法近似，必须先核实编译的direct-BF16 MAC，不能用MEDIUM BFP16替代并声称FP32等价。NPU尚待完整数值验证。
- Qwen新provider已实现原HF无hook baseline、固定128行ABI的实际外层32/64/128行分块和权重staged/resident数据决策；这不等于重新搜索ELF内的core replica/tiling。对既有v6仅mutual-top5的验收不足已提出修正：须预注册full-logits及72个KV tensor数值门槛，3种完整128-token prompt全部通过才给可行价格。

所有已列数值测试均不能代替完整模型的实际NPU搜索与冻结复测。当前依然待完成：真实NPU完整输出、搜索、复测与Python图。

### Qwen首次真实完整 baseline

新的 `/dev/shm/orbit-qwen-full-joint-v1` campaign已实际完成原HF CPU全零assignment：原BF16 checkpoint、batch1、128-token、36层；三个不同prompt的全部151936维末位logits及每层K/V（共72个tensor）均逐位一致。正式3次完整forward中位820.977702 ms，源ATen捕获开销在独立证明调用中，不计入此数值。该值是原CPU baseline，尚不是NPU候选、搜索winner或最终冻结对照。NPU候选正进行完整执行验证。

为避免原先top5漏洞，本次搜索前冻结logits相对L2≤0.05且maxabs≤1.0，全部KV逐元素误差≤0.1+0.1×abs(reference)且每tensor相对L2≤0.05，另保留mutual-top5；这是明确近似数值合同，不是严格BF16算术等价。CPU baseline另外要求逐位相等。任何数值拒绝均不产生可行价格。

主agent新增 `experimental/full-workload-real-audit/`，独立读取绑定NPY/NPZ、重算误差和完整输出shape、验证原ONNX节点覆盖与原始计时中位数，不导入provider的pass函数。完整campaign结束后执行独立审计，不能以工具已写出当成审计已通过。

### 首个完整NPU候选被数值检查拒绝

`provider-1`（outer row tile32、resident weights）实际跑完全部36层与三个prompt，源覆盖通过，但完整KV检查失败，故不计可行价格。三个prompt的logits maxabs为0.375/0.7578/0.5、relative-L2约0.0216/0.0313/0.0271，均通过；每个prompt分别有68–70/72个KV数组存在逐元素超界，最大KV relative-L2约0.0593/0.0607/0.0711，最早失败为L1.keys。该结果说明旧mutual-top5不足以验收完整prefill状态。

预注册门槛保持不变，继续保留完整负结果。下一实现路径是共享direct-BF16→F32高精度NPU矩阵后端，并让Qwen保留原HF attention/RoPE/cache，仅替换原linear调用；同时支持真正内核tiling/replica，避免继续局限于旧128行固定ABI。BF16 Qwen应走单乘法路径，避免无必要的F32高低位权重复制；F32视觉模型仍需独立的高低位重构与完整oracle。此修复尚未完成编译及实际验收。

### 首轮结束与独立审计

首轮8/8组合已结束：仅CPU baseline合格，6个实际完整NPU方案严格数值拒绝，1个CPU-resident组合不适用。独立审计重算3066份绑定数组后确认上述结果；未给拒绝方案补性能价格。[首轮数值图、逐层误差和阶段receipt](orbit-qwen-full-fixed-abi-20261202/README.md)已保存。

总wall379.933516 s、solver0.012753 s、callback379.919173 s、worker合计187.310581 s。原轮的协议/依赖校验等约192.609 s只能归为residual，不能伪造精确hash阶段；现补CLI每callback的dependencies_before、worker_process、dependencies_after、request/response阶段receipt，保留全部强校验，后续重新测。

### 高精度后端与后续流程

共享direct-BF16原生矩阵后端已完成真实小矩阵资格：1core最小8×16×8、以及4×4 workers/column-major都编译并上板通过；F32高低位四乘和BF16单乘两条路径均有全部输入/输出capture，不能据此宣布完整模型成功。下一顺序为完整Qwen HIGH资格、Mixer全部49个MatMul资格、ResNet全部53个Conv资格，然后各自完整联合搜索和冻结复测。

ResNet两个输入尺寸×三个seed的CPU完整123节点执行已由主agent独立审计全logits双oracle和原始时间数组，通过；这只是CPU语义基线，512时序受到同期编译环境影响，不作性能结论。

CLI阶段计时和设备协作式callback生命周期已实际实现并通过9项回归；正式NPU使用显式callback_timeout_seconds=0，compile子进程仍有独立限时，完整全局wall明确为callback间软预算。后续记录实际完整耗时，不把drain/失败时间删掉。冻结binary为protocol-v2、SHA f2e4e83b45bd5cf566791a7a4d42a7813b6e31f001ab755f3a73ff2e34e7b2ce。

### HIGH 完整资格的实际进展

共享后端冻结为 `8664d91b23a221103f74a75e595e69bb1a17f239245377957cf89e8337c7e097`，[小矩阵证据](orbit-common-native-high-qualification-20261202.json)覆盖1核与16核、BF16单乘与F32四乘。该冻结仅保证已测形状，不代表所有大矩阵都能编译。

- **Qwen HIGH 第一次完整资格未成功**：原CPU零点完整运行中位807.766491 ms；NPU跑过L0的Q/K/V/O后，第一个gate projection `(M,N,K)=(128,11008,2048)` 的列主DMA描述符编译失败，尚未跑完36层。完整search wall94.586706 s；该NPU方案为unknown，没有性能价格，不能计为数值拒绝或完整模型成功。实际错误为BD sizes `[86,64,32,32]` 的拆分需要不同repeat count；当前runtime task共用repeat count。正在给7种投影角色独立选择Task几何和布局，并预先做真实形状编译资格。
- **Mixer224 完整NPU资格通过**：399源节点全部执行，49个MatMul均走实际NPU，350个辅助算子走CPU；5次完整调用共980次实际设备提交。3个独立输入的全部1000 logits均通过事前冻结的Torch+ORT双oracle门槛，maxabs约3.52e-6。单次资格计时376.317002 ms、一次权重准备215.970938 ms、冷编译约31 s；这不是正式多次冻结复测，暂不报告加速比。正式98维联合搜索、512输入资格及冻结验证仍待完成。
- **ResNet** 已获设备，先保留原all53Conv完整NPU方案的真实执行/编译结果，再按需要测试显式有序分块。单Conv smoke和CPU-only结果均不作为大任务完成。

主agent新增独立 `campaign.py`：检查首个assignment全零、所有完整计划不重复、unknown/失败无价格、搜索与callback/worker的嵌套时序无重复相加，并绘制累计搜索进展/不重叠阶段图。6项反例测试通过；Qwen HIGH首轮2个plan的实际receipt已通过该账目审计。数值和硬件覆盖仍由另外的完整输出审计核实，不能由时间账目推断。

### ResNet完整设备控制通过，主agent独立复核

ResNet原all-full控制已实际执行43/53 Conv后，在新shape创建context时报 `DRM_IOCTL_AMDXDNA_CREATE_HWCTX -22`。未推断确切硬件上限，也未记作数值失败。新控制保持原Task不变，显式将同时存活的native geometry context限制为1；切换先drain/close再创建，全部开销进入完整运行时间。

新控制完成123节点、全部53Conv NPU，其余70节点CPU。seed20261202三份全1000 logits通过冻结双oracle门槛，maxabs约4.84e-5、L2约9.46e-6；单次诊断计时3012.554737 ms，明显不能据此声称加速。3次完整调用对应636模型设备提交，另有18资格提交；context创建/释放开销真实保留。当前继续另外两个seed，正式联合搜索仍待完成。

主agent不调用provider判定函数，独立重算了上述ResNet输出、Mixer224的5次完整调用输出及全部399节点映射，以及Qwen CPU的584份绑定数组（含最后计时输出），均通过。[独立审计JSON及Python时间图](orbit-full-workload-qualification-20261202/README.md)已保存。

### 资格补齐与正式搜索准备

ResNet224三独立seed已全部通过同一all53Conv-NPU方案；单context保证释放后Qwen接手。Qwen的新7角色几何已经对真实完整shape编译通过（4个不同ELF；gate/up采用n64×4，down采用n16×4），现在执行新完整资格。原失败配置、原source bytes和失败耗时均保留。

正式Mixer采用98维，每49个原MatMul分别选择Task和data；ResNet178维对应121个scope。按当前算法每约3次评价出现一次scope-block偏好，192次不足覆盖ResNet全部scope的首次轮转，因此其上限提高到768，最终仍以实际solve trace和实际候选变化审计，预算本身不是覆盖证明。所有完整价格重新测量，原CPU全零assignment始终先检查。

静态审查还发现context eviction调用close会重复序列化全部诊断events。现有资格时间如实包含它；正式执行器将延后诊断输出到计时外，同时保留真实drain、context重建和全部完整事件。这是测量边界修正，不声称为Orbit的数据优化收益；所有正式baseline/control/winner使用相同策略。

### Qwen完整HIGH与CPU边界诊断：保留严格负结果

新7角色HIGH方案实际执行3个prompt×36层×252Linear，并保留每个prompt全部73份输出。原source覆盖全部通过，context peak4、最终完全释放；但三个prompt分别16/14/25个KV数组存在200/249/615个逐元素违规，最早L20.keys。全部logits通过，KV L2虽低于上限，逐元素合同仍拒绝；没有正式NPU计时或可行价格。完整资格search wall约98.979 s，之前真实shape compile约26.9 s另外记录。

进一步15.731 s的CPU-only诊断，保留HF其他操作，仅以F32 GEMM+bias再单次BF16舍入替换Linear，也违反同一KV合同（17/11/21个数组、213/246/659个元素）。先把matmul结果舍入BF16再加bias反而在首层产生更多差异，因此没有据此修改正确的bias边界。该证据支持累加顺序/舍入微差逐层放大的解释，但不能声称已排除所有根因。原合同不变，下一正式域允许各角色独立CPU/native选择，所有252Linear和全部其他操作继续完整执行并检查；全252native负控制仍保留。

### 完整大模型已进入正式搜索；算法按实际问题修正

Mixer512已完成全部399节点、49MatMul NPU资格；三seed全部1000 logits通过原合同，980次实际提交、context峰值1，诊断最终完整写出1次。资格单次完整调用2223.819154 ms，不是最终多次性能比较。Mixer224正式192评价搜索已从原CPU零点启动，新的CPU中位226.411057 ms；objective是一次prep+20次完整warm调用，不能与单次ms混用。前10个候选9个数值合格、1个真实DMA编译unknown，尚无改善结果。

主agent根据ResNet执行域的未启用native参数别名问题加入activation约束（静态已实现，编译/回归进行中）；这是精确源语义规约，不是性能剪枝。为避免重编译干扰设备计时，仅暂停Mixer搜索CLI父进程，当前provider未被发signal，已自然结束/drain；新CPU构建窗口期间原192预算/源冻结保持，随后恢复原进程。独立orchestration receipt保留暂停与恢复时刻，外部等待属于实际总wall，不能冒充solver/kernel运行。

### activation回归完成，恢复原正式搜索

新增精确activation约束已通过39项ProgramSearch、61项beam、24项region、source变换集成和11项CLI回归。新CLI独立冻结为activation-v3（SHA256 `22b62ee9bb57d4f8b2d04f6df9a8adefff7a202d47b272c0cfa3e6378c447bf8`），ResNet后续使用；原Mixer192评价campaign继续使用旧f2e4，未重置/缩减预算。原父进程2701543已经SIGCONT；receipt记录总暂停674.588351秒，其中确认设备已drain后的外部等待576.456865秒，最终图保留并标注此项，不将其算作kernel或求解器耗时。

主agent独立复核Mixer512资格的全部5次capture、399源节点、每次49个native MatMul和980实际设备提交，三个seed全部1000 logits对双oracle通过，原始单次timing精确重算为2223.819154 ms。该检查未调用provider的判定函数；[独立JSON](orbit-full-workload-qualification-20261202/orbit-mixer512-native-independent-audit.json)已落盘。时间审计新增外部协调receipt支持，11项对抗测试通过；仅分离确认的idle区间，保留原始总wall。

### 搜索规模与昂贵评价的边界

用户询问是否全部交给求解器、搜索时间是否爆炸。当前大模型域使用有界CP-SAT生成Task/data有限选择的合法完整组合；候选排序交替全局choice覆盖、当前最佳附近改动、同scope联合改动。求解器的目标是提案次序，不是真实延时；真实延时必须来自完整模型。当前并未将所有CT的逐周期调度/所有data逐时刻位置一起展开为一个大MILP。

每次提案求解1秒软限时，没找到可行提案时允许最多同上限的一次纯可满足性fallback。Mixer为192评价/14400秒软总预算。预算限制最坏花费，不证明有限域全局最优；未完成的callback须drain，所以不是严格wall硬截断。实测Qwen旧首轮总wall379.934秒而solver仅0.012753秒，后续HIGH两候选的依赖校验又占45.89秒，说明目前瓶颈主要在编译、完整执行与协议验证。

已有反例必须保留：旧798维Mixer分析域的adaptive提案曾在600.084831秒wall中消耗586.653679秒solver，仅完成10个callback。当前单次1秒提案限时、可行解接受和SAT fallback正是针对该问题；不能用小域Qwen的微小solver时间推断所有规模都安全。该历史是分析域算法证据，不是实际NPU性能，详见[原记录](orbit-unified-task-data-search-20261201.md)。

Mixer最新粗粒度checkpoint为34/192：30个完整可行、4个编译unknown，CPU零点仍best，尚不能声称NPU加速。后续Qwen mixed路径正在增加“当前候选真实全shape编译预检”和固定prompt顺序的失败即停；这些只减少已无法获得价格方案的后续开销，成功价格仍须完整3prompt和post-timing gate。运行中Mixer冻结版本不修改。

activation-v3之外，独立review发现了raw table+activation联合资源上限及非法空trigger payload扫描的两个边界问题。后续v4静态补丁已写出，尚待下一独占CPU窗口构建/回归；ResNet正式启动前继续hold，不能将尚未验证的新代码标为已通过。

### 完整图profile暴露的数据/后端机会

基于已结束Mixer512资格新增[真实完整调用profile](orbit-full-workload-qualification-20261202/mixer512-profile/complete-call-profile.png)。timed调用2.223819秒中，native MatMul连同host路径占2.011411秒，CPU布局算子0.068691秒。全部5次调用的累计native计数另列：冷编译24.106429秒、context/BO创建3.398655秒、context关闭1.603458秒、submit/wait3.014385秒。冷/暖与全5次/单次分母明确分开，不能宣称这些都是同一次warm执行的分解，更不能把submit/wait当纯计算。

当前完整图native数据域只有row/column-major，不能把它表述为已覆盖所有数据重排。新增High subagent只在独立目录静态实现基于真实B-DMA访问的通用packed-layout候选，复用已有AccessPatternLayout地址证明；须保证算术对象/运算顺序不变、逐元素搬运序列一致，再做真实编译和完整图验证。当前192候选冻结实验不修改；新候选未验证前不报告支持或收益。

Qwen queued mixed实现增加按当前候选真实shape的编译预检，正式搜索允许首个完整prompt数值失败即停，资格控制仍保留三prompt诊断。可定价计划必须全部三prompt及post-timing73输出通过。另准备生成NPY证据的精确内容硬链接去重：每次reference/candidate仍重新计算、写出、hash，保留原路径/内容/数值门槛，只减少重复证据的存储，不复用计算或旧价格。以上新路径尚待实际设备执行。

Mixer最新粗粒度checkpoint75/192，64可行、11编译unknown，CPU零点仍best。安排第二个有界协调窗口：安全暂停父进程、现有provider自然drain后，完成C++资源边界v4回归及Qwen七个完整mixed资格控制，再恢复原Mixer进程。窗口不执行Qwen正式96点搜索，避免长时间占用；所有额外等待保留在receipt和实际wall。

### v4测试完成，Qwen七个完整mixed资格执行中

v4通过41项ProgramSearch、source raw联合资源边界/完整变换集成、61项beam、24项region和11项CLI回归。冻结SHA256 `b124571138a6aeb9224f233b05ef51c1e8e926e79c1bde0311ba9bcd89ac1ed3`。Qwen已显式获得设备，只执行七个预注册完整mixed资格控制（全三prompt诊断，未启动正式96点）；当前Mixer停在83个已结束provider之后，原192预算与原CLI均保留。待Qwen全部结束drain后恢复原Mixer。
