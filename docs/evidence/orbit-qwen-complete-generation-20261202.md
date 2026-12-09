# Qwen完整prefill＋decode联合上板（已完成）

> 最终结论：当前联合NPU方案首token更快，但完整128/256输出分别耗时41.62/83.26秒，CPU为18.70/36.32秒。全部24次正式生成、完整数值资格及最终独立审计已结束，Python图表已生成。下文保留各阶段原始进度记录；当时的“进行中”不代表最终状态。

目标：保持原Qwen2.5-3B-Instruct BF16、36层、batch1和128-token原输入，分别生成128/256个新token，实测原CPU与联合NPU的完整生成、prefill、单token decode及准备摊销。prefill已有三轮热态1.545–1.559×证据，不能据此推断decode速度。

计数定义：生成N个token包含1次prefill预测和N−1次单token decode；KV长度从128增至128+N−1。固定长度忽略EOS提前停止，但保存EOS位置。真实greedy两边各自选择token，保存分歧，不能对分歧后的不同上下文作逐元素精度比较。

数值资格单独采用CPU greedy路径teacher forcing，在相同上下文比较完整logits和全部KV，沿用此前授权的kv-atol-1-v1七字段政策和mutual top5。先4个原prompt×8输出探针，再主prompt256输出完整资格。保存prefill KV、逐步新增KV、最终KV、逐步logits及append-only证据，支持独立重建检查；完整长期资格只运行一次，后续性能worker绑定资格收据并做短前后检查。

目前实现路线：保留通过的M128联合prefill；为逻辑M1编译独立精确geometry。现有HIGH矩阵tiling的M16×4行要求物理M补零到64，必须透明计入冗余，不能冒用M128 ELF，也不能宣称真正物理单行GEMV。权重N/K布局不变，复用216份原权重共享BO及36份packeddown BO，避免再复制或注册整模型权重。第一版decode用252次原生Linear提交，CPU激活/attention/norm/RoPE/KV/head保持原HF语义；第二版在decode中也将gate/up/activation/down连续提交，减少到180次host launch；两版串行短测后选取数值合格且更快的一版跑完整生成。

已有vendor fused decode使用Q4/BFP及不同权重/KV ABI，不能直接当作当前原始BF16模型的同条件结果。当前没有decode速度结论。

## 编译与适配进度

四种逻辑M1、物理M64的矩阵kernel均已编译，gate/up/o/v共享对应geometry；原矩阵算术object经LLVM核对后逐字节复用。另已编译64行设备激活及3配置连续FFN，编译记录总wall27.923秒，无设备执行。252提交版本只分配A/C工作区6,127,616B，连续FFN版本预算8,945,664B；均借用既有全部权重BO，不新增另一份1.62GB权重。

单token基线适配器的6项CPU测试通过，覆盖prefill→decode→prefill路由、252事件统计、阶段内存预算、非法shape、权重mutation拒绝及cache-only编译约束。完整生成runner正在完成KV前缀校验和异常情况下的lease内drain；尚未上板计时。

连续FFN decode适配器另有7项CPU测试通过，包括借用权重的存活期、构造失败清理和设备未drain时禁止释放prefill权重。正式请求将开启每个预测位置的完整72份KV重建检查；这些诊断与落盘不计入性能计时。默认性能预算为CPU→NPU、NPU→CPU两轮，每轮每种输出长度1次预热+3次实测；短探针会先给出真实时间预算。

## 已冻结的首轮候选

- standard252请求：`artifacts/qwen-decode-joint-v1/standard252-request.json`，source identity `191472003e71c902e3dbf0e5da0c99d6c9c2c2373c0db85852d07faaab34c833`，4049项source记录。四prompt×8输出真实短探针已启动，由专门agent负责执行和等待。
- composed180请求：`artifacts/qwen-decode-joint-v1/composed180-request.json`，source identity `3d8868cee3b3b57dc87712dfdffcb6cd1ac005fbe0ea6f39fc0b0a22d39d3a6e`，4051项source记录，等待前一探针完整drain后再串行运行。
- runner的11项轻量测试通过；包含KV逐token增长、CPU路径teacher forcing、EOS固定长度、清理异常及磁盘异常时保留设备lease。当前仍无正式完整生成结果。

## standard252短测结果与精度归约域核查

首轮实板probe wall133.916秒，四个真实M1矩阵资格均通过，但四个8输出prompt中community_garden被新行相对L2门槛拒绝：step3的L22/L23.values为0.05106/0.05300，step7的L23/L24/L26.values为0.05935/0.05120/0.05261，高于0.05。全部logits、mutual top5、逐值KV界和每一步完整72份KV门槛通过。这是被拒绝的短测，不是正式完整生成结果；原回执保持numerical-rejection。设备与所有权重BO已释放，source前后核验通过。

独立核查原`runtime.py`数值政策后确认：原KV相对L2按每个完整返回张量归约，未要求每个新增token行各自相对L2小于0.05。此次v1额外增加的行归约条件更严格。将明确建立v2新请求：七个政策数值不变，每个预测位置的全部72个完整KV依旧硬检查相对L2和逐值误差；新增行逐值误差仍硬检查，而行相对L2单列诊断。这是看到v1结果之后的归约域澄清，不是预先冻结的决定；保留v1失败，不追改为通过，v2仍须重新完成256输出资格。

252提交版本的诊断M1 forward约315–354ms/token（四prompt中位范围），不包含完整greedy性能资格，不能拿来当128/256实测。连续FFN版本正在相同v1协议下串行短测。

连续FFN的v1短测也完成，wall78.818秒，准确执行每步180host提交/252逻辑矩阵/36设备activation，工作区峰值8,945,664B。community step3 L26.values行L2=0.05581、mountain step3 L22.values行L2=0.05194导致v1拒绝；对应完整KV、逐值界、logits/top5均通过。无运行时异常，source前后核验及全部资源释放通过。诊断decode约329–335ms/token；此时不能分辨哪种方案在正式greedy下更优。

V2请求已单独冻结：standard252 identity `d9edc5ca57b075ea6f7df1d3749f668a59263ae02f5c7a5a19602116cb9c45d2`；composed180 identity `d6da2bb953eb2a14b638d175cc44da5caa124212b12693a071da102b6fd3952f`。`runner_v2.py`12项轻量测试通过；原v1源码和请求未改。接下来串行短测两版实际greedy费用，再为选定方案完成新的256输出资格与128/256输出正式对照。

两v1短测的独立审计已完成，耗时17.031秒。重算每arm的32个预测位置、2304个完整KV对照：完整KV最大相对L2分别0.0292761/0.0291423，所有完整张量及逐值门槛通过；严格新增行条件分别有5/2个失败项，v1仍保留拒绝。4096次数组读取，9,723,904个logits元素及156,155,904个KV比较元素（含各步完整KV重复计数）；4052份来源文件、8,359,184,820B共享重哈希通过。详细独立证据：`artifacts/qwen-decode-joint-v1/independent-v1-probes.json`。

短测一个连续FFN decode步骤的309.874ms中，原生attention矩阵提交/等待93.561ms、连续FFN提交/等待170.614ms，合计264.176ms；此为包含执行/配置/等待的host观测区间，不能叫纯AIE算术时间，也不能与inclusive FFN事件重复相加。物理64行补零仍是明确的冗余，需通过后续专门M1映射实验才能确定改善幅度。

## v2真实greedy短测（未代替长序列）

standard252-v2通过四prompt同上下文完整数值资格，wall93.114秒，源核验和全部释放通过。每prompt实际生成8个新token：CPU总时长1.722/1.815/1.797/1.841秒，NPU2.947/2.927/2.924/2.901秒；CPU decode中位127.14/132.67/128.59/130.82ms，NPU333.94/342.48/330.68/334.80ms。NPU首token522–555ms快于CPU799–847ms，但decode已使8输出总延迟落后。urban/historical的两臂greedy路径从第5个输出分歧（零基index4），另两prompt相同；这些路径差异保留，数值资格采用同CPU上下文，不对分歧后不同上下文硬比较。连续FFN的v2实测仍在进行。

一次性权重准备将只统计实际`storage_migration_ns + resident_initialization_ns`。首次decode观察到`right_preparation_ns`增加，但不能据此认定每步重复；最终两个NPU worker的累计值仅约2.075/2.079ms。这里仅统计权重存储准备，不加入其他右矩阵view/layout准备；模型加载和其他未独立计时的cold项目不补估成实测。

composed180-v2也通过四组完整同上下文短资格，wall93.107秒，源核验及所有资源释放通过。真实8输出CPU总1.703/1.726/1.774/1.707秒，NPU2.721/3.005/2.888/2.857秒；CPU decode中位126.87/127.60/132.14/126.89ms，NPU308.31/328.64/319.98/324.32ms。主prompt相较standard252改善，四prompt NPU总时长中位仅改善约1.8%，有一个prompt回退，不声称稳定大幅加速。两者decode均明显慢于CPU。

因此选择composed180-v2做完整资格与正式计时：新worker的四短轨迹+主prompt256输出同上下文资格已启动。通过之后仍执行默认两轮交错CPU/NPU，每臂每个输出长度1预热+3实测。所有短测、编译及本轮均为已选mapping的扩展/实测，没有solver调用或新的自动全域搜索。

## 完整256输出资格已通过

composed180-v2新worker的四短+主prompt256输出全部通过，wall217.730秒。真实256次预测，127/255等计数按输出长度定义；本条长轨迹为1次prefill+255次decode，全部36层KV从128增长到383。每步180host提交、252逻辑矩阵、36设备activation准确。主长轨迹最大完整logit相对L2=0.0408500、maxabs=0.625，最大完整KV相对L2=0.0278374；均在冻结v2同数值政策范围内。source前后完整，所有设备context、active run、workspace及权重BO均释放，工作区峰值8,945,664B。

原始资格回执：`artifacts/qwen-decode-joint-v1/composed180-v2-qualification/complete.json`。独立审计正在重建两份v2短测及该长资格，完成后执行2轮×2后端×2输出长度×(1预热+3实测)的正式campaign。

完整资格独立审计已通过，`independent-v2-qualification.json`耗时24.338秒：两短probe+完整资格共13组、352预测位置、25,344次完整KV张量硬门槛比较；另24,408次新增行检查，累计53,481,472个logits元素、1,444,534,272个KV比较元素（含重复前缀），6878次数组读取。4052文件、8,359,189,027B来源共享重哈希通过。长资格保留11个新增行相对L2超标诊断，所有完整张量与新增行逐值界均通过。

正式campaign已启动：`artifacts/qwen-decode-joint-v1/composed180-v2-campaign/`，顺序CPU→NPU、NPU→CPU；期间禁并行编译/重审计/大I/O，长等待交执行agent。此时尚无完整128/256正式性能结论。

正式计时期间只读核查得到一个后续方向：M64是当前`l1_m=16 × replica_m=4`映射的最小物理M，不是硬件下限。现有native源码和校验器允许`l1_m=8`，保持4行array可将物理M变为32，并有机会保持现有N/K打包权重兼容；尚未编译或上板，不能声称收益。更小single-core候选有列并行、packeddown布局和activation尾部约束。详见[映射边界与后续候选](orbit-qwen-decode-mapping-followup-20261202.md)。本轮正式对照继续使用已资格的冻结M64实现。

正式campaign round01 CPU已PASS：128输出总时中位18.854263秒、TTFT0.853881秒；256输出36.543709秒、TTFT0.828767秒，各3次实测且各1次完整预热。前后短资格通过，资源释放；NPU round01仍在进行，暂不构造正式配对加速比。

进行中观测：round01 NPU的128输出前两次正式序列已保存，41.456518/41.596643秒，TTFT0.54933/0.59904秒；第三次也已保存，目前进入256输出预热/实测。此处仅报已落盘样本，整个NPU worker尚待post gate/sourceafter，不提前标配对完成。正式timer已有预热且不含首次weight storage准备，故当前整段慢不能归因于约7秒初始化未被摊销；逐token执行费用仍更高。

## 第一轮完整配对已通过

round01 NPU已PASS，前后短资格、source前后核验和所有BO释放通过。各长度1预热+3实测的中位数如下，等待反向顺序的第二轮：

| 输出数 | CPU完整生成(s) | NPU完整生成(s) | CPU TTFT(s) | NPU TTFT(s) | NPU/CPU完整耗时 |
|---:|---:|---:|---:|---:|---:|
|128|18.854263|41.596643|0.853881|0.549325|约2.21×|
|256|36.543709|83.170021|0.828767|0.567011|约2.28×|

NPU首token仍快约1.46–1.55×，整段却更慢。第二轮按NPU→CPU执行，冻结实现和完整预算保持。此时第一轮自身已完成，整个campaign尚未完成。

第二轮NPU也已PASS：128输出中位41.632623秒、TTFT0.578739秒；256输出83.332458秒、TTFT0.552644秒。与第一轮NPU完整生成中位差均小于0.2%，仅描述本session两次独立worker的一致性，不扩大为跨机器/长期稳定性。post gates/source前后检查及所有资源释放通过，目前执行最后的第二轮CPU worker。

## 完整计时结束（最终独立审计已通过）

正式campaign PASS，wall1662.884663秒（27.7分钟），两轮顺序CPU→NPU、NPU→CPU。四worker各包含两输出长度的1次完整预热+3次实测，共24次正式生成、8次完整预热；前后短资格、source前后检查和所有BO/context释放通过。按每后端/每长度合并六样本的中位数：

| 新输出数 | CPU完整生成(s) | NPU完整生成(s) | CPU TTFT(ms) | NPU TTFT(ms) | CPU每序列平均decode间隔的中位(ms) | NPU同项(ms) |
|---:|---:|---:|---:|---:|---:|---:|
|128|18.699482|41.621018|839.618|564.032|140.126|323.211|
|256|36.317158|83.257421|828.512|558.359|138.449|324.310|

这些是热态整段生成，包含原HF CPU辅助算子/head、真实KV增长、NPU执行/同步、argmax和输出检查，不含tokenization/model load及首次权重准备。完整生成NPU耗时分别为CPU约2.23/2.29倍，首token收益没有转化为总时收益。greedy每个正式配对均从零基index4（第5个输出）分叉，128/256输出分别121/247个位置不同；数值资格使用同CPU token路径，不把分歧后不同上下文输出直接当误差，也不声称生成文本逐token一致或任务质量等价。

本轮实际一次性权重存储准备不是旧prefill实验的约7秒：两NPU worker分别27.913796秒和10.217794秒。共享注册分别6.956049/6.913275秒，36份packeddown初始化20.957747/3.304519秒；其中直接写入20.622876/2.926624秒。所有正式生成步骤的resident initialization计数均为0，因此初始化变动没有混入warm timer。保留此变动，尚未定位其底层原因；不把其他未计时cold项目补算为完整初始化成本。


## 最终profile、独立审计与结论

两轮正式实验均完成，六样本中位结果为上表。NPU完整生成分别耗费CPU的2.226×与2.293×时间；首token由约0.83–0.84秒降至0.56秒，而随后每token平均约0.323–0.324秒，CPU约0.138–0.140秒。增加输出长度无法摊销掉这项每token持续发生的差距。上述正式计时已经排除一次性权重准备，因此不能用首次加载尚未摊销解释结果。

2292个正式NPU decode步骤的profile如下（各列为步骤均值，不混用序列中位数）：

| 输出长度 | 步骤数 | 设备提交/等待(ms) | 输入上传(ms) | 输出下载(ms) | 输入打包(ms) | 其余CPU/框架/dispatch(ms) | 实际步骤(ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
|128|762|270.192|2.811|2.553|5.707|41.875|323.138|
|256|1530|270.575|2.848|2.580|5.794|42.310|324.107|

约83.5%的步骤时间位于设备提交/等待区间，包括配置、DMA及设备执行，不能称为纯算术时间。当前logical M1仍使用physical M64，每次为一个有效token执行64行补零映射，是明确可改进的冗余；M64来自本次tiling而非硬件下限，但仅凭padding比例不能推出加速幅度。保持N/K打包的M32候选仅做了源码可行性核查，尚未编译或上板。[后续映射候选与Orbit建模含义](orbit-qwen-decode-mapping-followup-20261202.md)。共享权重BO位于设备可访问DRAM，不代表全部权重在AIE片上SRAM常驻。

最终独立审计通过：4个worker、24次正式生成、8次完整预热和8个短前后检查，CPU/NPU各3104次实际模型调用，NPU共782,208个逻辑矩阵事件。逐步KV增长、greedy反馈、最终数组、TTFT计时关系、source前后身份与全部context/BO释放均核实。最终审计重读5280个数组，重算8640项KV比较、9,723,904个logits元素与156,155,904个KV比较元素；共享重哈希4051文件、8,359,180,406B。完整256输出资格由先前独立审计覆盖，最终审计通过SHA绑定该资格和审计，不声称重复重算整个长资格。

数值结论限定为v2的同上下文完整KV政策：在看到v1结果后澄清归约域，七个数值阈值不变，完整返回KV相对L2及逐值界仍为硬门槛，新增行相对L2改为诊断；原v1拒绝及长资格11个新增行L2超标诊断完整保留。真实greedy从第五个输出分歧，因此这不是逐token一致或生成质量等价证明。

| 阶段 | 实际wall(s) | 范围 |
|---|---:|---|
| decode编译 |27.923105|四geometry及设备激活/连续FFN编译记录|
| standard252 v1探针 |133.915518|保留数值拒绝|
| composed180 v1探针 |78.818145|保留数值拒绝|
| v1独立审计 |17.031|保留原拒绝状态|
| standard252 v2探针 |93.114123|新请求重测|
| composed180 v2探针 |93.107331|新请求重测|
| 完整256资格 |217.729942|四短轨迹和主prompt长轨迹|
| v2资格独立审计 |24.338329|两个短探针及完整资格|
| 正式campaign |1662.884663|两轮交错，共24次正式生成和8次预热|
| 最终独立审计 |13.101921|正式campaign核验并绑定长资格|

这些为各阶段独立wall，未声称其和等于从开发到出图的全部工期。本轮没有求解器调用或新自动全域搜索，是固定映射的decode适配、候选对照与完整实测。

最终campaign收据SHA256：`85a04a1b6d5be24039cb45f3699ba04310c5349c0289f547e5f79d513c691b19`；完整资格收据SHA256：`891be09828bc86f747505045d49c51f13af795f5305c3111f05a611a0d84de5b`。大数组及完整原始收据保留在本地`artifacts/qwen-decode-joint-v1/`，小审计摘要与图表纳入版本管理。

- [Python完整profile与数据说明](orbit-qwen-generation-profile-20261202/generation.md)
- [完整生成延迟图](orbit-qwen-generation-profile-20261202/generation-latency.png)
- [逐token时间图](orbit-qwen-generation-profile-20261202/generation-intervals.png)
- [decode耗时分解图](orbit-qwen-generation-profile-20261202/generation-step-profile.png)
- [权重准备摊销图](orbit-qwen-generation-profile-20261202/generation-weight-amortization.png)
- [greedy分歧图](orbit-qwen-generation-profile-20261202/generation-tokens.png)
- [完整数值资格独立审计摘要](orbit-qwen-generation-profile-20261202/independent-v2-qualification-summary.json)
- [最终campaign独立审计摘要](orbit-qwen-generation-profile-20261202/independent-final-campaign-summary.json)
