# 完整 Qwen 联合优化上板对照（已完成，2026-12-02）

完整36层Qwen2.5-3B-Instruct BF16、batch1、128-token prefill实板对照已完成。FFN连续执行降低本轮原NPU方案延迟8.05%；再加256MiB权重BO复用，共降低9.36%，但仍比CPU慢38.87%。计入首次准备成本、按8次调用摊销时，连续执行而不常驻权重的候选更优。不能把减少搬运字节直接等同于端到端收益。

## 固定方案与结果

保留此前实测选定的七角色Task tiling/replica及column-major物理布局，组合36个FFN内部共享设备BO并合为一次host提交、256MiB预算内静态保留部分权重BO两个决策。本次是固定已选映射的组合消融，未进行新的全域映射搜索；solver调用和新编译均为0。

| 完整模型方案 | warm中位 ms | 首次准备/常驻初始化 ms | 按8次摊销 ms |
|---|---:|---:|---:|
| 原CPU | 858.829 | 0 | 858.829 |
| 原NPU逐Linear | 1315.902 | 2.641 | 1316.232 |
| 逐Linear＋权重复用 | 1319.362 | 295.326 | 1356.277 |
| FFN连续执行 | 1209.924 | 1.272 | 1210.083 |
| FFN连续执行＋权重复用 | 1192.695 | 183.306 | 1215.608 |

每组独立进程，四个相同真实输入、fresh CPU参考、warmup1、timed7，最后一次计时输出再次检查。完整timer包括原CPU attention/norm/RoPE/残差/lm_head、张量转换、设备搬运/配置/等待及输出copy，排除模型加载、编译、资格检查和磁盘保存。额外冷成本只计实际host权重准备和常驻BO首次分配/上传，未声称包含全部进程启动成本。

权重复用单独未改善延迟；加入连续FFN后的边际warm改善1.42%，尚无跨session稳定性证据。按本轮中位和冷成本，额外常驻成本约需11次重复调用才能摊平，这只是固定测量值下的代数估计。reuse8应选择chain-stream；仅比较warm则chain-resident最低。CPU仍是本次五组中最快的完整模型方案。

![完整模型Python profile](orbit-qwen-joint-chain-profile-20261202/qwen-joint-chain-profile.png)

左图保留全部七个样本与中位；中图取实际中位那一次调用的互斥阶段；右图纳入首次准备/常驻初始化按8次摊销。单session、非交错顺序并有两次RAM准入重试；不把约1%的差异宣称为稳定加速。

## 为什么有改善，以及为什么仍慢

| 实际中位调用阶段 ms | 原NPU逐Linear | FFN连续 | FFN连续＋权重复用 |
|---|---:|---:|---:|
| 权重copy/sync | 300.956 | 289.477 | 276.689 |
| 输入/最终输出copy/sync | 70.872 | 18.677 | 18.164 |
| 设备提交/等待 | 766.207 | 762.652 | 755.785 |
| 其余完整模型CPU工作 | 177.866 | 139.119 | 142.057 |

连续FFN把gate/up→SiLU/乘法→down中间数据留在共享设备可访问BO内，避免回到主机再上传；SiLU/乘法也在设备上执行。每forward host提交252→180（144次attention Linear＋36次FFN），仍包含252个逻辑矩阵乘和36次设备激活。一次FFN host提交内部仍有四配置；并非片上融合kernel，也不代表全模型驻留AIE SRAM。

实际计数确认：输入/输出payload从743,178,240B降为217,055,232B，少526,123,008B；权重复用使B上传从252次/5,549,064,192B降为234次/5,280,628,736B。它们是软件copy/sync payload计数，不是芯片DRAM硬件流量计数。

联合方案的设备提交/等待仍约756ms、权重copy/sync约277ms，两者已超过CPU完整调用859ms。设备等待包括实际配置和执行等成本，当前profile不能把它全部归因于纯矩阵算术。下一步有实测支撑的重点是降低设备配置/执行与大规模权重流式访问成本，并将BO保留的冷成本、内存容量和重复次数纳入选择目标。继续去掉host中转有价值，但不能据此保证反超CPU。

## 权重与容量合同

两组resident严格使用相同18份权重：层0 gate/up/down、层1 gate/up五份FFN权重各43MiB，共215MiB；另13份attention权重共41MiB，按固定名称顺序和完整权重大小选择。总额外BO峰值恰为256MiB，计入准入和首次分配成本。warm调用无重新初始化，18个命中均有实际计数。

模型原checkpoint、host权重存储和已冻结ELF不改变，不额外复制全部host权重。准入要求checkpoint＋staging BO＋pin预算＋2GiB reserve。设备owner与常驻BO均已在释放独占lease前drain。

## 数值与独立审计

沿用用户已授权的kv-atol-1-v1：KV atol1、rtol0.1、每数组相对L2≤5%，logits最大绝对误差≤1、相对L2≤5%，以及双向top5门槛。未为本轮再放宽。五臂共25个完整门槛均通过；独立读取原始数组，重算1,825份数组对照、62,780,800个候选元素（3,650次数组读取）。观察到最大logit相对L2约2.04%、最大单份KV相对L2约3.09%；通过容差不表示所有输出逐位相等。

独立审计同时核对35次完整计时、全部36层252角色事件、实际提交次数、常驻集合一致性、容量峰值、上传计数、冷成本及源码前后检查。[完整审计JSON](orbit-qwen-joint-chain-profile-20261202/summary.json)、[SVG](orbit-qwen-joint-chain-profile-20261202/qwen-joint-chain-profile.svg)、[PDF](orbit-qwen-joint-chain-profile-20261202/qwen-joint-chain-profile.pdf)。

## 完整耗时与保留的失败

首轮五组campaign wall288.348秒。native-resident初次加载前available8,088,305,664B低于required8,750,965,200B；chain-stream初次available8,293,158,912B低于required8,482,005,456B，均被原guard拒绝，未加载模型/打开设备、没有价格。随后内存恢复，以同一冻结request独立重试两组均通过；未降低guard，未终止其他用户进程。原失败保留，最终manifest明确采用每组首个成功attempt，而不是挑选更快样本。

首轮campaign加两个重试worker wall合计394.164秒（不含协调间隔及独立审计），独立审计另13.37秒。七个worker记录的阶段合计：

| 阶段 | 秒 |
|---|---:|
| 前置源码/绑定文件检查 | 101.868 |
| 内存准入与模型加载 | 14.643 |
| fresh CPU参考 | 22.460 |
| adapter安装与kernel资格检查 | 80.866 |
| 四输入完整候选执行/捕获 | 33.219 |
| warmup | 5.901 |
| 七次完整计时 | 41.421 |
| 计时后输出门槛 | 0.206 |
| 后置源码/绑定文件检查 | 80.494 |

阶段表不穷尽解释器import、协调及部分门槛计算，不能与warm推理时间混为一谈。[所有attempt、失败、完整stage及原始计数](orbit-qwen-joint-chain-attempts-20261202.json)。

## 复现与来源

冻结source identity：`d69659fcdc16ccea851998b00ab1f87bea37bbff45e6e21391cf26b0dcff4fbd`，3954份绑定文件、8,348,090,398B；包含原checkpoint、原矩阵cache、composed FFN、显式conv_even激活、driver/adapter/审计实现。全部执行源码在测量期间不变。

[源码与复现说明](../../experimental/qwen-joint-chain/README.md)。原始request、成功和失败receipt、完整数组与最终比较manifest保留在`artifacts/qwen-joint-chain-v1/`，未将大模型/设备binary/原始数组加入Git。独立审计和所有计时摘要、图与代码纳入Git；不是脱离当前checkpoint和工具链即可运行的便携artifact。
