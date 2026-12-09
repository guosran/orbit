# 完整 Qwen 的权重 BO 复用控制

本次在原始 Qwen2.5-3B、batch1、完整128-token prefill中，使用已选定的完整七role Task/layout计划，仅改变权重buffer是否复用。全部36层252个Transformer Linear真实调用NPU；原attention、RMSNorm、RoPE、残差、激活、lm_head和传输等待仍计入完整调用。它是独立固定策略对照，不是ProgramSearch自动选择常驻预算的搜索结果。

## 实际对照结果

两臂各独立启动进程，重新生成四个完整CPU参考，检查四输入和最后一次计时的全部logits/KV，warmup1、calls7。kernel、ELF、Task切分、replica和权重layout一致。数值政策为用户授权的`kv-atol-1-v1`；原严格政策的失败不改写。

| 实际量 | 每次上传权重 | 复用权重 BO |
|---|---:|---:|
| 完整调用中位数 | 1317.121ms | 1249.909ms |
| 准备和首次常驻开销按reuse8摊销后的成本 | 1318.264ms | 1256.922ms |
| 每次完整调用B上传 | 5,549,064,192B | 5,346,689,024B |
| 每次命中 / streaming权重数 | 0 / 252 | 18 / 234 |
| 额外BO预算 / 实际峰值 | 0 / 0 | 256MiB / 193MiB |
| 首次BO初始化 | 0 | 47.245ms |

warm中位数下降约5.10%，摊销成本下降4.65%。每次实际减少193MiB上传（约3.65%），这是由调用计数和字节账本确认的数据移动变化。它复用XRT设备可访问的外部buffer，省掉host到BO的重复拷贝/sync；NPU从BO读取权重仍然发生。本次没有硬件DRAM流量计数，不能将上传字节减少等同于所有DRAM访问减少，也不是AIE片上SRAM全权重驻留。

**时间归因仍有限制。** 这是一次先streaming后resident的串行对照，不能称为跨session稳定收益。嵌套计数中，B上传中位数292.574→283.587ms，device submit/wait也从751.218→716.023ms；因此不能把完整调用的67.212ms差值全部归因于省掉上传，也不能把不同phase的中位数相加。首次分配30.840ms、首次上传16.322ms均嵌套于47.245ms初始化，摊销时没有重复加账。该结果没有超过原CPU的实测证据。

[Python完整图](orbit-full-workload-qualification-20261202/qwen-full-residency-64MiB-profile/complete-residency-profile.png)同时显示7个样本、摊销成本、上传字节、命中、BO预算与嵌套计数；另保留SVG/PDF与[结构化profile](orbit-full-workload-qualification-20261202/qwen-full-residency-64MiB-profile/summary.json)。

## 完整数值和执行证据

根代理使用独立后处理重新计算两臂共1460数组、25,112,320个候选元素的数值门槛，全部通过；另读取并比较两臂4组CPU参考和5组候选捕获的657份NPY原始字节，全部逐位一致。独立审计不依赖执行程序的`passed`布尔值，不推导设备行为或稳定加速。[独立数组审计](orbit-full-workload-qualification-20261202/qwen-full-residency-64MiB-independent-audit.json)，脚本为`experimental/full-workload-real-audit/qwen_residency.py`。

每个timed forward的实际计数为252次原生BF16 Linear；每臂模型共3024次（4输入+warmup1+timed7），资格72次另列。resident首次18次miss，随后每次18hits，无timed初始化；每臂4个owner最终均activeNone、contexts0、额外BOowner0，租约重新取得后释放。两臂前后各验证3830份绑定文件，未使用输出或价格缓存。

合格控制source为`e4aef726d1a1a8e3d8d0267271b3a13d29cc18df43f12cea06de2379de525c4f`，原始根`/dev/shm/orbit-qwen-full-residency-control-64MiB-v1`。request、两臂complete、parentcomplete和预算决定已[复制到项目](orbit-qwen-full-residency-control-20261202/copied-evidence.json)；完整原始数组仍在原始根，且已与三臂七调用复测一起压缩归档到项目本地；3285份NPY和168份JSON全部按原expected SHA与解码后SHA复核。[恢复与验证说明](../../artifacts/qwen-complete-controls-20261202/RESTORE.md)、[归档校验记录](orbit-qwen-complete-controls-archive-20261202.json)。大归档未纳入Git，需随项目存储保留；它保存输出证据，不包含外部模型权重或工具链。

## 1GiB 尝试保留为 unknown

最初按fresh快照选择每owner256MiB、总1GiB：准备时MemAvailable10,510,180,352B，大于原guard含预算需求9,556,271,568B。但streaming臂通过后，resident臂实际加载前MemAvailable降至9,135,878,144B，被原guard拒绝，未执行resident NPU调用，整个pair为unknown。没有放宽guard，也没有将前一臂价格拼接到新pair。

按预先约定的保守预算，另建source/root重新运行总256MiB的完整双臂；fresh快照10,497,736,704B高于需求8,750,965,200B。原1GiB失败和其真实streaming结果均保留在上述项目证据目录，不能把它表述为“1GiB控制通过”。

## 对 Orbit 的含义

此例证明，同一计算映射和layout下，给数据增加明确的外部存储位置、驻留区间、预算和复用次数，可以实际省掉跨完整forward的上传；这类决策不应混入kernel算术或把冷准备隐藏到timer外。当前实现以固定source-name顺序在每个实际共享owner的预算内pin，未优化pin选择，也未把预算作为这两轮ProgramSearch的决策维度。图表示/搜索的后续设计可使用实测上传成本和生命周期容量约束，但不能把本次手动冻结策略的收益冒充为自动搜索发现。
