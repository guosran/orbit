# 完整 Qwen 首轮：固定 ABI 被严格 KV 检查拒绝

此处是完整真实执行的负结果，不能作NPU加速比。模型为原BF16 Qwen2.5-3B-Instruct、batch1、128-token prefill、全部36层。输出检查包括末位完整151936维词表及全部72个K/V tensor；不是Q4_0 decode，也没有将抽样层乘36。

8个完整assignment已结束：原HF CPU全零起点合格（3次完整forward median820.977702 ms）；6种outer row32/64/128 × staged/resident在三个prompt上实际执行但均被KV门槛拒绝；CPU+resident组合不适用。固定ELF内部映射未重新搜索，因此不声称这是全核内Task域从零搜索。

主agent独立审计了7个实际执行方案的3066份绑定数组，不导入provider的判定函数。CPU三prompt的logits和全部KV逐位一致；6个NPU方案都在三个prompt上分别有68/70/70个KV数组不满足预注册门槛。logits通过并不意味着prefill cache合格。

![完整prefill逐层KV误差](fixed-abi-kv-failure.png)

图展示一个代表NPU方案：左图每层取K/V的较大relative-L2；中图是每层全部65536个K/V元素中超过逐元素门槛的比例；右图是全部末位词表的relative-L2。L2门槛5%，KV逐元素门槛为0.1+0.1×abs(reference)。全部阈值在候选执行前冻结，没有因失败放宽。PNG/SVG/PDF均由Python从独立审计结果生成。

总wall379.933516 s，solver0.012753 s，model build0.000250 s，8次callback总379.919173 s；worker自身总187.310581 s。剩余约192.609 s位于进程启动/完整依赖哈希/CLI协议检查等边界，原轮没有更细receipt，不能准确全归因于哈希。六个拒绝worker未分别记录内部load/prep/reference/candidate/validation，保留null与residual。新CLI会增加协议阶段receipt，新provider也补失败路径内部阶段记录。

- [独立审计精简结果](independent-numerical-summary.json)
- [逐层误差原始数值](per-layer-errors.json)
- [首轮阶段receipt及记录缺口](phase-receipts.json)
- 原始完整运行目录：`/dev/shm/orbit-qwen-full-joint-v1`
- 独立审计与作图脚本：`experimental/full-workload-real-audit/`

后续继续共享direct-BF16高精度NPU内核与真实kernel tiling/replica/data搜索；此负结果不代表完整大任务完成。
