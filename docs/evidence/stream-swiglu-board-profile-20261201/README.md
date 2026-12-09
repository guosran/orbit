# STREAM 已优化 SwiGLU：2026-12-01 新上板 profile

本次重新在 `RyzenAI-npu4` 上执行，采集了 **3,600 次稳态计时、120 次 warmup、4 次独立 trace 调用**，共 3,724 次完整五算子 SwiGLU 调用。52 份完整输出均通过原数值门槛和 admitted output 的逐位一致性检查，并由 `analyze.py` 重新核验原始输出与两份参考。这里测试的是完整 SwiGLU 块，不是完整 Qwen 模型。

## 对照与计量边界

`G=X·Wgate; U=X·Wup; I=SiLU(G)⊙U; Y=I·Wdown`，T=256、D=4096、F=14336。

- 基线：既有 STREAM native MEDIUM 搜索完成所提供候选域后选出的映射，front `(1,8)`、down `(0,8)`。本轮复用其编译产物，未重新搜索或编译。搜索范围、精度资格与静态对照见[先前证据报告](../stream-optimized-swiglu-profile-20261201/README.md)。不声称全局最优。
- 对照：同一算术对象、core/FIFO 程序、缓冲与 down transaction，仅改变两份 front 静态权重外部布局和匹配的 16 个 shim DMA 描述。`P[c,j,k,n]=W[k,256*j+64*c+n]`；K512×N64 staging 块变为连续 64 KiB，逻辑搬运量仍为 793 MiB。
- MEDIUM 使用 BFP16 emulation 乘法、FP32 accumulation、BF16 边界。原资格验证中 cancellation-stress 的失败保留，不扩大数值适用范围。
- 两个输入 profile：small-normal 和 signed-sparse-noncancelling-routing，seed=20261130。每 profile 固定交错顺序 B/P/P/B/B/P，各 3 个独立进程；每进程 10 次 warmup、3×100 次计时。每进程 warmup 后及每 batch 后各抓取完整 Y，共 48 份；四次 trace 另有 4 份 Y。
- 主指标是每组 **3 个进程 p50 的中位数**。单次计时为 `host:sequence run.start()+wait()`，包含 full-reset 和两次设备调用/配置；输入及权重预上传，排除一次性 packing、初始 upload、最终 download、参考验证。
- trace 与性能计时分开；trace 调用时长只作诊断，不混入性能指标。所有上板调用均在 `/tmp/npu.lock` 独占租约内进行；未修改时钟、电源或温控设置。
- 稳态 campaign 开始时间保存在 `analysis.json/started_utc`，总墙钟 **104.87 s**；两组 trace 采集墙钟约 0.85 s、0.91 s，包含各自初始化与检查。这不是 STREAM 搜索时间。

## 新测性能

| 输入 | STREAM 已选映射 | 权重重排 | 时延下降 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| small-normal | 23.4913 ms | 18.4748 ms | 21.35% | 1.272× |
| signed-sparse | 23.5429 ms | 18.4766 ms | 21.52% | 1.274× |

small-normal 三个进程 p50：基线 `[23.4913,23.4863,23.5947]` ms，packed `[18.4887,18.3022,18.4748]` ms；signed-sparse：基线 `[23.4995,23.7238,23.5429]`，packed `[18.2950,18.4766,18.5002]`。原始 3,600 个计时值保存在 `steady/*/durations-ns.npy`。

![Fresh timing and lock profile](profile.png)

## 等待在哪里

官方 `aie.utils.trace.parse` 解码每 arm 两份独立 1 MiB trace；采样 front core `(0,3)`。每份得到一个 Start、29,344 对完整 kernel 标记，匹配重复 112 次的源程序 motif：256 个 matmul、cast/mul/cast/mul、两个 zero。使用首个当前 matmul 至最后当前 mul 的窗口，排除初始 zero 和末尾下一轮的两个 zero；尾部零填充和标记完整性均核验。

| 采样指标 | STREAM capture 1 / 2 | Packed capture 1 / 2 |
| --- | ---: | ---: |
| 窗口长度，百万 cycles | 29.378 / 29.272 | 19.088 / 19.088 |
| LOCK_STALL / 窗口 | 35.761% / 35.812% | 1.734% / 1.730% |
| matmul 标记内，百万 cycles | 17.965 / 17.882 | 17.851 / 17.852 |
| X/W 获取前间隙，百万 cycles | 10.676 / 10.655 | 0.515 / 0.514 |

基线约 **97.27%–97.28% 的 closed lock cycles** 落在需要获取 X/W 的 matmul 前。计算区间大致稳定，输入获取前间隙显著缩短；结合只改变外部权重组织及匹配 DMA 的干预，这支持“该候选存在可改善的输入供给等待”。

![Fresh source-aligned timelines](timeline.png)

时间线选取每份 trace 的第一个完整源程序 motif，四份全部展示，未按结果挑选。上图蓝色是 matmul 标记区间，橙色在独立 lane 上表示 LOCK_STALL；下图按源位置对完整采样窗口作互不重叠的分区。标记内时长可能包含内部 stall；源位置间隙不是纯 DDR 传输时长。单核 trace 不能给出全芯片利用率，也不能分开 DDR 服务、FIFO 依赖与反压；没有采集 down 部分或全调用 trace，不能据此伪造完整调用的分阶段时间分解。

## 对 Orbit 上层优化的支撑

这里可具体建模为 `CPU pack task → 带布局的持久权重副本 → N 次 NPU 调用 → 释放`。副本布局、生成成本、复用次数、内存占用和 DMA 实现需要一并选择。

本次六个 packed 进程的两份权重 copy-only 总成本为 **35.97–38.59 ms**；每次稳态节省约 5.02–5.07 ms。在只增加这项 packing 成本、其他初始化成本相同的模型中，六次估计均在 **第 8 次调用**后摊销。实际验证脚本含 SHA256 的 pack-and-hash 为 **128.99–141.10 ms**，若保留这段校验，不能仍宣称 8 次摊销。输入/权重 upload 本次为 22.17–25.41 ms；这些都在主计时之外，未测完整冷启动请求。

两份 packed payload 为 224 MiB；同时保留原布局时它是额外外部内存，还要计入临时副本和 BO。这个案例是人工构造并验证的布局对照，支持在上层联合考虑数据组织与生命周期；没有证明 Orbit 已自动发现该解，也没有证明 STREAM 抽象不能表示它。真实 Qwen layer-0 HIGH 的既有同类负对照仍没有显著收益，不能推广为所有精度、输入与模型的普遍加速。

## 文件与复现

- `analysis.json`：新板测的汇总、各进程计时、每份 trace 的源位置分区。
- `steady/`：12 个进程的原始计时、48 份完整 gzip 输出、门槛结果、来源绑定、命令与退出码。
- `trace/`：4 份原始 trace、4 份完整 Y、设备信息、命令、收据，以及解码后供绘图的小时间线 JSON。
- `references/`：两组原始参考输出和 manifest，支持离线重做完整数值门槛检查；不复制大权重。
- `artifacts/`：两组 traced/untraced ELF、trace routed IR、ABI、recipe 和冻结 trace runner。
- `scripts/steady_benchmark.py`、`scripts/run_steady_campaign.py`：实际使用的冻结脚本副本；`scripts/run_traces.py` 为本轮采集控制器。源脚本/ELF 哈希保留在协议与 `artifact-bindings.json` 中。
- `analyze.py`：重新检查 52 份完整输出（finite、逐元素 `abs<=.05+.05*abs(ref)`、relative L2<=.03，对 canonical FP32 与 staged BF16 两个参考均要求通过）、计时和 raw SHA；官方解码并按源分区。仅分析，无设备调用。
- `plot.py`：NumPy + matplotlib 绘图；`profile.png/pdf`、`timeline.png/pdf`。
- `SHA256SUMS`：本目录的归档校验值。

```bash
/home/shiran/project/aie-toy/.venv/bin/python analyze.py
/tmp/orbit-stream-bottlenecks-v2/venv/bin/python plot.py
sha256sum -c SHA256SUMS
```

`analyze.py` 需要含 `aie.utils.trace` 的原环境，`plot.py` 只依赖 NumPy 与 matplotlib。采集脚本保留原机器输入与资格检查路径；再次上板须使用新的输出目录并保留这些依赖，不能覆盖本次目录。
