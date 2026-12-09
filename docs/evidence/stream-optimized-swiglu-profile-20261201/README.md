# STREAM 优化后 SwiGLU 的 profile 与上层优化机会

2026-12-01 本轮重新解码四份既有硬件 trace，并从十二个进程的原始数组重算全部 3,600 次计时。**没有新上板采样，也没有自动运行 Orbit 搜索。** 这是一个五算子的小图，但 tensor 尺寸较大：T=256、D=4096、F=14336，不能称为小尺寸性能结果。

## 基线与唯一改动

完整计算为 `G=X·Wgate; U=X·Wup; I=SiLU(G)⊙U; Y=I·Wdown`。基线为既有 STREAM 默认 MEDIUM 精度的原生搜索结果：front(1,8)、down(0,8)，所提供的候选域均完成搜索；既有记录搜索耗时 280.50 秒。它不是第一份可行映射，也不代表全空间最优。执行使用已记录的兼容修复与 full-reset 组合入口，包含两个设备配置。

实验改动是两份静态 front 权重的外部存储布局，以及匹配该布局的 16 个 shim DMA 描述。每份 W[4096,14336] 变为：

```
P[c,j,k,n] = W[k,256*j+64*c+n]
c < 4, j < 56, k < 4096, n < 64
```

原来 K512×N64 的读取包含 128 B 行片段、28,672 B 行跨度；排列后这个阶段可成为连续的 64 KiB 数据。**八份算术 object、core/FIFO 程序、分配缓冲和 down 部分保持一致；逻辑传输量不变。** 整个块原先已由 STREAM 从 seed 的 1353 MiB 逻辑 DMA 降至 793 MiB；本次布局对照的两臂都维持 793 MiB。地址计数不是 DDR 硬件计数器。

布局改动是既有人工构造的 AIE boundary-lowering 对照，不是 STREAM 自动选出或 Orbit 自动发现。基线已有 runtime layout 与片上转换机制；这个结果仅表明该次自动候选没有选择此种外部静态权重排列。

## 从原始证据重算的结果

| 输入分布 | STREAM 基线 | 增加权重重排 | 稳态延迟下降 |
| --- | ---: | ---: | ---: |
| small-normal | 23.6184 ms | 18.4750 ms | 21.78% |
| signed-sparse-noncancelling-routing | 23.5081 ms | 18.4855 ms | 21.37% |

每项是三个新进程各自 p50 的中位数；每进程 10 次 warmup、300 次计时。固定 baseline/packed/packed/baseline/baseline/packed 顺序，两个输入分布共 12 进程、3,600 次计时。边界包含相同 full-reset 入口及两个配置的完整 FFN submit/wait；不包含输入上传、输出下载、静态 packing 或审计 hashing。

本轮从原始 trace 经安装的官方 parser 重新解码，检查每个 capture 只有一个 Start、末尾 trace word 为零、29,344 对 kernel marker，并按源码的周期序列限定窗口：从本轮第一个 matmul marker 到最后一个有效 multiply marker，排除开头未捕获的 zeroing 和下一轮两个 zero marker。

| 采样 core (0,3) | capture 0 的 LOCK_STALL/窗口 | capture 1 |
| --- | ---: | ---: |
| STREAM 基线 | 36.88% | 36.66% |
| 权重重排 | 6.36% | 1.73% |

基线中约 97.4% 的窗口内 closed lock cycles 位于需获取 X 和 W 的 matmul 之前。结合相同计算、相同字节数、仅改布局的实际加速，证据支持这一具体映射存在可改善的输入供给等待。**LOCK_STALL 单独无法区分 DDR 服务、FIFO 依赖或反压；这不是 DDR 带宽测量、全调用时间拆分或全 NPU 利用率。** 两份 packed capture 的差异亦保留，不选择其中更好的一份。

![既有设备记录的本轮复核](profile.png)

## 从 profile 到 Orbit 的上层任务图

一个可表达的候选是：创建一次 `pack(W)` CPU 任务，产生有明确布局的持久副本 `Wpacked`；后续 N 次调用绑定匹配它的 DMA 实现，最后一个消费者完成后才释放该副本。CPU packing、数据副本、布局契约、后续使用者和生命周期共同进入图，而不是只记录单个 matmul 的计算时间。

既有六次 packing-copy 耗时为 35.86–117.07 ms。按各自输入分布的稳态单次节省量，条件模型为：

```
T_original(N) = N × t_original
T_packed(N)   = t_pack + N × t_packed
```

该模型推算收支平衡约在 **7–24 次调用**；五次较短 setup 对应 7–8 次，117.07 ms 那次对应 24 次。它是由独立 setup 测量与稳态中位数构造的推算，**不是重新测得的冷启动多调用请求**；没有计入两臂相同的上传/初始化，若这些成本改变须重新纳入。审计 hashing 不是算法必需 packing，但原始 129.20–210.25 ms 的 pack+hash 时间仍保留在输入记录中。

两份 packed payload 合计 **224 MiB**。若原布局仍需保留，这是额外逻辑数据空间，位于外部存储，并非片上 SRAM；实际峰值还取决于临时数组和 BO 副本。若所有后续消费者可统一采用新布局，可进一步研究何时释放旧副本，不能直接把额外空间视为零。

因此，这个例子支持布局、传输访问方式、一次性准备与跨调用复用的联动：只看单次 kernel 无法决定是否值得创建并保留重排副本。它尚未证明整图分组/CPU-NPU placement 联合搜索优于 STREAM，更没有证明 Orbit 已自动找到此方案。

## 数值与外推边界

本轮计时数组按 producer manifest 校验 SHA256，trace 按原 capture receipt 校验文件与原始字节 SHA256。未重新计算所有输出的数学参考。既有完整数值资格检查和独立审计保留 12 次通过、6 次 cancellation-stress 失败；资格通过的输入才进入稳态计时，不能推广为训练模型准确率。原来的 48 个抽样完整输出检查也不等于检查每次计时输出。

同类 layout 改动曾用于真实 Qwen2.5-3B layer-0 HIGH FFN，三个 prompt 的改善仅约 0.002%–0.091%，进程区间重叠，没有建立有意义的收益。这个负对照必须与此处正例一起解释：优化机会依赖形状、实现与瓶颈，不能直接推广到完整 Qwen。

## 复核入口与来源

- `reanalyze.py`：读取迁移后的既有档案，重算原始计时、解码 trace、计算条件摊销。不会执行设备任务。
- `analysis.json`：数值结果与限制；`source-manifest.json`：复制输入的来源、大小与 SHA256。
- `inputs/steady/`：12 进程的原始时长数组、原汇总、setup 与协议。
- `inputs/trace/`：4 份原始 trace、各自 routed IR、原数值/trace receipts。
- `plot.py`：从分析结果生成 PNG/PDF。
- 较完整的既有历史与反例见 [研究设计记录](../../taskflow-graph-optimizer-design.md) 的“native AIE external-weight layout counterfactual”和“real Qwen HIGH is a negative layout-transfer result”。完整既有归档位于 `/home/shiran/project/orbit-artifact/results/taskflow/graph-optimization-20261129/stream-aie-evidence-v18`。

原机复核命令：

```bash
/home/shiran/project/aie-toy/.venv/bin/python docs/evidence/stream-optimized-swiglu-profile-20261201/reanalyze.py
/tmp/orbit-stream-bottlenecks-v2/venv/bin/python docs/evidence/stream-optimized-swiglu-profile-20261201/plot.py
```

首条命令默认读取 `/tmp/orbit-remaining-ram-evidence-on-disk-20261201`，可用 `--archive-root` 指定迁移档案；需要既有官方 AIE trace parser。仓库中的复制输入足以追溯本轮结果，脚本的完整原路径复核还依赖原 manifest 与目录结构。
