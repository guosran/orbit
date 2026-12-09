# 新布局搜索实现的条件实验

2026-12-01。这次实际调用 Orbit 的 C++ `searchDataLayouts`，扫描 256 个条件场景；每个场景评估 row-major 与 packed 两种候选。**不是新上板测量，也不代表整个 Orbit 搜索耗时。**

![布局选择与调用次数](choices.png)

使用[此前 motivation 中保存的 profile 参数](../orbit-sda-data-motivation-20261201/results.json)：原布局单次 23.51709075 ms，packed 18.4757285 ms。初始化取已记录样本最大值：仅 pack 为 38.586208 ms；pack 加验证哈希为 141.102944 ms。参数来自此前 FFN 测量，不能推广到完整 Qwen 或任意新 kernel。

实际搜索结果与独立公式核对一致：

- 有足够空间保留 packed 副本时，仅 pack 从第 **8** 次调用开始被选择。
- 若计入验证哈希，阈值为第 **28** 次。
- 如果没有额外 224 MiB 容纳两个 front 权重的 packed payload，则全部 1–64 次场景选择原布局。

这里明确假设原始权重仍保留，packed 是额外副本；224 MiB 是额外 payload，**不是整个设备内存峰值**。模型为串行 setup + N×call，其它初始化成本相同，不计差异上传/下载、并发请求、权重更新与额外临时空间。两个权重被绑定成一个选择组，布局描述表示相同 shape 的单个权重，时间与 bytes 则按整个 pair 计。`consumerContractId` 在该离线例子中只标识使用的历史参数模型，不是新硬件执行证书。

`results.json` 保存每个场景的候选数、容量淘汰数、所选方案、条件时间与搜索墙钟，另附参数文件及执行文件 SHA256。此次每个两候选小搜索的最大观测墙钟约 **0.014 ms**；这只测本地有限域枚举和算术，不包含编译、上板、完整图调度或模型加载。完整 ProgramSearch 与真实 graph materialization 的连接由独立集成测试验证，见[实施记录](../orbit-data-layout-implementation-20261201.md)。

## 复现

```sh
cmake --build /tmp/orbit-review-full-build --target taskflow-data-layout-motivation -j 3
/tmp/orbit-stream-bottlenecks-v2/venv/bin/python experimental/data-layout-search/plot.py \
  --tool /tmp/orbit-review-full-build/tools/taskflow-opt/taskflow-data-layout-motivation
```

C++ 实验：[motivation.cpp](../../../experimental/data-layout-search/motivation.cpp)；运行、核验和作图：[plot.py](../../../experimental/data-layout-search/plot.py)。Python 需要 matplotlib。独立核对同时验证使用的 setup、baseline 和候选时间仍与已保存参数一致，避免把硬编码漂移误当成搜索结果。

最终[编译与测试回执](checks.json)和[实现文件 SHA256](implementation-sha256.json)已保存。所有新集成检查、原有物理映射检查和原有 ProgramSearch 29 项检查通过。
