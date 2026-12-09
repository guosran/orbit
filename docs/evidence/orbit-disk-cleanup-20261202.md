# 2026-12-02 磁盘清理记录

按用户“清理磁盘”的明确要求，仅清理可重建缓存和已完成构建的中间文件。累计目标allocated bytes约24,301,010,944B（24.30GB / 22.63GiB）；这与系统同时写入下的df净变化可能略有差异。清理后根盘可用约22.8GiB，另释放tmpfs 1,221,001,216B（1.14GiB）。

| 清理项 | 实际目标占用 | 边界 |
|---|---:|---|
| pip HTTP/wheel下载缓存 | 2.06GB | 安装环境与模型缓存保留 |
| npm内容下载缓存 | 0.43GB | 已安装node_modules保留 |
| Orbit未绑定.o/.a构建中间文件 | 根盘2.30GB；tmpfs1.22GB | 源码、CMake配置、已链接ELF与动态库保留 |
| 旧Qwen32B重排权重副本8份 | 19.50GB | 原始5份GGUF权重、packer、layout、manifest及结果保留；再次使用须重新生成 |

32B副本清理前确认所有再生依赖存在且小源文件hash相符，实际layout/headers-only检查通过；只在可读进程范围检查reader，不声称跨用户/proc完整可读。清理记录中的raw SHA是旧manifest的expected SHA，不冒称此次重新hash了19GB。

曾为解除根盘满导致的会话故障，把一份142.9MB旧构建归档校验后临时移到tmpfs；空间恢复后已校验并移回原持久路径，临时副本删除。旧诊断根没有迁移或改成symlink，避免破坏旧冻结记录的canonical路径；CAS没有孤儿，因此未删CAS。

原始3B/32B权重、源码、冻结运行ELF、动态库、工具链、数值失败记录及完整实验输出均保留。未清理用户浏览器、其他项目或Git历史。

精确清单和重建说明：

- [pip](orbit-disk-cleanup-20261202-pip.json)、[npm](orbit-disk-cleanup-20261202-npm.json)
- [74个.o](orbit-disk-cleanup-20261202-objects.json)、[后续323个.o/.a](orbit-disk-cleanup-20261202-static-objects.json)
- [32B派生副本与重建](orbit-disk-cleanup-20261202-packed32b.json)
- [归档临时迁移及恢复](orbit-disk-cleanup-20261202-archive-relocation.json)、[保留CAS的审计](orbit-disk-cleanup-20261202-CAS-audit.json)

清理后继续[固定3B的prefill长度对照](orbit-qwen-prefill-length-control-20261202.md)，每个实际worker仍重新检查内存和输出空间，未放宽原guard。
