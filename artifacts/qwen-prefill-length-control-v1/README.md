# Qwen prefill长度对照：本地证据

完整`intent.json`、`request.json`、`native-cache/`及`results/`保留在此目录，包含原始输出NPY、数值门槛、计时、事件及ELF/proof。大文件不纳入Git；Git仅保留本说明、忽略规则和小型执行交接记录。

执行源码提交`aaeeb2a6`，最终control source为`47cf3f98b119e68d55af76fbb9bf78ea4c5401b4940c1818c0f46dbdf9d16335`。外部checkpoint、既有冻结源码/cache/toolchain依赖仍按request绝对路径绑定，本目录不是可独立迁移运行的完整包。

`execution-handoff.json`记录子代理交接当时状态，其独立审计pending字段属于历史事实。根代理随后完成六臂独立审计，最终结果见[报告](../../docs/evidence/orbit-qwen-prefill-length-control-20261202.md)及[审计JSON](../../docs/evidence/orbit-full-workload-qualification-20261202/qwen-prefill-length-profile/summary.json)。全部异常样本保留。
