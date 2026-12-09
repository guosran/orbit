# 同一完整 FFN 的搜索时间比较

T=256、D=4096、F=14336，完整五算子 SwiGLU。使用原始运行记录，没有重新搜索。

| 指标 | STREAM 原生 MEDIUM | Orbit 联合 Task / layout |
|---|---:|---:|
| 搜索 wall | 280.500704 s（4.68 min） | 3724.434790 s（62.07 min） |
| 最终 winner 首次出现 | 未单独记录 | 596.720491 s（第31次 callback） |
| 提案求解器 | 未单独记录 | 0.751106 s |
| 评价数 | 32 个分组候选：16 priced、16 rejected | 126 个完整组合：50 feasible、76 unknown |
| 冻结实板 FFN 时延 | 23.485619 ms | 14.847036 ms |

本轮 wall 比值为13.278倍。Orbit 约9.95分钟已经发现最终winner，但之后仍搜索至预算结束；不能把事后首次发现时间当作已实现的安全停止规则。

STREAM 的280.50秒来自 fresh、unforced MEDIUM native search：包含分组候选的模型估价及选中映射的MLIR生成，不包含随后最终ELF编译、上板资格验证。其选中源与已验证程序逐字节一致。37.68秒的另一个记录只是固定已知选择的MEDIUM重放/codegen，不能作为搜索时间。

Orbit 的3724.43秒包含Task和三个条件权重layout联合提案、完整实现与编译、上板和数值检查；不包含之后独立冻结复测。候选空间、目标和每个callback的工作均不同。因此总时间比较描述这两次实际工程流程，不能用于宣称一个搜索算法或求解器慢13.3倍。

Orbit耗时构成：Task codegen/binding 1510.966s，data提案1.939s，完整物化/证明/编译691.125s，板测与输入检查232.177s，失败及其他worker开销1260.694s，进程与搜索调度27.534s。0.751s求解时间已经包含在调度项，不能重复相加。STREAM各候选评价wall合计277.576763s，尚无可信的solver/编译/其他细分，缺失不记为0。

![Search wall time](search-time.png)

[复算数据及源哈希](comparison.json) · [复算脚本](analyze.py) · [Python绘图](plot.py) · [Orbit详细验收](../orbit-ffn-zero-joint-search-20261202.md)。32个STREAM评价是分组候选，126个Orbit评价是完整FFN组合，数量不能直接相除作为搜索效率。

该STREAM运行的错误收据明确标记`ORTOOLS_GSCIP`后端；不是论文Gurobi后端的独立求解速度测试。Orbit这里的0.751s是CP-SAT提案求解累计时间，也不是整个候选评价时间。
