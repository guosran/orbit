# Raw-source FFN joint search

The first measured plan uses the raw ONNX graph, minimum legal kernel calls, one replica per GEMM, and dense weights. No previous selected mapping or price table initializes the search. This is a complete five-operation FFN, **not a complete Qwen model**.

126 full callbacks: 50 feasible, 76 unknown, 0 rejected. All accepted full output captures were independently checked against both mathematical oracles. Task and three conditional weight layouts are searched together under a finite budget.

![Search progress](zero-search-progress.png)

![Stage times](zero-search-stages.png)

Frozen six-case speedup over the strong STREAM control: 1.579–1.585×. Including measured once host packing plus 64 calls: 1.492–1.499×. Stress profile passed: `False`; retained separately.

![Frozen strong controls](zero-frozen-comparison.png)

[Results and provenance](zero-results.json) · [Complete trace](search-trace.csv). PNG, SVG and PDF figures are provided. Search cost is once host packing plus repeated preuploaded full calls; it is not cold end-to-end inference latency.

[中文方法、对照与边界](../orbit-ffn-zero-joint-search-20261202.md) · [完整本地归档摘要](archive.json).
