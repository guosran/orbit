# Raw FFN audit-script review, 2026-12-02

This CPU-only review covered `experimental/ffn-joint-search/{audit_zero,validate_zero,audit_validation,task_ablation,report_zero}.py`. The measurement runner, native code generator, providers and active search were not modified. The review did not open the NPU, run a provider or poll the long-running search. The search owner explicitly requested one independent prefix audit of already recorded measurements before final validation.

## Findings and repairs

1. **Search selection was bound only by its cost.** `audit_zero.py` now binds the final `best_result` and `best_choices` to the actual independently checked provider response and request, including equal-cost alternatives. It also requires accepted measurements to have complete four-phase captures, the configured warmup/calls and one priming call, the final full-Y `output_path`, successful post-execution identity checks and no host intermediate computation. The existing frozen optimizer executable binding remains intact.
2. **A stale audit could be plotted against a changed search.** `report_zero.py` now checks the exact search, search-config and provider-config hashes certified by the independent audit. Frozen validation reporting checks its independent audit's hashes of `frozen.json`, `results.json` and `complete.json`, and reloads each summary instead of trusting a separate embedded copy.
3. **Validation labels and verdicts lacked an independent frozen binding.** `validate_zero.py` freezes the measurement runner and all nine profile/seed manifest records before any measurement. It rechecks the runner, current manifest and search hash before each subprocess and requires actual measurement provenance and process exit status to agree. `audit_validation.py` independently checks the frozen search/audit, all case arrays, profile and seed labels, typed full captures, phase sequence, final output path, raw timing dtype/count/median, packing cost, process exit status and post-execution identity checks. Its report binds the three validation metadata files by hash.
4. **Stress completion flags could disagree with saved outputs.** The validation auditor now recomputes both qualified and stress outcomes from complete arrays. A legitimate diagnostic stress failure remains `stress_pass=false`; the independent evidence audit may still pass because it correctly records that failure. A forged `stress_pass=true` is rejected. Stress cases are excluded from the six qualified performance comparisons. Cross-Task bit equality is not required; each plan's repeated captures must remain stable and pass both mathematical oracle gates.
5. **The ablation claimed that the search was unchanged without checking it.** `task_ablation.py` now rejects output inside the search result tree and hashes the completed search, both configurations and search audit before/after its external evaluation. It records `search_unchanged_verified=true` only after successful checks. A validation Task-only arm requires that verified field. All three weight decisions are reset to the zero dense choice while both selected Task choices remain unchanged. Ablation results never enter the search result or budget.

Reports also reject output directories inside the protected search or validation result trees. Existing frozen runs without the new validation provenance fields must be validated/audited afresh; no old pass verdict is silently upgraded.

## Verification

The existing-record prefix audit passed with **105 responses, 46 feasible, 59 unknown, 184 full output captures, and no audit failures**. This was an incomplete snapshot, not final campaign qualification. Unknown plans retained their failure evidence and received no cost. The prefix artifact is `/tmp/orbit-ffn-zero-review-prefix.json`, SHA-256 `fdf10611ee3b696013fd83e8536fc1fbac1c1bfc9af41a2391ba731f7f71b56a`.

Eleven CPU-only tests passed in 0.611 seconds:

```sh
OPENBLAS_NUM_THREADS=1 /tmp/orbit-stream-bottlenecks-v2/venv/bin/python -B \
  -m unittest discover -s experimental/ffn-joint-search -p 'test_zero_audit_contracts.py'
```

The tests construct tiny persisted arrays and raw nanosecond traces; they never import pyxrt. They cover valid qualified outputs plus retained failed stress outputs, a forged stress success, changed manifest/seed, incorrect final output path, missing capture, negative packing time, changed search bytes, stale report audit, forbidden ablation output location, preservation of selected Tasks with dense weights, and a mocked provider that attempts to mutate search results. Such mutation is detected and the ablation's verified flag remains false.

Compact review evidence and exact reviewed script hashes are in [`zero-audit-review-20261202.json`](../../experimental/ffn-joint-search/zero-audit-review-20261202.json). The complete device validation pipeline belongs to the search owner and is not claimed by this CPU review. The mathematical references are the hash-bound complete oracle arrays already present in each input manifest; this auditor independently recomputes comparison metrics over every output item, rather than regenerating those expensive oracle arrays or trusting provider pass fields.
