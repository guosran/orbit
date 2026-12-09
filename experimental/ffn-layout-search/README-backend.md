# Static DMA layout backend

`backend.py` describes actual static weight DMA walks and lowers typed layout
candidates for the frozen six-buffer, two-configuration front/down ABI. It does
not generate a preferred layout, change arithmetic, or execute a device.

`describe(recipe)` returns a hash-bound recipe, both design/kernel identities,
the ABI, backend/helper-script identities, baseline external-object identities, and
`weights`. Each weight has its global
`argument_index`, `local_argument_index` in the front design, logical `shape`,
and every `walks` entry (`index`, `offset`, `length`, `sizes`, `strides`). Walk
indices count all DMA operations in the front runtime, including nonweights.
The parser accepts the explicit static generic `"aie.dma_bd"` syntax in the
bound source; unsupported dynamic or custom syntax rejects.

The candidate schema is:

```json
{
  "id": "optional-candidate-name",
  "source_identity": "the description source_identity",
  "weights": [
    {
      "argument_index": 1,
      "layout": {
        "kind": "split-permutation",
        "axis_factors": [[2], [2, 2]],
        "axis_order": [1, 2, 0]
      },
      "walks": [{"index": 0, "offset": 0, "sizes": [2, 4], "strides": [1, 2]}]
    }
  ]
}
```

Numbers above illustrate the grammar only. Actual candidates must cover both
weights and every source-owned walk, with factors matching the original logical
shape and unchanged DMA sizes. No FFN dimensions, packed stride pattern, or
winning factor order is embedded in the backend.

`materialize(recipe, candidate, out, compile=False)` requires a new output
directory. It exhaustively checks every unique DMA iteration domain against an
independent mixed-radix layout address map, using bounded NumPy chunks. Identical
walks across weights/replays share the proof. It replaces only target DMA
`static_offset` and `static_strides` fields, retains all other source bytes,
and invokes the installed AIE parser/verifier to independently compare every
nonruntime operation. Recipe, IR, kernel bindings and helper scripts are checked
before and after subprocesses. The unchanged down design remains hash-bound.

With `compile=True`, it invokes the bound original `compose.py` and
`compile_full_reset.py` using argument vectors, writes the complete full-reset
ELF, verifies every external arithmetic object is byte-identical to the bound
baseline object referenced by `link_with`, and records commands, exit codes,
elapsed times and artifact hashes in
`materialization.json`. No board call is made. Use a tmpfs output directory for
compilation when ordinary disk capacity is limited.

The proof process needs NumPy; use the existing AIE Python environment. The AIE
verification and compiler interpreter defaults to
`/home/shiran/project/aie-toy/.venv/bin/python` and can be set with the `python`
keyword or `ORBIT_FFN_PYTHON`.

```sh
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/ffn-layout-search/test_backend.py
python3 -B experimental/ffn-layout-search/backend.py describe /path/to/recipe.json --out /tmp/description.json
/home/shiran/project/aie-toy/.venv/bin/python -B experimental/ffn-layout-search/backend.py materialize /path/to/recipe.json /path/to/candidate.json /tmp/new-proof-directory
```
