# Orbit finite F2 linear layouts (2026-12-01)

The prior `PhysicalLayout` represented exact integer factorization and axis
permutation. It did not represent XOR swizzles. `LinearLayout` now represents a
finite map from physical coordinates to logical coordinates by F2 basis columns.
Coordinates flatten with the final dimension in the least-significant bits.
Shapes must have power-of-two dimensions and at most 63 bits on each side.

The public map permits replication and missing logical values. Matrix rank
reports injectivity/surjectivity, and preimage solving returns one representative
plus an independent kernel basis describing every alternative. Inversion requires
a bijection. Composition applies one map after another with matching intermediate
shapes. The dense `PhysicalLayout` wrapper accepts only bijections; existing
integer layouts still support arbitrary positive exact factors.

Implementation was written independently after reading the conceptual overview
in the locally cached Triton `include/triton/Tools/LinearLayout.h` under
`/tmp/orbit-data-research-20261201/code/triton-lang/triton`. Its physical-to-logical
direction and F2-basis formulation informed this design; no Triton code was
copied. Orbit uses a bounded packed-bit representation and elementary column
elimination without adding a Triton/MLIR dependency to this utility.

Validation completed with direct C++17 compilation using
`-Wall -Wextra -Werror`, then independently with
`-fsanitize=address,undefined -fno-omit-frame-pointer`:

- `test/TaskflowGeneric/linear-layout.cpp`: PASS. Enumerates all 689 matrices
  with zero through three input/output bits, compares matrix rank/image sizes
  against brute-force sets, and compares every solution set against every XOR
  combination of the solver's representative/kernel basis. Checks the genuine
  4x4 `(row, column) -> (row, column XOR row)` map, noncommuting composition,
  inversion, replication, absent outputs, unit shapes, the 63-bit boundary,
  malformed inputs, factory aliasing and moved-from invalidity.
- `test/TaskflowGeneric/physical-layout.cpp`: PASS. Retains the 720 integer
  permutation and exact FFN oracles and adds the XOR map's complete address
  oracle, actual byte pack/unpack and in-place packing, transformations between
  two linear variants, exact physical-run starts/lengths and budget exhaustion.
  Explicitly rejects replicated, nonsurjective and invalid maps at the dense
  `PhysicalLayout` boundary. Linear variants do not use the factor/order-only
  byte-copy shortcut, since their integer metadata is empty.
- Both sanitizer binaries pass with no reported address or undefined-behavior
  errors. `git diff --check` passes for all owned files.

Reproduction commands (from the repository root):

```sh
g++ -std=c++17 -Wall -Wextra -Werror -Iinclude lib/Taskflow/LinearLayout.cpp test/TaskflowGeneric/linear-layout.cpp -o /tmp/orbit-linear-layout-test
/tmp/orbit-linear-layout-test
g++ -std=c++17 -Wall -Wextra -Werror -Iinclude lib/Taskflow/LinearLayout.cpp lib/Taskflow/PhysicalLayout.cpp test/TaskflowGeneric/physical-layout.cpp -o /tmp/orbit-physical-layout-linear-test
/tmp/orbit-physical-layout-linear-test
```

These tests establish finite host address-map and byte-transform semantics.
Backend legalization must still establish its own supported layouts and device
transfer constraints; a host-address bijection alone does not establish them.

Integrated results: 59 typed registration/parser checks pass, including the
linear JSON schema and source-shape/artifact binding. Python host/CLI/replay
passes 16 tests including an independent coordinate-XOR byte oracle and changed
basis rejection. Layout candidate identities include the representation tag,
both shapes and bases; distinct linear maps cannot collide because the integer
factor metadata is empty. The 27-check local planner and 13-check production
adapter both pass. These extend the earlier integer-only evidence.
