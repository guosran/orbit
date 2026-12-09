"""CPU-only backend grammar, identity and independent address-oracle checks."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("ffn_layout_backend", Path(__file__).with_name("backend.py"))
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)


def design(shapes, walks):
    arguments = ", ".join(f"%a{i}: memref<{'x'.join(map(str, shape))}xbf16>"
                          for i, shape in enumerate(shapes))
    lines = ["builtin.module {", " aie.device(npu2) {", f"  aie.runtime_sequence @sequence({arguments}) {{"]
    for argument, offset, sizes, strides in walks:
        typ = "x".join(map(str, shapes[argument])) + "xbf16"
        lines.append(f'   "aie.dma_bd"(%a{argument}) <{{static_offset = {offset} : i32, '
                     f'static_len = {sizes[-1]} : i32, static_sizes = array<i64: '
                     + ", ".join(map(str, sizes)) + ">, static_strides = array<i64: "
                     + ", ".join(map(str, strides)) + f'>}}> : (memref<{typ}>) -> ()')
    return "\n".join(lines + ["  }", " }", "}", ""])


class BackendTests(unittest.TestCase):
    def test_generic_static_dma_grammar_and_argument_ownership(self):
        text = design([[2, 4], [4, 8]], [(0, 0, [2, 4], [4, 1]),
                                        (1, 2, [4, 2], [8, 1])])
        arguments, walks = backend._parse_design(text)
        self.assertEqual(arguments[1]["shape"], [4, 8])
        self.assertEqual(walks[1]["argument_index"], 1)
        self.assertEqual(walks[1]["offset"], 2)
        self.assertEqual(walks[1]["sizes"], [4, 2])
        with self.assertRaises(ValueError):
            backend._parse_design(text.replace("static_offset = 2", "static_offset = -1"))
        with self.assertRaises(ValueError):
            backend._parse_design(text.replace('"aie.dma_bd"(%a1)', '"aie.dma_bd"(%missing)'))
        with self.assertRaises(ValueError):
            backend._parse_design(text.replace("static_sizes", "dynamic_sizes"))

    def test_complete_mixed_radix_oracle(self):
        # Two rows, four columns transposed physically. These small dimensions
        # are deliberately unrelated to any FFN shape or known winning layout.
        layout = dict(kind="split-permutation", axis_factors=[[2], [2, 2]],
                      axis_order=[1, 2, 0])
        old = dict(offset=0, sizes=[2, 4], strides=[4, 1])
        new = dict(offset=0, sizes=[2, 4], strides=[1, 2])
        self.assertEqual(backend._prove_walk([2, 4], layout, old, new, 3), 8)
        bad = dict(offset=0, sizes=[2, 4], strides=[1, 1])
        with self.assertRaisesRegex(ValueError, "differs from typed layout"):
            backend._prove_walk([2, 4], layout, old, bad, 3)
        bad = dict(offset=1, sizes=[2, 4], strides=[1, 2])
        with self.assertRaisesRegex(ValueError, "escapes"):
            backend._prove_walk([2, 4], layout, old, bad, 3)
        bad_layout = copy.deepcopy(layout)
        bad_layout["axis_order"] = [0, 0, 2]
        with self.assertRaises(ValueError):
            backend._layout_map(bad_layout, [2, 4])
        bad_layout = copy.deepcopy(layout)
        bad_layout["axis_factors"][1] = [3]
        with self.assertRaises(ValueError):
            backend._layout_map(bad_layout, [2, 4])

    def test_recipe_identity_and_materialization_rejection(self):
        with tempfile.TemporaryDirectory(prefix="orbit-ffn-backend-test-") as temporary:
            root = Path(temporary)
            shapes = [[2, 4], [4, 8], [4, 8], [8, 4], [2, 8], [2, 4]]
            front = root / "front.mlir"
            front.write_text(design([shapes[i] for i in [0, 1, 2, 4]],
                                    [(1, 0, [4, 8], [8, 1]),
                                     (2, 0, [4, 8], [8, 1])]).replace(
                                         "  aie.runtime_sequence", '  func.func private @tiny() attributes {link_with = "tiny.o"}\n  aie.runtime_sequence'))
            baseline_objects = root / "full-reset-elf"
            baseline_objects.mkdir()
            (baseline_objects / "tiny.o").write_bytes(b"frozen arithmetic object")
            down = root / "down.mlir"
            down.write_text(design([shapes[i] for i in [4, 3, 5]],
                                   [(1, 0, [8, 4], [4, 1])]))
            kernels = root / "kernels.json"
            kernels.write_text("[]\n")
            for name in ["compose.py", "compile_full_reset.py"]:
                (root / name).write_text("raise RuntimeError('test must not compile')\n")
            recipe = dict(roles=["X", "Wgate", "Wup", "Wdown", "intermediate", "Y"],
                          arguments=shapes,
                          calls=[dict(design="front", argument_indices=[0, 1, 2, 4]),
                                 dict(design="down", argument_indices=[4, 3, 5])],
                          designs=[dict(name=name, mlir=backend._record(path),
                                        kernels=backend._record(kernels))
                                   for name, path in [("front", front), ("down", down)]])
            recipe_path = root / "recipe.json"
            recipe_path.write_text(json.dumps(recipe))
            description = backend.describe(recipe_path)
            self.assertEqual([o["name"] for o in description["arithmetic_objects"]], ["tiny.o"])
            self.assertEqual(description["backend"], backend._record(backend.__file__))
            compiled_objects = root / "compiled-object-fixture"
            compiled_objects.mkdir()
            (compiled_objects / "tiny.o").write_bytes(b"frozen arithmetic object")
            self.assertTrue(backend._verify_arithmetic_objects(
                description["arithmetic_objects"], compiled_objects)[0]["byte_identical"])
            (compiled_objects / "tiny.o").write_bytes(b"changed arithmetic object")
            with self.assertRaisesRegex(ValueError, "arithmetic object differs"):
                backend._verify_arithmetic_objects(description["arithmetic_objects"], compiled_objects)
            self.assertEqual([w["argument_index"] for w in description["weights"]], [1, 2])
            self.assertEqual(description["weights"][1]["walks"][0]["index"], 1)
            invalid = dict(source_identity="stale", weights=[])
            with self.assertRaisesRegex(ValueError, "source identity"):
                backend.materialize(recipe_path, invalid, root / "stale")
            invalid["source_identity"] = description["source_identity"]
            with self.assertRaisesRegex(ValueError, "cover every static"):
                backend.materialize(recipe_path, invalid, root / "missing-weight")
            candidate = dict(source_identity=description["source_identity"], weights=[])
            for weight in description["weights"]:
                candidate["weights"].append(dict(
                    argument_index=weight["argument_index"],
                    layout=dict(kind="split-permutation", axis_factors=[[4], [8]], axis_order=[0, 1]),
                    walks=[{k: walk[k] for k in ["index", "offset", "sizes", "strides"]}
                           for walk in weight["walks"]]))
            candidate["weights"][0]["walks"][0]["strides"] = [8, 2]
            with self.assertRaisesRegex(ValueError, "escapes"):
                backend.materialize(recipe_path, candidate, root / "bad-proof")
            receipt = json.loads((root / "bad-proof" / "materialization.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse(receipt["compiled"])
            self.assertEqual(receipt["stages"], [])
            self.assertEqual(backend.describe(recipe_path)["source_identity"], description["source_identity"])
            before = description["source_identity"]
            (root / "compose.py").write_text("raise RuntimeError('different helper')\n")
            helper_changed = backend.describe(recipe_path)["source_identity"]
            self.assertNotEqual(helper_changed, before)
            (baseline_objects / "tiny.o").write_bytes(b"changed baseline object")
            self.assertNotEqual(backend.describe(recipe_path)["source_identity"], helper_changed)
            front.write_text(front.read_text() + "// changed source\n")
            with self.assertRaisesRegex(ValueError, "identity differs"):
                backend.describe(recipe_path)


if __name__ == "__main__":
    unittest.main()
