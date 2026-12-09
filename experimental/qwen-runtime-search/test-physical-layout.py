#!/usr/bin/env python3
"""Host pack and registered replay contracts; no device/runtime dependency."""

import copy
import importlib.util
import itertools
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).parent


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


layout = module('physical_layout.py', 'physical_layout_tested')
replay = module('replay-r18-selection.py', 'packing_replay_tested')


class PhysicalLayoutTests(unittest.TestCase):
    @staticmethod
    def linear():
        return dict(kind='linear', physical_shape=[4, 4], logical_shape=[4, 4],
                    bases=[1, 2, 5, 10])

    def test_linear_xor_independent_address_and_byte_oracle(self):
        descriptor = self.linear()
        mapping = layout.PhysicalLayout([4, 4], descriptor)
        # physical (row, col) maps to logical (row, col XOR row).
        # The oracle uses that coordinate equation, not Gaussian elimination.
        bits = struct.pack('<16H', *[0x7f80 + n for n in range(16)])
        expected = b''.join(bits[(row * 4 + (col ^ row)) * 2:
                                (row * 4 + (col ^ row) + 1) * 2]
                            for row in range(4) for col in range(4))
        for row, col in itertools.product(range(4), repeat=2):
            self.assertEqual(mapping.offset([row, col]), row * 4 + (col ^ row))
        self.assertEqual(mapping.descriptor(), descriptor)
        self.assertEqual(layout.pack_bytes(bits, [4, 4], descriptor, 2), expected)
        self.assertEqual(layout.unpack_bytes(expected, [4, 4], descriptor, 2), bits)

    def test_linear_rejects_nonbijective_and_malformed_maps(self):
        good = self.linear()
        invalid = [dict(good, bases=[1, 2, 5, 5]), dict(good, bases=[1, 2, 5, 16]),
                   dict(good, bases=[1, 2, 5]), dict(good, bases=[True, 2, 5, 10]),
                   dict(good, physical_shape=[2, 4]), dict(good, physical_shape=[3, 4]),
                   dict(good, logical_shape=[2, 8]), dict(good, axis_order=[])]
        for descriptor in invalid:
            with self.subTest(descriptor=descriptor), self.assertRaises(ValueError):
                layout.PhysicalLayout([4, 4], descriptor)
        scalar = dict(kind='linear', physical_shape=[1], logical_shape=[1], bases=[])
        self.assertEqual(layout.pack_bytes(b'x', [1], scalar, 1), b'x')

    def test_linear_registered_replay_rejects_basis_drift(self):
        source, impl, mapping = self.registered()
        fragments = (impl['storage']['prepared_weight_copies'][0],
                     mapping['packed_inputs'][0]['fragments'][0])
        for fragment in fragments:
            fragment.update(physical_shape=[4, 4], physical_offsets=[0, 0],
                            strides=[4, 1], physical_layout=self.linear())
        replay.verify_packing(source, impl, mapping)
        self.assertEqual(layout.pack_fragment_bytes(bytes(range(32)), fragments[1]),
                         layout.pack_bytes(bytes(range(32)), [4, 4], self.linear(), 2))
        fragments[1]['physical_layout']['bases'] = [1, 2, 4, 8]
        with self.assertRaises(ValueError):
            replay.verify_packing(source, impl, mapping)

    def test_linear_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, source, packed, restored = (root / n for n in ('layout.json', 'source', 'packed', 'restored'))
            config.write_text(json.dumps(dict(logical_shape=[4, 4],
                                             physical_layout=self.linear(), element_bytes=1)))
            source.write_bytes(bytes(range(16)))
            inspection = self.cli('inspect', '--config', config)
            self.assertEqual(inspection.returncode, 0, inspection.stderr)
            self.assertEqual(json.loads(inspection.stdout)['physical_layout'], self.linear())
            for operation, input_path, output_path in (('pack', source, packed), ('unpack', packed, restored)):
                result = self.cli(operation, '--config', config, '--input', input_path, '--output', output_path)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(restored.read_bytes(), source.read_bytes())
            self.assertEqual(packed.read_bytes(), bytes(row * 4 + (col ^ row) for row in range(4) for col in range(4)))

    def test_measured_ffn_formula_in_original_rank_two_domain(self):
        descriptor = dict(kind='split-permutation', axis_factors=[[4096], [56, 4, 64]],
                          axis_order=[2, 1, 0, 3])
        mapping = layout.PhysicalLayout([4096, 14336], descriptor)
        self.assertEqual(mapping.physical_shape, (4, 56, 4096, 64))
        for k, n in itertools.product((0, 1, 4095), (0, 63, 64, 255, 256, 14335)):
            expected = ((((n // 64) % 4) * 56 + n // 256) * 4096 + k) * 64 + n % 64
            self.assertEqual(mapping.offset([k, n]), expected)

    def test_pack_matches_independent_nested_loop_oracle_and_preserves_bits(self):
        descriptor = dict(kind='split-permutation', axis_factors=[[3], [2, 3, 4]],
                          axis_order=[2, 1, 0, 3])
        # Include signed zero, infinity, distinct NaN payloads and arbitrary bits.
        words = [0, 0x80000000, 0x7f800000, 0x7fc00001, 0x7fc00002, 0xffffffff]
        words = (words * 12)[:72]
        source = struct.pack('<72I', *words)
        expected = b''.join(source[(k * 24 + j * 12 + c * 4 + n) * 4:
                                  (k * 24 + j * 12 + c * 4 + n + 1) * 4]
                            for c in range(3) for j in range(2)
                            for k in range(3) for n in range(4))
        packed = layout.pack_bytes(source, [3, 24], descriptor, 4)
        self.assertEqual(packed, expected)
        self.assertEqual(layout.unpack_bytes(packed, [3, 24], descriptor, 4), source)

    def test_all_axis_orders_are_bijections(self):
        source = bytes(range(12))
        for order in itertools.permutations(range(3)):
            descriptor = dict(kind='split-permutation', axis_factors=[[2], [2, 3]],
                              axis_order=list(order))
            mapping = layout.PhysicalLayout([2, 6], descriptor)
            self.assertEqual(sorted(mapping.offset([i, j]) for i in range(2)
                                    for j in range(6)), list(range(12)))
            self.assertEqual(layout.unpack_bytes(layout.pack_bytes(source, [2, 6], descriptor, 1),
                                                [2, 6], descriptor, 1), source)

    def test_invalid_domains_and_buffers_fail_closed(self):
        good = dict(kind='split-permutation', inner_factors=[1, 2], axis_order=[0, 1, 2, 3])
        invalid = [dict(good, inner_factors=[1, 4]), dict(good, axis_order=[0, 1, 2, 2]),
                   dict(good, axis_order=[False, 1, 2, 3]),
                   dict(good, axis_factors=[[2], [3, 2]]),
                   dict(good, unknown_layout_option=True),
                   dict(kind='split-permutation', axis_factors=[[2], []], axis_order=[0]),
                   dict(kind='split-permutation', axis_factors=[[2], [2, 2]], axis_order=[0, 1, 2])]
        for descriptor in invalid:
            with self.subTest(descriptor=descriptor), self.assertRaises(ValueError):
                layout.PhysicalLayout([2, 6], descriptor)
        for width, source in ((0, bytes(12)), (1, bytes(11)), (True, bytes(12))):
            with self.assertRaises(ValueError):
                layout.pack_bytes(source, [2, 6], good, width)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            layout.pack_bytes(memoryview(bytes(24))[::2], [2, 6], good, 1)

    @staticmethod
    def registered():
        descriptor = dict(kind='split-permutation', inner_factors=[2, 2], axis_order=[2, 0, 1, 3])
        fragment = dict(allocation_id='packed-W', memory='host', dtype='bf16', bytes=32,
                        source_offsets=[0, 0], source_extents=[4, 4], physical_shape=[2, 2, 2, 2],
                        physical_offsets=[0, 0, 0, 0], strides=[8, 4, 2, 1], physical_layout=descriptor)
        source = dict(values=[dict(id='W')])
        impl = dict(storage=dict(prepared_weight_copies=[dict(fragment, source_value='W')]))
        mapping = dict(packed_inputs=[dict(source_value=0, packing_identity='prepared',
                                         fragments=[copy.deepcopy(fragment)])])
        return source, impl, mapping

    def test_registered_fragment_materialization_and_replay(self):
        source, impl, mapping = self.registered()
        replay.verify_packing(source, impl, mapping)
        fragment = mapping['packed_inputs'][0]['fragments'][0]
        bits = struct.pack('<16H', *range(16))
        self.assertEqual(layout.pack_fragment_bytes(bits, fragment),
                         layout.pack_bytes(bits, [4, 4], fragment['physical_layout'], 2))

    def test_cpp_normalized_factor_serialization_matches_inner_form(self):
        source, impl, mapping = self.registered()
        fragment = mapping['packed_inputs'][0]['fragments'][0]
        fragment['physical_layout'] = layout.PhysicalLayout(
            fragment['source_extents'], fragment['physical_layout']).descriptor()
        self.assertEqual(fragment['physical_layout']['axis_factors'], [[2, 2], [2, 2]])
        replay.verify_packing(source, impl, mapping)

    def test_changed_or_missing_typed_descriptor_is_rejected(self):
        for change in ('missing-actual', 'missing-registration', 'axis-order', 'both-forms'):
            source, impl, mapping = self.registered()
            registered = impl['storage']['prepared_weight_copies'][0]
            actual = mapping['packed_inputs'][0]['fragments'][0]
            if change == 'missing-actual':
                del actual['physical_layout']
            elif change == 'missing-registration':
                del registered['physical_layout']
            elif change == 'axis-order':
                actual['physical_layout']['axis_order'] = [0, 2, 1, 3]
            else:
                actual['physical_layout']['axis_factors'] = [[2, 2], [2, 2]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.verify_packing(source, impl, mapping)

    def test_malformed_allocation_metadata_is_rejected_even_if_registered(self):
        for field, value in (('bytes', 31), ('physical_offsets', [0, 0, 0, 1]),
                             ('physical_shape', [2, 2, 4]), ('strides', [8, 4, 1, 2]),
                             ('physical_layout', None)):
            source, impl, mapping = self.registered()
            impl['storage']['prepared_weight_copies'][0][field] = value
            mapping['packed_inputs'][0]['fragments'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay.verify_packing(source, impl, mapping)

    def test_legacy_padded_rectangle_contract_still_replays(self):
        source, impl, mapping = self.registered()
        for fragment in (impl['storage']['prepared_weight_copies'][0],
                         mapping['packed_inputs'][0]['fragments'][0]):
            del fragment['physical_layout']
            fragment.update(physical_shape=[4, 8], physical_offsets=[0, 0],
                            strides=[8, 1], bytes=64)
        replay.verify_packing(source, impl, mapping)

    @staticmethod
    def cli(*arguments):
        return subprocess.run([sys.executable, str(ROOT / 'physical_layout.py'),
                               *map(str, arguments)], capture_output=True, text=True)

    def test_cli_roundtrip_and_normalized_inspect(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'layout.json'
            descriptor = dict(kind='split-permutation', inner_factors=[1, 2],
                              axis_order=[2, 0, 1, 3])
            config.write_text(json.dumps(dict(logical_shape=[2, 6],
                                             physical_layout=descriptor, element_bytes=2)))
            source, packed, restored = (root / name for name in ('source', 'packed', 'restored'))
            source.write_bytes(struct.pack('<12H', *range(12)))
            inspection = self.cli('inspect', '--config', config)
            self.assertEqual(inspection.returncode, 0, inspection.stderr)
            metadata = json.loads(inspection.stdout)
            self.assertEqual(metadata['physical_shape'], [3, 2, 1, 2])
            self.assertEqual(metadata['element_count'], 12)
            self.assertEqual(metadata['physical_layout']['axis_factors'], [[2, 1], [3, 2]])
            for operation, input_path, output_path in (('pack', source, packed),
                                                       ('unpack', packed, restored)):
                result = self.cli(operation, '--config', config, '--input', input_path,
                                  '--output', output_path)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(restored.read_bytes(), source.read_bytes())
            self.assertNotEqual(packed.read_bytes(), source.read_bytes())

    def test_cli_refuses_overwrite_and_allows_explicit_atomic_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, source = root / 'layout.json', root / 'source'
            descriptor = dict(kind='split-permutation', axis_factors=[[2], [2, 3]],
                              axis_order=[1, 0, 2])
            config.write_text(json.dumps(dict(logical_shape=[2, 6],
                                             physical_layout=descriptor, element_bytes=1)))
            original = bytes(range(12))
            source.write_bytes(original)
            result = self.cli('pack', '--config', config, '--input', source, '--output', source)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--force', result.stderr)
            self.assertEqual(source.read_bytes(), original)
            for operation in ('pack', 'unpack'):
                result = self.cli(operation, '--config', config, '--input', source,
                                  '--output', source, '--force')
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['layout.json', 'source'])

    def test_cli_malformed_input_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, source, output = (root / name for name in ('layout.json', 'source', 'output'))
            good = dict(logical_shape=[2, 6], element_bytes=1,
                        physical_layout=dict(kind='split-permutation', axis_factors=[[2], [2, 3]],
                                             axis_order=[1, 0, 2]))
            source.write_bytes(bytes(range(12)))
            output.write_bytes(b'preserve actual output')
            for failure in ('descriptor', 'short-input', 'byte-limit'):
                config.write_text(json.dumps(good))
                source.write_bytes(bytes(range(12)))
                extra = []
                if failure == 'descriptor':
                    bad = copy.deepcopy(good)
                    bad['physical_layout']['axis_order'] = [0, 0, 1]
                    config.write_text(json.dumps(bad))
                elif failure == 'short-input':
                    source.write_bytes(b'short')
                else:
                    extra = ['--max-bytes', '11']
                result = self.cli('pack', '--config', config, '--input', source,
                                  '--output', output, '--force', *extra)
                with self.subTest(failure=failure):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(output.read_bytes(), b'preserve actual output')
                    self.assertEqual(sorted(path.name for path in root.iterdir()),
                                     ['layout.json', 'output', 'source'])


if __name__ == '__main__':
    unittest.main()
