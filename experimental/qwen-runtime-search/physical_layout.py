"""Bit-preserving host materialization for registered dense physical layouts.

This helper describes no device capability. A backend must separately register
the matching executable artifact and its actual preparation contract. Inputs to
pack_bytes are the contiguous row-major bytes of one logical fragment.
"""

import itertools
import math


MAX_ELEMENTS = (1 << 64) - 1


def _integers(values, label, positive=False):
    if not isinstance(values, (list, tuple)) or any(
            type(value) is not int or value < (1 if positive else 0)
            for value in values):
        raise ValueError(label + ' must contain ' +
                         ('positive' if positive else 'nonnegative') + ' integers')
    return tuple(values)


class PhysicalLayout:
    """Dense integer split/permutation or bijective F₂ physical-to-logical map."""

    def __init__(self, logical_shape, descriptor):
        self.logical_shape = _integers(logical_shape, 'logical shape', True)
        if not self.logical_shape:
            raise ValueError('layout requires a nonempty logical shape')
        self.kind = descriptor.get('kind') if isinstance(descriptor, dict) else None
        if self.kind == 'linear':
            self._init_linear(descriptor)
            return
        if (not isinstance(descriptor, dict) or
                set(descriptor) not in ({'kind', 'inner_factors', 'axis_order'},
                                        {'kind', 'axis_factors', 'axis_order'}) or
                descriptor['kind'] != 'split-permutation'):
            raise ValueError('unsupported or malformed physical_layout descriptor')
        self.axis_order = _integers(descriptor['axis_order'], 'axis order')
        rank = len(self.logical_shape)
        if 'inner_factors' in descriptor:
            self.inner_factors = _integers(descriptor['inner_factors'], 'inner factors', True)
            if len(self.inner_factors) != rank:
                raise ValueError('inner factor rank mismatch')
            if any(extent % factor for extent, factor in
                   zip(self.logical_shape, self.inner_factors)):
                raise ValueError('inner factor must divide its logical dimension exactly')
            self.axis_factors = tuple((extent // factor, factor) for extent, factor in
                                      zip(self.logical_shape, self.inner_factors))
        else:
            factors = descriptor['axis_factors']
            if not isinstance(factors, (list, tuple)) or len(factors) != rank:
                raise ValueError('axis factor rank mismatch')
            self.axis_factors = tuple(_integers(row, 'axis factors', True) for row in factors)
            if any(not row or math.prod(row) != extent for row, extent in
                   zip(self.axis_factors, self.logical_shape)):
                raise ValueError('axis factors must exactly factor each logical dimension')
        canonical_shape = tuple(value for row in self.axis_factors for value in row)
        if sorted(self.axis_order) != list(range(len(canonical_shape))):
            raise ValueError('axis order must be a complete permutation')
        self.elements = math.prod(self.logical_shape)
        if self.elements > MAX_ELEMENTS:
            raise ValueError('layout element count overflows uint64_t')
        self.physical_shape = tuple(canonical_shape[axis] for axis in self.axis_order)

    def _init_linear(self, descriptor):
        if set(descriptor) != {'kind', 'physical_shape', 'logical_shape', 'bases'}:
            raise ValueError('linear layout requires exact shape and basis fields')
        logical = _integers(descriptor['logical_shape'], 'linear logical shape', True)
        physical = _integers(descriptor['physical_shape'], 'linear physical shape', True)
        if logical != self.logical_shape or not physical:
            raise ValueError('linear layout shape differs from logical source')
        if any(n & (n - 1) for n in logical + physical):
            raise ValueError('linear layout requires power-of-two dimensions')
        logical_bits = sum(n.bit_length() - 1 for n in logical)
        physical_bits = sum(n.bit_length() - 1 for n in physical)
        self.bases = _integers(descriptor['bases'], 'linear bases')
        if logical_bits > 63 or physical_bits > 63 or logical_bits != physical_bits or len(self.bases) != physical_bits:
            raise ValueError('dense linear layout needs equal bit domains within 63 bits')
        self.elements = math.prod(logical)
        if any(v >= self.elements for v in self.bases):
            raise ValueError('basis maps outside logical domain')
        self.pivots = {}
        for i, column in enumerate(self.bases):
            vector, witness = column, 1 << i
            while vector:
                pivot = vector.bit_length() - 1
                if pivot not in self.pivots:
                    self.pivots[pivot] = (vector, witness)
                    break
                old_vector, old_witness = self.pivots[pivot]
                vector ^= old_vector
                witness ^= old_witness
            if not vector:
                raise ValueError('dense linear layout must be bijective')
        self.physical_shape = physical

    def descriptor(self):
        """Match C++ serialization's normalized typed layout descriptor."""
        if self.kind == 'linear':
            return dict(kind='linear', physical_shape=list(self.physical_shape),
                        logical_shape=list(self.logical_shape), bases=list(self.bases))
        return dict(kind='split-permutation',
                    axis_factors=[list(row) for row in self.axis_factors],
                    axis_order=list(self.axis_order))

    def offset(self, coordinates):
        coordinates = _integers(coordinates, 'logical coordinates')
        if len(coordinates) != len(self.logical_shape) or any(
                coordinate >= extent for coordinate, extent in
                zip(coordinates, self.logical_shape)):
            raise ValueError('logical coordinate is out of bounds or has wrong rank')
        if self.kind == 'linear':
            logical = 0
            for coordinate, extent in zip(coordinates, self.logical_shape):
                logical = logical * extent + coordinate
            physical = 0
            while logical:
                pivot = logical.bit_length() - 1
                vector, witness = self.pivots[pivot]
                logical ^= vector
                physical ^= witness
            return physical
        canonical = []
        for coordinate, factors in zip(coordinates, self.axis_factors):
            digits = []
            for factor in reversed(factors):
                coordinate, digit = divmod(coordinate, factor)
                digits.append(digit)
            canonical.extend(reversed(digits))
        offset = 0
        for extent, axis in zip(self.physical_shape, self.axis_order):
            offset = offset * extent + canonical[axis]
        return offset


def _transform(source, logical_shape, descriptor, element_bytes, unpack):
    layout = PhysicalLayout(logical_shape, descriptor)
    if type(element_bytes) is not int or element_bytes <= 0:
        raise ValueError('element byte width must be positive')
    view = memoryview(source)
    if not view.c_contiguous:
        raise ValueError('host packing requires contiguous fragment bytes')
    view = view.cast('B')
    if view.nbytes != layout.elements * element_bytes:
        raise ValueError('host fragment byte count differs from logical layout')
    result = bytearray(view.nbytes)
    for ordinal, coordinates in enumerate(itertools.product(
            *(range(extent) for extent in layout.logical_shape))):
        physical = layout.offset(coordinates)
        source_index, target_index = (physical, ordinal) if unpack else (ordinal, physical)
        result[target_index * element_bytes:(target_index + 1) * element_bytes] = \
            view[source_index * element_bytes:(source_index + 1) * element_bytes]
    return bytes(result)


def pack_bytes(source, logical_shape, descriptor, element_bytes):
    """Return packed bytes without converting or interpreting element bits."""
    return _transform(source, logical_shape, descriptor, element_bytes, False)


def unpack_bytes(source, logical_shape, descriptor, element_bytes):
    """Return logical row-major bytes from the registered dense representation."""
    return _transform(source, logical_shape, descriptor, element_bytes, True)


def validate_typed_fragment(fragment):
    """Validate an opted-in typed fragment; legacy rectangles are not changed."""
    if 'physical_layout' not in fragment:
        return
    layout = PhysicalLayout(fragment['source_extents'], fragment['physical_layout'])
    if _integers(fragment['physical_shape'], 'physical shape', True) != layout.physical_shape:
        raise ValueError('physical shape differs from typed layout')
    if _integers(fragment['physical_offsets'], 'physical offsets') != (0,) * len(layout.physical_shape):
        raise ValueError('typed physical offsets must be zero')
    strides, stride = [], 1
    for extent in reversed(layout.physical_shape):
        strides.append(stride)
        stride *= extent
    if _integers(fragment['strides'], 'physical strides') != tuple(reversed(strides)):
        raise ValueError('typed physical strides must be row major')
    width = {'f32': 4, 'i32': 4, 'bf16': 2, 'f16': 2, 'i16': 2,
             'f64': 8, 'i64': 8, 'i8': 1, 'ui8': 1}.get(fragment['dtype'])
    if (not width or type(fragment['bytes']) is not int or
            fragment['bytes'] != layout.elements * width or
            fragment['bytes'] > (1 << 63) - 1):
        raise ValueError('typed physical allocation bytes/dtype mismatch')


def pack_fragment_bytes(source, fragment):
    """Materialize one registered typed fragment from its row-major bytes."""
    if 'physical_layout' not in fragment:
        raise ValueError('pack_fragment_bytes requires a typed physical_layout')
    validate_typed_fragment(fragment)
    return pack_bytes(source, fragment['source_extents'], fragment['physical_layout'],
                      fragment['bytes'] // math.prod(fragment['source_extents']))


def main(argv=None):
    """Inspect or materialize raw host bytes; never launch a device kernel."""
    import argparse
    import json
    import os
    from pathlib import Path
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'pack', 'unpack'):
        command = commands.add_parser(name)
        command.add_argument('--config', type=Path, required=True,
                             help='JSON object: logical_shape, physical_layout, element_bytes')
        if name != 'inspect':
            command.add_argument('--input', type=Path, required=True)
            command.add_argument('--output', type=Path, required=True)
            command.add_argument('--force', action='store_true', help='replace an existing output')
            command.add_argument('--max-bytes', type=int, default=256 * 1024 * 1024,
                                 help='maximum payload bytes (default: 256 MiB)')
    args = parser.parse_args(argv)
    temporary = None
    try:
        config = json.loads(args.config.read_text())
        if not isinstance(config, dict) or set(config) != {
                'logical_shape', 'physical_layout', 'element_bytes'}:
            raise ValueError('config requires logical_shape, physical_layout and element_bytes only')
        mapping = PhysicalLayout(config['logical_shape'], config['physical_layout'])
        width = config['element_bytes']
        if type(width) is not int or width <= 0:
            raise ValueError('element byte width must be positive')
        total_bytes = mapping.elements * width
        if args.command == 'inspect':
            print(json.dumps(dict(logical_shape=list(mapping.logical_shape),
                                  physical_layout=mapping.descriptor(),
                                  physical_shape=list(mapping.physical_shape),
                                  element_count=mapping.elements, element_bytes=width,
                                  bytes=total_bytes), sort_keys=True))
            return 0
        if args.max_bytes <= 0 or total_bytes > args.max_bytes:
            raise ValueError('payload exceeds --max-bytes or the limit is not positive')
        if not args.force and os.path.lexists(args.output):
            raise ValueError('output already exists; use --force to replace it')
        if args.input.stat().st_size != total_bytes:
            raise ValueError('input file size differs from configured layout bytes')
        transform = pack_bytes if args.command == 'pack' else unpack_bytes
        result = transform(args.input.read_bytes(), config['logical_shape'],
                           config['physical_layout'], width)
        # Finish validation/materialization before touching output. Reading first
        # also permits an explicit --force in-place transformation safely.
        with tempfile.NamedTemporaryFile(dir=args.output.parent,
                                         prefix='.' + args.output.name + '.',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(result)
            stream.flush()
            os.fsync(stream.fileno())
        if args.force:
            os.replace(temporary, args.output)
        else:
            # Atomic creation refuses even an output created since the earlier
            # existence check; no concurrent writer's file is overwritten.
            os.link(temporary, args.output)
        return 0
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    raise SystemExit(main())
