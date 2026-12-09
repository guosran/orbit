#!/usr/bin/env python3
"""Import complete Qwen2 dense prefill/decode *logical* graphs from GGUF headers.

This does not load tensor data, execute inference, or claim executable lowering.
By default every split GGUF must be present. --allow-incomplete-shards records
unobserved tensor entries explicitly and never marks tensor validation complete.
"""
import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

SCHEMA = 'orbit.llm-logical-program.v1'
GGUF_TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 30: 'BF16'}
GGUF_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def read_header(path):
    """Parse metadata/tensor directory only; a partial download can suffice."""
    with Path(path).open('rb') as f:
        def scalar(fmt):
            size = struct.calcsize('<' + fmt)
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f'{path}: incomplete GGUF header')
            return struct.unpack('<' + fmt, data)[0]

        def string():
            size = scalar('Q')
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f'{path}: truncated GGUF string')
            return data.decode('utf-8')

        def value(kind, retain=True):
            if kind in GGUF_SCALARS:
                return scalar(GGUF_SCALARS[kind])
            if kind == 8:
                return string()
            if kind == 9:
                subtype, count = scalar('I'), scalar('Q')
                if count > 10_000_000:
                    raise ValueError('Unreasonable GGUF metadata array size')
                if retain:
                    return [value(subtype) for _ in range(count)]
                for _ in range(count):
                    value(subtype, False)
                return None
            raise ValueError(f'Unsupported GGUF metadata type {kind}')

        if f.read(4) != b'GGUF' or scalar('I') not in (2, 3):
            raise ValueError(f'{path}: expected GGUF v2/v3')
        nt, nm = scalar('Q'), scalar('Q')
        meta = {}
        for _ in range(nm):
            key, kind = string(), scalar('I')
            entry = value(kind, not key.startswith('tokenizer.'))
            if not key.startswith('tokenizer.'):
                meta[key] = entry
        tensors = []
        for _ in range(nt):
            name = string()
            dims = [scalar('Q') for _ in range(scalar('I'))]
            tensors.append({'name': name, 'gguf_dimensions': dims, 'type_id': scalar('I'), 'offset': scalar('Q')})
        header_size = f.tell()
        f.seek(0)
        digest = hashlib.sha256(f.read(header_size)).hexdigest()
    return {'path': str(Path(path).resolve()), 'header_bytes': header_size, 'header_sha256': digest, 'metadata': meta, 'tensors': tensors}


def validate_metadata(meta):
    if meta.get('general.architecture') != 'qwen2':
        raise ValueError('Only ordinary dense Qwen2 is implemented')
    if meta.get('split.no', 0) != 0:
        raise ValueError('First shard must have split.no=0')
    supported = {'qwen2.embedding_length', 'qwen2.attention.head_count', 'qwen2.attention.head_count_kv', 'qwen2.feed_forward_length', 'qwen2.block_count', 'qwen2.context_length', 'qwen2.attention.layer_norm_rms_epsilon', 'qwen2.rope.freq_base', 'qwen2.rope.dimension_count', 'qwen2.rope.scaling.type', 'qwen2.vocab_size'}
    unsupported = {k for k in meta if k.startswith('qwen2.') and k not in supported}
    if unsupported:
        raise ValueError(f'Unsupported Qwen2 metadata; no logical-coverage claim: {sorted(unsupported)}')
    if meta.get('qwen2.rope.scaling.type', 'none') != 'none':
        raise ValueError('Scaled RoPE is not implemented')
    d, h, kv = (meta[k] for k in ['qwen2.embedding_length', 'qwen2.attention.head_count', 'qwen2.attention.head_count_kv'])
    if min(d, h, kv, meta['qwen2.block_count'], meta['qwen2.feed_forward_length']) <= 0 or d % h or h % kv:
        raise ValueError('Invalid model/GQA dimensions')
    hd = d // h
    if hd % 2 or meta.get('qwen2.rope.dimension_count', hd) != hd:
        raise ValueError('Partial/odd-width rotary embedding is not implemented')
    if not math.isfinite(meta['qwen2.rope.freq_base']) or meta['qwen2.rope.freq_base'] <= 0:
        raise ValueError('Invalid rotary theta')


def expected_tensors(meta):
    d = meta['qwen2.embedding_length']
    h = meta['qwen2.attention.head_count']
    kv = meta['qwen2.attention.head_count_kv']
    f = meta['qwen2.feed_forward_length']
    if d % h or h % kv:
        raise ValueError('Invalid Qwen2 GQA dimensions')
    hd = d // h
    result = {'token_embd.weight': [d, 'vocab'], 'output_norm.weight': [d], 'output.weight': [d, 'vocab']}
    for i in range(meta['qwen2.block_count']):
        p = f'blk.{i}.'
        for suffix, shape in {
            'attn_norm.weight': [d], 'ffn_norm.weight': [d],
            'attn_q.weight': [d, d], 'attn_k.weight': [d, kv * hd], 'attn_v.weight': [d, kv * hd],
            'attn_q.bias': [d], 'attn_k.bias': [kv * hd], 'attn_v.bias': [kv * hd],
            'attn_output.weight': [d, d], 'ffn_gate.weight': [d, f], 'ffn_up.weight': [d, f], 'ffn_down.weight': [f, d],
        }.items():
            result[p + suffix] = shape
    return result


def phase_graph(meta, vocab, phase):
    d, f, layers = (meta[f'qwen2.{k}'] for k in ['embedding_length', 'feed_forward_length', 'block_count'])
    h, kv = (meta[f'qwen2.attention.{k}'] for k in ['head_count', 'head_count_kv'])
    hd = d // h
    t, pos, length = ('P', 0, 'P') if phase == 'prefill' else (1, 'position', 'position+1')
    values, ops, inputs, outputs = {}, [], [], []

    def val(name, shape, dtype='runtime-defined', role='intermediate'):
        if name in values:
            raise ValueError(f'Duplicate logical value {name}')
        values[name] = {'shape': shape, 'dtype': dtype, 'role': role}
        return name

    def op(name, kind, args, shape, attrs=None, dtype='runtime-defined'):
        result = val(name + '.value', shape, dtype)
        attributes = dict(attrs or {})
        if kind == 'quantized-matmul':
            attributes.update(weight_storage='tensor-specific GGUF type; may be floating or quantized', activation_storage='runtime-defined', accumulator='runtime-defined', executable_lowering=False)
        ops.append({'id': name, 'kind': kind, 'inputs': args, 'outputs': [result], 'attributes': attributes})
        return result

    def weight(layer, key):
        return 'weights.' + (f'blk.{layer}.' if layer is not None else '') + key

    ids = val('input.tokens', [t], 'i32', 'input')
    positions = val('input.positions', [t], 'i64', 'input')
    x = op('embedding', 'embedding-gather', [ids, weight(None, 'token_embd.weight')], [t, d])
    for i in range(layers):
        prefix = f'L{i}'
        norm = op(prefix + '.attn_norm', 'rms-norm', [x, weight(i, 'attn_norm.weight')], [t, d], {'eps': meta['qwen2.attention.layer_norm_rms_epsilon']})
        projections = []
        for key, heads in [('q', h), ('k', kv), ('v', kv)]:
            width = heads * hd
            proj = op(prefix + '.' + key, 'quantized-matmul', [norm, weight(i, f'attn_{key}.weight')], [t, width], {'GGUF_weight_orientation': '[out,in] after reversing GGUF dimensions', 'quantization': 'tensor-specific GGUF type', 'rounding_contract': 'runtime-defined; not implemented by logical importer'})
            proj = op(prefix + '.' + key + '_bias', 'broadcast-add', [proj, weight(i, f'attn_{key}.bias')], [t, width])
            proj = op(prefix + '.' + key + '_heads', 'reshape', [proj], [t, heads, hd])
            if key != 'v':
                proj = op(prefix + '.' + key + '_rope', 'neox-rope', [proj, positions], [t, heads, hd], {'theta': meta['qwen2.rope.freq_base'], 'pairing': 'half-split'})
            projections.append(proj)
        q, k, v = projections
        cache = []
        for key, current in [('K', k), ('V', v)]:
            state = val(prefix + '.' + key + '.old', [pos, kv, hd], role='input-state')
            inputs.append(state)
            new = op(prefix + '.' + key + '.append', 'kv-cache-append', [state, current], [length, kv, hd], {'write_position': pos, 'append_length': t, 'state_id': f'layer{i}.{key}', 'logical_version': 'one append per layer per phase; physical in-place aliasing not assigned'})
            values[new]['role'] = 'output-state'
            outputs.append(new)
            cache.append(new)
        score = op(prefix + '.QK', 'gqa-qk-matmul', [q, cache[0]], [h, t, length], {'group_size': h // kv, 'scale': 1 / math.sqrt(hd)})
        score = op(prefix + '.causal', 'causal-mask', [score, positions], [h, t, length], {'mask_future_with': '-inf'})
        prob = op(prefix + '.softmax', 'softmax', [score], [h, t, length], {'axis': -1})
        attention = op(prefix + '.PV', 'gqa-pv-matmul', [prob, cache[1]], [t, d], {'group_size': h // kv})
        projected = op(prefix + '.O', 'quantized-matmul', [attention, weight(i, 'attn_output.weight')], [t, d])
        x = op(prefix + '.attn_residual', 'add', [x, projected], [t, d])
        norm = op(prefix + '.ffn_norm', 'rms-norm', [x, weight(i, 'ffn_norm.weight')], [t, d], {'eps': meta['qwen2.attention.layer_norm_rms_epsilon']})
        gate = op(prefix + '.gate', 'quantized-matmul', [norm, weight(i, 'ffn_gate.weight')], [t, f])
        up = op(prefix + '.up', 'quantized-matmul', [norm, weight(i, 'ffn_up.weight')], [t, f])
        gate = op(prefix + '.silu', 'silu', [gate], [t, f])
        glu = op(prefix + '.glu', 'eltwise-mul', [gate, up], [t, f])
        down = op(prefix + '.down', 'quantized-matmul', [glu, weight(i, 'ffn_down.weight')], [t, d])
        x = op(prefix + '.ffn_residual', 'add', [x, down], [t, d])
    x = op('final_norm', 'rms-norm', [x, weight(None, 'output_norm.weight')], [t, d], {'eps': meta['qwen2.attention.layer_norm_rms_epsilon']})
    x = op('last_token', 'last-token-gather', [x], [1, d])
    logits = op('lm_head', 'quantized-matmul', [x, weight(None, 'output.weight')], [1, vocab])
    return {'symbols': {'P': 'actual prompt token count >=1', 'position': 'absolute decode token index, seeded from prefill count'}, 'values': values, 'operators': ops, 'input_states': inputs, 'output_states': outputs, 'output_logits': logits}


def audit(graph):
    tensors = graph['tensors']
    layers = graph['model']['layers']
    checks = {}
    for phase, p in graph['phases'].items():
        available = {'weights.' + n for n in tensors}
        available.update(k for k, v in p['values'].items() if v['role'] in ('input', 'input-state'))
        for op in p['operators']:
            if any(v not in available for v in op['inputs']):
                raise ValueError(f'{phase}: undefined or future input at {op["id"]}')
            for v in op['outputs']:
                if v in available:
                    raise ValueError('Multiple producer')
                available.add(v)
        for i in range(layers):
            for suffix in ['attn_norm', 'q', 'k', 'v', 'QK', 'PV', 'O', 'gate', 'up', 'down', 'ffn_residual']:
                if not any(o['id'] == f'L{i}.{suffix}' for o in p['operators']):
                    raise ValueError(f'Missing complete layer {i}: {suffix}')
        if len(p['input_states']) != 2 * layers or len(p['output_states']) != 2 * layers:
            raise ValueError('Incomplete KV state coverage')
        m = graph['model']
        hd, kv = m['hidden'] // m['query_heads'], m['kv_heads']
        if m['hidden'] % m['query_heads'] or m['query_heads'] % kv:
            raise ValueError('Invalid GQA ratio')
        pos, length = (0, 'P') if phase == 'prefill' else ('position', 'position+1')
        ids = {o['id']: o for o in p['operators']}
        for i in range(layers):
            for key in ('K', 'V'):
                state = f'L{i}.{key}.old'
                append = ids[f'L{i}.{key}.append']
                out = append['outputs'][0]
                if state not in p['input_states'] or out not in p['output_states'] or append['inputs'][0] != state:
                    raise ValueError('KV state identity/cross-layer mismatch')
                if append['attributes']['state_id'] != f'layer{i}.{key}':
                    raise ValueError('Wrong persistent state binding')
                if p['values'][state]['shape'] != [pos, kv, hd] or p['values'][out]['shape'] != [length, kv, hd]:
                    raise ValueError('KV state shape mismatch')
            for stage in ('QK', 'PV'):
                if ids[f'L{i}.{stage}']['attributes']['group_size'] != m['query_heads'] // kv:
                    raise ValueError('GQA indexing group mismatch')
        for operation in p['operators']:
            if operation['kind'] != 'quantized-matmul':
                continue
            x, w = operation['inputs']
            ws = tensors[w.removeprefix('weights.')]['logical_shape']
            xs = p['values'][x]['shape']
            ys = p['values'][operation['outputs'][0]]['shape']
            if len(ws) != 2 or xs[-1] != ws[-1] or ys[-1] != ws[0] or xs[:-1] != ys[:-1]:
                raise ValueError('Matmul weight/input/output shape mismatch')
            if operation['attributes'].get('weight_storage') != 'tensor-specific GGUF type; may be floating or quantized':
                raise ValueError('Missing per-tensor quantization contract')

        checks[phase] = {'operators': len(p['operators']), 'layers': layers, 'input_states': len(p['input_states']), 'output_states': len(p['output_states']), 'all_inputs_defined_in_topological_order': True, 'complete_layer_and_head_coverage': True}
    observed = sum(t['validation'] == 'observed-header-shape-match' for t in tensors.values())
    return {'phase_checks': checks, 'expected_tensors': len(tensors), 'observed_tensors': observed, 'all_tensor_headers_validated': observed == len(tensors), 'scope': 'structural checks only; does not validate mathematical execution or physical lowering'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, required=True, help='first GGUF shard or first .gguf.part')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete-shards', action='store_true')
    args = parser.parse_args()
    first = read_header(args.gguf)
    meta = first['metadata']
    validate_metadata(meta)
    match = re.fullmatch(r'(.+)-00001-of-(\d{5})\.gguf(?:\.part)?', args.gguf.name)
    headers = [first]
    if match:
        count = int(match.group(2))
        if meta.get('split.count') != count:
            raise ValueError('Split count mismatch')
        for i in range(2, count + 1):
            base = args.gguf.parent / f'{match.group(1)}-{i:05d}-of-{count:05d}.gguf'
            candidate = base if base.exists() else Path(str(base) + '.part')
            if candidate.exists():
                h = read_header(candidate)
                if h['metadata'].get('split.no') != i - 1 or h['metadata'].get('split.count') != count:
                    raise ValueError('Shard identity mismatch')
                headers.append(h)
            elif not args.allow_incomplete_shards:
                raise ValueError(f'Missing shard {base}')
    observed = {}
    for h in headers:
        for tensor in h['tensors']:
            if tensor['name'] in observed:
                raise ValueError('Duplicate tensor across shards')
            observed[tensor['name']] = dict(tensor, source_header=h['path'])
    vocab = observed['token_embd.weight']['gguf_dimensions'][1]
    expected = expected_tensors(meta)
    if set(observed) - set(expected):
        raise ValueError(f'Unexpected tensors: {sorted(set(observed) - set(expected))}')
    tensors = {}
    for name, shape in expected.items():
        shape = [vocab if x == 'vocab' else x for x in shape]
        if name in observed and observed[name]['gguf_dimensions'] != shape:
            raise ValueError(f'Tensor shape mismatch: {name}')
        if name in observed and observed[name]['type_id'] not in GGUF_TYPES:
            raise ValueError(f'Unsupported GGUF tensor storage type: {name}')
        if name in observed and (name.endswith('.bias') or 'norm.weight' in name) and observed[name]['type_id'] not in (0, 1, 30):
            raise ValueError(f'Norm/bias must use floating storage: {name}')
        tensors[name] = dict(observed.get(name, {'name': name, 'gguf_dimensions': shape}), gguf_storage_type=GGUF_TYPES[observed[name]['type_id']] if name in observed else None, logical_shape=list(reversed(shape)), validation='observed-header-shape-match' if name in observed else 'expected-from-global-metadata-not-observed', storage_contract='GGUF per-tensor quantization; no dequantized weight copy created')
    graph = {'schema': SCHEMA, 'lowering_status': 'unimplemented', 'numerical_contract': 'logical architecture only; executable quantization/rounding contract remains runtime-owned', 'model': {'architecture': 'qwen2', 'supported_variant': 'ordinary full-head half-split RoPE, dense MLP, no sliding-window/scaled-RoPE metadata', 'layers': meta['qwen2.block_count'], 'hidden': meta['qwen2.embedding_length'], 'intermediate': meta['qwen2.feed_forward_length'], 'query_heads': meta['qwen2.attention.head_count'], 'kv_heads': meta['qwen2.attention.head_count_kv'], 'vocab': vocab}, 'provenance': {'headers': [{k: v for k, v in h.items() if k != 'tensors'} for h in headers], 'source': str(Path(__file__).resolve()), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'weights_content_sha256_validated': False}, 'tensors': tensors, 'phases': {p: phase_graph(meta, vocab, p) for p in ('prefill', 'decode')}, 'state_layout': {'logical_axes': ['absolute_token_position', 'kv_head', 'head_channel'], 'physical_layout': 'not assigned', 'storage_dtype': 'runtime-defined (KV and intermediate logical shapes do not assign physical precision)', 'recurrence': 'prefill output KV states seed decode; each generated token increments position by one; output logits feed greedy sampling/token input'}, 'execution_evidence': None}
    graph['structural_audit'] = audit(graph)
    if not args.allow_incomplete_shards and not graph['structural_audit']['all_tensor_headers_validated']:
        raise ValueError('Complete tensor header validation required')
    canonical = json.dumps(graph, sort_keys=True, separators=(',', ':')).encode()
    graph['graph_id'] = hashlib.sha256(canonical).hexdigest()
    args.output.write_text(json.dumps(graph, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'graph_id': graph['graph_id'], 'audit': graph['structural_audit']}, indent=2))


if __name__ == '__main__':
    main()
