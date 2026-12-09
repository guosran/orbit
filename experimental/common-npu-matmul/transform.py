"""Preserve singleton herds and omit optional loop-count-dependent hoisting.

The installed generic transform assumes nonunit output replica loops and two
remaining scalar loops. Those optimization assumptions are not native kernel
requirements. We preserve the unit forall until it becomes an AIR herd and
omit optional hoisting which would otherwise fail on empty/single handles.
All bufferization, vector contraction, packing and accumulation remain.
"""


def generate(candidate):
    from triton.backends.amd_triton_npu.matmul_transform import generate_matmul_transform
    text=generate_matmul_transform(l1_m=candidate['l1_m'],l1_n=candidate['l1_n'],
        l2_k=candidate['l2_k'],pack_sizes=(8,4,8))
    before,after=text.split('// PHASE 10:',1)
    before=before.replace('            transform.apply_patterns.canonicalization\n','')
    # Canonicalize packed fill/layout before creating any output forall.
    # Later canonicalization must not erase the singleton forall handles.
    marker='    // PHASE 5: TILE FOR MULTI-CORE PARALLELISM'
    if before.count(marker)!=1:raise ValueError('Installed transform phases changed')
    before=before.replace(marker,'''    // Packed layout cleanup before singleton forall creation.
        %pre_herd_func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
        transform.apply_patterns to %pre_herd_func {
            transform.apply_patterns.canonicalization
        } : !transform.any_op

'''+marker)
    text=before+'// PHASE 10:'+after
    fragments=[
        '        %scf_fors_1 = transform.structured.match ops{["scf.for"]} in %herd2_1 : (!transform.any_op) -> !transform.any_op\n',
        '        %innermost_for, %outer_fors = transform.split_handle %scf_fors_1 overflow_result = 1 : (!transform.any_op) -> (!transform.any_op, !transform.any_op)\n',
        '        %innermost_for_updated_3 = transform.air.hoist_loop_invariant_transfers %herd2_1, %innermost_for : (!transform.any_op, !transform.any_op) -> !transform.any_op\n',
        '        %innermost_for_updated_4 = transform.air.flatten_for_iter_args %innermost_for_updated_3 : (!transform.any_op) -> !transform.any_op\n',
        '        %innermost_for_updated_5 = transform.air.hoist_vector_transfer_pointers %innermost_for_updated_4 : (!transform.any_op) -> !transform.any_op\n']
    for fragment in fragments:
        if text.count(fragment)!=1:raise ValueError('Installed transform contract changed')
        text=text.replace(fragment,'')
    return text
