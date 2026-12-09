#!/usr/bin/env python3
"""Small independent CPU properties; no compiler, device, or large packing."""
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import backend as b


def fixture(root, column=False):
    root=Path(root);root.mkdir(exist_ok=True)
    c=dict(l1_m=8,l1_n=16,l2_k=8,replica_m=1,replica_n=1,right_layout='column-major' if column else 'row-major')
    shape=[32,16] if column else [16,32]
    sizes=[2,2,16,8] if column else [2,2,8,16]
    strides=[256,8,16,1] if column else [16,256,32,1]
    text='''module {
  aie.device(npu2) {
    func.func private @matmul() attributes {link_with = "kernel.o"}
    aie.runtime_sequence(%arg0: memref<128xbf16> loc("source.py":1:1), %arg1: memref<512xbf16> loc("source.py":1:1), %arg2: memref<256xf32> loc("source.py":1:1)) {
      aie.dma_bd(%arg0 : memref<128xbf16> offset = 0 len = 128 sizes = [8, 16] strides = [16, 1]) loc(#loc)
      aie.dma_bd(%arg1 : memref<512xbf16> offset = 0 len = 128 sizes = [SIZES] strides = [STRIDES]) loc(#loc)
      aie.dma_bd(%arg2 : memref<256xf32> offset = 0 len = 256 sizes = [8, 32] strides = [32, 1]) loc(#loc)
    }
  }
}
'''.replace('SIZES',', '.join(map(str,sizes))).replace('STRIDES',', '.join(map(str,strides)))
    (root/'input.mlir').write_text(text);(root/'kernel.o').write_bytes(b'fixture object, not compiled')
    (root/'kernel.ll').write_text('; fixture LLVM, not real precision evidence')
    proof=dict(schema='orbit.native-high-compiled-matrix.v1',compiled=True,bfp_emulation=False,candidate=c,
               geometry=[8,32,16,8,32,16,8,16],input=b.record(root/'input.mlir'),
               arithmetic_objects=[b.record(root/'kernel.o')],llvm=[b.record(root/'kernel.ll')],
               called_arithmetic_functions=['matmul'],entry='fixture:0')
    b.write(root/'precision-proof.json',proof)
    return root/'precision-proof.json',shape,text


def scalar_physical(linear,shape,factors,order):
    # Independent scalar coordinate decomposition, no backend layout oracle.
    coords=[]
    for extent in reversed(shape):coords.append(linear%extent);linear//=extent
    coords=list(reversed(coords));digits=[];extents=[]
    for coordinate,axis in zip(coords,factors):
        values=[]
        for factor in reversed(axis):values.append(coordinate%factor);coordinate//=factor
        digits.extend(reversed(values));extents.extend(axis)
    result=0
    for axis in order:result=result*extents[axis]+digits[axis]
    return result


def stream(w):
    for index in itertools.product(*(range(n) for n in w['sizes'])):
        yield w['offset']+sum(i*s for i,s in zip(index,w['strides']))


class Tests(unittest.TestCase):
    def test_bitwise_complete_bijection_nonpower_shapes(self):
        rng=random.Random(912)
        for shape,factors in [([6,10],[[2,3],[2,5]]),([12,7],[[3,4],[7]]),([1,8],[[1],[2,4]])]:
            count=np.prod(shape);source=np.array([rng.randrange(65536) for _ in range(count)],dtype=np.uint16)
            for order in itertools.permutations(range(sum(map(len,factors)))):
                layout=dict(kind='split-permutation',axis_factors=factors,axis_order=list(order))
                packed=b.pack_bits(source,layout,shape)
                self.assertEqual(packed.dtype,np.uint16);self.assertEqual(packed.size,count)
                destinations=[scalar_physical(i,shape,factors,order) for i in range(count)]
                self.assertEqual(sorted(destinations),list(range(count)))
                np.testing.assert_array_equal(packed[destinations],source)
                np.testing.assert_array_equal(b.unpack_bits(packed,layout,shape).reshape(-1),source)
                np.testing.assert_array_equal(np.sort(packed),np.sort(source))

    def test_rewrite_keeps_exact_order_and_padding_bits(self):
        with tempfile.TemporaryDirectory() as td:
            proof,shape,text=fixture(td)
            original=json.loads(proof.read_text());original['geometry'][:3]=[7,27,13];b.write(proof,original)
            d=b.describe(proof)
            self.assertEqual(d['padding']['logical'],[13,27])
            layout=dict(kind='split-permutation',axis_factors=[[2,8],[2,16]],axis_order=[2,0,1,3])
            old=d['weights'][0]['walks'][0]
            new=dict(index=old['index'],offset=0,sizes=old['sizes'],strides=[256,128,16,1])
            candidate=dict(source_identity=d['source_identity'],weights=[dict(argument_index=1,layout=layout,walks=[new])])
            modified,receipt=b.rewrite(text,d,candidate,chunk_elements=17)
            values=np.zeros((16,32),dtype=np.uint16);values[:13,:27]=np.arange(1,352,dtype=np.uint16).reshape(13,27)
            values=values.reshape(-1)  # complete K/N padding remains part of BO
            packed=b.pack_bits(values,layout,shape)
            np.testing.assert_array_equal(packed[list(stream(new))],values[list(stream(old))])
            self.assertTrue(receipt['all_other_source_bytes_identical'])
            self.assertIn('func.func private @matmul()',modified)
            self.assertEqual(b.parse(text)[0],b.parse(modified)[0])
            bad=json.loads(json.dumps(candidate));bad['weights'][0]['walks'][0]['strides'][0]+=1
            with self.assertRaisesRegex(ValueError,'escapes|differs'):b.rewrite(text,d,bad)
            bad=json.loads(json.dumps(candidate));bad['weights'][0]['walks'][0]['sizes'][0]=1
            with self.assertRaisesRegex(ValueError,'loop domain'):b.rewrite(text,d,bad)
            bad=json.loads(json.dumps(candidate));bad['weights'][0]['walks']*=2
            with self.assertRaisesRegex(ValueError,'duplicate'):b.rewrite(text,d,bad)
            out=Path(td)/'out';r=b.materialize(proof,candidate,out,chunk_elements=19)
            self.assertFalse(r['compiled']);self.assertFalse(r['device_executed'])
            self.assertEqual(r['arithmetic_objects'],d['arithmetic_objects'])
            (Path(td)/'kernel.o').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):b.describe(proof)

    def test_generic_cli_conditional_domain_both_source_orders(self):
        cli=Path('/tmp/orbit-review-full-build/tools/orbit-layout-search/orbit-layout-search')
        if not cli.exists():self.skipTest('existing generic CLI unavailable')
        with tempfile.TemporaryDirectory() as td:
            for column in [False,True]:
                root=Path(td)/str(column);proof,shape,text=fixture(root,column)
                domain=b.propose(proof,cli,root/'domain',8);d=b.describe(proof)
                self.assertGreater(len(domain['groups'][0]['candidates']),1)
                for rank in range(len(domain['groups'][0]['candidates'])):
                    candidate=b.selected_candidate(d,domain,rank)
                    modified,_=b.rewrite(text,d,candidate,chunk_elements=31)
                    old=d['weights'][0]['walks'][0];new=candidate['weights'][0]['walks'][0]
                    raw=np.arange(512,dtype=np.uint16);packed=b.pack_bits(raw,candidate['weights'][0]['layout'],shape)
                    np.testing.assert_array_equal(packed[list(stream(new))],raw[list(stream(old))])
                with self.assertRaisesRegex(ValueError,'absent'):b.selected_candidate(d,domain,1000)
                changed=dict(d,source_identity='another-task')
                with self.assertRaisesRegex(ValueError,'another Task'):b.selected_candidate(changed,domain,0)

    def test_fail_closed_dynamic_and_bad_allocation(self):
        with tempfile.TemporaryDirectory() as td:
            proof,shape,text=fixture(td)
            with self.assertRaisesRegex(ValueError,'dynamic'):b.parse(text.replace('strides = [16, 256','strides = [%dynamic, 256'))
            with self.assertRaisesRegex(ValueError,'escapes'):b.parse(text.replace('offset = 0 len = 128 sizes = [2','offset = 512 len = 128 sizes = [2'))
            p=json.loads(proof.read_text());p['candidate']['replica_m']=4;b.write(proof,p)
            with self.assertRaisesRegex(ValueError,'whole-array'):b.describe(proof)

if __name__=='__main__':unittest.main()
