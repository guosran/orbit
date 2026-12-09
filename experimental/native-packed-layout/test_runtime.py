#!/usr/bin/env python3
"""Tiny actual host-packing/upload-binding tests, with dispatch mocked only.

These are CPU unit properties, explicitly NOT NPU numerical/compile evidence.
"""
import unittest
from unittest.mock import patch
import numpy as np
import torch
import runtime


class Tests(unittest.TestCase):
    def test_packed_bits_reach_inherited_upload_abi_for_both_orders(self):
        for column in [False,True]:
            obj=object.__new__(runtime.PackedNativeMatrix)
            obj.layout_rank=1;obj.mode='npu';obj.candidate=dict(right_layout='column-major' if column else 'row-major')
            obj.packed_weights={};obj.stats=dict(packed_right_ns=0,right_preparation_ns=0,packed_right_copies=0,packed_right_bytes=0)
            shape=[32,16] if column else [16,32]
            factors=[[2,16],[2,8]] if column else [[2,8],[2,16]]
            layout=dict(kind='split-permutation',axis_factors=factors,axis_order=[2,0,1,3])
            obj.compile_shape=lambda *args: (None,dict(packing_layout=layout,physical_source_shape=shape))
            bits=np.arange(512,dtype=np.uint16)*127  # contains all BF16 categories, kept as bits
            b=torch.from_numpy(bits.copy()).view(torch.bfloat16).reshape(16,32)
            if column:b=b.T.contiguous().T
            expected_source=(b.T if column else b).contiguous().view(torch.uint16).numpy()
            expected=runtime.backend.pack_bits(expected_source,layout,shape)
            uploads=[]
            def raw(self,a,b,g):
                uploaded=(b.T if column else b).contiguous().view(torch.uint16).numpy().reshape(-1).copy()
                uploads.append(uploaded);return uploaded
            with patch.object(runtime.NativeMatrix,'_raw',raw):
                for _ in range(2):obj._raw(torch.zeros((8,16),dtype=torch.bfloat16),b,(8,32,16,8,32,16,8,16))
            for actual in uploads:np.testing.assert_array_equal(actual,expected)
            self.assertEqual(obj.stats['packed_right_copies'],1)
            self.assertEqual(obj.stats['packed_right_bytes'],1024)
            self.assertEqual(obj.stats['right_preparation_ns'],obj.stats['packed_right_ns'])
            self.assertIs(next(iter(obj.packed_weights.values()))[0],b)

    def test_actual_inherited_f32_four_product_grouping(self):
        obj=object.__new__(runtime.PackedNativeMatrix)
        obj.candidate=dict(l1_m=8,l1_n=16,l2_k=8,replica_m=1,replica_n=1,right_layout='row-major')
        obj.mode='cpu-emulation';obj.weights={};obj.events=[];obj.qualified=False
        obj.stats=dict(left_packing_ns=0,right_preparation_ns=0,host_recombine_ns=0,matrix_calls=0)
        calls=[];constants=[1e20,-1e20,3.,4.]
        def raw(a,b,g):
            calls.append((a.clone(),b.clone()))
            return torch.full((g[3],g[4]),constants[len(calls)-1],dtype=torch.float32)
        obj._raw=raw
        a=torch.arange(15,dtype=torch.float32).reshape(3,5)/7
        b=torch.arange(35,dtype=torch.float32).reshape(5,7)/11
        y=obj.matmul(a,b,'fixture')
        torch.testing.assert_close(y,torch.full((3,7),7.))
        self.assertEqual(len(calls),4)
        ah=torch.nn.functional.pad(a,(0,3,0,5)).to(torch.bfloat16)
        al=(torch.nn.functional.pad(a,(0,3,0,5))-ah.float()).to(torch.bfloat16)
        bh=torch.nn.functional.pad(b,(0,9,0,3)).to(torch.bfloat16)
        bl=(torch.nn.functional.pad(b,(0,9,0,3))-bh.float()).to(torch.bfloat16)
        for actual,expected in zip(calls,[(ah,bh),(ah,bl),(al,bh),(al,bl)]):
            for x,z in zip(actual,expected):self.assertTrue(torch.equal(x.view(torch.uint16),z.view(torch.uint16)))

    def test_four_product_order_and_recombination_inherited(self):
        # Proves no override of source F32 split/product/recombination or BF16 API.
        self.assertIs(runtime.PackedNativeMatrix.matmul,runtime.NativeMatrix.matmul)
        self.assertIs(runtime.PackedNativeMatrix.qualify,runtime.NativeMatrix.qualify)
        self.assertNotIn('matmul',runtime.PackedNativeMatrix.__dict__)

if __name__=='__main__':unittest.main()
