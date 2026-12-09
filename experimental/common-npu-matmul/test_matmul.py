"""CPU-only checks; no mock measurements or NPU performance claims."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from matmul import Matrix,BASELINE,split,candidate_space
from native import validate


class Contract(unittest.TestCase):
    def test_exact_bf16(self):
        torch.manual_seed(19)
        a=torch.randn(17,33).to(torch.bfloat16).float()
        b=torch.randn(33,29).to(torch.bfloat16).float()
        for layout in ['row-major','column-major']:
            with tempfile.TemporaryDirectory() as d:
                m=Matrix({**BASELINE,'right_layout':layout},d,mode='cpu-emulation')
                torch.testing.assert_close(m.matmul(a,b,'static'),a@b,atol=1e-5,rtol=1e-5)
                self.assertEqual(m.stats['native_launches'],0)
                m.finish()

    def test_float_reconstruction_and_batch(self):
        torch.manual_seed(31);a=torch.randn(2,19,127);b=torch.randn(127,71)*.02
        with tempfile.TemporaryDirectory() as d:
            m=Matrix(BASELINE,d,mode='cpu-emulation')
            y=m.matmul(a,b,'weight')
            torch.testing.assert_close(y,a@b,atol=5e-5,rtol=5e-5)
            self.assertEqual(y.shape,(2,19,71))
            m.matmul(a,b,'weight');self.assertEqual(len(m.weights),1)

    def test_no_source_dtype_change_or_invalid_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            m=Matrix(BASELINE,d,mode='cpu-emulation')
            with self.assertRaises(ValueError):m.matmul(torch.ones(16,16,dtype=torch.bfloat16),torch.ones(16,16),'x')
        for change in [dict(replica_m=8),dict(replica_n=3),dict(l1_n=8),dict(l2_k=True),dict(right_layout='fake')]:
            with self.assertRaises(ValueError):validate({**BASELINE,**change})

    def test_bf16_source_column_view_has_no_f32_copy(self):
        a=torch.randn(16,32).to(torch.bfloat16);weight=torch.randn(32,32).to(torch.bfloat16);b=weight.T
        with tempfile.TemporaryDirectory() as d:
            m=Matrix({**BASELINE,'right_layout':'column-major'},d,mode='cpu-emulation')
            torch.testing.assert_close(m.matmul(a,b,'original-weight'),a.float()@b.float())
            source,packed=next(iter(m.weights.values()))
            self.assertEqual(packed.data_ptr(),weight.data_ptr())
            self.assertEqual(packed.dtype,torch.bfloat16)
            self.assertEqual(m.stats['bf16_single_product_calls'],1)

    def test_source_only_space_minimum_and_distinct_controls(self):
        s=candidate_space([(128,11008,2048),(128,2048,11008)],32,'column-major')
        self.assertEqual(s['baseline'],{**BASELINE,'right_layout':'column-major'})
        self.assertEqual(s['task_candidates'][0]['parameters']['replica_m'],1)
        self.assertFalse(s['prior_winner_used'])
        for row in s['task_candidates']:validate({**row['parameters'],'right_layout':'row-major'})

    def test_nonterminal_wait_retains_owners_until_drain(self):
        with tempfile.TemporaryDirectory() as d:
            m=Matrix(BASELINE,d,mode='cpu-emulation')
            rt=SimpleNamespace(ert_cmd_state=SimpleNamespace(ERT_CMD_STATE_COMPLETED='completed'))
            self.assertFalse(m._terminal(rt,None))
            class Run:
                calls=0
                def wait(self,timeout):
                    self.calls+=1
                    assert m.active is not None and 'owners' in m.contexts
                    if self.calls==1:raise RuntimeError('nonterminal wait error')
                    return 'completed'
                def state(self):return 'running'
            run=Run();m.active=(rt,object(),object(),object(),object(),[],run)
            m.contexts['owners']=m.active
            with patch('native.time.sleep'):m.close()
            self.assertIsNone(m.active);self.assertEqual(m.contexts,{})
            self.assertEqual(run.calls,2)


if __name__=='__main__':unittest.main()
