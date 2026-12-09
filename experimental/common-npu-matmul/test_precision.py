import tempfile
from pathlib import Path
import unittest
from precision import inspect_llvm


CALL='%x = tail call noundef <32 x float> @llvm.aie2p.I512.I512.ACC1024.bf.mac.conf(<32 x bfloat> %a, <32 x bfloat> %b, <32 x float> %c, i32 60)'


class Precision(unittest.TestCase):
    def run_text(self,text):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'kernel.ll';path.write_text(text);return inspect_llvm([path])
    def test_actual_call_and_function_location(self):
        proof=self.run_text('define void @math() {\n'+CALL+'\n}\n')
        self.assertEqual(proof['call_instructions'][0]['line'],2)
        self.assertEqual(proof['call_instructions'][0]['function'],'math')
    def test_declaration_is_not_compute(self):
        with self.assertRaises(ValueError):self.run_text(CALL.replace('call','declare'))
    def test_other_precision_rejected(self):
        for change in [CALL.replace('bf.mac.conf','mac.conf'),CALL.replace('<32 x float>','<16 x float>',1),
                       CALL+'\ncall void @llvm.aie2p.to.bfp16()']:
            with self.assertRaises(ValueError):self.run_text('define void @math() {\n'+change+'\n}\n')


if __name__=='__main__':unittest.main()
