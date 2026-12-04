import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare_qwen4_activations import metrics, order
class TraceTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(metrics([1.,2.],[1.,2.]),(0.,0.,1.))
        self.assertAlmostEqual(metrics([1.,2.],[2.,4.])[1],1.)
        with self.assertRaises(ValueError):
            metrics([1.],[1.,2.])
    def test_order(self):
        names=["l_last-0.0.f32","hc_mixed-0.1.f32","hc_init.0.f32","linear_attn_out-0.0.f32","hc_mixed-0.0.f32"]
        self.assertEqual(sorted(names,key=order),[names[2],names[4],names[3],names[1],names[0]])
    def test_engram_order(self):
        names=["hc_mixed-1.0.f32","ple_gated_value-1.0.f32","ple_embd.0.f32","l_last-0.0.f32"]
        self.assertEqual(sorted(names,key=order),[names[3],names[2],names[1],names[0]])
if __name__=="__main__":
    unittest.main()
