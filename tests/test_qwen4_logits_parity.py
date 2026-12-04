import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_qwen4_logits import compare, metrics


class ParityTests(unittest.TestCase):
    def test_identical(self):
        m = metrics([1., 2., 3.], [1., 2., 3.], 2)
        self.assertAlmostEqual(m["kl_reference_to_candidate"], 0., places=14)
        self.assertEqual(m["rmse"], 0.)
        self.assertTrue(m["top1_match"])

    def test_uniform_shift(self):
        m = metrics([1., 2., 3.], [101., 102., 103.], 2)
        self.assertAlmostEqual(m["kl_reference_to_candidate"], 0., places=10)
        self.assertEqual(m["rmse"], 100.)
        self.assertAlmostEqual(m["centered_cosine"], 1.)

    def test_ranking_and_stability(self):
        m = metrics([10000., -10000., 0.], [-10000., 10000., 0.], 1)
        self.assertFalse(m["top1_match"])
        self.assertEqual(m["top_k_overlap"], 0.)
        self.assertTrue(math.isfinite(m["kl_reference_to_candidate"]))
        self.assertEqual(metrics([1., 1.], [1., 1.], 1)["reference_top1"], 0)
        with self.assertRaises(ValueError):
            metrics([float("nan")], [0.], 1)

    def test_trace(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.bin", Path(d) / "b.bin"
            a.write_bytes(struct.pack("<6f", 1, 2, 3, 3, 2, 1))
            b.write_bytes(struct.pack("<6f", 1, 2, 3, 1, 2, 3))
            r = compare(a, b, 3, 2)
            self.assertEqual(r["row_count"], 2)
            self.assertEqual(r["top1_agreement"], 0.5)
            b.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                compare(a, b, 3, 2)


if __name__ == "__main__":
    unittest.main()
