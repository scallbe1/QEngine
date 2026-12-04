import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bind_qwen4_checkpoint import requirements, bind


def inventory(specs):
    tensors = {s["tensor"]: {"dtype": s["dtype"], "shape": s["shape"],
                              "bytes": math.prod(s["shape"]) * 2}
               for s in specs.values()}
    return {"model_type": "qwen4_moe", "mismatches": {}, "quantization_config": None,
            "tensor_count": len(tensors), "total_bytes": sum(t["bytes"] for t in tensors.values()),
            "tensors": tensors}


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.specs = requirements("model.language_model.", "fused", 1, 2048, False)
        self.audit = inventory(self.specs)

    def test_candidate_inventory(self):
        result = bind(self.audit, self.specs, [])
        self.assertTrue(result["validated_trunk_headers"])
        self.assertFalse(result["inference_verified"])
        self.assertEqual(result["bound_source_bytes"], self.audit["total_bytes"])
        self.assertEqual(result["bindings"]["layers.3.q_gate"]["shape"], [8192, 2048])
        self.assertEqual(result["bindings"]["layers.0.qkv"]["shape"], [8192, 2048])

    def test_wrong_dtype_and_shape(self):
        name = self.specs["layers.0.A_log"]["tensor"]
        self.audit["tensors"][name]["dtype"] = "F16"
        self.assertFalse(bind(self.audit, self.specs, [])["validated_trunk_headers"])
        self.audit["tensors"][name]["dtype"] = "BF16"
        self.audit["tensors"][name]["shape"] = [16, 2]
        self.assertFalse(bind(self.audit, self.specs, [])["validated_trunk_headers"])

    def test_unknown_and_explicit_deferral(self):
        self.audit["tensors"]["mtp.test"] = {"shape": [1], "dtype": "BF16", "bytes": 2}
        self.audit["tensor_count"] += 1
        self.audit["total_bytes"] += 2
        self.assertFalse(bind(self.audit, self.specs, [])["validated_trunk_headers"])
        r = bind(self.audit, self.specs, ["mtp."])
        self.assertTrue(r["validated_trunk_headers"])
        self.assertEqual(r["deferred_bytes"], 2)
        self.assertFalse(bind(self.audit, self.specs, ["mtp.", "mtp.test"])["validated_trunk_headers"])

    def test_explicit_tied_head(self):
        specs = requirements("model.", "fused", 1, 2048, True)
        audit = inventory(specs)
        r = bind(audit, specs, [])
        self.assertTrue(r["validated_trunk_headers"])
        self.assertEqual(r["bound_source_bytes"], audit["total_bytes"])

    def test_separate_experts(self):
        specs = requirements("model.", "separate", 1, 2048, False)
        self.assertIn("layers.39.experts.255.down", specs)
        self.assertTrue(bind(inventory(specs), specs, [])["validated_trunk_headers"])

    def test_quantization_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["quantization_config"] = {"method": "int4"}
        with self.assertRaises(ValueError):
            bind(audit, self.specs, [])


if __name__ == "__main__":
    unittest.main()
