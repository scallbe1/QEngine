import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from plan_qwen4_pipeline import plan, GIB


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.tensors = {f"model.layers.{i}.weight": {"bytes": GIB} for i in range(40)}
        self.tensors.update({"model.embed.weight": {"bytes": GIB},
                             "model.head.weight": {"bytes": 2 * GIB},
                             "model.engram.weight": {"bytes": 38 * GIB},
                             "visual.weight": {"bytes": GIB}})
        self.rules = {"layer_prefix": "model.layers.", "rules": [
            {"prefix": "model.embed.", "target": "first"},
            {"prefix": "model.head.", "target": "last"},
            {"prefix": "model.engram.", "target": "host"},
            {"prefix": "visual.", "target": "deferred"},
        ]}

    def run_plan(self, capacities=None, reserves=None, host_budget=50 * GIB, kv=2):
        inventory = {"tensors": self.tensors, "tensor_count": len(self.tensors),
                     "total_bytes": sum(x["bytes"] for x in self.tensors.values())}
        return plan(inventory, self.rules, capacities or [24 * GIB] * 4,
                    reserves or [2 * GIB] * 4, host_budget, 1048576, kv)

    def test_every_byte_and_tensor_accounted(self):
        p = self.run_plan()
        self.assertTrue(p["fits_estimate"])
        self.assertEqual(sum(d["raw_trunk_kv_bytes"] for d in p["devices"]), 20 * GIB)
        self.assertEqual(p["host_weight_bytes"], 38 * GIB)
        self.assertEqual(p["deferred_bytes"], GIB)
        self.assertEqual(sum(d["weight_bytes"] for d in p["devices"]) +
                         p["host_weight_bytes"] + p["deferred_bytes"],
                         p["total_checkpoint_tensor_bytes"])
        names = [name for d in p["devices"] for name in d["tensor_names"]]
        names += list(p["host_tensors"]) + list(p["deferred_tensors"])
        self.assertCountEqual(names, self.tensors)
        self.assertEqual(p["devices"][0]["layer_start"], 0)
        self.assertEqual(p["devices"][-1]["layer_end_exclusive"], 40)
        for a, b in zip(p["devices"], p["devices"][1:]):
            self.assertEqual(a["layer_end_exclusive"], b["layer_start"])

    def test_one_byte_kv(self):
        self.assertEqual(sum(d["raw_trunk_kv_bytes"] for d in self.run_plan(kv=1)["devices"]),
                         10 * GIB)

    def test_uneven_gpu_budgets(self):
        p = self.run_plan(capacities=[16 * GIB, 24 * GIB, 24 * GIB, 24 * GIB])
        self.assertTrue(p["fits_estimate"])
        self.assertLess(p["devices"][0]["weight_bytes"], p["devices"][1]["weight_bytes"])

    def test_impossible_fit(self):
        p = self.run_plan(capacities=[10 * GIB] * 4)
        self.assertFalse(p["fits_estimate"])
        self.assertTrue(any(d["remaining_bytes"] < 0 for d in p["devices"]))

    def test_unknown_tensor(self):
        self.tensors["mtp.unmapped"] = {"bytes": GIB}
        with self.assertRaisesRegex(ValueError, "unassigned tensors"):
            self.run_plan()

    def test_overlapping_rule(self):
        self.rules["rules"].append({"prefix": "model.embed.weight", "target": "host"})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_plan()

    def test_host_limit(self):
        with self.assertRaisesRegex(ValueError, "host weight budget"):
            self.run_plan(host_budget=GIB)

    def test_missing_layer(self):
        del self.tensors["model.layers.17.weight"]
        with self.assertRaisesRegex(ValueError, "all 40"):
            self.run_plan()

    def test_unused_rule(self):
        self.rules["rules"].append({"prefix": "unused.", "target": "host"})
        with self.assertRaisesRegex(ValueError, "unused placement rules"):
            self.run_plan()


if __name__ == "__main__":
    unittest.main()
