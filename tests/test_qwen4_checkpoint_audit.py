import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inspect_qwen4_checkpoint import inspect, read_header


def shard(path, tensors, payload):
    header = json.dumps(tensors).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = {"model_type": "qwen4_moe", "text_config": {"hidden_size": 2048}}
        (self.root / "config.json").write_text(json.dumps(self.config))
        self.entry = {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}

    def test_inventory(self):
        shard(self.root / "model.safetensors", {"model.ngram.weight": self.entry}, b"1234")
        result = inspect(self.root)
        self.assertEqual(result["total_bytes"], 4)
        self.assertEqual(result["bytes_by_dtype"], {"BF16": 4})
        self.assertEqual(result["bytes_by_component"], {"ngram": 4})
        self.assertFalse(result["mismatches"])

    def test_shape_mismatch(self):
        self.config["text_config"]["hidden_size"] = 2560
        (self.root / "config.json").write_text(json.dumps(self.config))
        shard(self.root / "model.safetensors", {"weight": self.entry}, b"1234")
        self.assertEqual(inspect(self.root)["mismatches"]["hidden_size"]["actual"], 2560)

    def test_truncated_tensor(self):
        path = self.root / "model.safetensors"
        shard(path, {"weight": self.entry}, b"12")
        with self.assertRaisesRegex(ValueError, "invalid tensor span"):
            read_header(path)

    def test_wrong_shard(self):
        shard(self.root / "part.safetensors", {"wrong": self.entry}, b"1234")
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"right": "part.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "does not match index"):
            inspect(self.root)

    def test_index_traversal(self):
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"right": "../part.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "invalid shard name"):
            inspect(self.root)

    def test_overlap(self):
        path = self.root / "model.safetensors"
        shard(path, {"a": self.entry, "b": self.entry}, b"1234")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            read_header(path)


if __name__ == "__main__":
    unittest.main()
