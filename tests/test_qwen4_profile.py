"""CPU-only model dispatch regression tests; no weights or CUDA required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from model_profile import Profile


class ModelProfileDispatchTests(unittest.TestCase):
    def profile(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(config), encoding="utf-8")
            return Profile(tmp)

    def test_released_qwen4_fails_closed(self):
        for config in (
            {"model_type": "qwen4_moe"},
            {"model_type": "qwen4"},
            {"model_type": "qwen4_moe_text"},
            {"model_type": "wrapper", "text_config": {"model_type": "qwen4_moe"}},
            {"text_config": {"model_type": "qwen4_moe"}},
        ):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "native Qwen4 inference is not implemented"):
                    self.profile(config)

    def test_existing_families_unchanged(self):
        for model_type, family in (
            ("qwen4_exp", "qwen38-flash-next"),
            ("qwen4_exp_moe", "qwen38-flash-next"),
            ("qwen3_8", "qwen38-27b"),
            ("glm5_next", "glm53-flash"),
            ("gpt_oss", "gptoss"),
            ("inkling2", "inkling"),
        ):
            with self.subTest(model_type=model_type):
                self.assertEqual(self.profile({"model_type": model_type}).family, family)


if __name__ == "__main__":
    unittest.main()
