"""Clef 2 release identity, importer and supplied-feature training contracts."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from version.v8.decision import package_clef_head as pack
from version.v8.decision.training_package import sha

FIXTURE = pack.ROOT / "tests/fixtures/decision/clef2"
PIN = json.loads((FIXTURE / "identity.json").read_text())


class Clef2Package(unittest.TestCase):
    def test_pinned_contract(self):
        for filename, field in (("config", "config"), ("joint_head_config", "joint_head_config")):
            self.assertEqual(sha(FIXTURE / (filename + ".json")), PIN[field + "_sha256"])
        config = json.loads((FIXTURE / "config.json").read_text())
        head = json.loads((FIXTURE / "joint_head_config.json").read_text())
        self.assertEqual(head["hidden_size"], config["text_config"]["hidden_size"])
        self.assertEqual((head["layers"], head["routing_layers"], head["heads"]), (4, 2, 16))
        self.assertEqual(config["model_type"], "qwen4_moe")

    def test_wrong_head_fails_before_decode(self):
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            pack.load_clef2_head(b"wrong", None, PIN["revision"])

    def test_invalid_dataset_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = folder / "dataset.json"
            dataset.write_text(json.dumps(dict(
                geometry=dict(tokens=6, questions=2, options=3),
                records=[dict(asset=dict(file="../bad.npz"))] * 2,
                backbone_id="test", backbone_revision="1"*40, tokenizer_revision="2"*40,
            )))
            with self.assertRaisesRegex(ValueError, "local feature archive"):
                pack.prepare_clef2_training(folder / "out", {}, {}, dataset, PIN["revision"])
            self.assertFalse((folder / "out").exists())

    def test_released_conversion(self):
        path = os.getenv("CKE_CLEF2_HEAD_PATH")
        if not path:
            self.skipTest("set CKE_CLEF2_HEAD_PATH to the released safetensors file")
        from safetensors.torch import load_file
        import numpy as np
        payload = Path(path).read_bytes()
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            pack.load_clef2_head(payload, None, "0"*40)
        with self.assertRaisesRegex(ValueError, "embedding"):
            pack.load_clef2_head(payload, np.zeros((16, 4096), "f4"), PIN["revision"])
        raw, geometry = pack.load_clef2_head(payload, np.zeros((16, 2048), "f4"), PIN["revision"])
        self.assertEqual(geometry["channels"], 2048)
        state = load_file(path)
        self.assertEqual(len(state), 122)
        self.assertEqual(sum(t.numel() for t in state.values()), 109175812)
        for name, tensor in state.items():
            np.testing.assert_array_equal(raw[name], tensor.float().numpy())
