import hashlib
import json
import unittest
from unittest.mock import patch

from scripts import audit_mtp_sources as audit


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.config = {"num_hidden_layers": 2, "hidden_size": 4}
        self.row = dict(
            width=4,
            layers=2,
            prefix="mtp.",
            tensors=1,
            signature=hashlib.sha256(b'[["mtp.fc","BF16",[4,8]]]').hexdigest(),
        )
        self.tensor = dict(dtype="BF16", shape=[4, 8], data_offsets=[0, 64])

    def test_release_pins(self):
        rows = json.loads(audit.SOURCES.read_text(), object_pairs_hook=audit.unique)
        self.assertEqual(len(rows), len({row["repo"] for row in rows}))
        for row in rows:
            self.assertRegex(row["revision"], r"^[a-f0-9]{40}$")
            self.assertRegex(row["signature"], r"^[a-f0-9]{64}$")
            self.assertGreater(row["tensors"], 0)

    def test_draft_settings_are_typed(self):
        row = dict(self.row, settings={"audio.count": 1})
        for count in (False, True, 2):
            with self.assertRaisesRegex(ValueError, "audio.count"):
                audit.validate(row, dict(self.config, audio={"count": count}), {"mtp.fc": self.tensor})
        self.assertEqual(audit.validate(row, dict(self.config, audio={"count": 1}), {"mtp.fc": self.tensor}),
                         {"BF16": 1})

    def test_corruptions(self):
        def check(entries):
            return audit.validate(self.row, self.config, entries)

        self.assertEqual(check({"mtp.fc": self.tensor}), {"BF16": 1})
        for entries in [
            {},
            {"mtp.other": self.tensor},
            {"mtp.fc": dict(self.tensor, shape=[8, 4])},
            {"mtp.fc": dict(self.tensor, data_offsets=[1, 64])},
            {"mtp.fc": dict(self.tensor, dtype="F32", data_offsets=[0, 128])},
        ]:
            with self.assertRaises(ValueError):
                check(entries)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.unique([("mtp.fc", 1), ("mtp.fc", 2)])

    def test_wrong_assistant(self):
        with self.assertRaisesRegex(ValueError, "width"):
            audit.validate(dict(self.row, prefix=""), dict(self.config, backbone_hidden_size=8), {})

    def test_index_must_agree_with_shard(self):
        index = {"weight_map": {"mtp.fc": "a.safetensors", "other": "b.safetensors"}}
        with patch.object(
            audit, "read", side_effect=[self.config, index, {"mtp.fc": self.tensor, "mtp.extra": self.tensor}]
        ):
            with self.assertRaisesRegex(ValueError, "misplaced"):
                audit.audit(self.row, None, False)
