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

    def test_nested_schedule_and_single_shard(self):
        text = dict(hidden_size=4, schedule=["attention", "mamba"], num_mtp_layers=1)
        row = dict(self.row, text_key="llm_config", layer_schedule="schedule",
                   single_file=True, settings={"llm_config.num_mtp_layers": 1})
        config = {"llm_config": text}
        header = {"__metadata__": {}, "target.weight": {}, "mtp.fc": self.tensor}
        with patch.object(audit, "read", side_effect=[config, header]):
            self.assertEqual(audit.audit(row, None, False), {"BF16": 1})
        text["num_hidden_layers"] = 3
        with self.assertRaisesRegex(ValueError, "conflicting backbone"):
            audit.validate_config(row, config)
        text.update(num_hidden_layers=2, num_mtp_layers=True)
        with self.assertRaisesRegex(ValueError, "incompatible MTP"):
            audit.validate(row, config, {"mtp.fc": self.tensor})

    def test_release_pins(self):
        rows = json.loads(audit.SOURCES.read_text(), object_pairs_hook=audit.unique)
        self.assertEqual(len(rows), len({row["repo"] for row in rows}))
        for row in rows:
            self.assertRegex(row["revision"], r"^[a-f0-9]{40}$")
            self.assertRegex(row["signature"], r"^[a-f0-9]{64}$")
            self.assertGreater(row["tensors"], 0)
            self.assertTrue(row["model_type"])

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


class LocalCompanionTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "draft.safetensors"
        self.source = self.root / "model.safetensors"
        self.config = {"num_hidden_layers": 2, "hidden_size": 4, "mtp_num_hidden_layers": 1}
        (self.root / "config.json").write_text(json.dumps(self.config))
        self.row = dict(
            repo="fixture", revision="a" * 40, layers=2, width=4, prefix="mtp.", tensors=1,
            settings={"mtp_num_hidden_layers": 1},
            signature=hashlib.sha256(b'[["mtp.fc","BF16",[4,8]]]').hexdigest(),
        )
        self.base = dict(dtype="BF16", shape=[4], data_offsets=[0, 8])
        self.draft = dict(dtype="BF16", shape=[4, 8], data_offsets=[8, 72])

    def write(self, entries, length=72):
        raw = json.dumps(entries).encode()
        raw += b" " * (-len(raw) % 8)
        self.source.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(range(length)))

    def test_config_alone_is_missing_and_export_fails(self):
        import sys
        from contextlib import redirect_stdout
        from io import StringIO

        self.write({"model.layers.0.norm": self.base}, 8)
        before = self.source.read_bytes()
        argv = ["audit", "--repo", "Qwen/Qwen3.5-4B", "--checkpoint", str(self.root)]
        row = dict(self.row, repo=argv[2])
        contracts = self.root / "contracts.json"
        contracts.write_text(json.dumps([row]))
        with patch.object(audit, "SOURCES", contracts):
            for extra, expected in [([], 0), (["--companion-out", str(self.output)], 1)]:
                with patch.object(sys, "argv", argv + extra), redirect_stdout(StringIO()) as stream:
                    self.assertEqual(audit.main(), expected)
                    self.assertEqual(json.loads(stream.getvalue())["status"], "missing")
        self.assertFalse(self.output.exists())
        self.assertEqual(before, self.source.read_bytes())

    def test_canonical_alias_and_byte_preservation(self):
        self.write({"model.layers.0.norm": self.base, "model.mtp.fc": self.draft})
        original = self.source.read_bytes()
        result = audit.inspect_local(self.row, self.root, self.output)
        self.assertEqual(result["status"], "detected")
        self.assertEqual(result["execution"], "unverified")
        self.assertTrue(result["preserved"])
        data = self.output.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), result["sha256"])
        end = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:end])
        self.assertEqual(set(header), {"__metadata__", "mtp.fc"})
        self.assertEqual(header["mtp.fc"], dict(self.draft, data_offsets=[0, 64]))
        self.assertEqual(data[end:], original[-64:])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(audit.inspect_local(self.row, self.root, self.output)["status"], "export_failed")
        self.assertEqual(self.output.read_bytes(), data)

    def test_two_shards_preserve_storage_order_and_skip_base(self):
        self.write({"base": self.base, "mtp.fc": self.draft})
        self.source.rename(self.root / "z.safetensors")
        self.write({"mtp.bias": self.base}, 8)
        self.source.rename(self.root / "a.safetensors")
        mapping = {"mtp.fc": "z.safetensors", "mtp.bias": "a.safetensors", "base": "z.safetensors"}
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        row = dict(self.row, tensors=2, signature=hashlib.sha256(
            b'[["mtp.bias","BF16",[4]],["mtp.fc","BF16",[4,8]]]'
        ).hexdigest())
        report = audit.inspect_local(row, self.root, self.output)
        self.assertEqual(report["status"], "detected")
        data = self.output.read_bytes()
        end = 8 + int.from_bytes(data[:8], "little")
        self.assertEqual(data[end:], bytes(range(72)))
        header = json.loads(data[8:end])
        self.assertEqual(header["mtp.bias"], self.base)
        self.assertEqual(header["mtp.fc"], self.draft)
        self.assertNotIn("base", header)

    def test_wrong_architecture_or_settings_cannot_export(self):
        self.write({"base": self.base, "mtp.fc": self.draft})
        for row in (dict(self.row, model_type="other"), dict(self.row, settings={"mtp_num_hidden_layers": 2})):
            self.assertEqual(audit.inspect_local(row, self.root, self.output)["status"], "incompatible")
            self.assertFalse(self.output.exists())

    def test_bad_storage_or_contract_cannot_export(self):
        for draft, size in (
            (dict(self.draft, data_offsets=[0, 64]), 64),
            (self.draft, 71),
            (dict(self.draft, dtype="F32", data_offsets=[8, 136]), 136),
            (dict(self.draft, shape=[8, 4]), 72),
        ):
            with self.subTest(draft=draft, size=size):
                self.write({"base": self.base, "mtp.fc": draft}, size)
                report = audit.inspect_local(self.row, self.root, self.output)
                self.assertEqual(report["status"], "incompatible")
                self.assertFalse(self.output.exists())

    def test_bad_index_or_duplicate_alias_cannot_export(self):
        self.write({"base": self.base, "mtp.fc": self.draft,
                    "model.mtp.fc": dict(self.draft, data_offsets=[72, 136])}, 136)
        self.assertIn("duplicate", audit.inspect_local(self.row, self.root)["error"])
        self.write({"base": self.base, "mtp.fc": self.draft})
        for names in (["base"], ["base", "mtp.fc", "model.mtp.fc"]):
            mapping = {name: self.source.name for name in names}
            (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            self.assertEqual(audit.inspect_local(self.row, self.root, self.output)["status"], "incompatible")
            self.assertFalse(self.output.exists())

    def test_discovery_cli_is_read_only_and_separates_weights_from_execution(self):
        import subprocess

        runner = audit.SOURCES.parents[1] / "scripts/cks-v8-run"

        def discover(*args, status=0):
            result = subprocess.run([runner, "discover", *args], cwd=self.root, capture_output=True, text=True)
            self.assertEqual(result.returncode, status, result.stderr)
            return result.stdout

        self.assertIn("## Discovery", discover())
        contracts = [json.loads(line) for line in discover("mtp").splitlines()]
        self.assertEqual(len(contracts), len(json.loads(audit.SOURCES.read_text())))
        self.assertTrue(all(r["status"] == "uninspected" and r["execution"] == "unverified" for r in contracts))
        args = ("mtp", "--repo", "Qwen/Qwen3.5-4B", "--checkpoint", str(self.root))
        self.write({"base": self.base}, 8)
        config = dict(model_type="qwen3_5", text_config=dict(hidden_size=2560, num_hidden_layers=32,
                      mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False))
        (self.root / "config.json").write_text(json.dumps(config))
        report = json.loads(discover(*args))
        self.assertEqual(report["status"], "missing")
        self.assertEqual(report["execution"], "unverified")
        self.write({"base": self.base, "mtp.fc": self.draft})
        self.assertEqual(json.loads(discover(*args, status=1))["status"], "incompatible")
        discover(*args, "--companion-out", str(self.output), status=2)
        discover("mtp", "--fetch", status=2)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"model.safetensors", "config.json"})
