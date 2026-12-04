"""Exercise the public GGUF conversion boundary without downloading weights."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "version/v8/scripts/convert_gguf_to_bump_v8.py"


def name(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def fixture(entries, metadata=(), payload_bytes=192):
    header = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(metadata))
    for key, value in metadata:
        header += name(key) + struct.pack("<II", 4, value)
    for key, dims, dtype, offset in entries:
        header += name(key) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", dtype, offset)
    return header + bytes(-len(header) % 32 + payload_bytes)


class GGUFSourceIntegrityTests(unittest.TestCase):
    def run_cli(self, root, blob, *options):
        src = root / "source.gguf"
        src.write_bytes(blob)
        return subprocess.run([sys.executable, str(SCRIPT), "--gguf", str(src), *options],
                              capture_output=True, text=True)

    def test_directory_and_mixed_payload(self):
        # One 256-value Q4_K block occupies 144 bytes; next aligned start is 160.
        weight = ("projection", (256,), 12, 0)
        bias = ("bias", (8,), 0, 160)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for blob, message in [
                (fixture([weight, bias], [("general.alignment", 32)] * 2), "duplicate GGUF metadata key"),
                (fixture([weight, bias], [("general.alignment", 0)]), "invalid GGUF alignment"),
                (fixture([weight, bias], [("split.count", 2)]), "split GGUF"),
                (fixture([weight, weight]), "duplicate tensor name"),
                (fixture([weight, ("bias", (8,), 0, 128)]), "projection: payload overlaps bias"),
                (fixture([weight, ("bias", (8,), 0, 161)]), "bias: misaligned"),
                (fixture([("projection", (255,), 12, 0)]), "projection: Q4_K requires"),
                (fixture([weight, bias], payload_bytes=191), "bias: truncated"),
            ]:
                with self.subTest(message=message):
                    out = root / "output.bump"
                    result = self.run_cli(root, blob, "--output", str(out))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertFalse(out.exists())
            full = self.run_cli(root, fixture([bias, weight]), "--inspect", "--check-payload")
            self.assertEqual(full.returncode, 0, full.stderr)
            header = fixture([weight, bias], payload_bytes=0)
            self.assertEqual(self.run_cli(root, header, "--inspect").returncode, 0)
            strict = self.run_cli(root, header, "--inspect", "--check-payload")
            self.assertNotEqual(strict.returncode, 0)
            self.assertIn("truncated", strict.stderr)


    def test_q3_k_directory_checks_full_rank_three_payload(self):
        weight = ("expert_gate", (256, 2, 3), 11, 0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for entries, size, message in [
                ([weight], 660, None),
                ([weight], 659, "expert_gate: truncated"),
                ([weight, ("bias", (8,), 0, 640)], 672, "expert_gate: payload overlaps bias"),
                ([("expert_gate", (255, 2, 3), 11, 0)], 660, "expert_gate: Q3_K requires"),
            ]:
                with self.subTest(message=message):
                    result = self.run_cli(root, fixture(entries, payload_bytes=size),
                                          "--inspect", "--check-payload")
                    if message:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(message, result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cohere_component_uses_the_same_directory_checks(self):
        from version.v8.scripts import convert_cohere_transcribe_gguf_to_bump_v8 as cohere
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "audio.gguf"
            tensor = ("dec.emb.weight", (8,), 0, 0)
            src.write_bytes(fixture([tensor, tensor]))
            with self.assertRaisesRegex(cohere.c.GGUFError, "duplicate tensor name: dec.emb.weight"):
                cohere.parse_gguf(src)
