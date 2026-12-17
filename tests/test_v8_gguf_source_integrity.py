"""Exercise the public GGUF conversion boundary without downloading weights."""
from io import BytesIO
import json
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
        if isinstance(value, str):
            header += name(key) + struct.pack("<I", 8) + name(value)
        else:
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


    def test_dense_bf16_weights_keep_their_storage_dtype(self):
        return self._check_dense_storage(30, "bf16")

    def test_dense_f16_weights_are_widened_to_match_the_manifest(self):
        return self._check_dense_storage(1, "fp32")

    def _check_dense_storage(self, source_type, runtime_type):
        tensors = [
            ("token_embd.weight", (8, 8), source_type),
            ("output.weight", (8, 8), source_type),
            ("output_norm.weight", (8,), 0),
            ("blk.0.attn_norm.weight", (8,), 0),
            ("blk.0.ffn_norm.weight", (8,), 0),
            ("blk.0.attn_q.weight", (8, 8), source_type),
            ("blk.0.attn_k.weight", (8, 8), source_type),
            ("blk.0.attn_v.weight", (8, 8), source_type),
            ("blk.0.attn_output.weight", (8, 8), source_type),
            ("blk.0.ffn_gate.weight", (8, 16), source_type),
            ("blk.0.ffn_up.weight", (8, 16), source_type),
            ("blk.0.ffn_down.weight", (16, 8), source_type),
        ]
        offsets = [(tensor, dims, dtype, i * 256)
                   for i, (tensor, dims, dtype) in enumerate(tensors)]
        meta = [
            ("general.architecture", "llama"),
            ("llama.block_count", 1),
            ("llama.context_length", 16),
            ("llama.embedding_length", 8),
            ("llama.feed_forward_length", 16),
            ("llama.attention.head_count", 2),
            ("llama.attention.head_count_kv", 2),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            result = self.run_cli(
                root, fixture(offsets, meta, payload_bytes=len(tensors) * 256),
                "--output", str(root / "weights.bump"), "--manifest-out", str(manifest),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            dtypes = {entry["name"]: entry["dtype"].lower()
                      for entry in json.loads(manifest.read_text())["entries"]}
            for key in ("token_emb", "output.weight", "layer.0.wq", "layer.0.wk", "layer.0.wv",
                        "layer.0.wo", "layer.0.w1", "layer.0.w2"):
                self.assertEqual(dtypes[key], runtime_type, key)
            summary = json.loads(manifest.read_text())["quant_summary"]
            self.assertEqual(summary["token_emb"], runtime_type)
            self.assertEqual(summary["lm_head"], runtime_type)
            self.assertEqual(set(summary["layer.0"].values()), {runtime_type})
            self.assertEqual(dtypes["layer.0.ln1_gamma"], "fp32")

    def test_bf16_widening_preserves_the_fp32_bit_pattern(self):
        from version.v8.scripts import convert_gguf_to_bump_v8 as converter

        words = (0x3F80, 0xBF81, 0x0001, 0x8000)
        source = BytesIO(struct.pack("<4H", *words))
        output = BytesIO()
        converter.copy_16bit_to_f32_stream(
            source, 0, len(words), converter.HashingWriter(output), 2, bf16=True,
        )
        self.assertEqual(output.getvalue(), struct.pack("<4I", *(word << 16 for word in words)))


    def test_q8_0_projection_widening_preserves_signed_weights(self):
        from version.v8.scripts import convert_gguf_to_bump_v8 as converter

        quant = tuple(range(-16, 16))
        payload = struct.pack("<e32be32b", 0.25, *quant, 2.0, *reversed(quant))
        output = BytesIO()
        converter.copy_q8_0_to_f32_stream(
            BytesIO(b"prefix" + payload), 6, 64, converter.HashingWriter(output),
        )
        expected = [0.25 * value for value in quant] + [2.0 * value for value in reversed(quant)]
        self.assertEqual(struct.unpack("<64f", output.getvalue()), tuple(expected))
        for count, raw, error in (
            (63, payload, "complete 32-element blocks"),
            (64, payload[:-1], "Unexpected EOF"),
        ):
            with self.subTest(count=count), self.assertRaisesRegex(converter.GGUFError, error):
                converter.copy_q8_0_to_f32_stream(
                    BytesIO(raw), 0, count, converter.HashingWriter(BytesIO()),
                )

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
