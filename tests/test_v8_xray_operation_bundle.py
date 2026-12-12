"""Operation replay packets reject stale or semantically inconsistent evidence."""

import ctypes
import ctypes.util
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from version.v8.scripts.xray_operation_bundle_v8 import BundleError, load_bundle, write_bundle
from version.v8.scripts.replay_audio_stft_bundle_v8 import validate_stft_bundle, replay


class TestReplayVerdict(unittest.TestCase):
    def test_equal_shape_wrong_role_and_signed_zero_fail_exact_edges(self):
        from version.v8.scripts.xray_operation_bundle_v8 import verify_edge

        key = np.array([[1, 2], [3, 4]], dtype=np.uint16)
        self.assertEqual(verify_edge("kv.key", key, key.copy()), hashlib.sha256(key.tobytes()).hexdigest())
        for other in (key[::-1], key.reshape(-1), key.astype(np.float32)):
            with self.assertRaisesRegex(BundleError, "kv.key"):
                verify_edge("kv.key", key, other)
        with self.assertRaisesRegex(BundleError, "signed_zero"):
            verify_edge("signed_zero", np.array([0.0]), np.array([-0.0]))

    def test_first_logical_index_across_byte_chunks(self):
        from version.v8.scripts.xray_operation_bundle_v8 import verify_edge

        produced = np.zeros((3, 16384), dtype="<u2").T
        consumed = produced.copy()
        consumed[12000, 1] = 256
        consumed[13000, 0] = 1
        with self.assertRaisesRegex(BundleError, r"index=\(12000, 1\), byte=1, produced=0x00, consumed=0x01"):
            verify_edge("decoder.cache", produced, consumed)

    def test_local_and_connected_differences_are_independent(self):
        from version.v8.scripts.xray_operation_bundle_v8 import replay_verdict

        self.assertEqual(replay_verdict(True, False, []), "local_arithmetic_differs")
        self.assertEqual(replay_verdict(False, True, ["value"]), "difference_already_present_at_input")
        self.assertEqual(replay_verdict(False, True, []), "insufficient_capture")
        self.assertEqual(replay_verdict(False, False, []), "outputs_match")


class GeneratedProjectionIsolationTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux loader maps")
    def test_bf16_projection_in_clean_process(self):
        from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
        from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

        # Midpoints on either side of an odd BF16 mantissa exercise round-to-nearest-even.
        weights = np.array([[0x3f80, 0x3b80], [0x3f81, 0x3b80]], dtype=np.uint16)
        config = dict(num_layers=1, embed_dim=2, num_heads=1, num_kv_heads=1, head_dim=2,
                      intermediate_size=2, context_length=1, max_seq_len=1,
                      activation_buffer_dtypes={"input": "bf16", "output": "bf16"})
        probe = """
import ctypes as C
from pathlib import Path
import sys
folder, offset, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
data = (folder / 'arena.bin').read_bytes()
storage = C.create_string_buffer(len(data) + 63)
address = (C.addressof(storage) + 63) & ~63
C.memmove(address, data, len(data))
entry = C.CDLL(str(folder / 'generated.so')).ck_xray_bf16_projection
entry.argtypes = [C.c_void_p, C.c_size_t]
for _ in range(2):
    assert entry(address, len(data)) == 0
    assert list((C.c_uint16 * 2).from_address(address + offset)) == [0x3f80, 0x3f82]
if mode == 'native':
    maps = Path('/proc/self/maps').read_text().lower()
    for name in ('libblas', 'libopenblas', 'libmkl', 'libdnnl', 'libtorch', 'libsleef', 'libblis'):
        assert name not in maps, name
"""
        with tempfile.TemporaryDirectory() as root:
            for mode in ("native", "blas"):
                env = {k: v for k, v in os.environ.items() if k not in (
                    "CK_BLAS_LIBRARY", "CK_MKL_LIBRARY", "CK_SLEEF_LIBRARY", "LD_PRELOAD")}
                graph = projection_graph(1, 2, 2)
                if mode == "blas":
                    library = ctypes.util.find_library("blas")
                    if not library or not hasattr(ctypes.CDLL(library), "dgemm_"):
                        continue  # Native isolation is mandatory even on hosts without LP64 BLAS.
                    env["CK_BLAS_LIBRARY"] = library
                    op = graph["block_types"]["block"]["body"]["ops"][0]
                    op["kernel"] = "linear_rows_bf16_blas_checked"
                    op["params"]["call_constants"]["work_elements"] = 8
                folder = Path(root) / mode
                folder.mkdir()
                _, arena, view, _ = compile_checked_weight_graph(
                    folder, graph, {"projection.weight": weights},
                    {"projection.weight": ([2, 2], "BF16")}, source_config=config)
                view("input", np.uint16)[:] = 0x3f80
                offset = view("output", np.uint16).ctypes.data - ctypes.addressof(arena)
                (folder / "arena.bin").write_bytes(bytes(arena))
                subprocess.run([sys.executable, "-I", "-S", "-c", probe, str(folder), str(offset), mode],
                               env=env, check=True)


class OperationBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runtime = self.root / "libtest.so"
        self.runtime.write_bytes(b"fixed test runtime")

    def tearDown(self):
        self.temp.cleanup()

    def bundle(self):
        return write_bundle(
            self.root / "bundle", operation="projection", provider="test_provider",
            contract="bf16_storage_fp32_compute", runtime=self.runtime,
            context={"layer": 0, "valid_rows": 2},
            tensors={
                "input": (np.array([0x3f80, 0x4000], dtype=np.uint16),
                          "bf16_bits", ("reduction",)),
                "packed_weight": (np.array([[0, 60, 128, 255]], dtype=np.uint8),
                                  "u8", ("channel", "packed_byte")),
                "output": (np.array([[1.0], [2.0]], dtype=np.float32),
                           "fp32", ("row", "channel")),
            },
        )

    def test_round_trip_and_byte_tampering(self):
        bundle = self.bundle()
        manifest, tensors = load_bundle(bundle)
        self.assertEqual(bundle.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(bundle.stat().st_mode & 0o777, 0o600)
        self.assertEqual((bundle.parent / 'input.bin').stat().st_mode & 0o777, 0o600)
        self.assertEqual(manifest["provider"], "test_provider")
        np.testing.assert_array_equal(tensors["input"], [0x3f80, 0x4000])
        self.assertEqual(tensors["packed_weight"].dtype, np.dtype("u1"))
        np.testing.assert_array_equal(tensors["packed_weight"], [[0, 60, 128, 255]])
        path = bundle.parent / "packed_weight.bin"
        changed = bytearray(path.read_bytes())
        changed[0] ^= 1
        path.write_bytes(changed)
        with self.assertRaisesRegex(BundleError, "tensor bytes changed"):
            load_bundle(bundle)

    def test_nonfinite_bf16_with_matching_digest_fails_replay(self):
        bundle = self.bundle()
        manifest = json.loads(bundle.read_bytes())
        payload = bundle.parent / "input.bin"
        for bits in (0x7f80, 0xff80, 0x7fc1):
            with self.subTest(bits=bits):
                raw = np.array([bits, 0], dtype="<u2").tobytes()
                payload.write_bytes(raw)
                manifest["tensors"]["input"]["sha256"] = hashlib.sha256(raw).hexdigest()
                bundle.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(BundleError, "input contains nonfinite BF16"):
                    load_bundle(bundle)

    def test_packed_storage_preserves_opaque_bytes(self):
        packed = np.arange(2 * 34, dtype=np.uint8).reshape(2, 34)
        packet = write_bundle(
            self.root / "packed", operation="projection", provider="test",
            contract="test_packed", runtime=self.runtime, context={},
            tensors={"weight": (packed, "u8", ("row", "packed_byte"))},
        )
        manifest, tensors = load_bundle(packet)
        self.assertEqual(manifest["tensors"]["weight"]["axes"], ["row", "packed_byte"])
        self.assertEqual(tensors["weight"].dtype, np.uint8)
        np.testing.assert_array_equal(tensors["weight"], packed)

    def test_fp64_latent_retains_values_between_fp32_numbers(self):
        latent = np.array([1.0, 1.0 + 2 ** -51], dtype=np.float64)
        packet = write_bundle(
            self.root / "latent", operation="ddpm_step", provider="test",
            contract="fp64", runtime=self.runtime, context={},
            tensors={"latent": (latent, "fp64", ("channel",))},
        )
        _, loaded = load_bundle(packet)
        self.assertEqual(loaded["latent"].dtype, np.float64)
        np.testing.assert_array_equal(loaded["latent"], latent)

    def test_stale_runtime_and_invalid_geometry(self):
        bundle = self.bundle()
        self.runtime.write_bytes(b"different runtime")
        with self.assertRaisesRegex(BundleError, "runtime library identity changed"):
            load_bundle(bundle)
        self.runtime.write_bytes(b"fixed test runtime")
        manifest = json.loads(bundle.read_text())
        manifest["tensors"]["output"]["shape"] = [3, 1]
        bundle.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(BundleError, "inconsistent byte extent"):
            load_bundle(bundle)

    def test_embedded_runtime_survives_packet_relocation(self):
        packet = write_bundle(
            self.root / 'embedded', operation='projection',
            provider='test_provider', contract='fp32', runtime=self.runtime,
            context={}, embed_runtime=True,
            tensors={'input': (np.array([1.], dtype=np.float32),
                               'fp32', ('channel',))})
        self.runtime.unlink()
        relocated = self.root / 'moved'
        shutil.move(str(packet.parent), relocated)
        manifest, _ = load_bundle(relocated / 'bundle.json')
        self.assertEqual(manifest['runtime']['path'], 'runtime.so')
        self.assertEqual((relocated / 'runtime.so').stat().st_mode & 0o777, 0o600)
        manifest['runtime']['path'] = '../libtest.so'
        (relocated / 'bundle.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(BundleError, 'invalid embedded runtime path'):
            load_bundle(relocated / 'bundle.json')

    def test_no_implicit_storage_cast_or_overwrite(self):
        with self.assertRaisesRegex(BundleError, "storage dtype"):
            write_bundle(
                self.root / "bad", operation="projection", provider="test_provider",
                contract="fp16", runtime=self.runtime, context={},
                tensors={"input": (np.array([1.0], dtype=np.float32),
                                   "fp16", ("channel",))},
            )
        bundle = self.bundle()
        with self.assertRaisesRegex(BundleError, "must be empty"):
            self.bundle()
        self.assertTrue(bundle.exists())

    def test_public_empty_packet_directory_rejected(self):
        directory = self.root / 'public'
        directory.mkdir(mode=0o755)
        os.chmod(directory, 0o755)
        with self.assertRaisesRegex(BundleError, 'must be private'):
            write_bundle(directory, operation='test', provider='test',
                         contract='test', runtime=self.runtime, context={},
                         tensors={'input': (np.array([1.], dtype=np.float32),
                                            'fp32', ('channel',))})

    def stft_bundle(self):
        fft, frames, stride = 20, 5, 7
        z = lambda shape: np.zeros(shape, dtype=np.float32)
        return write_bundle(
            self.root / "stft", operation="audio_stft_mag_phase_checked",
            provider="audio_stft_mag_phase_checked_f32",
            contract="audio_stft_mag_phase_direct_f64_accum_fp32",
            runtime=self.runtime,
            context={"samples_capacity": 20, "samples_count": 20,
                     "window_capacity": fft, "table_capacity": 220,
                     "output_capacity": 22 * stride, "output_stride": stride,
                     "scratch_capacity": 22 * frames, "n_fft": fft,
                     "hop": 5, "frames": frames, "state": "stateless",
                     "reference_identity": {"model_pin": "test", "code_pin": "test",
                                            "asset_sha256": {"config.json": "a" * 64}}},
            tensors={"samples": (z(20), "fp32", ("sample",)),
                     "reference_samples": (z(20), "fp32", ("sample",)),
                     "window": (z(20), "fp32", ("tap",)),
                     "cos_table": (z((11, 20)), "fp32", ("bin", "tap")),
                     "sin_table": (z((11, 20)), "fp32", ("bin", "tap")),
                     "cke_output": (z((22, stride)), "fp32",
                                    ("channel", "physical_frame")),
                     "reference_output": (z((22, frames)), "fp32",
                                          ("channel", "valid_frame"))})

    def test_stft_packet_validates_abi_before_library_load(self):
        packet = self.stft_bundle()
        validate_stft_bundle(packet)
        original = json.loads(packet.read_text())
        for location, value, message in (
                (("provider",), "wrong", "provider or numerical contract"),
                (("contract",), "wrong", "provider or numerical contract"),
                (("context", "frames"), 4, "length, stride or capacity"),
                (("context", "output_stride"), 4, "length, stride or capacity"),
                (("context", "state"), "dirty", "no recurrent or RNG state"),
                (("context", "reference_identity", "asset_sha256"), "test",
                 "lacks reference identity"),
                (("context", "reference_identity", "asset_sha256"), {},
                 "lacks reference identity"),
                (("context", "reference_identity", "asset_sha256"),
                 {"config.json": "invalid"}, "lacks reference identity"),
                (("tensors", "cke_output", "axes"), ["frame", "channel"],
                 "physical layout labels")):
            altered = json.loads(json.dumps(original))
            field = altered
            for key in location[:-1]:
                field = field[key]
            field[location[-1]] = value
            packet.write_text(json.dumps(altered))
            with self.assertRaisesRegex(BundleError, message):
                replay(packet)
        packet.write_text(json.dumps(original))
        validate_stft_bundle(packet)
        with self.assertRaisesRegex(BundleError, 'trusted runtime path'):
            replay(packet)
        different = self.root / 'different.so'
        different.write_bytes(b'not the captured library')
        with self.assertRaisesRegex(BundleError, 'chosen runtime differs'):
            replay(packet, runtime=different)


if __name__ == "__main__":
    unittest.main()
