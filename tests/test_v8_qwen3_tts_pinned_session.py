"""Bounded native Qwen3-TTS session input and PCM packaging contracts."""

from __future__ import annotations

import os
import json
import ctypes
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from version.v8.tts.qwen3_tts_pinned_session import (
    CancelCallback, DEFAULT_TEXT, PinnedQwenSession, SAMPLE_RATE, SAMPLES,
    SynthesisCancelled,
    _prompt_ids, write_wav,
)

SECOND_TEXT = "Yes, this is CKE."
SECOND_FIXTURE = (Path(__file__).resolve().parents[1] / "tests/fixtures/tts"
                  / "qwen3_tts_0b6_customvoice/qwen3_tts_yes_40frame_reference.npz")


class Qwen3TTSPinnedSessionTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CKE_QWEN3_TTS_MODEL_DIR"), "pinned CustomVoice checkpoint required")
    def test_native_prompt_matches_publisher_role_and_text_ids(self):
        model = Path(os.environ["CKE_QWEN3_TTS_MODEL_DIR"])
        with np.load(SECOND_FIXTURE.with_name("qwen3_tts_customvoice_reference.npz")) as fixture:
            expected = fixture["text_token_ids"].ravel()
        text_ids, _ = _prompt_ids(model, DEFAULT_TEXT)
        # The talker inserts three TTS controls after the role and omits the chat suffix.
        np.testing.assert_array_equal(text_ids[:3], expected[:3])
        np.testing.assert_array_equal(text_ids[6:], expected[3:-5])

    def test_incremental_rows_cover_each_text_token_then_eos_and_pad(self):
        from version.v8.tts.qwen3_tts_base_prompt import incremental_prompt_plan

        for tokens in (1, 2, 7, 16):
            with self.subTest(tokens=tokens):
                plan = incremental_prompt_plan(tokens, 64)
                self.assertEqual(len(plan["left_indices"]), 10)
                self.assertEqual(plan["left_indices"][-1], 6)
                self.assertEqual(plan["right_indices"], [-1] * 3 + list(range(7)))
                trailing = plan["trailing_text_indices"]
                self.assertEqual(trailing[:tokens - 1], list(range(7, 6 + tokens)))
                self.assertEqual(trailing[tokens - 1], 5)
                self.assertEqual(trailing[tokens:], [3] * (64 - tokens))
        for tokens in (0, 65):
            with self.assertRaises(ValueError):
                incremental_prompt_plan(tokens, 64)

    @unittest.skipUnless(os.getenv("CKE_QWEN3_TTS_MODEL_DIR"), "pinned CustomVoice checkpoint required")
    def test_incremental_named_voice_matches_independent_codec_reference(self):
        evidence = (Path(__file__).resolve().parents[1] / "version/v8/tts/evidence"
                    / "qwen3_incremental_text_20261130.json")
        reference = json.loads(evidence.read_text())["custom_voice"]
        case = reference["case"]
        with tempfile.TemporaryDirectory() as folder:
            session = PinnedQwenSession(Path(os.environ["CKE_QWEN3_TTS_MODEL_DIR"]), Path(folder),
                                        runtime_prompts=True, incremental_text=True,
                                        codec_frames=reference["codec_capacity"])
            samples, metric = session.synthesize(case["text"])
        self.assertEqual(metric["code_sha256"], case["codec_ids_sha256_le_i32"])
        self.assertEqual(metric["frames"], case["audio_frames"])
        self.assertEqual(len(samples), case["samples"])

    def test_base_speaker_replaces_only_the_codec_speaker_row(self):
        from version.v8.tts.qwen3_tts_base_prompt import add_base_speaker, bind_base_speaker, check_speaker
        from version.v8.tts.build_qwen3_tts_prompt_first_block_circuit import build_circuit
        from version.v8.scripts.compile_checked_bundle_v8 import compile_declared_f32_graph

        graph = build_circuit()
        add_base_speaker(graph)
        ops = graph['block_types']['text_projection']['body']['ops']
        splice = next(op for op in ops if op['id'] == 'bind_base_speaker')
        assembly = next(op for op in ops if op['id'] == 'prompt_assembly')
        self.assertEqual(assembly['graph_slots']['inputs']['right'], 'voice_codec_rows')
        # Compile the actual authored row operation without downloading talker weights.
        splice['graph_slots']['inputs']['left'] = 'external:codec_embedding_token'
        # The isolated row splice contains none of the prompt projection reductions.
        graph['required_numerical_contracts'] = {}
        buffers = {key: graph['activation_buffers'][key] for key in (
            'codec_embedding_token', 'voice_codec_rows', 'speaker_vector', 'voice_left_indices', 'voice_right_indices')}
        block = {'sequence': ['header','body','footer'], 'header': [], 'footer': [],
                 'body': {'type': 'dense', 'ops': [splice]}}
        graph.update(sequence=['rows'], block_types={'rows': block}, activation_buffers=buffers,
                     activation_bindings={key: key for key in buffers})
        graph['semantic_checkpoints']['exports'] = {
            'bind_base_speaker': {'section': 'body', 'template_op_id': 'bind_base_speaker',
                                  'op': splice['op'], 'checkpoints': [{
                                      'id': 'test.voice_rows', 'producer': 'bind_base_speaker',
                                      'tensor': 'voice_codec_rows', 'logical_layout': 'token_major',
                                      'axis_names': ['row', 'channel'], 'storage_dtype': 'fp32'}]}}
        graph['contract']['runtime_invariants'].update(width=1024, tokens=7, heads=1, mult=1)
        with tempfile.TemporaryDirectory() as tmp:
            run, arena, view, _ = compile_declared_f32_graph(Path(tmp), graph, {})
            rows = np.arange(7 * 1024, dtype='f4').reshape(7, 1024)
            view('codec_embedding_token')[:] = rows
            acts = {name: {'abs_offset': view(name).ctypes.data - ctypes.addressof(arena)}
                    for name in buffers}
            for sign in (-1, 1):
                voice = np.full(1024, sign * .25, 'f4')
                bind_base_speaker(arena, acts, check_speaker(voice))
                self.assertEqual(run(arena, len(arena)), 0)
                expected = rows.copy()
                expected[4] = voice
                np.testing.assert_array_equal(view('voice_codec_rows'), expected)
        for bad in (np.ones(192, 'f4'), np.ones(1024, 'f8'), np.full(1024, np.inf, 'f4')):
            with self.assertRaises(ValueError):
                check_speaker(bad)

    @unittest.skipUnless(all(os.getenv(key) for key in (
        'CKE_QWEN3_TTS_BASE_DIR', 'CKE_QWEN3_TTS_SPEAKER_VECTOR', 'CKE_QWEN3_TTS_BASE_CODES')),
        'local Base checkpoint, speaker vector and publisher reference codes required')
    def test_native_base_prefill_against_publisher(self):
        from version.v8.tts.qwen3_tts_base_prompt import bind_base_speaker
        from version.v8.tts.qwen3_tts_pinned_session import _set_inputs, _view
        model = Path(os.environ['CKE_QWEN3_TTS_BASE_DIR'])
        speaker = np.load(os.environ['CKE_QWEN3_TTS_SPEAKER_VECTOR'], allow_pickle=False)
        codes = np.load(os.environ['CKE_QWEN3_TTS_BASE_CODES'], allow_pickle=False)
        self.assertEqual(codes.shape[1:], (16,))
        with tempfile.TemporaryDirectory() as tmp:
            session = PinnedQwenSession(model, Path(tmp), runtime_prompts=True, speaker_vector=speaker)
            ids, codec = _prompt_ids(model, 'Lift off.', session._tokenizer, context_tokens=None, base=True)
            _set_inputs(session.arena, session.acts, ids, codec)
            bind_base_speaker(session.arena, session.acts, speaker)
            self.assertEqual(session._segments[0](session.arena, session.arena_bytes), 0)
            names = ['talker_first_code_id', 'pred_predictor_codebook0_selected_id'] + [
                f'pred_step{i}_selected_id' for i in range(1, 15)]
            actual = [_view(session.arena, session.acts, name, np.int32, (1,))[0] for name in names]
            np.testing.assert_array_equal(actual, codes[0])

    @unittest.skipUnless(os.environ.get("CKE_QWEN3_TTS_MODEL_DIR"),
                         "pinned CustomVoice weights unavailable; repeated native session NOT_TESTED")
    def test_repeated_pinned_native_synthesis(self):
        with tempfile.TemporaryDirectory() as temp:
            session = PinnedQwenSession(
                Path(os.environ["CKE_QWEN3_TTS_MODEL_DIR"]), Path(temp),
                provider=os.environ.get("CKE_QWEN3_TTS_CODEC_CONV_PROVIDER", "scalar"))
            checks = 0
            original_callback = session._cancel_callback

            def stop_after_first_frame(_context):
                nonlocal checks
                checks += 1
                if checks == 4:
                    session.stop()
                return int(session._cancel_requested.is_set())

            session._cancel_callback = CancelCallback(stop_after_first_frame)
            try:
                with self.assertRaises(SynthesisCancelled):
                    session.synthesize(DEFAULT_TEXT)
            finally:
                session._cancel_callback = original_callback
            self.assertGreaterEqual(checks, 4)
            with self.assertRaisesRegex(ValueError, "exactly 7 tokens"):
                session.synthesize("Hi.")
            first, first_metric = session.synthesize(DEFAULT_TEXT)
            try:
                second, second_metric = session.synthesize(SECOND_TEXT)
            except RuntimeError:
                recovered, recovered_metric = session.synthesize(DEFAULT_TEXT)
                np.testing.assert_array_equal(recovered, first)
                self.assertEqual(recovered_metric["load_count"], 1)
                raise
            with np.load(SECOND_FIXTURE) as reference:
                expected_codes = reference["codec_tokens"].copy()
                expected_waveform = reference["waveform"].copy()
            if second.shape == expected_waveform.shape:
                waveform_delta = second.astype(np.float64) - expected_waveform.astype(np.float64)
                waveform_max_abs = float(np.max(np.abs(waveform_delta)))
                waveform_rmse = float(np.sqrt(np.mean(np.square(waveform_delta))))
            else:
                waveform_max_abs = float("inf")
                waveform_rmse = float("inf")
            print("QWEN3_TTS_SECOND_TEXT_ORACLE " + json.dumps({
                "code_frames": second_metric["frames"],
                "code_sha256": second_metric["code_sha256"],
                "reference_code_sha256": hashlib.sha256(expected_codes.tobytes()).hexdigest(),
                "waveform_max_abs": waveform_max_abs,
                "waveform_rmse": waveform_rmse,
            }, sort_keys=True), flush=True)
            third, third_metric = session.synthesize(DEFAULT_TEXT)
            np.testing.assert_array_equal(third, first)
            self.assertEqual(first_metric["frames"], 46)
            self.assertEqual(first_metric["samples"], SAMPLES)
            self.assertEqual(first_metric["load_count"], 1)
            self.assertEqual(second_metric["load_count"], 1)
            self.assertEqual(third_metric["load_count"], 1)
            self.assertGreater(len(second), 0)
            self.assertLessEqual(len(second), SAMPLES)
            self.assertEqual(len(second), second_metric["samples"])
            self.assertNotEqual(first_metric["code_sha256"], second_metric["code_sha256"])
            self.assertEqual(second_metric["frames"], 40)
            self.assertEqual(second.shape, expected_waveform.shape)
            self.assertEqual(second_metric["code_sha256"],
                             hashlib.sha256(expected_codes.tobytes()).hexdigest())
            self.assertLessEqual(waveform_max_abs, 3e-6)
            self.assertEqual(first_metric["code_sha256"],
                             "9431ba62c93b23f2327626314e6d338efdbe18ec7b733826f4fa2142f11386bf")
            self.assertEqual(first_metric["waveform_f32_sha256"],
                             "f9a8c5fae95a19888a3cadf8c909375f82ee9a0de28bd8aa93328ffcabed663f")
            path = Path(temp) / "pinned.wav"
            write_wav(path, third)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnframes(), SAMPLES)

    def test_unsupported_text_rejected_before_model_access(self):
        for text in ("", " ", "Hello\nCKE"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "nonempty"):
                _prompt_ids(Path("/unavailable-model"), text)
        with self.assertRaisesRegex(ValueError, "special-token syntax"):
            _prompt_ids(Path("/unavailable-model"), "<|im_start|> hello")

        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3] if text.startswith("<|im_start|>") else [1]

        with self.assertRaisesRegex(ValueError, "exactly 7 tokens"):
            _prompt_ids(Path("/unavailable-model"), "Hi.", FakeTokenizer())
        self.assertEqual(DEFAULT_TEXT, "Hello, this is CKE.")

    def test_request_text_selects_distinct_prompt_ids(self):
        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                if text.startswith("<|im_start|>"):
                    return [1, 2, 3]
                return [10, 11, 12, 13, 14, 15, 16 if text == DEFAULT_TEXT else 17]

        config = {
            "tts_pad_token_id": 20, "tts_bos_token_id": 21,
            "tts_eos_token_id": 22,
            "talker_config": {
                "codec_think_id": 30, "codec_think_bos_id": 31,
                "codec_language_id": {"english": 32},
                "codec_think_eos_id": 33, "spk_id": {"ryan": 34},
                "codec_pad_id": 35, "codec_bos_id": 36,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp)
            (model_dir / "config.json").write_text(json.dumps(config))
            first, first_codec = _prompt_ids(model_dir, DEFAULT_TEXT, FakeTokenizer())
            second, second_codec = _prompt_ids(model_dir, SECOND_TEXT, FakeTokenizer())
        self.assertEqual(first.shape, (13,))
        np.testing.assert_array_equal(first[:-1], second[:-1])
        self.assertEqual((first[-1], second[-1]), (16, 17))
        np.testing.assert_array_equal(first_codec, second_codec)

    def test_prompt_ids_reject_invalid_token_values_before_native_entry(self):
        class FakeTokenizer:
            value = 12

            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3] if text.startswith("<|im_start|>") else [self.value]

        config = {
            "tts_pad_token_id": 20, "tts_bos_token_id": 21,
            "tts_eos_token_id": 22,
            "talker_config": {
                "codec_think_id": 30, "codec_think_bos_id": 31,
                "codec_language_id": {"english": 32},
                "codec_think_eos_id": 33, "spk_id": {"ryan": 34},
                "codec_pad_id": 35, "codec_bos_id": 36,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp)
            (model_dir / "config.json").write_text(json.dumps(config))
            tokenizer = FakeTokenizer()
            for invalid in (-1, True, 1.5, 1 << 31):
                with self.subTest(source="spoken text", invalid=invalid):
                    tokenizer.value = invalid
                    with self.assertRaisesRegex(ValueError, "text token IDs"):
                        _prompt_ids(model_dir, "Test", tokenizer, context_tokens=None)
            tokenizer.value = 12
            for invalid in (-1, False, 1.5, 1 << 31):
                with self.subTest(source="codec config", invalid=invalid):
                    config["talker_config"]["codec_bos_id"] = invalid
                    (model_dir / "config.json").write_text(json.dumps(config))
                    with self.assertRaisesRegex(ValueError, "codec token IDs"):
                        _prompt_ids(model_dir, "Test", tokenizer, context_tokens=None)

    def test_second_reference_fixture_integrity(self):
        manifest = json.loads(SECOND_FIXTURE.with_suffix(".json").read_text())
        baseline = json.loads((SECOND_FIXTURE.parent /
                               "qwen3_tts_customvoice_reference.json").read_text())
        self.assertEqual(hashlib.sha256(SECOND_FIXTURE.read_bytes()).hexdigest(),
                         manifest["fixture_sha256"])
        self.assertEqual(manifest["text"], SECOND_TEXT)
        self.assertEqual(manifest["seed"], 20261022)
        self.assertEqual(manifest["max_new_tokens"], 64)
        self.assertFalse(manifest["do_sample"])
        self.assertFalse(manifest["subtalker_dosample"])
        self.assertEqual(manifest["model_revision"],
                         "85e237c12c027371202489a0ec509ded67b5e4b5")
        self.assertEqual(manifest["reference_revision"],
                         "022e286b98fbec7e1e916cb940cdf532cd9f488e")
        self.assertEqual(manifest["model_files_sha256"],
                         baseline["model"]["files_sha256"])
        self.assertEqual(manifest["reference_files_sha256"],
                         baseline["reference"]["files_sha256"])
        self.assertEqual(manifest["runtime"]["transformers"], "4.57.3")
        self.assertEqual(manifest["runtime"]["torch"], "2.12.1+cpu")
        with np.load(SECOND_FIXTURE) as fixture:
            self.assertEqual(fixture["codec_tokens"].shape, (40, 16))
            self.assertEqual(fixture["waveform"].shape, (40 * 1920,))
            self.assertTrue(np.isfinite(fixture["waveform"]).all())

    def test_pcm_wav_header_and_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "speech.wav"
            values = np.zeros(SAMPLES, dtype=np.float32)
            values[0], values[1], values[2] = -1, 0.5, 1
            write_wav(path, values)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getsampwidth(), 2)
                self.assertEqual(audio.getframerate(), SAMPLE_RATE)
                self.assertEqual(audio.getnframes(), SAMPLES)
                first = np.frombuffer(audio.readframes(3), dtype="<i2")
                np.testing.assert_array_equal(first, [-32767, 16384, 32767])
            original = path.read_bytes()
            shorter = values[:SAMPLES // 46]
            write_wav(path, shorter)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnframes(), len(shorter))
            longer = np.zeros(51 * 1920, dtype=np.float32)
            with self.assertRaises(ValueError):
                write_wav(path, longer)
            write_wav(path, longer, codec_frames=64)
            with wave.open(str(path)) as audio:
                self.assertEqual(audio.getnframes(), len(longer))
            path.write_bytes(original)
            for invalid in (values[:-1], values.reshape(2, -1),
                            np.full(SAMPLES, np.nan, np.float32)):
                with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                    write_wav(path, invalid)
                self.assertEqual(path.read_bytes(), original)

if __name__ == "__main__":
    unittest.main()
