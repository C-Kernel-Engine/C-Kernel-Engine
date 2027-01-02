"""Reject unbound arithmetic even when a WAV frontend still returns text."""
import copy
import unittest

from version.v8.scripts import audit_frontend_ownership_v8 as audit


class HeaderContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contracts = audit.resolver.load_json(audit.resolver.DEFAULT_CONTRACTS)
        cls.catalog = audit.resolver.load_kernel_capabilities(contracts=cls.contracts)
        cls.source = audit.resolver.load_json(audit.V8 / "circuits/cohere_asr_v2.json")

    def test_graph_headers(self):
        plans = audit.inventory()
        for name in ("whisper_audio_frontend", "audio_transformer_encoder",
                     "parakeet_tdt", "cohere_transcribe", "cohere_asr_v2"):
            self.assertEqual(plans[name][0]["op"], "audio_wav_decode")
        self.assertEqual(plans["cohere_asr_v2"][3]["provider"], "audio_preemphasis_pytorch_f32")
        self.assertEqual(plans["parakeet_tdt"][1]["provider"], "audio_preemphasis_f32")

        self.assertNotIn("nemotron_streaming_asr", plans)

    def test_checked_transducer_requires_bound_features(self):
        source = audit.resolver.load_json(audit.V8 / "circuits/nemotron_streaming_asr.json")
        audit.validate_transducer_frontend(source, self.contracts, self.catalog)
        for field in ("wav_parser", "wav_decoder", "audio_stft", "audio_log_mel"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                circuit = copy.deepcopy(source)
                if field.startswith("wav_"):
                    del circuit["contract"]["audio_frontend"][field]
                else:
                    circuit["required_numerical_contracts"][field]["checkpoint"]["producer"] = "wrong"
                audit.validate_transducer_frontend(circuit, self.contracts, self.catalog)

    def test_reject_invalid_header(self):
        for error in ("missing", "order", "arithmetic", "producer", "duplicate"):
            with self.subTest(error=error), self.assertRaises(ValueError):
                circuit = copy.deepcopy(self.source)
                stages = circuit["block_types"]["frontend"]["header"]
                requirements = circuit["required_numerical_contracts"]
                if error == "missing":
                    del requirements["audio_dither"]
                elif error == "order":
                    stages.reverse()
                elif error == "arithmetic":
                    circuit["kernels"]["audio_preemphasis"] = "audio_preemphasis_f32"
                elif error == "producer":
                    requirements["audio_dither"]["checkpoint"]["producer"] = "audio_stft"
                else:
                    stages.insert(2, copy.deepcopy(stages[2]))
                audit.resolve_header(circuit, self.contracts, self.catalog)
