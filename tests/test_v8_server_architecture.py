"""Run without checkpoints on every PR. Mutate policy inputs to prove rejection."""
import copy
import json
import unittest
import tempfile
from pathlib import Path
from version.v8.scripts import audit_server_architecture_v8 as audit
from version.v8.scripts import compile_worker_v8 as compiler


class ServerArchitectureTests(unittest.TestCase):
    def test_repository(self):
        audit.check()

    def test_dispatch_mutations(self):
        for snippet in (
            'if (strcmp(name, "qwen3") == 0) return 1;',
            'return strstr(id, "whis" "per");',
            'return run_kokoro_adapter();',
            'route->family = "future";',
            'CKWorkerRouteV8 r = { .hint_tokens = 23 };',
            'if (!strcmp(model, "future")) return 0;',
            'if (!strcmp(route->family, "future")) return 0;',
            'if (!strcmp(model_id, "future")) return 0;',
            '#define ROUTE "/v1/audio/speech"',
            'return "cke.fake.capabilities.v1";',
            'open("weights.bump", 0);',
            'return tensor_tanh_f32_checked(x, y, n);',
            'route->pcm_sessions = 3;',
            'callback = audio_resample_windowed_sinc_f32;',
        ):
            with self.subTest(snippet=snippet), self.assertRaises(ValueError):
                audit.check_source("ck_http_new.c", snippet)
        audit.check_source("generic.h", '/* whisper */ return json_object_new_string(route->family);')

    def test_new_included_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ck_http_v8.c").write_text('#include "helper.h"')
            (root / "helper.h").write_text('return load_future_model();')
            with self.assertRaisesRegex(ValueError, "helper.h"):
                audit.check_transport(root, {"future"})

    def test_every_declared_service_must_resolve(self):
        profiles, circuits = audit.load()
        for broken in (profiles[:-1], profiles + profiles[:1]):
            with self.assertRaises(ValueError):
                audit.validate(broken, circuits)
        chat = copy.deepcopy(circuits)
        next(c for c in chat.values() if "serving" in c)["serving"]["default_variant"] = "missing"
        with self.assertRaisesRegex(ValueError, "invalid text serving profile"):
            audit.validate(profiles, chat)
        extra = dict(circuits, future={"contract": {"serving": {}}})
        with self.assertRaises(ValueError):
            audit.validate(profiles, extra)

    def test_metadata_must_be_valid_and_lowered(self):
        profiles, circuits = audit.load()
        for profile in profiles:
            circuit = copy.deepcopy(circuits[profile["circuit"]])
            service = circuit["contract"]["serving"]
            invalid = [("family", ""), ("schema", "invalid"), ("family", 'bad"\n')]
            if service.get("frame_ms"):
                invalid.extend([("language_required", False), ("cancellable", False),
                                ("pcm_media", "audio/unknown"), ("pcm_sessions", True),
                                ("pcm_sessions", 9), ("idle_seconds", 0)])
            for field, value in invalid:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    compiler.serving_contract(profile, dict(circuit, contract=dict(
                        circuit["contract"], serving=dict(service, **{field: value}))))
            service.update(family="fixture", schema="cke.fixture.capabilities.v1")
            checked = compiler.serving_contract(profile, circuit)
            if "stream" in checked:
                checked["bundle_identity_sha256"] = "0"*64
            binding = compiler.header(dict(profile, serving=checked), json.dumps({"commands": []}), {})
            self.assertIn('.family = "fixture"', binding)
            self.assertIn('.schema = "cke.fixture.capabilities.v1"', binding)
            if service.get("frame_ms"):
                self.assertIn('.cancellable = 1', binding)
                self.assertIn('.language_required = 1', binding)
                self.assertIn('.pcm_media = "audio/pcm"', binding)
                self.assertIn(f'.pcm_sessions = {service["pcm_sessions"]}', binding)
                self.assertIn(f'.idle_seconds = {service["idle_seconds"]}', binding)
