"""A missing measurement must never count as a model pass."""

import json
import pytest
from version.v8.scripts import bringup_checklist_v8 as checklist


def test_profile_rejects_stale_source_and_wrong_context(tmp_path):
    import hashlib
    from version.v8.scripts.checked_bundle_evidence_v8 import digest_json

    doc = {'context': 2048}
    inputs = {}
    for name, field in [('circuit.json', 'circuit_sha256'), ('generated.c', 'generated_source_sha256'),
                        ('layout.json', 'layout_sha256'), ('call.json', 'call_ir_sha256')]:
        data = json.dumps(doc).encode() if name == 'circuit.json' else name.encode()
        (tmp_path / name).write_bytes(data)
        inputs[field] = hashlib.sha256(data).hexdigest()
    (tmp_path / 'generated.so').write_bytes(b'fixture')
    identity = dict(identity_inputs=inputs, build_identity_sha256=digest_json(inputs),
                    library_sha256=hashlib.sha256(b'fixture').hexdigest())
    (tmp_path / 'build-identity.json').write_text(json.dumps(identity))
    assert checklist.verify_profile(doc, tmp_path) == identity['build_identity_sha256']
    with pytest.raises(ValueError, match='context'):
        checklist.verify_profile({'context': 128}, tmp_path)
    (tmp_path / 'generated.c').write_text('stale')
    with pytest.raises(ValueError, match='generated.c'):
        checklist.verify_profile(doc, tmp_path)


def test_worker_profile_does_not_pass_without_oracle_or_worker():
    entry = dict(circuit=dict(status='pass'), arithmetic=dict(status='pass'),
                 generated=dict(memory='pass', structure='pass'))
    checks = dict(base=entry, draft=entry)
    runs = {'pytorch': {'1024': dict(status='pass'), '2048': dict(status='blocked')}}
    profile = checklist.nano_profile(checks, runs, 2048, dict(status='pass'))
    assert profile['status'] == 'blocked' and 4096 in profile['outside_capacity']
    assert checklist.nano_profile(checks, runs, 1024, dict(status='blocked'))['status'] == 'blocked'
    assert checklist.nano_profile(checks, runs, 128, dict(status='pass'))['status'] == 'blocked'


def test_missing_evidence(tmp_path):
    assert checklist.xray(tmp_path, "gemma4", "pytorch", 1024)["status"] == "blocked"
    assert checklist.trace({}, tmp_path)["memory"] == "blocked"
    assert checklist.CONTEXTS == (1024, 2048, 4096, 8192, 10240, 32768, 65536)


@pytest.mark.parametrize("fault", ["model", "tokens", "backend", "length"])
def test_reject_unrelated_capture(tmp_path, fault):
    root = tmp_path / "pytorch" / "2"
    root.mkdir(parents=True)
    subject = {"run": {"model": "gemma4", "phase": "prefill"}, "backend": "cke"}
    oracle = {"run": dict(subject["run"]), "backend": "pytorch"}
    tokens = {"subject": [1, 2], "oracle": [1, 2]}
    if fault == "model":
        oracle["run"]["model"] = "gemma3"
    if fault == "tokens":
        tokens["subject"][0] = 9
    if fault == "backend":
        oracle["backend"] = "cke"
    if fault == "length":
        tokens = {"subject": [1], "oracle": [1]}
    for name, obj in [("profile", {}), ("subject", subject), ("oracle", oracle), ("tokens", tokens)]:
        (root / (name + ".json")).write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="mismatch"):
        checklist.xray(tmp_path, "gemma4", "pytorch", 2)


def test_capture_capacity_and_token_range(tmp_path, monkeypatch):
    # Refuse unsupported prefixes before executing either runtime.
    monkeypatch.setattr(checklist.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected capture"))
    config = {"model": "qwen2", "context_length": 2048, "max_seq_len": 1024, "vocab_size": 10}
    (tmp_path / "lowered_prefill_call.json").write_text(json.dumps({"config": config}))
    plan = {"runtime": str(tmp_path), "checkpoint": str(tmp_path), "tokens": [10] * 2048}
    (tmp_path / "capture.json").write_text(json.dumps(plan))
    assert checklist.capture_pytorch(tmp_path, "qwen2", 2048)["status"] == "blocked"
    with pytest.raises(ValueError, match="invalid capture token"):
        checklist.capture_pytorch(tmp_path, "qwen2", 1024)
