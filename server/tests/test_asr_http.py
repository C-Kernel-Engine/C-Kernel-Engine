"""Asset-free tests of the ASR catalog on the production speech queue."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from server.asr_http import catalog_app
from server.asr_runtime import ResidentBackend
from server.whisper_http import SpeechModel, create_app
from server.tests.test_whisper_http import _FakeBackend, _wav, _wait_queued


def post(client, query="", rid="asr"):
    return client.post(
        "/audio/transcriptions" + query,
        content=_wav(1),
        headers={"Content-Type": "audio/wav", "X-CKE-Request-ID": rid},
    )


def test_catalog_switch_is_serial_and_default_is_request_local():
    workers = []

    def load():
        assert not workers or workers[-1].closed
        workers.append(_FakeBackend(len(workers) + 1))
        return workers[-1]

    models = {"a": SpeechModel("one", load), "b": SpeechModel("two", load)}
    with TestClient(create_app(models=models, default_model="a")) as client:
        health = client.get("/health").json()
        assert health["model"] == "a" and health["loaded_model"] is None
        assert health["capabilities"]["schema"] == "cke.asr.capabilities.v1"
        assert client.get("/telemetry").json()["schema"] == "cke.asr.usage.v1"
        assert post(client, "?model=../anything").status_code == 404
        assert post(client, "?model=a&model=b").status_code == 400
        assert post(client, "?model=b&vocabulary_hint=foo").status_code == 501
        assert not workers
        for i, (query, model, generation) in enumerate(
            [("", "a", 1), ("?model=a", "a", 1), ("?model=b", "b", 2), ("", "a", 3)]
        ):
            response = post(client, query, str(i))
            result = response.json()
            assert response.headers["X-CKE-Request-ID"] == str(i)
            assert result["service_instance_id"] == health["service_instance_id"]
            assert (result["model"], result["worker_generation"]) == (model, generation)
            assert client.get("/health").json()["loaded_model"] == model
            endpoints = client.get("/audio/discovery").json()["http_endpoints"]
            assert [e["model_family"] for e in endpoints] == ["one", "two"]
            assert [e["model"] for e in endpoints if e["ready"]] == [model]
    assert [w.calls for w in workers] == [2, 1, 1]
    assert all(w.closed for w in workers)


def test_cancel_queued_switch_does_not_evict_or_load():
    worker = _FakeBackend(1, block=True)
    models = {
        "a": SpeechModel("one", lambda: worker),
        "b": SpeechModel("two", lambda: pytest.fail("cancelled load")),
    }
    with TestClient(create_app(models=models, default_model="a")) as client:
        with ThreadPoolExecutor(2) as pool:
            active = pool.submit(post, client)
            assert worker.started.wait(2)
            queued = pool.submit(post, client, "?model=b", "later")
            _wait_queued(client)
            assert client.post("/audio/transcriptions/later/cancel").status_code == 200
            worker.released.set()
            assert queued.result().status_code == 409
            assert active.result().status_code == 200
            assert post(client).json()["worker_generation"] == 1


def test_failed_load_is_redacted_and_next_model_can_recover():
    def unavailable():
        raise OSError("sensitive local path")

    models = {
        "bad": SpeechModel("one", unavailable),
        "good": SpeechModel("two", lambda: _FakeBackend(1)),
    }
    with TestClient(create_app(models=models, default_model="bad")) as client:
        assert post(client).status_code == 503
        health = client.get("/health").json()
        assert not health["ready"] and "sensitive" not in json.dumps(health)
        assert post(client, "?model=good").json()["model"] == "good"
        assert client.get("/health").json()["startup_error"] is None


def test_catalog_rejects_ambiguous_or_unsupported_models(tmp_path):
    catalog = tmp_path / "catalog.json"
    for contents in [
        '{"default":"a","default":"b","models":{}}',
        '{"default":"b","models":{"a":{"family":"parakeet_tdt","directory":"a"}}}',
        '{"default":"a","models":{"a":{"family":"unknown","directory":"a"}}}',
        '{"default":"a","models":{"a":{"family":"cohere_asr_v2","command":"sh"}}}',
    ]:
        catalog.write_text(contents)
        with pytest.raises(ValueError):
            catalog_app(catalog)


def test_parent_removes_recording_when_worker_times_out():
    paths = []

    class Connection:
        def send(self, path):
            paths.append(path)
            assert Path(path).read_bytes() == _wav(7)

        def poll(self, timeout):
            return False

    worker = ResidentBackend.__new__(ResidentBackend)
    worker.connection = Connection()
    worker.timeout = 1
    with pytest.raises(TimeoutError):
        worker.run(_wav(7))
    assert len(paths) == 1 and not paths[0].parent.exists()
