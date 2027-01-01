"""Native speech acceptance. Supply the two generated packages independently."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build/ck-cli-v8"
HOST = ROOT / "build/ck-host-v8"
WAV = ROOT / "version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"
ENV = dict(os.environ, PATH="/nonexistent", CK_NUM_THREADS="4")


def package(name):
    if not os.getenv(name):
        pytest.skip(f"set {name} to the generated package")
    return Path(os.environ[name]).resolve()


def run(*args, lines=""):
    return subprocess.run(args, input=lines, text=True, env=ENV, capture_output=True,
                          check=True, timeout=180).stdout


@contextmanager
def resident(mode, root, host=HOST, chat_bundle=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([host, mode, root, "--server", "--port", str(port)],
                            env=ENV if not chat_bundle else dict(ENV, CK_NATIVE_READER_CHAT_BUNDLE=str(chat_bundle)))
    try:
        for _ in range(300):
            assert proc.poll() is None
            try:
                with urlopen(url + "/v1/models", timeout=1) as res:
                    model = json.load(res)["data"][0]
                    assert model["id"] == "local"
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("native speech server startup timed out")
        with urlopen(url + "/v1/models/local", timeout=3) as res:
            if chat_bundle:
                assert json.load(res)["cke_input"] == "ocr_grounded_chat"
                yield url
                return
            assert json.load(res) == model
        media = model["cke_media"]
        assert (media["endpoint"], media["content_type"], media["response_type"]) == {
            "--asr": ("/v1/audio/transcriptions", "audio/wav", "application/json"),
            "--asr-catalog": ("/v1/audio/transcriptions", "audio/wav", "application/json"),
            "--tts": ("/v1/audio/speech", "application/json", "audio/wav"),
            "--reader": ("/v1/images/read", "image/x-portable-pixmap", "application/json"),
        }[mode]
        endpoint = url + media["endpoint"]
        post(endpoint, b"", media["content_type"], 400)
        post(endpoint, b"x" * (media["max_body_bytes"] + 1), media["content_type"], 413)
        req = Request(endpoint, b"x", {"Content-Type": media["content_type"], "Content-Encoding": "gzip"})
        with pytest.raises(HTTPError) as err:
            urlopen(req, timeout=5)
        assert err.value.code == 415
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def post(url, payload, media="application/json", status=200):
    try:
        with urlopen(Request(url, payload, {"Content-Type": media}), timeout=90) as res:
            assert res.status == status
            assert res.headers["Cache-Control"] == "no-store"
            return res.read()
    except HTTPError as error:
        assert error.code == status
        assert "error" in json.load(error)


def same_transcription(first, other):
    assert first["id"] and other["id"] and first["id"] != other["id"]
    assert first["inference_seconds"] >= 0 and other["inference_seconds"] >= 0
    def stable(result):
        return {k: v for k, v in result.items() if k not in {"id", "inference_seconds"}}
    assert stable(first) == stable(other)


def test_audio_pair_matches_native_one_shot(tmp_path):
    root = package("CK_ASR_PAIR")
    encoder = root / "encoder"
    trace = tmp_path / "original.json"
    reference = run(CLI, "--bundle", root / "decoder", "--encoder-lib", encoder / "libmodel.so",
                    "--encoder-weights", encoder / "weights.bump", "--encoder-manifest",
                    encoder / "weights_manifest.map", "--audio", WAV, "--token-trace-json", trace)
    original = json.loads(trace.read_text())
    assert original["token_ids"] and original["stop_reason"] == "eos"
    for key, args, lines in [("direct", ["--audio", WAV], ""),
                             ("repl", [], f"{WAV}\n/reset\n{WAV}\n/exit\n")]:
        target = tmp_path / f"{key}.json"
        text = run(CLI, "--asr", root, "--token-trace-json", target, *args, lines=lines)
        actual = json.loads(target.read_text())
        for field in ("token_ids", "prompt_tokens", "first_logits_fnv1a64", "stop_reason"):
            assert original[field] == actual[field]
        if lines:
            assert "[KV cache reset]" in text
            repeated = text
    with resident("--asr", root) as url:
        endpoint = url + "/v1/audio/transcriptions"
        data = WAV.read_bytes()
        first = json.loads(post(endpoint, data, "audio/wav"))
        assert first["text"].strip() and first["text"] in reference
        assert repeated.count(first["text"]) == 2
        assert first["generated_tokens"] == len(original["token_ids"])
        assert first["finish_reason"] == "stop"
        assert first["complete"] and first["stop"] == "eos"
        from server.examples.whisper_http_client import transcribe
        same_transcription(first, transcribe(url, WAV))
        assert transcribe(url, WAV, hint="C kernel")["vocabulary_hint_applied"]
        same_transcription(first, json.loads(post(endpoint + "?model=local", data, "Audio/WAV")))
        post(endpoint + "?model=other", data, "audio/wav", 404)
        post(endpoint + "?model=local&model=local", data, "audio/wav", 400)
        post(endpoint, b"bad", status=415)
        post(endpoint, data[:-10], "audio/wav", 400)
        post(endpoint, b"x" * 1048577, "audio/wav", 413)
        post(endpoint + "?timestamps=true", data, "audio/wav", 400)
        post(url + "/v1/chat/completions", b"{}", status=404)
        second = json.loads(post(url + "/audio/transcriptions", data, "audio/wav"))
        assert first["id"] != second["id"]
        assert first["complete"] and first["stop"] == "eos"
        for key in first.keys() - {"id", "inference_seconds"}:
            assert second[key] == first[key]


def test_lexicon_speech_matches_generated_wav(tmp_path):
    root = package("CK_TTS_PACKAGE")
    text = "Hello there."
    original = tmp_path / "original.wav"
    run(root / "frontend/native-kokoro-text", root / "bundle", root / "frontend/us-gold.cklex",
        original, "42", text)
    with wave.open(str(original)) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 24000, 2)
        assert wav.getnframes() > 0
    expected = original.read_bytes()
    run(CLI, "--tts", root, "--prompt", text, "--output", tmp_path / "direct.wav")
    run(HOST, "--tts", root, "--output-dir", tmp_path, lines=f"{text}\n{text}\n/exit\n")
    for name in ["direct.wav", "speech-000001.wav", "speech-000002.wav"]:
        assert (tmp_path / name).read_bytes() == expected
    existing = tmp_path / "speech-000001.wav"
    existing.write_bytes(b"preserve")
    with pytest.raises(subprocess.CalledProcessError):
        run(HOST, "--tts", root, "--output-dir", tmp_path, lines=f"{text}\n/exit\n")
    assert existing.read_bytes() == b"preserve"
    with resident("--tts", root) as url:
        import hashlib
        import base64
        endpoint = url + "/v1/audio/speech"
        source = text + " " + text
        stream = url + "/audio/speech"
        records = [json.loads(row) for row in post(stream, json.dumps(
            dict(text=source, seed=42)).encode()).splitlines()]
        assert [r["type"] for r in records] == ["started", "chunk", "chunk", "complete"]
        assert records[-1]["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
        assert base64.b64decode(records[1]["wav_base64"]) == expected
        assert records[1]["audio_end_sample"] == records[2]["audio_start_sample"]
        assert records[2]["audio_end_sample"] == records[-1]["samples"]
        req = Request(stream, json.dumps(dict(text=source)).encode(),
                      {"Content-Type": "application/json", "X-CKE-Request-ID": "abort_22"})
        with urlopen(req, timeout=30) as res:
            assert json.loads(res.readline())["id"] == "abort_22"
            post(endpoint, b'{"input":"hello"}', status=429)
            assert json.loads(post(stream + "/abort_22/cancel", b""))["status"] == "cancelling"
            assert json.loads(res.readlines()[-1])["type"] == "cancelled"
        request = json.dumps({"input": text}).encode()
        assert post(endpoint, request) == expected
        body = json.dumps(dict(input=text, model="local", voice="default", response_format="wav")).encode()
        assert post(endpoint, body, "application/json; charset=utf-8") == expected
        post(endpoint, request, "text/plain", 415)
        post(endpoint + "?stream=true", request, status=400)
        post(endpoint, b'{"input":"hello","output":"/tmp/invalid"}', status=400)
        post(endpoint, b'{"input":""}', status=400)
        post(endpoint, b'{"input":"a\\u0000b"}', status=400)
        post(endpoint, b'{"input":"hi","stream":true}', status=400)
        post(endpoint, b"x" * 65537, status=413)
        assert post(endpoint, request) == expected


@pytest.mark.parametrize("mode", ["--asr", "--tts", "--reader"])
def test_media_contract(mode, tmp_path):
    """No-weight regression for HTTP dispatch, default options and error recovery."""
    with resident(mode, tmp_path, package("CK_MEDIA_TEST_HOST")) as url:
        post(url + "/v1/chat/completions", b"{}", status=404)
        if mode == "--asr":
            with urlopen(url + "/health") as response:
                health = json.load(response)
            cap = health["capabilities"]
            assert health["ready"] and cap["schema"] == "cke.fixture.capabilities.v1"
            assert cap["audio"]["sample_rate_hz"] == 8000
            assert cap["audio"]["max_seconds"] == 5
            assert cap["vocabulary_hint"]["max_utf8_bytes"] == 16
            with urlopen(url + cap["speech_discovery_path"]) as response:
                descriptor, = json.load(response)["http_endpoints"]
            assert descriptor["model_family"] == "fixture"
            assert descriptor["service_instance_id"] == health["service_instance_id"]
            endpoint = url + "/v1/audio/transcriptions"
            req = Request(endpoint, b"w\0av", {"Content-Type": "audio/wav", "X-CKE-Request-ID": "speech_17"})
            with urlopen(req) as response:
                result = json.load(response)
                assert result["id"] == response.headers["X-CKE-Request-ID"] == "speech_17"
                assert result["service_instance_id"] == health["service_instance_id"]
            req.add_header("X-CKE-Request-ID", "invalid/id")
            with pytest.raises(HTTPError) as error:
                urlopen(req)
            assert error.value.code == 400
            post(endpoint + "?vocabulary_hint=" + "a"*17, b"w\0av", "audio/wav", 400)
            post(endpoint + "?model=other", b"w\0av", "audio/wav", 404)
            post(endpoint + "?model=local&model=local", b"w\0av", "audio/wav", 400)
            post(endpoint, b"w\0av", "text/plain", 415)
            post(endpoint, b"bad", "audio/wav", 400)
            for hint in ("a&vocabulary_hint=b", "a%00b", "%FF", "%C0%AF", "%ED%A0%80", "%F4%90%80%80", "x"*1025):
                post(endpoint + "?vocabulary_hint=" + hint, b"w\0av", "audio/wav", 400)
            result = json.loads(post(endpoint + "?vocabulary_hint=a%20b", b"w\0av", "audio/wav"))
            assert result["vocabulary_hint_applied"] and result["vocabulary_hint_token_count"] == 1
            assert json.loads(post(endpoint + "?model=local", b"w\0av", "Audio/WAV"))["text"] == "voice"
        elif mode == "--reader":
            endpoint = url + "/v1/images/read"
            with urlopen(url + "/v1/models/local") as res:
                formats = json.load(res)["cke_media"].get("input_types", [])
            for kind in ("image/png", "image/jpeg"):
                post(endpoint, b"bad", kind, 400 if kind in formats else 415)
            post(endpoint, b"bad", "image/x-portable-pixmap", 400)
            assert json.loads(post(endpoint, b"p\0m", "image/x-portable-pixmap")) == {"text": "page"}
        else:
            endpoint = url + "/v1/audio/speech"
            stream = url + "/audio/speech"
            with urlopen(url + "/v1/models/local") as res:
                route = json.load(res)["cke_media"].get("stream_endpoint")
            if not route:
                post(stream, b'{"text":"hello"}', status=501)
            else:
                assert route == "/audio/speech"
                records = [json.loads(row) for row in post(stream, b'{"text":"hello. hello"}').splitlines()]
                assert [r["type"] for r in records] == ["started", "chunk", "chunk", "complete"]
                assert records[2]["source_start"] == records[1]["source_end"] == 6 and records[-1]["samples"] == 2
                post(stream, b'{"text":"hello","seed":-1}', status=400)
                post(stream, b'{"text":"hello","technical_mode":"exact"}', status=400)
                post(stream + "/missing/cancel", b"", status=404)
            for change in ({"voice": "other"}, {"response_format": "mp3"}, {"voice": None},
                           {"input": " \t"}, {"input": "x\0y"}, {"input": "é" * 513}, {"stream": True}):
                post(endpoint, json.dumps({"input": "hello", **change}).encode(), status=400)
            post(endpoint, b'{"model":"other","input":"hello"}', status=404)
            body = b'{"model":"local","voice":"default","response_format":"wav","input":"hello"}'
            assert post(endpoint, body, "application/json; charset=utf-8").startswith(b"RIFF")


def test_native_whisper_catalog(tmp_path):
    """Compare hinted HTTP output to explicit previous-context decoder IDs."""
    root = package("CK_ASR_PAIR")
    from tokenizers import Tokenizer  # independent oracle in the test process
    decoder = root / "decoder"
    tokenizer = Tokenizer.from_file(str(decoder / "tokenizer.json"))
    prefix = [tokenizer.token_to_id("<|startofprev|>")]
    hint_ids = tokenizer.encode(" C kernel", add_special_tokens=False).ids
    prefix.extend(hint_ids)
    prefix.extend(tokenizer.token_to_id(f"<|{name}|>") for name in
                  ("startoftranscript", "en", "transcribe", "notimestamps"))
    original = run(CLI, "--asr", root, "--audio", WAV,
                   "--decoder-prefix-tokens", ",".join(map(str, prefix)))
    catalog = tmp_path / "catalog.json"
    entries = {"local": dict(family="whisper", encoder=str(root/"encoder"), decoder=str(decoder))}
    if os.getenv("CK_ASR_SECOND_PAIR"):
        other = package("CK_ASR_SECOND_PAIR")
        entries["second"] = dict(family="whisper", encoder=str(other/"encoder"), decoder=str(other/"decoder"))
    catalog.write_text(json.dumps(dict(default="local", models=entries)))
    with resident("--asr-catalog", catalog) as url:
        endpoint = url + "/v1/audio/transcriptions"
        data = WAV.read_bytes()
        for query in ("vocabulary_hint=a&vocabulary_hint=b", "vocabulary_hint=%00",
                      "vocabulary_hint=" + "abc+" * 80, "vocabulary_hint=%3C%7Cstartofprev%7C%3E"):
            post(endpoint + "?" + query, data, "audio/wav", 400)
        first = json.loads(post(endpoint, data, "audio/wav"))
        assert not first["vocabulary_hint_applied"]
        result = json.loads(post(endpoint + "?model=local&vocabulary_hint=C%20kernel", data, "audio/wav"))
        assert result["vocabulary_hint_applied"]
        assert result["vocabulary_hint_token_count"] == len(hint_ids)
        assert result["text"].strip() and result["text"] in original
        if "second" in entries:
            second = json.loads(post(endpoint + "?model=second", data, "audio/wav"))
            assert second["model"] == "second" and second["text"]
        same_transcription(first, json.loads(post(endpoint, data, "audio/wav")))
