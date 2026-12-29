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
def resident(mode, root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([HOST, mode, root, "--server", "--port", str(port)], env=ENV)
    try:
        for _ in range(300):
            assert proc.poll() is None
            try:
                with urlopen(url + "/v1/models", timeout=1) as res:
                    assert json.load(res)["data"][0]["id"] == "local"
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("native speech server startup timed out")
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
            return res.read()
    except HTTPError as error:
        assert error.code == status
        assert "error" in json.load(error)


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
        endpoint = url + "/v1/audio/speech"
        request = json.dumps({"input": text}).encode()
        assert post(endpoint, request) == expected
        post(endpoint, request, "text/plain", 415)
        post(endpoint + "?stream=true", request, status=400)
        post(endpoint, b'{"input":"hello","output":"/tmp/invalid"}', status=400)
        post(endpoint, b'{"input":""}', status=400)
        post(endpoint, b'{"input":"a\\u0000b"}', status=400)
        post(endpoint, b'{"input":"hi","stream":true}', status=400)
        post(endpoint, b"x" * 65537, status=413)
        assert post(endpoint, request) == expected
