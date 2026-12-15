import pytest


def test_speech_routes_and_recovery():
    client = pytest.importorskip("fastapi.testclient")
    from server.tts_http import create_app

    def synthesize(text):
        if text == "bad":
            raise ValueError("too long")
        if text == "partial":
            raise RuntimeError("no EOS")
        if text == "nested":
            assert speak(input="other").status_code == 503
        return b"RIFF"

    with client.TestClient(create_app("test", synthesize)) as http:
        def speak(**kwargs):
            data = {"model": "test", "input": "hello", **kwargs}
            return http.post("/v1/audio/speech", json=data)

        assert http.get("/v1/models").json()["data"][0]["id"] == "test"
        assert speak(model="unknown").status_code == 404
        assert speak(input="bad").status_code == 400
        assert speak(input="partial").status_code == 500
        assert speak(response_format="mp3").status_code == 422
        assert speak(input="nested").status_code == 200
        result = speak()
        assert result.headers["content-type"] == "audio/wav" and result.content == b"RIFF"
