"""Exercise the actual REPL and HTTP lifecycle with deterministic verified blocks."""

from types import SimpleNamespace

import pytest

from scripts.ck_resident import BlockSession, respond
from server.session_v8 import SessionError


@pytest.fixture
def session():
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"<pad>": 0, "<eos>": 1, "<bos>": 2, "test": 3, "foo": 4, "ba": 5, "r": 6, "ignored": 7},
            unk_token="test",
        )
    )
    tokenizer.decoder = tokenizers.decoders.Fuse()

    def blocks(ids, budget, cancelled):
        assert ids == [3]
        yield [4, 5, 6, 1, 7][:budget], None, None

    return BlockSession(
        SimpleNamespace(blocks=blocks, capacity=32), tokenizer, "{{ messages[-1].content }}", [1]
    )


def test_stream(session):
    def run(emit, **kwargs):
        return session.generate(None, "test", temperature=0, top_p=1, on_token=emit, max_tokens=6, **kwargs)

    pieces = []

    def collect(token, delta):
        pieces.append(delta)

    assert run(collect, stop_on_text=["bar"])["stop_reason"] == 1
    assert "".join(pieces) == "foo"
    pieces.clear()
    assert run(collect)["generated_tokens"] == 4
    assert "".join(pieces) == "foobar"
    assert run(lambda t, d: True)["stop_reason"] == 4
    assert run(lambda t, d: session.cancel())["stop_reason"] == 3
    assert run(collect)["stop_reason"] == 1
    session.close()
    with pytest.raises(SessionError):
        run(collect)


def test_repl(session, capsys):
    from ck_chat import chat_loop

    inputs = iter(["test", "/stats", "test", "/exit"])
    chat_loop(session, temperature=0, max_tokens=6, input_fn=lambda _: next(inputs), generate_fn=respond)
    assert capsys.readouterr().out.count("foobar") == 2


def test_http(session):
    client = pytest.importorskip("fastapi.testclient")
    from version.v8.scripts.ck_serve_v8 import create_app

    app = create_app(
        session,
        model="test",
        context_length=32,
        max_tokens=6,
        temperature=0,
        chat_template=session.template,
        renderer_tokens=session.renderer_tokens,
    )
    with client.TestClient(app) as http:
        url = "/v1/chat/completions"
        request = dict(model="test", messages=[dict(role="user", content="test")])
        result = http.post(url, json=request)
        assert result.status_code == 200, result.text
        assert result.json()["choices"][0]["message"]["content"] == "foobar"
        assert http.post(url, json=dict(request, temperature=1)).status_code == 400
        assert http.post(url, json=dict(request, max_tokens=35)).status_code == 400
        result = http.post("/v1/responses", json=dict(model="test", input="test", stream=True))
        assert "response.completed" in result.text, result.text


def test_diffusion_partial_budget_and_timing(session):
    from scripts.ck_resident import DiffusionBlocks

    def generate(ids, *, seed, budget, should_cancel):
        assert ids == [3] and seed == 41 and budget == 8 and not should_cancel()
        return {"generated_ids": [4, 5, 6, 7, 7, 7, 7, 7]}

    native = SimpleNamespace(generate_ids=generate, state=SimpleNamespace(block_rows=8))
    session.engine = DiffusionBlocks(native, 32)
    pieces = []
    result = session.generate(None, "test", temperature=0, top_p=1, max_tokens=3,
                              on_token=lambda _, piece: pieces.append(piece))
    assert "".join(pieces) == "foobar"
    assert result["generated_tokens"] == 3 and result["prefill_time_ms"] == 0
    assert result["decode_time_ms"] > 0


def test_terminal_rendering_without_http_packages(monkeypatch, session):
    import sys
    monkeypatch.setitem(sys.modules, "server.live", None)
    monkeypatch.setitem(sys.modules, "fastapi", None)
    session.template = "{{ bos_token }}{% generation %}{{ messages[-1].content }}{% endgeneration %}"
    session.renderer_tokens = {"bos_token": "<bos>"}
    assert session.format_chat_prompt("test") == "<bos>test"
