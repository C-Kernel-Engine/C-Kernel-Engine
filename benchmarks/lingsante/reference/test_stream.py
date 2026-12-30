"""Offline test of production head shapes and streaming state transitions."""

import torch

from fp8_reference import kda, mla, restore


def test_streaming():
    torch.manual_seed(23)
    torch.set_num_threads(2)
    x = torch.randn(5, 16)

    def matrix(n, k=16):
        return torch.randn(n, k) / k**0.5

    w = {p + "_proj": matrix(8192) for p in "qkvfg"}
    w.update({p + "_conv1d": matrix(8192, 4).view(-1, 1, 4) for p in "qkv"})
    w.update(
        o_proj=matrix(16, 8192),
        A_log=torch.randn(64),
        dt_bias=torch.randn(8192),
        b_proj=matrix(64),
        o_norm=torch.ones(128),
    )
    m = {
        "q_a_proj": matrix(32),
        "q_a_layernorm": torch.ones(32),
        "q_b_proj": matrix(12288, 32),
        "kv_a_proj_with_mqa": matrix(576),
        "kv_a_layernorm": torch.ones(512),
        "kv_b_proj": matrix(16384, 512),
        "g_proj": matrix(64),
        "dense": matrix(16, 8192),
    }
    for fn, params in [(kda, w), (mla, m)]:
        params = {"attention." + key: v for key, v in params.items()}
        expected = {}
        full = fn(x, params, expected)
        state = {}
        chunks = torch.cat([fn(t, params, state) for t in x.split([2, 1, 2])])
        torch.testing.assert_close(chunks, full, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(state, expected, atol=3e-6, rtol=3e-5)


def test_fp8_partial_scale():
    weights = torch.ones(576, 256).to(torch.float8_e4m3fn)
    scale = torch.arange(1.0, 11.0).reshape(5, 2)
    w = restore({"x.weight": weights, "x.weight_scale_inv": scale}, "")
    torch.testing.assert_close(
        w["x"], scale.repeat_interleave(128, 0)[:576].repeat_interleave(128, 1)
    )


def test_range_cache(tmp_path, monkeypatch):
    import io

    import pytest

    import ranges

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LING_OFFLINE", "1")
    with pytest.raises(FileNotFoundError):
        ranges.fetch("test", 2, 6)
    monkeypatch.delenv("LING_OFFLINE")
    monkeypatch.setattr(ranges.time, "sleep", lambda _: None)

    def serve(req, timeout):
        assert req.get_header("Range") == "bytes=2-5"
        response = io.BytesIO(b"abcd")
        response.status = 206
        response.headers = {"Content-Range": "bytes 2-5/100"}
        return response

    monkeypatch.setattr(ranges.urllib.request, "urlopen", serve)
    assert ranges.fetch("test", 2, 6).read_bytes() == b"abcd"
    monkeypatch.setenv("LING_OFFLINE", "1")
    assert ranges.fetch("test", 2, 6).read_bytes() == b"abcd"
    monkeypatch.delenv("LING_OFFLINE")

    def wrong(req, timeout):
        response = serve(req, timeout)
        response.status = 200
        return response

    monkeypatch.setattr(ranges.urllib.request, "urlopen", wrong)
    with pytest.raises(ValueError, match="unexpected range"):
        ranges.fetch("ignored", 2, 6)
    assert not list(tmp_path.glob("*.tmp"))


def test_native_embedding(tmp_path, monkeypatch):
    import ctypes
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    import pytest
    import fp8_reference as run

    library = tmp_path / "embedding.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-Iinclude", "src/kernels/embedding_kernels_bf16.c",
         "-o", str(library)],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )
    lib = ctypes.CDLL(str(library))
    width, vocab = 4096, 157184
    stride = width * 2
    name = "model.word_embeddings.weight"
    length = vocab * stride
    meta = {"dtype": "BF16", "shape": [vocab, width]}
    cp = SimpleNamespace(groups={name: [("test", 8, length + 8, {name: (0, length, meta)})]})
    rows = {i: torch.arange(width).add(i).bfloat16() for i in (0, 341, vocab - 1)}
    fetched = []

    def fetch(file, start, end):
        assert file == "test" and end - start == stride
        token, remainder = divmod(start - 8, stride)
        assert remainder == 0
        fetched.append(token)
        path = tmp_path / str(token)
        path.write_bytes(rows[token].view(torch.uint8).numpy().tobytes())
        return path

    monkeypatch.setattr(run, "fetch", fetch)
    ids = [vocab - 1, 341, 0, 341]
    result = run.embed(cp, lib, ids)
    assert torch.equal(result, torch.stack([rows[i].float() for i in ids]))
    assert sorted(fetched) == sorted(rows)
    for invalid in ([], [-1], [True], [vocab]):
        with pytest.raises(ValueError):
            run.embed(cp, lib, invalid)
