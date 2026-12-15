"""Independent dense causal oracle, including the hidden-first draft join."""
import ctypes
import json
import mmap
import subprocess

import numpy as np
import pytest

from version.v8.scripts.build_mtp_pair_v8 import package, dense_decoder


def geometry():
    return dict(model_type="mimo", hidden_size=32, intermediate_size=48, vocab_size=64,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_hidden_layers=2,
                rms_norm_eps=1e-5, rope_theta=640000, max_position_embeddings=32, hidden_act="silu",
                attention_bias=True, tie_word_embeddings=False, num_nextn_predict_layers=1)


def oracle(c, weights, tokens, previous=None):
    def norm(x, key):
        return x * weights[key+".weight"] / np.sqrt((x*x).mean(-1, keepdims=True)+c["rms_norm_eps"])

    def project(x, key):
        return x @ weights[key+".weight"].T + weights.get(key+".bias", 0)

    def rotate(x):
        t = np.arange(len(x))[:, None, None] * c["rope_theta"]**(-np.arange(0, d, 2)/d)
        t = np.concatenate([t, t], axis=2)
        a, b = np.split(x, 2, axis=2)
        return x*np.cos(t) + np.concatenate([-b, a], axis=2)*np.sin(t)

    h, d, kv = c["num_attention_heads"], c["head_dim"], c["num_key_value_heads"]
    x = weights["model.embed_tokens.weight"][tokens].astype("f8")
    mtp = "model.mtp_layers.0."
    if previous is not None:
        x = project(np.concatenate([norm(previous, mtp+"hidden_layernorm"),
                                    norm(x, mtp+"token_layernorm")], axis=-1), mtp+"input_proj")
    for i in range(c["num_hidden_layers"] if previous is None else 1):
        p = f"model.layers.{i}." if previous is None else mtp
        z = norm(x, p+"input_layernorm")
        q, k, v = [project(z, p+"self_attn."+s+"_proj").reshape(len(x), -1, d) for s in "qkv"]
        q, k = rotate(q), rotate(k)
        scores = np.einsum("thd,shd->hts", q, k.repeat(h//kv, axis=1)) / np.sqrt(d)
        scores[:, np.triu_indices(len(x), 1)[0], np.triu_indices(len(x), 1)[1]] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        attn = np.einsum("hts,shd->thd", prob/prob.sum(-1, keepdims=True), v.repeat(h//kv, axis=1))
        x += project(attn.reshape(len(x), -1), p+"self_attn.o_proj")
        z = norm(x, p+"post_attention_layernorm")
        gate = project(z, p+"mlp.gate_proj")
        x += project(gate / (1+np.exp(-gate)) * project(z, p+"mlp.up_proj"), p+"mlp.down_proj")
    x = norm(x, "model.norm" if previous is None else mtp+"final_layernorm")
    return x, project(x, "lm_head")


def check_entry(folder, role, tokens, expected, inputs=None):
    path = folder / role
    from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle
    from version.v8.scripts.checked_execution_exports_v8 import digest_file, load_exports

    identity = path/"build-identity.json"
    lib = load_verified_checked_bundle(path/"generated.so", identity, digest_file(identity))
    exports = load_exports(path, lib)
    if (folder/(role+".bin")).stat().st_size != exports["arena_bytes"]:
        raise ValueError("wrong arena length")
    entry = getattr(lib, exports["entries"][role])
    entry.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    with (folder/(role+".bin")).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as arena:
        def port(name):
            p = exports["ports"][name]
            return np.ndarray(p["shape"], "i4" if p["dtype"] == "i32" else "f4", arena, p["offset"])

        for i, token in enumerate(tokens):
            port("anchor")[:] = token
            if inputs is not None:
                port("predecessor")[:] = inputs[i]
            if entry(ctypes.addressof(ctypes.c_char.from_buffer(arena)), len(arena), i):
                raise ValueError(f"{role} rejected position {i}")
            for key, ref in zip(("feedback", "logits"), expected):
                if not np.isfinite(port(key)).all() or not np.isfinite(ref[i]).all():
                    raise ValueError(f"nonfinite {role} {key} at position {i}")
                np.testing.assert_allclose(port(key)[0], ref[i], rtol=1e-4, atol=2e-5,
                                           err_msg=f"{role} {key} at position {i}")
            if port("candidate")[0] != expected[1][i].argmax():
                raise ValueError(f"{role} greedy ID mismatch at position {i}")


def test_standalone(tmp_path):
    c = geometry()
    t, d = [dense_decoder(c, 16, draft=b) for b in (False, True)]
    rng = np.random.default_rng(1604)
    weights = {k: (rng.normal(scale=.1, size=shape) + int("norm" in k)).astype("f4")
               for k, (shape, _) in (t[0].weights | d[0].weights).items()}

    def reader(key, shape):
        yield weights[key]

    folder = tmp_path / "pair"
    package(folder, t, d, (reader, reader))
    tokens = [2, 7, 4, 13]
    target = oracle(c, weights, tokens)
    check_entry(folder, "target", tokens, target)
    previous = target[0][:-1]
    check_entry(folder, "draft", tokens[1:], oracle(c, weights, tokens[1:], previous), previous)
    expected = []
    for _ in range(13):
        expected.append(int(oracle(c, weights, tokens + expected)[1][-1].argmax()))
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, check=True)
    for depth in (0, 1, 3, 8):
        result = json.loads(subprocess.check_output(["./decode", str(depth), "13", *map(str, tokens)],
                                                    cwd=folder, env={}))
        assert result["tokens"] == expected
        if depth:
            assert result["proposed"] > 0
            assert result["accepted"] + result["bonuses"] + result["corrections"] == 13
    for args in ("3 14 1 2 3 4", "1 1 1", "1 1 2 64", "-1 1 1 2"):
        assert subprocess.run(["./decode", *args.split()], cwd=folder).returncode
    original = (folder/"target"/"execution-bindings.json").read_bytes()
    (folder/"target"/"execution-bindings.json").write_text("{}")
    with pytest.raises(ValueError, match="execution bindings"):
        check_entry(folder, "target", tokens, target)
    (folder/"target"/"execution-bindings.json").write_bytes(original)
    (folder/"draft.bin").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="arena length"):
        check_entry(folder, "draft", tokens[1:], expected, previous)
    assert subprocess.run(["./decode", "1", "2", "1", "2"], cwd=folder).returncode


@pytest.mark.parametrize("change", [dict(num_nextn_predict_layers=True), dict(rope_scaling={"type": "yarn"}),
                                    dict(num_key_value_heads=3), dict(use_sliding_window=True)])
def test_unsupported_geometry(change):
    with pytest.raises(ValueError):
        dense_decoder(geometry() | change, 16, draft=True)
