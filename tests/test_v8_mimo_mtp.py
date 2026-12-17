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


def oracle(c, weights, tokens, previous=None, *, q8=False):
    def norm(x, key):
        return x * weights[key+".weight"] / np.sqrt((x*x).mean(-1, keepdims=True)+c["rms_norm_eps"])

    def project(x, key):
        if q8 and key+".bias" not in weights:
            blocks = x.astype("f4").reshape(-1, 32)
            peak = np.abs(blocks).max(1, keepdims=True)
            scale = (peak / 127).astype("f2").astype("f4")
            inv = np.divide(127, peak, out=np.zeros_like(peak), where=scale > 0)
            x = (np.rint(blocks * inv).clip(-127, 127) * scale).reshape(x.shape)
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


def check_entry(folder, role, tokens, expected, inputs=None, *, trace=None):
    path = folder / role
    from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle
    from version.v8.scripts.checked_execution_exports_v8 import digest_file, load_exports

    identity = path/"build-identity.json"
    lib = load_verified_checked_bundle(path/"generated.so", identity, digest_file(identity))
    exports = load_exports(path, lib)
    if (folder/(role+".bin")).stat().st_size != exports["arena_bytes"]:
        raise ValueError("wrong arena length")
    if trace:
        calls = path/"call.json"
        buffers = {b["name"]: b for b in json.loads(calls.read_text())["memory"]["activations"]["buffers"]}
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
            for name, ref in (trace or {}).items():
                b = buffers[name]
                dtype = {"i32": "i4", "fp32": "f4"}[b["dtype"]]
                if b["size"] != ref[i].size * 4 or ref[i].dtype != np.dtype(dtype):
                    raise ValueError(f"incompatible trace slot {name}")
                value = np.ndarray(ref[i].shape, dtype, arena, b["abs_offset"])
                label = f"{role} {name} at position {i}"
                if dtype == "i4":
                    np.testing.assert_array_equal(value, ref[i], err_msg=label)
                else:
                    if not np.isfinite(value).all() or not np.isfinite(ref[i]).all():
                        raise ValueError("nonfinite " + label)
                    np.testing.assert_allclose(value, ref[i], rtol=1e-4, atol=2e-5, err_msg=label)
            for key, ref in zip(("feedback", "logits"), expected):
                if not np.isfinite(port(key)).all() or not np.isfinite(ref[i]).all():
                    raise ValueError(f"nonfinite {role} {key} at position {i}")
                np.testing.assert_allclose(port(key)[0], ref[i], rtol=1e-4, atol=2e-5,
                                           err_msg=f"{role} {key} at position {i}")
            if port("candidate")[0] != expected[1][i].argmax():
                raise ValueError(f"{role} greedy ID mismatch at position {i}")


def check_packet(folder, tokens, expected):
    """Read every batched hidden row, including rows a rejection might discard."""
    from version.v8.scripts.compile_checked_bundle_v8 import ROOT
    sources = json.loads((folder/"target/build-identity.json").read_text())["source_sha256"]
    path = folder/"packet.so"
    exports = folder/"packet.map"
    exports.write_text("{ global: ck_verify_packet; local: *; };")
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-ffp-contract=off", "-I", ROOT/"include",
                    "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", "-Wl,--no-undefined",
                    "-Wl,--version-script=" + str(exports),
                    folder/"verify.c", *(ROOT/p for p in sorted(sources)), "-lm", "-lpthread",
                    "-o", path], check=True)
    lib = ctypes.CDLL(str(path))
    packet = lib.ck_verify_packet
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    packet.argtypes = [ptr, size, size, ctypes.c_int32, ptr, size, ptr, ptr]
    proposals = np.asarray(tokens[1:], dtype="i4")
    states = np.empty_like(expected[0], dtype="f4", order="C")
    ids = np.empty(len(tokens), "i4")
    with (folder/"target.bin").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as arena:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(arena))
        def run(position, rows):
            return packet(addr, len(arena), position, tokens[0], proposals.ctypes.data, rows,
                          ids.ctypes.data, states.ctypes.data)
        assert run(0, 0) and run(15, 2)
        assert not run(0, len(tokens))
        np.testing.assert_array_equal(ids, expected[1].argmax(axis=1))
        np.testing.assert_allclose(states, expected[0], rtol=1e-4, atol=2e-5, equal_nan=False)


@pytest.mark.parametrize("packed,q8", [(False, False), (True, False), (True, True)])
def test_standalone(tmp_path, packed, q8):
    c = geometry()
    if packed:
        c["intermediate_size"] = 64
    t, d = [dense_decoder(c, 16, draft=b) for b in (False, True)]
    rng = np.random.default_rng(1604)
    weights = {k: (rng.normal(scale=.1, size=shape) + int("norm" in k)).astype("f4")
               for k, (shape, _) in (t[0].weights | d[0].weights).items()}

    def reader(key, shape):
        yield weights[key]

    folder = tmp_path / "pair"
    if q8:
        with pytest.raises(ValueError, match="packed weights"):
            package(folder, t, d, (reader, reader), q8_activations=True)
    package(folder, t, d, (reader, reader), packed=packed, q8_activations=q8)
    if q8:
        for role in ("target", "draft"):
            assert "linear_rows_q8_0_checked_q8_activation(" in (folder/role/"generated.c").read_text()
    if packed:
        for name, value in weights.items():
            if value.ndim == 2 and name.removesuffix(".weight")+".bias" not in weights:
                blocks = value.reshape(-1, 32)
                scale = (np.max(abs(blocks), axis=1) / 127).astype("f2").astype("f4")[:, None]
                blocks[:] = np.round(blocks/scale).clip(-127, 127)*scale
    tokens = [2, 7, 4, 13]
    target = oracle(c, weights, tokens, q8=q8)
    check_entry(folder, "target", tokens, target)
    check_packet(folder, tokens, target)
    previous = target[0][:-1]
    check_entry(folder, "draft", tokens[1:], oracle(c, weights, tokens[1:], previous, q8=q8), previous)
    expected = []
    for _ in range(13):
        expected.append(int(oracle(c, weights, tokens + expected, q8=q8)[1][-1].argmax()))
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, check=True)
    for depth in (0, 1, 3, 8):
        result = json.loads(subprocess.check_output(["./decode", str(depth), "13", *map(str, tokens)],
                                                    cwd=folder, env={}))
        batched = json.loads(subprocess.check_output(["./decode", "--batch", str(depth), "13", *map(str, tokens)],
                                                    cwd=folder, env={}))
        assert batched == result
        assert result["tokens"] == expected
        if depth:
            assert result["proposed"] > 0
            assert result["accepted"] + result["bonuses"] + result["corrections"] == 13
    if q8:
        from tests.sweep_mtp_pair import sweep
        records = list(sweep(folder, tokens*3, [4, 9], [1, 3], 8, 2, 2, serial=True))
        assert len(records) == 24
        controlled = list(sweep(folder, tokens*3, [4], [1], 10, 2, 1,
                                packet_only=True, adaptive=True))
        assert [r["adaptive"] for r in controlled] == [False, False, True]
        assert controlled[-1]["budget_ns"] == controlled[0]["target_ns"] // 10
        stop = controlled[0]["tokens"][0]
        stopped = list(sweep(folder, tokens*3, [4], [3], 10, 2, 1,
                             packet_only=True, adaptive=True, eos=[stop]))
        assert len(stopped) == 3
        assert all(r["stopped"] and r["tokens"] == [stop] for r in stopped)
        for row in records:
            assert row["prefix_ns"] + row["target_ns"] + row["draft_ns"] <= row["wall_ns"]
            if not row["depth"]:
                assert row["draft_ns"] == 0
                assert row["target_rows"] == row["target_calls"] == 8
            else:
                assert row["draft_ns"] > 0
        with pytest.raises(ValueError, match="bounds"):
            list(sweep(folder, tokens, [5], [1], 2, 1, 1))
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


def test_quant_blocks():
    from version.v8.scripts.convert_safetensors_to_bump_v8 import pack_weight_rows as pack
    with pytest.raises(ValueError, match="complete"):
        pack(np.zeros((2, 16), "f4"), "Q8_0")
    with pytest.raises(ValueError, match="scale"):
        pack(np.full((1, 32), 1e10, "f4"), "Q8_0")
    x = np.zeros((3, 32), "f4")
    x[1, 0], x[2, :2] = 2**-24, [-127, 127]
    data = pack(x, "Q8_0")
    assert not data[0].any()
    assert data[1, :3].tolist() == [1, 0, 1]
    assert data[2, :4].tolist() == [0, 60, 129, 127]
    # Decode the actual packed group bit fields independently.
    x = np.random.default_rng(42).uniform(-1, 1, (3, 256)).astype("f4")
    for block, row in zip(pack(x, "Q4_K"), x):
        d, m = block[:4].view("<f2").astype(float)
        fields = block[4:16].tolist()
        for i, value in enumerate(row):
            g, j = divmod(i, 32)
            s = fields[g] & 63 if g < 4 else (fields[g+4] & 15) + (fields[g-4] >> 6)*16
            b = fields[g+4] & 63 if g < 4 else (fields[g+4] >> 4) + (fields[g] >> 6)*16
            code = (int(block[16+g//2*32+j]) >> (4*(g%2))) & 15
            assert abs(value - (code*s*d - b*m)) < .09


def test_activation_oracle():
    from tests.mtp_q8_oracle import projection
    # Unit activation scale, halfway ties round to the nearest even integer.
    inputs = np.zeros((2, 64), "f4")
    inputs[0, :5] = [.5, 1.5, -1.5, -2.5, 127]
    weights = np.eye(5, 64, dtype="f4") * 127
    np.testing.assert_array_equal(projection(inputs, weights),
                                  [[0, 254, -254, -254, 16129], [0]*5])
