"""Check complete fixed Muse Q4_K prefixes without a host-side layer loop."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from version.v8.scripts.muse_gguf_prefill_v8 import compile_gguf, prefill


META = {
    "embedding_length": 256, "feed_forward_length": 256, "attention.head_count": 4,
    "attention.head_count_kv": 2, "attention.key_length": 64, "attention.value_length": 64,
    "block_count": 2, "attention.sliding_window": 2, "context_length": 16,
    "attention.sliding_window_pattern": [True, False], "attention.layer_norm_rms_epsilon": 1e-5,
    "rope.freq_base": 500000., "logit_scale": .25, "final_logit_softcapping": .5,
}


def fixture():
    # Every 32-element subgroup uses scale 1 and minimum 1. Encode
    # (nibble - 8)/64 and keep the original matrix for an independent oracle.
    graph, _, _ = prefill(META, 32, 3)
    rng = np.random.default_rng(114)
    matrices, tensors = {}, []
    for key, (shape, dtype) in graph.weights.items():
        if key == "unit.weight":
            continue
        if dtype == "Q4_K":
            q = rng.integers(0, 16, shape, dtype=np.uint8)
            matrices[key] = (q.astype(np.float32)-8)/64
            pairs = q.reshape(-1, 4, 2, 32)
            data = np.empty((len(pairs), 144), np.uint8)
            data[:, :4] = np.array([1/64, 8/64], "<f2").view("u1")
            data[:, 4:12], data[:, 12:16] = 1, 0x11
            data[:, 16:] = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(-1, 128)
        else:
            data = rng.uniform(.6, 1.4, shape).astype(np.float32)
            matrices[key] = data
        tensors.append(SimpleNamespace(name=key, data=data, shape=shape[::-1],
                                       tensor_type=SimpleNamespace(name=dtype)))
    fields = {"general.architecture": SimpleNamespace(contents=lambda: "muse-glimmer")}
    for key, value in META.items():
        fields["muse-glimmer." + key] = SimpleNamespace(contents=lambda x=value: x)
    return SimpleNamespace(fields=fields, tensors=tensors), matrices


def oracle(weights, ids):
    def project(x, key):
        # One Q8_K block per input row in this fixture.
        index = np.abs(x).argmax(axis=-1, keepdims=True)
        scale = -127 / np.take_along_axis(x, index, axis=-1)
        return (np.rint(x*scale) @ weights[key+".weight"].T) / scale

    def norm(x, key=None, eps=1e-5):
        inv = 1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True, dtype=np.float64).astype("f") + eps)
        return x * inv * (1 if key is None else weights[key+".weight"])

    def rotate(x):
        angles = np.outer(np.arange(3), 500000. ** (-np.arange(0, 64, 2)/64))
        z = (x[..., ::2] + 1j*x[..., 1::2]) * np.exp(1j*angles[:, None, :])
        return np.stack((z.real, z.imag), axis=-1).reshape(x.shape).astype("f")

    x = norm(weights["token_embd.weight"][ids])
    for layer in range(2):
        p = f"blk.{layer}."
        a = norm(x, p+"attn_norm")
        q, k, v = [project(a, p+"attn_"+key).reshape(3, -1, 64) for key in ("q", "k", "v")]
        q, k = norm(q, p+"attn_q_norm"), norm(k, p+"attn_k_norm")
        if layer == 0:
            q, k = rotate(q), rotate(k)
        scores = np.einsum("ihd,jhd->hij", q, k.repeat(2, axis=1))/8
        allowed = np.tri(3, dtype=bool)
        if layer == 0:
            allowed[2, 0] = False
        scores[:, ~allowed] = -np.inf
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        y = np.einsum("hij,jhd->ihd", probs, v.repeat(2, axis=1)).reshape(3, 256)
        y /= 1 + np.exp(-project(a, p+"attn_gate"))
        x += norm(project(y, p+"attn_output"), p+"post_attention_norm", 1e-8)
        a = norm(x, p+"ffn_norm")
        gate = project(a, p+"ffn_gate")
        act = gate * project(a, p+"ffn_up") / (1 + np.exp(-gate))
        x += norm(project(act, p+"ffn_down"), p+"post_ffw_norm", 1e-8)
    raw = project(norm(x[-1:], "output_norm"), "output")
    return .5 * np.tanh(.25 * raw / .5)


def test_generated_prefill_and_recovery(tmp_path):
    reader, weights = fixture()
    fn, arena, view, _ = compile_gguf(tmp_path, reader, 3)
    ids = view("ids", np.int32)
    ids[:] = [1, 32, 3]
    assert fn(arena, len(arena)) != 0
    for seq in ([0, 1, 2], [3, 7, 3]):
        ids[:] = seq
        assert fn(arena, len(arena)) == 0
        expected = oracle(weights, seq)
        np.testing.assert_allclose(view("logits"), expected, atol=2e-5, rtol=2e-5)
        assert view("next_token", np.int32)[0] == expected.argmax()


def test_reject_missing_mixed_or_transposed():
    reader, _ = fixture()
    reader.tensors[0].tensor_type.name = "Q5_K"
    with pytest.raises(ValueError, match="expected Q4_K"):
        compile_gguf(None, reader, 3)
    reader, _ = fixture()
    reader.tensors[0].shape.reverse()
    with pytest.raises(ValueError, match="unexpected dimensions"):
        compile_gguf(None, reader, 3)
    reader, _ = fixture()
    reader.tensors.pop()
    with pytest.raises(ValueError, match="expected Q4_K"):
        compile_gguf(None, reader, 3)
    with pytest.raises(ValueError, match="geometry"):
        prefill(dict(META, **{"attention.sliding_window_pattern": [True]}), 32, 3)


def test_published_prefixes(tmp_path):
    """Opt in with CK_MUSE_Q4_K_GGUF and a TMPDIR with 16 GiB free.

    The existing CKE benchmark supplies a differential reference only. Its
    reductions differ from the generated graph, especially at Q8_K rounding
    boundaries. This test gates greedy agreement and aggregate score drift.
    """
    path = os.environ.get("CK_MUSE_Q4_K_GGUF")
    if not path:
        pytest.skip("set CK_MUSE_Q4_K_GGUF to the Muse Glimmer 1.5 Q4_K checkpoint")
    import gguf
    from benchmarks.run_muse_glimmer_gguf_v8 import Decoder, bind_engine

    engine = bind_engine(Path(__file__).resolve().parents[1] / "build/libckernel_engine.so")
    reader = gguf.GGUFReader(path)
    ids = [int(n) for n in (Path(__file__).parent / "fixtures/muse15/rollover.ids").read_text().split()]
    prefixes = (ids[:3], ids[-3:], ids[8:11])
    # Each independent reference is a fixed prefix. No sampled token drives input.
    references = [Decoder(reader, engine, 3).step(prefix) for prefix in prefixes]
    fn, arena, view, _ = compile_gguf(tmp_path, reader, 3)
    for prefix, expected in zip(prefixes, references, strict=True):
        view("ids", np.int32)[:] = prefix
        assert fn(arena, len(arena)) == 0
        logits = view("logits")[0]
        cosine = logits @ expected / (np.linalg.norm(logits)*np.linalg.norm(expected))
        error = np.abs(logits - expected).max()
        token = view("next_token", np.int32)[0]
        print(f"Muse {prefix} token={token} cosine={cosine:.8f} max_abs={error:.8f} arena={len(arena)}")
        assert token == logits.argmax() == expected.argmax()
        assert cosine >= .995 and error < 1
