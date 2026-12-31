"""Check fixed attention components independently of full checkpoint support."""
import numpy as np
import pytest

from version.v8.scripts.attention_positions_v8 import alibi_bias, relative_buckets, visibility_ranges
from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from tests.test_v8_attention_ranges_checked import build_runtime, put_request


@pytest.mark.parametrize("causal", [False, True])
def test_t5_buckets(causal):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.t5.modeling_t5 import T5Attention
    index = torch.arange(257)
    ref = T5Attention._relative_position_bucket(index[None, :] - index[:, None], bidirectional=not causal)
    np.testing.assert_array_equal(relative_buckets(len(index), causal=causal), ref.numpy())


def test_alibi_providers(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.bloom.modeling_bloom import build_alibi_tensor as bloom
    from transformers.models.falcon.modeling_falcon import build_alibi_tensor as falcon
    from transformers.models.mpt.modeling_mpt import build_mpt_alibi_tensor as mpt
    t, h, d = 17, 6, 4
    w = h*d
    g = Graph("linear_attention_bias", t, w, h, w)
    g.buffers.clear()
    ports = dict(query=t*w, key=t*w, value=t*w, bias=t*t*h)
    g.buffers.update({k: {"shape": [v]} for k, v in ports.items()})
    op = "attention_additive_bias_f32_checked"
    g.op("result", op, op, {k: "external:" + k for k in ports}, w,
         dict(query_elements=t*w, key_elements=t*w, value_elements=t*w, bias_elements=t*t*h,
              output_elements=t*w, r=t, h=h, d=d), R=t, H=h, D=d)
    run, arena, view, lib = compile_checked_weight_graph(tmp_path, g.finish().circuit, {}, {})
    rng = np.random.default_rng(8)
    q, k, v = rng.standard_normal((3, t, h, d)).astype("f")
    for name, data in zip(("query", "key", "value"), (q / np.sqrt(d), k, v)):
        view(name)[:] = data.ravel()
    mask = torch.ones((1, t), dtype=torch.long)
    for slopes, scale in ((bloom(mask, h, torch.float32), 1.), (mpt(h, t), 1.),
                          (falcon(mask, h, torch.float32), d**-0.5)):
        view("bias")[:] = np.asarray(alibi_bias(t, h, scale=scale)).ravel()
        assert lib and run(arena, len(arena)) == 0
        logits = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(d) + slopes.numpy().reshape(h, 1, t)*scale
        logits[:, np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        ref = np.einsum("hij,jhd->ihd", weights / weights.sum(-1, keepdims=True), v)
        np.testing.assert_allclose(view("result"), ref.reshape(t, w), atol=2e-6)


def test_window_edges(tmp_path):
    t = 135
    runtime = build_runtime(tmp_path, t, t, heads=2, kv_heads=1, head_dim=4)
    arena, arrays, run = put_request(runtime)
    arrays["query"].fill(0)
    arrays["key"].fill(0)
    arrays["value"][:] = np.arange(t)[:, None]
    for left, right in [(64, 64), (None, None), (31, 0), (None, 0)]:
        arrays["ranges"][:] = visibility_ranges(t, left=left, right=right)
        assert run(arena, len(arena)) == 0
        for i, row in enumerate(arrays["output"]):
            ref = [j for j in range(t) if (left is None or i-j <= left)
                   and (right is None or j-i <= right)]
            np.testing.assert_allclose(row, np.mean(ref), atol=2e-5)
    np.testing.assert_array_equal(visibility_ranges(4097, left=4095, right=0)[-1], [1, 4097, 4097, 4097])


@pytest.mark.parametrize("heads,rotary,base", [(12, 64, 1000.), (32, 16, 10000.)])
def test_full_and_partial_split_rotary(tmp_path, heads, rotary, base):
    """Nomic and StableLM publisher head geometry, including unchanged suffix lanes."""
    d = 64
    width = heads*d
    g = Graph("split_rotation", 1, width, heads, width)
    g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})
    g.op("rotated", "rope_split_partial_position_checked",
         "rope_split_partial_position_f32_checked", {"input": "external:input"}, width,
         dict(input_elements=width, output_elements=width, heads=heads, head_dim=d,
              rotary_dim=rotary, capacity=2048), H=heads, D=d, RD=rotary, S=2048, freq_base=base)
    run, arena, view, lib = compile_checked_weight_graph(tmp_path, g.finish().circuit, {}, {})
    x = view("input").reshape(heads, d)
    x[:] = np.random.default_rng(35).standard_normal(x.shape)
    half = rotary//2
    for pos in (0, 7, 1023, 2047):
        assert lib and run(arena, len(arena), pos) == 0
        theta = pos / base ** (np.arange(half) / half)
        ref = (x[:, :half] + 1j*x[:, half:rotary]) * np.exp(1j*theta)
        out = view("rotated").reshape(heads, d)
        np.testing.assert_allclose(out[:, :rotary], np.column_stack((ref.real, ref.imag)), atol=4e-4)
        np.testing.assert_array_equal(out[:, rotary:], x[:, rotary:])
    assert run(arena, len(arena), 2048) != 0


def test_multi_query_causal_attention(tmp_path):
    """One shared KV head and twelve query heads as in tiny StarCoder."""
    t, h, d = 9, 12, 64
    runtime = build_runtime(tmp_path, t, t, heads=h, kv_heads=1, head_dim=d, scale=d**-0.5)
    arena, arrays, run = put_request(runtime)
    arrays["ranges"][:] = visibility_ranges(t, right=0)
    assert run(arena, len(arena)) == 0
    for i in range(t):
        q = arrays["query"][i].reshape(h, d).astype(float)
        scores = q @ arrays["key"][:i+1].T / np.sqrt(d)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        ref = weights @ arrays["value"][:i+1] / weights.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(arrays["output"][i], ref.ravel(), atol=2e-6)


def test_scaled_residual_and_parameter_free_norm(tmp_path):
    """Check residual scaling before addition and the identity-affine LayerNorm case."""
    t, c = 3, 2048
    g = Graph("residual_scaling", t, c, 32, c)
    g.buffers["branch"] = {"shape": [t, c]}
    g.op("scaled", "channel_scale_rows_checked", "channel_scale_rows_checked_f32",
         {"input": "external:branch"}, c,
         dict(input_elements=t*c, input_stride=c, scale_elements=c, output_elements=t*c,
              output_stride=c, rows=t, channels=c), refs={"scale": g.weight("gain", c)}, R=t, C=c)
    g.add("skip_result", "external:input", "scaled", c)
    g.norm("normalized", "skip_result", c, "norm", epsilon=1e-5)
    constants = {"gain": np.full(c, .22, "f"), "norm.weight": np.ones(c, "f"), "norm.bias": np.zeros(c, "f")}
    run, arena, view, lib = compile_checked_weight_graph(tmp_path, g.finish().circuit, constants, g.weights)
    rng = np.random.default_rng(11)
    view("input")[:] = rng.normal(size=(t, c))
    view("branch")[:] = rng.normal(size=(t, c))
    assert lib and run(arena, len(arena)) == 0
    ref = view("input").astype(float) + .22 * view("branch").astype(float)
    np.testing.assert_allclose(view("skip_result"), ref, atol=5e-7)
    ref = (ref - ref.mean(axis=1, keepdims=True)) / np.sqrt(ref.var(axis=1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(view("normalized"), ref, atol=2e-6)
