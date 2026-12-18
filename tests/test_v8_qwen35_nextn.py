from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.test_v8_inkling2_routed_moe import pack_quant
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.qwen35_nextn_v8 import nextn_ingress


def test_generated_ingress():
    rows, width, eps = 3, 32, 1e-6
    graph = nextn_ingress(rows, width, eps)
    rng = np.random.default_rng(1620)
    codes = rng.integers(-4, 5, (width, 2 * width), dtype=np.int8)
    weights = {"nextn.eh_proj": pack_quant(codes, "q8_0")}
    inputs = {}
    expected = []
    for name, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        x = inputs[name] = rng.standard_normal((rows, width), dtype=np.float32)
        gamma = weights["nextn." + role] = rng.standard_normal(width, dtype=np.float32)
        expected.append(x / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps) * gamma)
    with TemporaryDirectory() as tmp:
        fn, arena, view, lib = compile_checked_weight_graph(Path(tmp), graph.circuit, weights, graph.weights)
        for name, x in inputs.items():
            view(name)[:] = x
        assert fn(arena, len(arena)) == 0
        joined = np.concatenate(expected, axis=1)
        np.testing.assert_allclose(view("joined"), joined, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(view("projected"), joined @ (codes.T * 0.125), atol=5e-6, rtol=2e-6)
        view("hidden")[0, 0] = np.nan
        assert fn(arena, len(arena)) != 0


@pytest.mark.parametrize("args", [(0, 32, 1e-6), (1, 17, 1e-6), (1, 32, float("nan"))])
def test_invalid_ingress(args):
    with pytest.raises(ValueError):
        nextn_ingress(*args)


def tiny_draft(**overrides):
    from version.v8.scripts.qwen35_nextn_v8 import nextn_block

    text = dict(model_type="qwen3_5_text", hidden_size=32, intermediate_size=48, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, vocab_size=64, rms_norm_eps=1e-6,
                mtp_num_hidden_layers=1, attn_output_gate=True, tie_word_embeddings=True,
                mtp_use_dedicated_embeddings=False, hidden_act="silu", attention_bias=False,
                max_position_embeddings=128,
                rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25))
    text.update(overrides)
    graph, _ = nextn_block(text, 64)
    rng = np.random.default_rng(1604)
    weights = {}
    for name, (shape, _) in graph.weights.items():
        if name.endswith("self_attn.gate_proj.weight"):
            continue
        if name.endswith("q_proj.weight"):
            shape = [2*shape[0], shape[1]]
        x = rng.normal(scale=0.12, size=shape).astype(np.float32)
        weights[name] = (x.view(np.uint32) >> 16).astype(np.uint16)
    return text, weights, weights.pop("tied.weight")


def test_nextn_transactions(tmp_path, monkeypatch):
    from version.v8.scripts import compile_checked_bundle_v8 as compiler
    from version.v8.scripts.qwen35_nextn_v8 import NextNSession

    args = tiny_draft()
    session = NextNSession(tmp_path / "draft", *args, 64, 3)
    control = NextNSession(tmp_path / "control", *args, 64, 3)
    monkeypatch.setattr(compiler, "compile_native_graph", lambda *a, **kw: pytest.fail("recompiled"))
    rng = np.random.default_rng(154)
    anchor = 5
    for matched, consumed in ((0, 1), (1, 2), (2, 3), (3, 4), (3, 1), (3, 2), (3, 3)):
        start = session.position
        hidden = rng.normal(size=(5, 64)).astype(np.float32)[:, ::2]
        with pytest.raises(ValueError, match="invalid token or predecessor"):
            session.propose(anchor, hidden[0].astype(np.float64), 3)
        drafts = session.propose(anchor, hidden[0], 3)
        ids = [*drafts, 7]
        ids[matched] = (ids[matched] + 1) % 64
        scores = np.eye(64, dtype=np.uint16)[ids] * 0x3f80
        with pytest.raises(ValueError):
            session.verify(scores[:-1])
        with pytest.raises(ValueError, match="expected one BF16 target row"):
            session.verify(scores.astype(np.int16))
        bad = scores.copy()
        bad[-1, 1] = 0x7fc0
        with pytest.raises(ValueError):
            session.verify(bad)
        verified = session.verify(np.repeat(scores, 2, axis=1)[:, ::2])
        assert verified == tuple(ids[:matched+1])
        with pytest.raises(ValueError):
            session.advance(anchor, hidden[0])
        with pytest.raises(ValueError):
            session.commit(len(verified)+1, hidden)
        with pytest.raises(ValueError, match="invalid consumed count or target predecessors"):
            session.commit(consumed, hidden[1:consumed].astype(np.float64))
        if consumed == 4:
            # A late error after one repaired cache entry must not publish a partial commit.
            broken = hidden[1:consumed].copy()
            broken[-1, 0] = np.nan
            with pytest.raises(ValueError):
                session.commit(consumed, broken)
        assert session.position == start
        session.commit(consumed, hidden[1:consumed])
        for i, token in enumerate([anchor, *verified[:consumed-1]]):
            control.advance(token, hidden[i])
        assert session.position == control.position == start + consumed
        for key in ("cache_k", "cache_v"):
            np.testing.assert_array_equal(session.view(key)[:, :session.position], control.view(key)[:, :control.position])
        anchor = verified[consumed-1]
        assert control.advance(anchor, hidden[4]) == session.advance(anchor, hidden[4])
        np.testing.assert_array_equal(session.view("draft_logits"), control.view("draft_logits"))
        session.propose(3, hidden[0], 2)
        session.cancel()
        assert session.position == control.position
        with pytest.raises(ValueError):
            session.commit(1, hidden[:0])


def test_nextn_rejects_wrong_geometry_and_payloads():
    from version.v8.scripts.qwen35_nextn_v8 import nextn_block, prepare_nextn_weights

    text, tensors, table = tiny_draft()
    for storage in ("Q6_K", "Q8_0", "Q4_K", "Q5_K"):
        # Q6_K has no checked tied lookup. The remaining formats need aligned inner widths.
        with pytest.raises(ValueError, match="storage or row alignment"):
            nextn_block(text, 8, storage)
    for update in (dict(num_key_value_heads=3), dict(attn_output_gate=False), dict(mtp_num_hidden_layers=2)):
        with pytest.raises(ValueError):
            nextn_block(dict(text, **update), 8)
    graph, _ = nextn_block(text, 8)
    with pytest.raises(ValueError):
        prepare_nextn_weights(text, graph, tensors, table.astype(np.float32))
    with pytest.raises(ValueError):
        prepare_nextn_weights(text, graph, tensors, table, lm_head=table)
    untied = dict(text, tie_word_embeddings=False)
    separate, _ = nextn_block(untied, 8)
    for head in (None, table[:-1], table.astype(np.float32)):
        with pytest.raises(ValueError):
            prepare_nextn_weights(untied, separate, tensors, table, lm_head=head)
    tensors.pop("mtp.norm.weight")
    with pytest.raises(ValueError):
        prepare_nextn_weights(text, graph, tensors, table)


@pytest.mark.parametrize("storage", ["F32", "Q8_0", "Q4_K", "Q5_K"])
@pytest.mark.parametrize("tied", [True, False])
def test_nextn_full_sequence_oracle(tmp_path, storage, tied):
    """Independent full attention in FP64 using the exact values encoded in each fixture."""
    from tests.test_v8_intellect3_gguf import q4_k_blocks, q5_k_blocks, q8_0_blocks
    from version.v8.scripts.qwen35_nextn_v8 import NextNSession, nextn_block, prepare_nextn_weights

    geometry = {} if storage == "F32" else dict(hidden_size=256, intermediate_size=256, num_attention_heads=16,
                                               num_key_value_heads=8)
    text, tensors, table = tiny_draft(**geometry)
    heads = text["num_attention_heads"]
    kv = text["num_key_value_heads"]
    rng = np.random.default_rng(43)
    payload, dense = {}, {}
    text["tie_word_embeddings"] = tied
    tables = {"input": table} if tied else {"input": table, "output": table[::-1].copy()}
    for key, tensor in {**tensors, **tables}.items():
        if storage == "F32" or tensor.ndim == 1:
            payload[key] = tensor
            dense[key] = (tensor.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        else:
            pack = {"Q8_0": q8_0_blocks, "Q4_K": q4_k_blocks, "Q5_K": q5_k_blocks}[storage]
            payload[key], values = pack(rng, tensor.size // (32 if storage == "Q8_0" else 256))
            dense[key] = values.reshape(tensor.shape).astype(np.float64)
    table = payload.pop("input")
    head = payload.pop("output", None)
    if storage != "F32":
        graph, _ = nextn_block(text, 4, storage)
        with pytest.raises(ValueError, match="packed byte span"):
            prepare_nextn_weights(text, graph, payload, table[:-1], lm_head=head)
    session = NextNSession(tmp_path, text, payload, table, 4, 2, storage=storage, lm_head=head)
    if storage != "F32":
        import json

        calls = json.loads((tmp_path / "block" / "call.json").read_text())["operations"]
        providers = [op["call_abi"]["kernel_id"] for op in calls]
        assert providers[0] == f"embedding_lookup_{storage.lower()}_checked_f32"
        assert providers.count(f"linear_rows_{storage.lower()}_checked_f32") == 10
        assert "linear_rows_checked_no_bias_f32" not in providers
    ids = [2, 17, 52, 1]
    hidden = np.random.default_rng(41).normal(size=(4, text["hidden_size"])).astype(np.float32)

    def weight(name):
        return dense["mtp."+name+".weight"]

    def norm(x, name):
        return (1 + weight(name)) * x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-6)

    def rotate(x):
        angles = np.arange(4)[:, None, None] / (1e7 ** np.array([0, .5]))
        a, b = x[..., :2], x[..., 2:4]
        return np.concatenate([a*np.cos(angles)-b*np.sin(angles),
                               b*np.cos(angles)+a*np.sin(angles), x[..., 4:]], -1)

    t = dense["input"]
    joined = np.concatenate([norm(t[ids], "pre_fc_norm_embedding"),
                             norm(hidden.astype(np.float64), "pre_fc_norm_hidden")], axis=1)
    x = joined @ weight("fc").T
    z = norm(x, "layers.0.input_layernorm")
    p = "layers.0.self_attn."
    q, gate = np.split((z @ weight(p+"q_proj").T).reshape(4, heads, 32), 2, axis=-1)
    q = rotate(norm(q, p+"q_norm"))
    k = rotate(norm((z @ weight(p+"k_proj").T).reshape(4, kv, 16), p+"k_norm"))
    v = (z @ weight(p+"v_proj").T).reshape(4, kv, 16)
    scores = np.einsum("thd,shd->hts", q, k.repeat(2, axis=1)) / 4
    scores[:, np.triu_indices(4, 1)[0], np.triu_indices(4, 1)[1]] = -np.inf
    prob = np.exp(scores - scores.max(-1, keepdims=True))
    attn = np.einsum("hts,shd->thd", prob/prob.sum(-1, keepdims=True), v.repeat(2, axis=1))
    x += (attn / (1 + np.exp(-gate))).reshape(4, heads*16) @ weight(p+"o_proj").T
    z = norm(x, "layers.0.post_attention_layernorm")
    p = "layers.0.mlp."
    gate = z @ weight(p+"gate_proj").T
    x += ((z @ weight(p+"up_proj").T) * gate / (1+np.exp(-gate))) @ weight(p+"down_proj").T
    logits = norm(x, "norm") @ (t if tied else dense["output"]).T
    for i, token in enumerate(ids):
        assert session.advance(token, hidden[i]) == logits[i].argmax()
        np.testing.assert_allclose(session.view("draft_logits")[0], logits[i], atol=3e-6, rtol=3e-6)
    with pytest.raises(ValueError):
        session.advance(0, hidden[0])


def test_nextn_sections_and_bridge_reach_generated_calls(tmp_path):
    import json
    from version.v8.scripts.qwen35_nextn_v8 import NextNSession

    session = NextNSession(tmp_path, *tiny_draft(), 8, 3)
    assert session.capabilities == ("draft", "greedy_verify", "draft_transaction")
    # A missing binding cannot claim native features.
    state = session._session.state
    state.predecessor = state.block_bytes
    assert session.capabilities == ()
    with pytest.raises(ValueError):
        session.advance(1, np.zeros(32, np.float32))
    assert session.position == 0
    block = tmp_path / "block"
    graph = json.loads((block / "circuit.json").read_text())
    sections = graph["block_types"]["block"]
    assert [x["id"] for x in sections["header"]] == ["embedding", "enorm", "hnorm", "joined", "projected"]
    assert [x["id"] for x in sections["footer"]] == ["draft_hidden", "draft_logits", "proposal"]
    calls = json.loads((block / "call.json").read_text())["operations"]
    assert [op["section"] for op in calls] == ["header"] * 5 + ["body"] * 19 + ["footer"] * 3
    declared = sections["header"] + sections["body"]["ops"] + sections["footer"]
    for call, op in zip(calls, declared, strict=True):
        if op["op"] == "rmsnorm_rows_checked":
            assert "kernel" not in op
            assert call["resolved_contract"]["contract_id"] == "rmsnorm_checked_fp32_square_fp32_sum"
            assert call["call_abi"]["kernel_id"] == "rmsnorm_rows_checked_f32"
        else:
            assert call["call_abi"]["kernel_id"] == op["kernel"]
    draft = json.loads((block / "execution-bindings.json").read_text())["ports"]
    verify = json.loads((tmp_path / "verify" / "execution-bindings.json").read_text())["ports"]
    assert draft["predecessor"]["shape"] == draft["feedback"]["shape"] == [1, 32]
    assert draft["candidate"]["dtype"] == verify["packet"]["dtype"] == "i32"
    assert verify["target"]["shape"] == [4, 64] and verify["target"]["dtype"] == "bf16"

    from version.v8.scripts.checked_mtp_session_v8 import bridge_offsets
    from version.v8.scripts.checked_execution_exports_v8 import load_exports

    verify_bindings = json.loads((tmp_path / "verify" / "execution-bindings.json").read_text())
    bindings = json.loads((block / "execution-bindings.json").read_text())
    for key, bad in (("dtype", "bf16"), ("shape", [1, 31]), ("buffer", "hidden")):
        previous = bindings["ports"]["feedback"][key]
        bindings["ports"]["feedback"][key] = bad
        with pytest.raises(ValueError, match="feedback"):
            bridge_offsets(bindings, verify_bindings, 32, 64, 3)
        bindings["ports"]["feedback"][key] = previous
    bindings["entry_parameters"].pop()
    with pytest.raises(ValueError, match="signature"):
        bridge_offsets(bindings, verify_bindings, 32, 64, 3)
    (block / "execution-bindings.json").write_text(json.dumps(bindings))
    with pytest.raises(ValueError, match="bindings differ"):
        load_exports(block, session._lib)
