"""Compile a checked GQA entry and compare explicit key visibility."""
import ctypes as C
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph
from version.v8.decision.packed_question_layout import Question, pack_questions


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    return build_runtime(tmp_path_factory.mktemp("attention_ranges"), 4, 8)


def build_runtime(folder, queries, memory, *, heads=4, kv_heads=2, head_dim=3,
                  scale=0.5, bf16=False, relative_rows=None, math_attention=False, score_rows=1, pv_fp32=False, lanes_and_pairs=False, tree64=False):
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    q_elements, kv_elements = queries * q_width, memory * kv_width
    scratch = q_elements + score_rows * memory
    provider = "attention_ranges_checked_bf16" if bf16 else "attention_ranges_checked_f32"
    if tree64:
        assert bf16 and not (math_attention or pv_fp32 or lanes_and_pairs)
        provider = "attention_ranges_checked_bf16_tree64"
    if math_attention:
        assert bf16
        provider = "attention_ranges_checked_bf16_math"
    if pv_fp32:
        assert bf16 and not math_attention
        provider = "attention_ranges_checked_bf16_pv_f32"
    if lanes_and_pairs:
        assert bf16 and not math_attention and not pv_fp32
        provider = "attention_ranges_checked_bf16_softmax_lanes_pv_pairs"
    buffers = {
        "query": {"shape": [queries, q_width]},
        "key": {"shape": [memory, kv_width]},
        "value": {"shape": [memory, kv_width]},
        "ranges": {"shape": [queries, 4]},
        "output": {"shape": [queries, q_width]},
    }
    op = {
        "id": "attend", "op": "attention_ranges_checked",
        "kernel": provider, "returns_status": True,
        "graph_slots": {
            "inputs": {name: f"external:{name}" for name in ("query", "key", "value", "ranges")},
            "outputs": {"output": "output"},
        },
        "params": {
            "Q": queries, "S": memory, "H": heads, "G": kv_heads, "D": head_dim,
            "X": scratch, "scale": scale,
            "call_constants": {
                "query_elements": q_elements, "key_elements": kv_elements, "value_elements": kv_elements,
                "range_elements": queries * 4, "output_elements": q_elements, "scratch_elements": scratch,
                "query_tokens": queries, "memory_tokens": memory, "heads": heads, "kv_heads": kv_heads,
                "head_dim": head_dim,
            },
        },
    }
    if math_attention:
        op["op"] = "attention_ranges_bf16_output_only"
        del op["kernel"]
    elif provider == "attention_ranges_checked_bf16":
        op["op"] = "attention_packed_scalar_fp64"
        del op["kernel"]
    elif tree64 or pv_fp32 or lanes_and_pairs:
        op["op"] = ("attention_packed_tree64" if tree64 else
                    "attention_ordered_value" if pv_fp32 else "attention_pair_value")
        del op["kernel"]
    if relative_rows is not None:
        provider = "attention_relative_ranges_checked_f32"
        op.update(op="attention_relative_ranges_checked", kernel=provider)
        extra = {"relative_key": [relative_rows, q_width],
                 "content_bias": [q_width], "position_bias": [q_width]}
        buffers.update({name: {"shape": shape} for name, shape in extra.items()})
        op["graph_slots"]["inputs"].update({name: f"external:{name}" for name in extra})
        op["params"]["P"] = relative_rows
        op["params"]["call_constants"].update(relative_rows=relative_rows,
                                             relative_elements=relative_rows * q_width, bias_elements=q_width)
    graph = {
        "version": 3, "name": "bounded_attention_ranges", "family": "bounded_graph",
        "contract": {"runtime_invariants": {"inference_only": True}},
        "checked_native_entry": True, "activation_buffers": buffers,
        "activation_bindings": {name: name for name in buffers},
        "native_entry": {
            "function": "ck_test_attention_ranges",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {
            "sequence": ["header", "body", "footer"], "header": [],
            "body": {"type": "dense", "ops": [op]}, "footer": [],
        }},
    }
    if provider == "attention_ranges_checked_f32":
        graph["required_numerical_contracts"] = {
            "attention_ranges_checked": {
                "op": "attention_ranges_checked",
                "operation_interface": "attention.two_ranges.token_major.gqa.fp32.checked.v1",
                "template_ops": ["attention_ranges_checked"],
                "phases": {"prefill": {
                    "contract_id": "attention_ranges_scalar_fp64_dot_fp32_scores_fp64_softmax",
                    "validation": "validated",
                    "evidence": "tests/test_v8_attention_ranges_checked.py::test_generated_clean_prefix_and_active_block_against_pytorch",
                }},
                "checkpoint": {
                    "id": "checked.attention_ranges_checked",
                    "producer": "attention_ranges_checked",
                    "logical_layout": "token_major",
                    "axis_names": ["token", "channel"],
                },
            },
        }
    dtypes = {"ranges": "i32"}
    if bf16:
        dtypes.update(dict.fromkeys(("query", "key", "value", "output"), "bf16"))
    source = {
        "config": {"num_layers": 1, "embed_dim": q_width, "num_heads": heads, "num_kv_heads": kv_heads,
                   "head_dim": head_dim, "intermediate_size": q_width * 2, "context_length": memory,
                   "max_seq_len": memory, "activation_buffer_dtypes": dtypes},
        "entries": [], "quant_summary": {}, "template": graph,
    }
    path = folder / "circuit.json"
    path.write_text(json.dumps(graph))
    layout, calls, _, lib, invoke = compile_native_graph(folder, source, path)
    assert [row["function"] for row in calls["operations"]] == [f"ck_{provider}"]
    if provider == "attention_ranges_checked_f32":
        assert calls["operations"][0]["resolved_contract"]["resolved_contract_id"] == (
            "attention_ranges_scalar_fp64_dot_fp32_scores_fp64_softmax"
        )
    elif bf16 and relative_rows is None:
        from version.v8.scripts.codegen_checked_calls_v8 import CheckedCallCodegenError, emit_checked_calls
        row = calls["operations"][0]
        expected = {
            "attention_ranges_checked_bf16": "attention_ranges_scalar_fp64_reduction_bf16_eager_boundaries",
            "attention_ranges_checked_bf16_math": "attention_ranges_scalar_fp64_reduction_bf16_output_only",
        }.get(provider, provider)
        assert row["resolved_contract"]["resolved_contract_id"] == expected
        stale = {**calls, "operations": [{**row, "op": "attention_ranges_checked"}]}
        with pytest.raises(CheckedCallCodegenError, match="numerical contract"):
            emit_checked_calls(stale, Path(__file__).resolve().parents[1])
    offsets = {row["name"]: row["abs_offset"] for row in layout["memory"]["activations"]["buffers"]}
    return buffers, offsets, layout["memory"]["arena"]["total_size"], lib, invoke


def put_request(runtime, *, bf16=False):
    buffers, offsets, size, _lib, invoke = runtime
    storage = (C.c_uint8 * (size + 63))()
    arena = (C.c_uint8 * size).from_buffer(storage, (-C.addressof(storage)) & 63)
    arrays = {
        name: np.ndarray(spec["shape"], dtype="i4" if name == "ranges" else "u2" if bf16 else "f4",
                         offset=offsets[name], buffer=arena)
        for name, spec in buffers.items()
    }
    if not bf16:
        rng = np.random.default_rng(611)
        for name in ("query", "key", "value"):
            arrays[name][:] = rng.normal(size=arrays[name].shape)
    return arena, arrays, invoke


def dense_oracle(arrays):
    q = arrays["query"].reshape(4, 4, 3).astype("f8").transpose(1, 0, 2)
    k = np.repeat(arrays["key"].reshape(8, 2, 3).astype("f8").transpose(1, 0, 2), 2, axis=0)
    v = np.repeat(arrays["value"].reshape(8, 2, 3).astype("f8").transpose(1, 0, 2), 2, axis=0)
    mask = np.zeros((4, 8), dtype=bool)
    for row, (a, b, c, d) in enumerate(arrays["ranges"]):
        mask[row, a:b] = True
        mask[row, c:d] = True
    scores = np.where(mask, (q @ k.transpose(0, 2, 1)) * 0.5, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    output = (probs @ v).transpose(1, 0, 2).reshape(4, 12)
    return output, (q, k, v, mask)


def test_generated_independent_question_ranges_and_invalid_input(runtime):
    arena, a, invoke = put_request(runtime)
    a["ranges"][:] = [[0, 2, 2, 4], [0, 2, 2, 4], [0, 2, 5, 8], [0, 2, 5, 8]]
    assert invoke(arena, len(arena)) == 0
    expected, _ = dense_oracle(a)
    np.testing.assert_allclose(a["output"], expected, rtol=1e-6, atol=1e-6)

    before = a["output"].copy()
    a["value"][2:4] += 23
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(a["output"][2:], before[2:])
    assert not np.allclose(a["output"][:2], before[:2])

    a["output"].fill(-91)
    a["ranges"][-1] = [0, 4, 3, 8]
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(a["output"], -91)
    a["ranges"][-1] = [0, 2, 5, 8]
    assert invoke(arena, len(arena)) == 0


def test_generated_clean_prefix_and_active_block_against_pytorch(runtime):
    torch = pytest.importorskip("torch")
    arena, a, invoke = put_request(runtime)
    a["ranges"][:] = [0, 2, 4, 8]
    assert invoke(arena, len(arena)) == 0
    _, (q, k, v, mask) = dense_oracle(a)
    t = torch.nn.functional.scaled_dot_product_attention(
        torch.tensor(q), torch.tensor(k), torch.tensor(v),
        attn_mask=torch.tensor(mask), scale=0.5,
    ).transpose(0, 1).reshape(4, 12)
    np.testing.assert_allclose(a["output"], t.numpy(), rtol=1e-6, atol=1e-6)


def test_publisher_token_blocks_against_separate_branch_oracle(tmp_path):
    torch = pytest.importorskip("torch")
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/decision/block_packed_bison_request.json").read_text()
    )
    prefix = tuple(fixture["prefix"])
    questions = tuple(
        Question(row["name"], tuple(row["tokens"]), tuple(map(tuple, row["options"])))
        for row in fixture["questions"]
    )
    prefix_len = len(prefix)
    total = prefix_len + sum(len(q.tokens) for q in questions)
    # Use a smaller window to exercise expiry within this short request.
    window = 24
    packed = pack_questions(prefix, questions, vocab_size=262144, sliding_window=window, capacity=total)
    assert packed.position_ids == tuple(range(prefix_len)) + tuple(
        position for q in questions for position in range(prefix_len, prefix_len + len(q.tokens))
    )
    assert packed.answers == (
        ("refund", prefix_len + len(questions[0].tokens) - 1, (("yes", 236776), ("no", 236799))),
        ("team", total - 1, (("billing", 236776), ("technical", 236799), ("fraud", 236780))),
    )
    with pytest.raises(ValueError, match="exceeds token capacity"):
        pack_questions(prefix, questions, vocab_size=262144, sliding_window=window, capacity=total - 1)

    arena, a, invoke = put_request(build_runtime(tmp_path, total, total))
    q = torch.from_numpy(a["query"]).reshape(total, 4, 3).transpose(0, 1)
    k = torch.from_numpy(a["key"]).reshape(total, 2, 3).transpose(0, 1).repeat_interleave(2, dim=0)
    v = torch.from_numpy(a["value"]).reshape(total, 2, 3).transpose(0, 1).repeat_interleave(2, dim=0)

    def reference(start, end, sliding):
        memory = list(range(prefix_len)) + list(range(start, end)) if start else list(range(end))
        local_q = torch.arange(len(memory) - (end - start), len(memory))[:, None]
        local_k = torch.arange(len(memory))[None, :]
        mask = (local_k <= local_q) & (local_k > local_q - window) if sliding else None
        out = torch.nn.functional.scaled_dot_product_attention(
            q[:, start:end], k[:, memory], v[:, memory], attn_mask=mask, scale=0.5,
        )
        return out.transpose(0, 1).reshape(end - start, 12).numpy()

    for sliding, ranges in [(False, packed.full_ranges), (True, packed.sliding_ranges)]:
        expected = [reference(0, prefix_len, sliding)]
        start = prefix_len
        for question in questions:
            end = start + len(question.tokens)
            expected.append(reference(start, end, sliding))
            start = end
        a["ranges"][:] = ranges
        assert invoke(arena, len(arena)) == 0
        np.testing.assert_allclose(a["output"], np.concatenate(expected), rtol=1e-6, atol=1e-6)

    a["ranges"][:] = packed.full_ranges
    row = packed.answers[1][1]
    a["ranges"][row] = [0, total, total, total]
    assert invoke(arena, len(arena)) == 0
    assert not np.allclose(a["output"][row], reference(row - len(questions[1].tokens) + 1, total, False)[-1])


@pytest.mark.parametrize("head_dim", [7, 19, 128])
@pytest.mark.parametrize("math_attention", [False, True])
def test_generated_bf16_attention_against_pytorch(tmp_path, head_dim, math_attention):
    torch = pytest.importorskip("torch")
    folder = tmp_path / "bf16"
    folder.mkdir()
    arena, arrays, invoke = put_request(
        build_runtime(folder, 5, 12, head_dim=head_dim, bf16=True, math_attention=math_attention), bf16=True,
    )
    generator = torch.Generator().manual_seed(37)
    inputs = {}
    for name in ("query", "key", "value"):
        inputs[name] = torch.randn(arrays[name].shape, generator=generator).bfloat16()
        arrays[name][:] = inputs[name].view(torch.uint16).numpy()
    arrays["ranges"][:] = [[0, 4, 4, 4], [0, 4, 4, 6], [0, 4, 4, 6], [0, 4, 7, 12], [0, 4, 7, 12]]
    q = inputs["query"].reshape(5, 4, head_dim).transpose(0, 1)
    k = inputs["key"].reshape(12, 2, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
    v = inputs["value"].reshape(12, 2, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
    mask = torch.zeros((5, 12), dtype=torch.bool)
    mask[0, :4] = True
    mask[1:3, :6] = True
    mask[3:, :4] = True
    mask[3:, 7:] = True
    if math_attention:
        scores = (q.double() @ k.double().transpose(-1, -2) * 0.5).float().masked_fill(~mask, -torch.inf).double()
        exps = (scores - scores.amax(dim=-1, keepdim=True)).exp().float().double()
        weighted = ((exps @ v.double()) / exps.sum(dim=-1, keepdim=True)).float().bfloat16()
    else:
        scores = (q @ k.transpose(-1, -2) * 0.5).masked_fill(~mask, -torch.inf)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).bfloat16()
        weighted = probs @ v
    expected = weighted.transpose(0, 1).reshape(5, 4 * head_dim)
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"], expected.view(torch.uint16).numpy())
    before = arrays["output"].copy()
    arrays["key"][0, 0] = 0x7F80
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(arrays["output"], before)
    arrays["key"][:] = inputs["key"].view(torch.uint16).numpy()
    arrays["value"][-1, -1] = 0x7f81
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(arrays["output"], before)


@pytest.mark.parametrize("math_attention", [False, True])
def test_generated_bf16_scores_and_values_keep_ascending_accumulation(tmp_path, math_attention):
    arena, a, invoke = put_request(build_runtime(
        tmp_path, 1, 4, heads=1, kv_heads=1, head_dim=19, scale=1.0, bf16=True, math_attention=math_attention,
    ), bf16=True)

    def bits(values):
        return (np.asarray(values,dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)

    for role in ("query", "key", "value"):
        a[role].fill(0)
    a["query"][0,:3] = bits([2**55,1,-2**55])
    a["key"][0,:3] = bits([1,1,1])  # Ordered dot is zero; a reassociation could make it one.
    a["value"][:,0] = bits([2**55,4,-2**55,0])  # Ordered weighted sum is also zero.
    a["value"][0,18] = bits(4)  # Uniform softmax leaves one in the scalar channel tail.
    a["ranges"][:] = [0,4,4,4]
    assert invoke(arena,len(arena)) == 0
    expected = np.zeros_like(a["output"])
    expected[0,18] = bits(1)
    np.testing.assert_array_equal(a["output"],expected)


def test_generated_math_attention_parallel_ranges_and_atomic_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("CK_NUM_THREADS", "4")
    cases = []
    rng = np.random.default_rng(205)
    for score_rows in (1, 16):
        folder = tmp_path / str(score_rows)
        folder.mkdir()
        cases.append(put_request(build_runtime(
            folder, 65, 23, head_dim=19, bf16=True, math_attention=True, score_rows=score_rows,
        ), bf16=True))
    _, serial, _ = cases[0]
    for name in ("query", "key", "value"):
        data = rng.standard_normal(serial[name].shape, dtype=np.float32).view(np.uint32)
        bits = (data >> 16).astype(np.uint16)
        for _, arrays, _ in cases:
            arrays[name][:] = bits
    for arena, arrays, invoke in cases:
        arrays["ranges"][:] = [0, 9, 11, 23]
        assert invoke(arena, len(arena)) == 0
    arena, parallel, invoke = cases[1]
    baseline = serial["output"].copy()
    np.testing.assert_array_equal(parallel["output"], baseline)
    query_row, key_row = parallel["query"][-1].copy(), parallel["key"][-1].copy()
    parallel["query"][-1, 0] = parallel["key"][-1, 0] = 0x7F7F
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(parallel["output"], baseline)
    parallel["query"][-1], parallel["key"][-1] = query_row, key_row
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(parallel["output"], baseline)


@pytest.mark.parametrize("bf16", [False, True])
def test_generated_episode_prefix_tree_matches_independent_histories(tmp_path, bf16):
    """Replay the published prefix-tree visibility on synthetic Q/K/V.

    The trunk contains the instruction and all observation tokens. Physical
    packing puts action branches after the trunk, with their visibility ending
    at the observation for their own timestep.
    """
    instruction = (0, 1)
    observations = ((2, 3), (4,), (5, 6, 7))
    actions = ((8, 9), (10,), (11, 12, 13))
    trunk = instruction + tuple(token for frame in observations for token in frame)
    total = len(trunk) + sum(map(len, actions))
    arena, a, invoke = put_request(
        build_runtime(tmp_path, total, total, head_dim=7, bf16=bf16, math_attention=bf16), bf16=bf16,
    )

    def expand(tensor):
        return (tensor.astype(np.uint32) << 16).view(np.float32) if bf16 else tensor

    def store(tensor):
        floats = np.asarray(tensor, dtype=np.float32)
        if not bf16:
            return floats
        bits = floats.view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    rng = np.random.default_rng(611)
    for name in ("query", "key", "value"):
        a[name][:] = store(rng.normal(size=a[name].shape))
    for token in trunk:
        a["ranges"][token] = [0, token + 1, token + 1, token + 1]
    history = list(instruction)
    for frame, branch in zip(observations, actions, strict=True):
        history.extend(frame)
        for token in branch:
            a["ranges"][token] = [0, len(history), branch[0], token + 1]

    def independent_sequence(ids):
        # Each episode step constructs a fresh sequence with its observation
        # history and just its own action, then uses ordinary causal attention.
        q = expand(a["query"][ids]).reshape(len(ids), 4, 7).astype(np.float64)
        k = expand(a["key"][ids]).reshape(len(ids), 2, 7).astype(np.float64)
        v = expand(a["value"][ids]).reshape(len(ids), 2, 7).astype(np.float64)
        k, v = (tensor.repeat(2, axis=1) for tensor in (k, v))
        scores = 0.5 * np.einsum("qhd,khd->hqk", q, k)
        causal = np.tril(np.ones((len(ids), len(ids)), dtype=bool))
        scores = np.where(causal, scores, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        return np.einsum("hqk,khd->qhd", probs, v).reshape(len(ids), 28)

    # BF16 rounds the final output. The small absolute allowance also
    # covers near-zero lanes where a relative comparison would be unstable.
    tolerance = {"atol": 0.008, "rtol": 0.004} if bf16 else {"atol": 1e-6, "rtol": 1e-6}
    assert invoke(arena, len(arena)) == 0
    baseline = a["output"].copy()
    np.testing.assert_allclose(expand(baseline[list(trunk)]), independent_sequence(list(trunk)), **tolerance)
    history = list(instruction)
    for frame, branch in zip(observations, actions, strict=True):
        history.extend(frame)
        np.testing.assert_allclose(
            expand(baseline[list(branch)]), independent_sequence(history + list(branch))[-len(branch):],
            **tolerance,
        )

    # Perturb one earlier ground-truth branch and a future observation. The
    # middle branch can see neither, so its result must remain bit-identical.
    for name, ids, delta in (("value", actions[0], 23), ("key", observations[-1], 17), ("value", observations[-1], -19)):
        a[name][list(ids)] = store(expand(a[name][list(ids)]) + delta)
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(a["output"][list(actions[1])], baseline[list(actions[1])])
    assert not np.allclose(a["output"][list(actions[0])], baseline[list(actions[0])])
    assert not np.allclose(a["output"][list(actions[-1])], baseline[list(actions[-1])])

    # A shape-compatible causal mask over the packed row indices leaks both
    # kinds of content. It must disagree with the independent sequence.
    row = actions[1][0]
    a["ranges"][row] = [0, row + 1, row + 1, row + 1]
    assert invoke(arena, len(arena)) == 0
    assert not np.allclose(a["output"][row], baseline[row])


def test_generated_bf16_fp32_value_reduction(tmp_path):
    torch = pytest.importorskip("torch")
    observed = []
    for fp32 in (False, True):
        folder = tmp_path / str(fp32)
        folder.mkdir()
        runtime = build_runtime(folder, 1, 6, heads=1, kv_heads=1, head_dim=16, bf16=True, pv_fp32=fp32)
        arena, arrays, invoke = put_request(runtime, bf16=True)
        arrays["query"][:] = 0
        arrays["key"][:] = 0
        v = torch.tensor([2.0 ** 20, 2.0 ** -8, -2.0 ** 20, 0, 0, 0], dtype=torch.bfloat16)
        arrays["value"][:] = v[:, None].view(torch.uint16).numpy()
        arrays["ranges"][:] = [0, 3, 3, 6]
        assert invoke(arena, len(arena)) == 0
        output = arrays["output"].copy()
        observed.append(torch.from_numpy(output).view(torch.bfloat16))
        arrays["value"][-1, -1] = 0x7FC0
        assert invoke(arena, len(arena)) != 0
        np.testing.assert_array_equal(arrays["output"], output)
    probability = torch.tensor(1 / 6, dtype=torch.bfloat16).float()
    expected = torch.zeros((), dtype=torch.float32)
    for value in v:
        expected += probability * value.float()
    torch.testing.assert_close(observed[1], expected.bfloat16().expand_as(observed[1]), rtol=0, atol=0)
    assert torch.count_nonzero(observed[0] != observed[1]) == observed[1].numel()


def test_released_zaya_layer1_fp32_value_reduction(tmp_path):
    capture = os.environ.get("CK_ZAYA_LAYER1_ATTENTION_CAPTURE")
    if not capture:
        pytest.skip("released layer-one Q/K/V operands are required")
    torch = pytest.importorskip("torch")
    with np.load(capture, allow_pickle=False) as file:
        expected = torch.from_numpy(file["oracle_context"].copy()).bfloat16().view(torch.uint16).numpy()
        inputs = {name: torch.from_numpy(file["oracle_" + checkpoint].copy()).bfloat16().view(torch.uint16).numpy()
                  for name, checkpoint in (("query", "query_rotary"), ("key", "key_rotary"), ("value", "v_mixed"))}
    for fp32, count in ((False, 1), (True, 0)):
        folder = tmp_path / str(fp32)
        folder.mkdir()
        runtime = build_runtime(folder, 6, 6, heads=8, kv_heads=2, head_dim=128,
                                scale=128 ** -0.5, bf16=True, pv_fp32=fp32)
        arena, arrays, invoke = put_request(runtime, bf16=True)
        for name, tensor in inputs.items():
            arrays[name][:] = tensor
        for row in range(6):
            arrays["ranges"][row] = 0, row + 1, row + 1, row + 1
        assert invoke(arena, len(arena)) == 0
        assert np.count_nonzero(arrays["output"] != expected) == count


def test_bf16_logical_pair_order_with_left_padding(tmp_path):
    torch = pytest.importorskip("torch")
    runtime = build_runtime(tmp_path, 1, 17, heads=1, kv_heads=1, head_dim=16, bf16=True, lanes_and_pairs=True)
    arena, arrays, invoke = put_request(runtime, bf16=True)
    arrays["query"][:] = arrays["key"][:] = 0
    v = torch.tensor([2.0**20, 2.0**-8, -(2.0**20), 0], dtype=torch.bfloat16)
    for start in (0, 1, 13):
        arrays["value"][:] = 0
        arrays["value"][start:start+4] = v[:, None].view(torch.uint16).numpy()
        arrays["ranges"][:] = [start, start+4, start+4, start+4]
        assert invoke(arena, len(arena)) == 0
        assert not arrays["output"].any()


def _ordered_tree64(torch, q, k, v):
    """Evaluate the lane order explicitly, independent of CPU matmul dispatch."""
    def tree(values, lanes):
        sums = torch.zeros((*values.shape[:-1], lanes), dtype=torch.float32)
        for chunk in values.split(lanes, dim=-1):
            sums[..., :chunk.size(-1)] += chunk
        while sums.size(-1) > 1:
            left, right = sums.chunk(2, dim=-1)
            sums = left + right
        return sums

    dot = tree(q.float().unsqueeze(2) * k.float().unsqueeze(1), 64).squeeze(-1)
    scores = (dot.bfloat16() * q.size(-1)**-0.5).float()
    # Match the checked exp approximation's explicit FP32 rounding points.
    def fma(a, b, c):
        return (a.double() * torch.as_tensor(b, dtype=torch.float32).double()
                + torch.as_tensor(c, dtype=torch.float32).double()).float()

    x = scores - scores.amax(-1, keepdim=True)
    assert x.min() >= -87  # This fixture exercises the polynomial range.
    power = (x * 1.4426950408889634).round()
    r = fma(power, -0.693145751953125, x)
    r = fma(power, -1.428606765330187e-6, r)
    p = torch.full_like(x, 0.00019852761761285365)
    for c in (0.0013930435525253415, 0.008333360776305199, 0.041666485369205475, 0.1666666716337204, 0.5):
        p = fma(p, r, c)
    weights = torch.ldexp(fma(r * r, p, r) + 1, power.int())
    prob = (weights * tree(weights, 8).reciprocal()).bfloat16().float()
    terms = prob.unsqueeze(-1) * v.float().unsqueeze(1)
    count = terms.size(-2)
    body = count - count % 4
    result = torch.zeros_like(terms[..., 0, :])
    for j in range(body, count):
        result += terms[..., j, :]
    for lane in range(4):
        partial = torch.zeros_like(result)
        for j in range(lane, body, 4):
            partial += terms[..., j, :]
        result += partial
    return result.bfloat16()


def _packed_attention_reference(path, lengths, dim):
    """Reproduce the tree64 contract with the AVX2 PyTorch reference backend."""
    import torch

    if sys.platform == "linux" and os.uname().machine == "x86_64" and torch.backends.cpu.get_cpu_capability() != "AVX2":
        raise RuntimeError("tree64 oracle requires ATen AVX2 dispatch")
    with np.load(path, allow_pickle=False) as inputs:
        arrays = dict(inputs)
    start = 0
    expected = []
    for length in lengths:
        end = start + length
        q, k, v = [torch.from_numpy(arrays[name][start:end].copy()).view(torch.bfloat16)
                   .reshape(length, -1, dim).transpose(0, 1) for name in ("query", "key", "value")]
        k, v = (x.repeat_interleave(2, dim=0) for x in (k, v))
        context = _ordered_tree64(torch, q, k, v)
        if torch.backends.cpu.get_cpu_capability() == "AVX2":
            scores = (q @ k.transpose(-1, -2)) * (dim**-0.5)
            eager = scores.float().softmax(-1).bfloat16() @ v
            torch.testing.assert_close(context, eager, rtol=0, atol=0)
        expected.append(context.transpose(0, 1).reshape(length, -1))
        start = end
    np.save(path.with_suffix(".npy"), torch.cat(expected).view(torch.uint16).numpy())


def test_tree64_packed_decision_reads(tmp_path):
    """Compare each packed read independently, including a nonzero start and scalar tails."""
    torch = pytest.importorskip("torch")
    lengths, dim = (133, 139, 148), 128
    rows = sum(lengths)
    arena, arrays, invoke = put_request(
        build_runtime(tmp_path, rows, rows, head_dim=dim, scale=dim**-0.5,
                      bf16=True, tree64=True), bf16=True)
    rng = torch.Generator().manual_seed(6115)
    for name in ("query", "key", "value"):
        arrays[name][:] = torch.randn(arrays[name].shape, generator=rng).bfloat16().view(torch.uint16).numpy()
    start = 0
    for length in lengths:
        end = start + length
        arrays["ranges"][start:end] = (start, end, end, end)
        start = end
    # The native host can use wider score products and softmax lanes. Select
    # both oracle backends before torch import without changing CKE dispatch.
    operands = tmp_path / "packed.npz"
    np.savez(operands, **{name: arrays[name] for name in ("query", "key", "value")})
    subprocess.run(
        [sys.executable, "-c",
         "import sys,json; from pathlib import Path; "
         "from tests.test_v8_attention_ranges_checked import _packed_attention_reference; "
         "_packed_attention_reference(Path(sys.argv[1]),json.loads(sys.argv[2]),int(sys.argv[3]))",
         str(operands), json.dumps(lengths), str(dim)],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(os.environ, ATEN_CPU_CAPABILITY="avx2", ONEDNN_MAX_CPU_ISA="AVX2",
                 DNNL_MAX_CPU_ISA="AVX2", MKL_ENABLE_INSTRUCTIONS="AVX2", OMP_NUM_THREADS="2"),
        check=True,
    )
    expected = np.load(operands.with_suffix(".npy"), allow_pickle=False)
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"], expected)
    first = arrays["output"][:lengths[0]].copy()
    arrays["value"][lengths[0]:] = 0
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"][:lengths[0]], first)
    assert not arrays["output"][lengths[0]:].any()
