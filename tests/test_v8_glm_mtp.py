"""Exercise both GLM draft geometries without a checkpoint or server."""
import json
import subprocess

import numpy as np
import pytest

from tests.replay_glm_mtp import mix_experts, quantized_reference, reference, verify_pair
from tests.test_v8_mimo_mtp import check_entry, check_packet, geometry
from version.v8.scripts.build_mtp_pair_v8 import package
from version.v8.scripts.glm_mtp_v8 import glm_decoder, glm_reader


def test_expert_reduction_by_id():
    # Rank order loses the unit before the large values cancel.
    values = np.array([[2**25], [1], [-2**25]], dtype="f4")
    np.testing.assert_array_equal(mix_experts([0, 2, 1], np.ones(3, "f4"), values), [1])


def config(lite):
    return geometry() | dict(model_type="glm4_moe_lite" if lite else "glm4_moe", attention_bias=not lite,
                             num_attention_heads=6, moe_intermediate_size=16, n_routed_experts=4,
                             num_experts_per_tok=2, v_head_dim=8, qk_nope_head_dim=4, qk_rope_head_dim=4,
                             q_lora_rank=12, kv_lora_rank=8, partial_rotary_factor=1 if lite else .5,
                             first_k_dense_replace=1, norm_topk_prob=True, routed_scaling_factor=1.8,
                             n_group=1, topk_group=1, n_shared_experts=1)


@pytest.mark.parametrize("lite", [True, False])
def test_generated_pair(tmp_path, lite):
    c = config(lite)
    rng = np.random.default_rng(1649)
    raw = {}

    def read(name, shape):
        if name not in raw:
            raw[name] = (rng.normal(scale=.12, size=shape) + int("norm" in name)).astype("f4")
        assert list(raw[name].shape) == shape
        yield raw[name]

    folder = tmp_path/"pair"
    packed = glm_reader(c, read)
    package(folder, glm_decoder(c, 16, draft=False), glm_decoder(c, 16, draft=True), (packed, packed))
    tokens = [1, 2, 3, 7]
    prev = rng.standard_normal((4, c["hidden_size"]), dtype=np.float32)
    trace = {}
    target = reference(c, read, tokens, trace=trace)
    check_entry(folder, "target", tokens, target, trace=trace)
    wrong = trace["b1_indices"].copy()
    wrong[1, 0] += 1
    with pytest.raises(AssertionError, match="target b1_indices at position 1"):
        check_entry(folder, "target", tokens, target, trace={"b1_indices": wrong})
    calls = folder/"target"/"call.json"
    original = calls.read_bytes()
    calls.write_bytes(original+b" ")
    with pytest.raises(ValueError, match=r"stale execution artifact: call\.json"):
        check_entry(folder, "target", tokens, target, trace=trace)
    calls.write_bytes(original)
    expected = reference(c, read, tokens, prev)
    check_entry(folder, "draft", tokens, expected, prev)
    for depth in (0, 1, 3):
        result = json.loads(subprocess.check_output(["./decode", str(depth), "8", *map(str, tokens)],
                                                    cwd=folder, env={}))
        batched = json.loads(subprocess.check_output(["./decode", "--batch", str(depth), "8", *map(str, tokens)],
                                                    cwd=folder, env={}))
        assert batched == result
        if not depth:
            baseline = result["tokens"]
        else:
            assert result["tokens"] == baseline
            assert result["proposed"] >= result["accepted"] + result["corrections"] > 0


@pytest.mark.parametrize("change", [dict(num_nextn_predict_layers=True), dict(n_group=2),
                                    dict(qk_rope_head_dim=5), dict(v_head_dim=4),
                                    dict(norm_topk_prob=False), dict(num_experts_per_tok=5)])
def test_unsupported(change):
    with pytest.raises(ValueError):
        glm_decoder(config(True) | change, 8, draft=True)


def test_mixed_checkpoint_rows(tmp_path):
    from version.v8.scripts.build_mtp_pair_v8 import checkpoint_reader
    from version.v8.scripts.convert_safetensors_to_bump_v8 import bf16_row_reader

    key = "model.layers.0.mlp.gate.e_score_correction_bias"
    correction = np.array([0.000123456, -0.654321], dtype="<f4")
    rows = np.arange(2050, dtype="<u2").reshape(1025, 2) + 0x3F00
    payload = rows.tobytes() + correction.tobytes() * 2
    n = rows.nbytes
    header = json.dumps({
        "matrix": {"dtype": "BF16", "shape": [1025, 2], "data_offsets": [0, n]},
        key: {"dtype": "F32", "shape": [2], "data_offsets": [n, n + 8]},
        "other": {"dtype": "F32", "shape": [2], "data_offsets": [n + 8, n + 16]},
    }).encode()
    header += b" " * (-len(header) % 8)
    (tmp_path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + payload)
    read = checkpoint_reader(tmp_path)
    np.testing.assert_array_equal(next(read(key, [2])), correction)
    chunks = list(read("matrix", [1025, 2]))
    assert [len(chunk) for chunk in chunks] == [1024, 1]
    np.testing.assert_array_equal(np.concatenate(chunks).view("<u4"), rows.astype("<u4") << 16)
    with pytest.raises(ValueError, match="BF16"):
        next(read("other", [2]))
    with pytest.raises(ValueError, match="BF16"):
        next(bf16_row_reader(tmp_path)(key, [2]))


@pytest.mark.parametrize("variant", ["air", "flash", "yarn"])
def test_packed_routed(tmp_path, variant):
    _check_packed(tmp_path, variant, False)


@pytest.mark.parametrize("variant", ["air", "flash"])
def test_q8_activation_pair(tmp_path, variant):
    _check_packed(tmp_path, variant, True)


@pytest.mark.parametrize("variant", ["air", "flash"])
def test_quantized_experts(tmp_path, variant):
    _check_packed(tmp_path, variant, True, True)


def _check_packed(tmp_path, variant, q8, experts=False):
    from version.v8.scripts.mtp_packing_v8 import packed_graph
    if variant == "yarn":
        from tests.test_v8_deepseek_mtp import geometry as deepseek_geometry
        from version.v8.scripts.deepseek_mtp_v8 import deepseek_decoder as decoder
        c = deepseek_geometry()
    else:
        c = config(variant == "flash")
        decoder = glm_decoder
    c.update(hidden_size=256, intermediate_size=256, moe_intermediate_size=256,
             num_attention_heads=8, q_lora_rank=32, kv_lora_rank=32)
    rng = np.random.default_rng(1649)
    weights = {}

    def read(name, shape):
        if name not in weights:
            weights[name] = (rng.normal(scale=.025, size=shape) + int("norm" in name)).astype("f4")
        yield weights[name]

    t, d = (decoder(c, 12, draft=b) for b in (False, True))
    for graph, _ in (t, d):
        body = graph.circuit["block_types"]["block"]["body"]["ops"]
        routes = [op for op in body if op.get("kernel") == "routed_swiglu_experts_checked_f32"]
        assert routes
        for op in routes:
            args = op["params"]["call_constants"]
            k = args["top_k"]
            assert args["work_elements"] >= (k+1)*args["hidden_dim"] + 3*k*args["inner"]
    g = packed_graph(d[0])
    assert {dtype for _, dtype in g.weights.values()} == {"F32", "Q4_K", "Q8_0"}
    assert all(dtype == "F32" for k, (_, dtype) in g.weights.items() if k.endswith("mlp.gate.weight"))
    reader = glm_reader(c, read)
    folder = tmp_path/"quant"
    package(folder, t, d, (reader, reader), packed=True, q8_activations=q8, q8_experts=experts)
    tokens = [3, 1, 2, 4]
    prev = rng.standard_normal((len(tokens), c["hidden_size"]), dtype=np.float32)
    sources = dict(activation_source=read if q8 else None, expert_source=read if experts else None)
    if variant == "flash" and q8:
        # Inspect every packet row, including rows that a correction discards.
        packet = reference(c, quantized_reference(c, read), tokens, **sources)
        check_packet(folder, tokens, packet)
    verify_pair(c, quantized_reference(c, read), folder, tokens, 3, 2, **sources)
    expected = reference(c, quantized_reference(c, read), tokens, prev, **sources)
    check_entry(folder, "draft", tokens, expected, prev)

    def run(depth):
        return json.loads(subprocess.check_output(["./decode", str(depth), "9", "3", "1", "2", "4"],
                                                   cwd=folder, env={}))
    serial = run(3)
    timed = json.loads(subprocess.check_output(
        ["./decode", "--profile-ops", "--batch", "3", "9", "3", "1", "2", "4"],
        cwd=folder, env={"CK_NUM_THREADS": "4"}))
    profile = timed.pop("profile")
    assert timed == serial
    ops = json.loads((folder/"target/call.json").read_text())["operations"]
    for phase in ("prefix", "target"):
        ns = profile[phase+"_packet_op_ns"]
        assert len(ns) == len(ops) and 0 < sum(ns) <= profile[phase+"_ns"]
    assert serial["tokens"] == run(0)["tokens"]
    assert json.loads(subprocess.check_output(
        ["./decode", "--batch", "3", "9", "3", "1", "2", "4"], cwd=folder, env={})) == serial
