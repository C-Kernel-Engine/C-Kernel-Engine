"""Exercise checked packed expert partitions on single and multirow routes."""

import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.reki_projection_layout_v8 import pack_weight
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def run_experts(root, torch, x, ids, scores, gate, down, single, multi):
    rows, width = x.shape
    experts, inner = down.shape[0], down.shape[2]
    graph = projection_graph(rows, width, width)
    shapes = {"input": [rows, width], "ids": [rows, 1], "scores": [rows, 1],
              "output": [rows, width], "routed_rows": [rows, 1, width]}
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = [{
        "id": "experts", "op": "routed_swiglu_fp32_route_sum_bf16_checked",
        "kernel": "routed_swiglu_packed_bf16_checked", "returns_status": True,
        "weight_refs": {"gate_up": "gate", "down": "down"},
        "graph_slots": {"inputs": {name: "external:" + name for name in ("input", "ids", "scores")},
                        "outputs": {"out": "output", "routes": "routed_rows"}},
        "params": {"R": rows, "H": width, "I": inner, "E": experts, "K": 1, "call_constants": {
            "rows": rows, "width": width, "inner": inner, "experts": experts, "top_k": 1,
            "hidden_elements": rows * width, "selected_elements": rows, "route_elements": rows * width,
            "gate_elements": gate.numel(), "down_elements": down.numel(),
            "single_row_pairs": single, "multi_row_pairs": multi,
        }},
    }]
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": inner, "context_length": rows, "max_seq_len": rows,
              "activation_buffer_dtypes": {**dict.fromkeys(shapes, "bf16"), "ids": "i32", "scores": "fp32"}}

    def bits(x):
        return x.contiguous().view(torch.uint16).numpy()

    root.mkdir(exist_ok=True)
    payload = {name: np.stack([pack_weight(bits(matrix)) for matrix in values])
               for name, values in (("gate", gate), ("down", down))}
    declarations = {name: (list(values.shape), "BF16") for name, values in payload.items()}
    run, arena, view, _ = compile_checked_weight_graph(root, graph, payload, declarations, source_config=config)
    view("input", np.uint16)[:] = bits(x)
    view("ids", np.int32)[:] = ids.numpy()
    view("scores", np.float32)[:] = scores.numpy()
    view("output", np.uint16).fill(0x4130)
    status = run(arena, len(arena))
    if status == -4:
        np.testing.assert_array_equal(view("output", np.uint16), 0x4130)
        print("Packed experts: unsupported ISA, output preserved")
        return None
    assert status == 0
    result = view("output", np.uint16).copy()
    view("input", np.uint16)[-1, -1] = 0x7FC0
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output", np.uint16), result)
    return torch.from_numpy(result).view(torch.bfloat16)


def oracle_experts(torch, x, ids, scores, gate, down):
    y = torch.empty_like(x)
    for expert in ids.unique().tolist():
        mask = ids[:, 0] == expert
        g, u = torch.nn.functional.linear(x[mask], gate[expert]).chunk(2, dim=-1)
        h = torch.nn.functional.silu(g) * u
        y[mask] = (torch.nn.functional.linear(h, down[expert]).float() * scores[mask]).bfloat16()
    return y


def test_generated_packed_expert_partitions(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(987)
    x = (torch.randn(6, 16, generator=rng) * 0.24).bfloat16()
    gate = (torch.randn(3, 32, 16, generator=rng) * 0.15).bfloat16()
    down = (torch.randn(3, 16, 16, generator=rng) * 0.14).bfloat16()
    ids = torch.tensor([[0], [1], [0], [0], [1], [2]], dtype=torch.int32)
    scores = torch.arange(1, 7, dtype=torch.float32)[:, None] / 8
    actual = run_experts(tmp_path, torch, x, ids, scores, gate, down, 4, 8)
    if actual is not None:
        expected = oracle_experts(torch, x, ids, scores, gate, down)
        torch.testing.assert_close(actual, expected, atol=0.0003, rtol=0.008)


def test_released_layer5_packed_expert_partitions(tmp_path):
    checkpoint = os.environ.get("CK_ZAYA_LAYER5_SHARD")
    capture = os.environ.get("CK_ZAYA_LAYER5_EXPERT_CAPTURE")
    if not checkpoint or not capture:
        pytest.skip("released layer-five shard and expert operands are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with np.load(capture, allow_pickle=False) as packet:
        x = torch.from_numpy(packet["oracle_router_input"].copy()).bfloat16()
        ids = torch.from_numpy(packet["oracle_expert"].copy()).int()
        scores = torch.from_numpy(packet["oracle_moe_route"].copy())
        reference = torch.from_numpy(packet["oracle_expert_output"].copy()).bfloat16()
    # Keep the distinct selected banks and remap IDs in ascending expert order.
    selected, dense_ids = torch.unique(ids, sorted=True, return_inverse=True)
    prefix = "model.layers.5.mlp.experts."
    with safe_open(Path(checkpoint), framework="pt", device="cpu") as source:
        gate = torch.stack([source.get_slice(prefix + "gate_up_proj")[i] for i in selected.tolist()])
        down = torch.stack([source.get_slice(prefix + "down_proj")[i] for i in selected.tolist()])
    dense_ids = dense_ids.int()
    measured = run_experts(tmp_path / "partitioned", torch, x, dense_ids, scores, gate, down, 256, 512)
    if measured is None:
        pytest.skip("AVX-512 BF16 is unavailable")
    torch.testing.assert_close(measured, reference, atol=0, rtol=0)
    fixed = run_experts(tmp_path / "fixed", torch, x, dense_ids, scores, gate, down, 256, 256)
    assert torch.count_nonzero(fixed != reference) > 0
