"""Independent decision reads, including isolation across multiple questions."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.nemotron_decision import build, decode, options, prepare, run
from version.v8.decision.packed_question_layout import PackedQuestionLayout
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_isolated_reads(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(91)
    cfg = dict(hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
               intermediate_size=24, num_hidden_layers=2, rms_norm_eps=1e-5)
    layout = PackedQuestionLayout((0, 1, 2, 0, 3, 4, 2), (0, 1, 2, 0, 1, 2, 3),
                                  ((0, 3, 3, 3),)*3 + ((3, 7, 7, 7),)*4, (), ((), ()))
    graph = build(cfg, layout, 5, 3, blas=False)
    freq = torch.tensor([1., .013])
    table = torch.randn(5, 16).bfloat16()
    weights = {}
    for name, (shape, dtype) in graph.weights.items():
        if dtype == "BF16":
            weights[name] = ((torch.randn(shape)*.1) + (1 if len(shape) == 1 else 0)).bfloat16()
    storage = {key: value.view(torch.uint16).numpy() for key, value in weights.items()}
    storage["rope.full.4"] = freq.numpy()
    invoke, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.graph, storage, graph.weights, source_config=graph.config, target_isa="portable")
    view("embedding_table", np.uint16)[:] = table.view(torch.uint16).numpy()
    view("positions", np.int32)[:] = layout.position_ids
    view("token_rows", np.int32)[:] = layout.token_ids
    view("full_ranges", np.int32)[:] = layout.full_ranges
    view("answer_rows", np.int32)[:] = [2, 6]
    assert invoke(arena, len(arena)) == 0
    actual = torch.from_numpy(view("scores", np.uint16).copy()).view(torch.bfloat16)

    def norm(x, key):
        return torch.nn.functional.rms_norm(x.float(), (16,), eps=1e-5).bfloat16()*weights[key]

    for index, ids in enumerate((layout.token_ids[:3], layout.token_ids[3:])):
        x = table[list(ids)]
        phase = torch.outer(torch.arange(len(ids)).float(), freq)[:, None, :]

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            c, s = phase.cos().bfloat16(), phase.sin().bfloat16()
            return torch.cat((a*c-b*s, b*c+a*s), dim=-1)

        for layer in range(2):
            prefix = f"model.layers.{layer}."
            z = norm(x, prefix+"input_layernorm.weight")
            q, k, v = [(z @ weights[prefix+"self_attn."+key+"_proj.weight"].T).reshape(len(ids), -1, 4)
                       for key in "qkv"]
            context = torch.nn.functional.scaled_dot_product_attention(
                rotate(q).transpose(0, 1), rotate(k).repeat_interleave(2, 1).transpose(0, 1),
                v.repeat_interleave(2, 1).transpose(0, 1))
            x = x + context.transpose(0, 1).reshape(len(ids), 16) @ weights[prefix+"self_attn.o_proj.weight"].T
            z = norm(x, prefix+"post_attention_layernorm.weight")
            gate, up = [z @ weights[prefix+"mlp."+k+"_proj.weight"].T for k in ("gate", "up")]
            x = x + (torch.nn.functional.silu(gate)*up) @ weights[prefix+"mlp.down_proj.weight"].T
        expected = norm(x[-1], "model.norm.weight") @ weights["option.weight"].T
        torch.testing.assert_close(actual[index].float(), expected.float(), atol=.01, rtol=0)
    view("token_rows", np.int32)[1] = 4
    assert invoke(arena, len(arena)) == 0
    changed = torch.from_numpy(view("scores", np.uint16).copy()).view(torch.bfloat16)
    assert not torch.equal(changed[0], actual[0])
    assert torch.equal(changed[1], actual[1])


def test_schema():
    logits = np.zeros(2)
    assert decode({"type": "noul"}, ["false", "true"], logits)["noul"] == .5
    score = decode({"type": "score", "criteria": ["low", "high"]}, ["0", "1"], logits)
    assert score["score"] == .5 and score["confidence"] == 0.
    assert decode({"type": "choice"}, ["x", "y"], logits)["confidence"] == 0.
    with pytest.raises(ValueError):
        options({"type": "noul", "instructions": "test", "criteria": {"x": "bad"}}, {})
    with pytest.raises(ValueError):
        decode({"type": "choice"}, ["x", "y"], np.array([0, np.nan]))


FIXTURES = Path(__file__).parent / "fixtures/nemotron_decision"


def checkpoint():
    root = os.getenv("CK_NEMOTRON_DECISION")
    if not root:
        pytest.skip("set CK_NEMOTRON_DECISION to the pinned BF16 directory")
    return Path(root)


def test_official_read_layout():
    import hashlib

    root = checkpoint()
    request = json.loads((FIXTURES / "request.json").read_text())
    expected = json.loads((FIXTURES / "reads.json").read_text())
    layout = prepare(root, request)
    start = 0
    for (_, row, opts), read in zip(layout.answers, expected, strict=True):
        end = row + 1
        ids = np.asarray(layout.token_ids[start:end], dtype="<i4")
        assert len(ids) == read["count"]
        assert hashlib.sha256(ids.tobytes()).hexdigest() == read["sha256"]
        assert [token for _, token in opts] == read["candidates"]
        assert layout.position_ids[start:end] == tuple(range(end-start))
        assert layout.full_ranges[start:end] == ((start, end, end, end),)*(end-start)
        start = end
    for state in ("<SPECIAL_100>", "<|im_start|>", "too long " * 600):
        with pytest.raises(ValueError):
            prepare(root, {**request, "state": state})


@pytest.fixture(scope="module")
def invoice(tmp_path_factory):
    root = checkpoint()
    request = json.loads((FIXTURES / "request.json").read_text())
    return run(root, request, tmp_path_factory.mktemp("model") / "invoice")


def test_publisher_scores(invoice):
    """Pinned NVIDIA eager BF16 scores from three separate reads."""
    reference = json.loads((FIXTURES / "scores.json").read_text())
    assert invoice["raw_scores"] == reference


def test_invoice_outcomes(invoice):
    report = invoice
    assert report["usage"] == {"input_tokens": 420, "output_tokens": 0}
    assert report["answers"]["team"]["choice"] == "billing"
    assert report["answers"]["duplicate"]["noul"] > .99
    assert abs(report["answers"]["urgency"]["score"] - 1.) < .01
