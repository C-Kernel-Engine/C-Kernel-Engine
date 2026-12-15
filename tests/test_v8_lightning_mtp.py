"""Exercise a complete small MTP graph and its indexed checkpoint import."""

import json

import numpy as np
import pytest

from tests.lightning_decode import compile_draft, load_weights
from version.v8.scripts.lightning_mtp_v8 import build_mtp


def geometry():
    return dict(
        model_type="nemotron_h",
        num_nextn_predict_layers=1,
        mtp_layers_block_type=["attention", "moe"],
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=64,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        mlp_hidden_act="relu2",
        layer_norm_epsilon=1e-5,
        routed_scaling_factor=2.5,
    )


@pytest.mark.parametrize(
    "override",
    [
        {"num_nextn_predict_layers": True},
        {"mtp_layers_block_type": ["moe", "attention"]},
        {"n_group": 4},
        {"num_key_value_heads": 3},
        {"norm_topk_prob": False},
        {"num_experts_per_tok": 9},
        {"routed_scaling_factor": float("nan")},
    ],
)
def test_reject_incompatible(override):
    with pytest.raises(ValueError):
        build_mtp(dict(geometry(), **override), 1)


def test_full_draft(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from tests.replay_lightning_mtp import replay

    c = geometry()
    _, _, schema = build_mtp(c, 3)
    generator = torch.Generator().manual_seed(1636)
    tensors = {}
    for name, (shape, _) in schema.items():
        data = torch.randn(shape, generator=generator) * 0.08
        if "norm.weight" in name:
            data += 1
        if not name.endswith("correction_bias"):
            data = data.bfloat16()
        if name.startswith("expert_"):
            for j, matrix in enumerate(data):
                tensors[f"mtp.layers.1.mixer.experts.{j}.{name[7:]}_proj.weight"] = matrix.clone()
        else:
            tensors[name] = data
    index = {name: "draft.safetensors" for name in tensors}
    st.save_file(tensors, tmp_path / "draft.safetensors")
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": index}))
    weights = load_weights(tmp_path, schema)
    np.testing.assert_array_equal(
        weights["expert_up"][7],
        tensors["mtp.layers.1.mixer.experts.7.up_proj.weight"].view(torch.uint16).numpy(),
    )
    hidden = torch.randn((3, 64), generator=generator)
    target = np.zeros((3, c["vocab_size"]), dtype=np.float32)
    target[:, 12] = 1
    result = replay(tmp_path, c, weights, [1, 5, 7], hidden, target_logits=target)
    assert len(result["prefix_checks"]) == 3
    for check in result["prefix_checks"]:
        assert check["target_id"] == 12
        assert check["accepted"] == (check["proposal"] == 12)
    folder = tmp_path / "repeat"
    folder.mkdir()
    propose, view = compile_draft(folder, c, 3, weights)
    first = propose([1, 5, 7], hidden.numpy())
    logits = view("draft_logits").copy()
    propose([1, 5, 9], hidden.numpy())
    np.testing.assert_array_equal(view("draft_logits")[:2], logits[:2])
    assert first == propose([1, 5, 7], hidden.numpy())
    with pytest.raises(ValueError, match="token IDs"):
        propose([1, 5, 128], hidden.numpy())
    with pytest.raises(ValueError, match="target states"):
        propose([1, 5, 7], hidden[:1].numpy())
    del index["mtp.layers.0.enorm.weight"]
    path.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="incomplete"):
        load_weights(tmp_path, schema)
