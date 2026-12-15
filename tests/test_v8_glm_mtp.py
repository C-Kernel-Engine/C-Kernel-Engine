"""Exercise both GLM draft geometries without a checkpoint or server."""
import json
import subprocess

import numpy as np
import pytest

from tests.replay_glm_mtp import reference
from tests.test_v8_mimo_mtp import check_entry, geometry
from version.v8.scripts.build_mtp_pair_v8 import package
from version.v8.scripts.glm_mtp_v8 import glm_decoder, glm_reader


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
    expected = reference(c, read, tokens, prev)
    check_entry(folder, "draft", tokens, expected, prev)
    for depth in (0, 1, 3):
        result = json.loads(subprocess.check_output(["./decode", str(depth), "8", *map(str, tokens)],
                                                    cwd=folder, env={}))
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
