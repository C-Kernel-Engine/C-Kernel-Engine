"""Dense numerical baselines for YaRN, biased group selection and FP8 import."""
import hashlib
import json
import subprocess

import numpy as np
import pytest

from tests.replay_glm_mtp import reference
from tests.test_v8_glm_mtp import config
from tests.test_v8_mimo_mtp import check_entry
from version.v8.scripts.build_mtp_pair_v8 import package
from version.v8.scripts.deepseek_mtp_v8 import deepseek_decoder, expand_e4m3
from version.v8.scripts.glm_mtp_v8 import glm_reader


def geometry():
    return config(True) | dict(
        model_type="deepseek_v3", qk_rope_head_dim=8, v_head_dim=4, moe_layer_freq=1,
        n_group=2, topk_group=1, topk_method="noaux_tc", scoring_func="sigmoid",
        quantization_config=dict(fmt="e4m3", weight_block_size=[128, 128],
                                 quant_method="fp8", activation_scheme="dynamic"),
        rope_scaling=dict(type="yarn", mscale=1., mscale_all_dim=1., factor=40, beta_fast=32,
                          beta_slow=1, original_max_position_embeddings=4096))


def test_mixed_checkpoint_reader(tmp_path):
    from version.v8.scripts.build_mtp_pair_v8 import checkpoint_reader

    tensors = {
        "proj.weight": ("F8_E4M3", [1, 2], bytes([56, 192])),
        "proj.weight_scale_inv": ("F32", [1, 1], np.array([0.5], dtype="<f4").tobytes()),
        "norm.weight": ("BF16", [1], bytes([128, 63])),
        "gate.e_score_correction_bias": ("F32", [1], np.array([0.25], dtype="<f4").tobytes()),
    }
    header, payload = {}, bytearray()
    for key, (dtype, shape, data) in tensors.items():
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(payload), len(payload)+len(data)])
        payload.extend(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (tmp_path / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded + payload)
    read = checkpoint_reader(tmp_path)
    np.testing.assert_array_equal(np.concatenate(list(read("proj.weight", [1, 2]))), [[0.5, -1]])
    np.testing.assert_array_equal(next(read("norm.weight", [1])), [1])
    np.testing.assert_array_equal(next(read("gate.e_score_correction_bias", [1])), [0.25])
    with pytest.raises(ValueError):
        next(read("proj.weight", [1, 129]))


def test_all_finite_e4m3fn_codes():
    # Reproduce the digest with PyTorch 2.12.1:
    # x = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    # hashlib.sha256(x[torch.isfinite(x)].numpy().astype("<f4").tobytes()).hexdigest()
    codes = np.delete(np.arange(256, dtype="u1"), [127, 255]).reshape(2, 127)
    data = next(expand_e4m3(codes, np.ones((1, 1), dtype="f4")))
    digest = hashlib.sha256(data.astype("<f4").tobytes()).hexdigest()
    assert digest == "f275e267d1b70f2c583fa6b5c47be61348a1aa22f7aa676cc5a0fb66798646a5"


def test_scaled_bytes():
    codes = np.array([0, 1, 7, 8, 56, 64, 126, 129, 184, 254], dtype=np.uint8)
    expected = np.array([0, 1/512, 7/512, 1/64, 1, 2, 448, -1/512, -1, -448])
    raw = np.resize(codes, (131, 135))
    scales = np.array([[1, .5], [.25, 2]], dtype="f4")
    actual = np.concatenate(list(expand_e4m3(raw, scales)))
    np.testing.assert_array_equal(actual, np.resize(expected, raw.shape) *
                                  scales[np.arange(131)[:, None]//128, np.arange(135)//128])
    for bad in (127, 255):
        raw[-1, -1] = bad
        with pytest.raises(ValueError):
            list(expand_e4m3(raw, scales))
    for broken in (scales[:1], scales*0, scales*np.nan):
        with pytest.raises(ValueError):
            list(expand_e4m3(raw, broken))


@pytest.mark.parametrize("changes", [dict(topk_group=3), dict(n_group=3), dict(num_experts_per_tok=3),
                                      dict(qk_rope_head_dim=7), dict(v_head_dim=16),
                                      dict(rope_scaling=None)])
def test_rejections(changes):
    with pytest.raises(ValueError):
        deepseek_decoder(geometry() | changes, 16, draft=True)


def test_grouped_pair(tmp_path):
    c = geometry()
    rng = np.random.default_rng(1649)
    raw = {}

    def read(key, shape):
        if key not in raw:
            raw[key] = (rng.normal(scale=.12, size=shape) + int("norm" in key)).astype("f4")
        assert list(raw[key].shape) == shape
        yield raw[key]

    packed = glm_reader(c, read)
    folder = tmp_path/"pair"
    package(folder, deepseek_decoder(c, 16, draft=False), deepseek_decoder(c, 16, draft=True), (packed, packed))
    tokens = [1, 2, 3, 4, 5, 6]
    prev = rng.standard_normal((len(tokens), c["hidden_size"]), dtype=np.float32)
    check_entry(folder, "draft", tokens, reference(c, read, tokens, prev), prev)
    for depth in (0, 1, 3):
        result = json.loads(subprocess.check_output(["./decode", str(depth), "10", *map(str, tokens)],
                                                    cwd=folder, env={}))
        batched = json.loads(subprocess.check_output(["./decode", "--batch", str(depth), "10", *map(str, tokens)],
                                                    cwd=folder, env={}))
        assert batched == result
        if not depth:
            baseline = result["tokens"]
        else:
            assert result["tokens"] == baseline
            assert result["proposed"] > 0


def test_checked_providers(tmp_path):
    import ctypes as ct
    from version.v8.scripts.compile_checked_bundle_v8 import ROOT

    so = tmp_path/"ops.so"
    subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC", "-Iinclude",
                    "src/kernels/rope_pairwise_rows_checked.c", "src/kernels/topk_kernels.c",
                    "-lm", "-o", so], check=True, cwd=ROOT)
    lib = ct.CDLL(str(so))
    size, ptr, f = ct.c_size_t, ct.c_void_p, ct.c_float
    router = lib.grouped_sigmoid_router_checked_f32
    router.argtypes = [ptr, size]*4 + [size]*3 + [f, size, size]
    x = np.array([5, -5, 1, .5, 0, 0], dtype="f4")
    bias = np.array([0, 0, 0, 0, .5, .5], dtype="f4")
    ids, weights = np.full(2, -1, "i4"), np.zeros(2, "f4")
    args = [x.ctypes.data, 6, bias.ctypes.data, 6, ids.ctypes.data, 2, weights.ctypes.data, 2, 1, 6, 2, 1.8]
    for groups, selected in ((0, 1), (4, 1), (3, 4), (6, 1)):
        assert router(*args, groups, selected) != 0
    bias[0] = np.finfo("f4").max
    assert router(*args, 3, 1) != 0
    np.testing.assert_array_equal(ids, [-1, -1])
    bias[0] = 0
    assert router(*args, 3, 1) == 0
    np.testing.assert_array_equal(ids, [4, 5])
    np.testing.assert_allclose(weights, [.9, .9])
    rope = lib.rope_split_yarn_position_f32_checked
    rope.argtypes = [ptr, size, ptr, size] + [size]*5 + [f]*4
    source, out = np.arange(8, dtype="f4"), np.full(8, -99, "f4")
    args = [source.ctypes.data, 8, out.ctypes.data, 8, 1, 8, 8, 32768, 8192, 10000]
    assert rope(*args, 40, 2, 2) != 0
    np.testing.assert_array_equal(out, -99)
    assert rope(*args, 40, 0, 2) == 0
    angles = 8192 * np.array([1, .1*(.5+.5/40), .01/40, .001/40])
    expected = (source[:4]+1j*source[4:])*np.exp(1j*angles)
    np.testing.assert_allclose(out, np.r_[expected.real, expected.imag], atol=2e-6)
