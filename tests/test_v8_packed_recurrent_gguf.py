import pytest

from version.v8.scripts import convert_gguf_to_bump_v8 as gguf


def packed():
    def tensor(name, shape, offset=0):
        return gguf.TensorInfo('blk.0.' + name, shape, gguf.GGML_TYPE_Q8_0, offset)

    return {t.name: t for t in (
        tensor('ssm_conv1d.weight', (4, 128)),
        tensor('ssm_out.weight', (64, 32)),
        tensor('ssm_dt.bias', (2,)),
        tensor('attn_qkv_gate.weight', (32, 192), 128),
        tensor('ssm_beta_alpha.weight', (32, 4), 8192),
    )}


def test_packed_views_use_encoded_row_stride():
    tensors = packed()
    origins = gguf.split_qwen35_projections(tensors, 0)
    for key, rows, offset in [('attn_qkv', 128, 128), ('attn_gate', 64, 128 + 128 * 34),
                              ('ssm_beta', 2, 8192), ('ssm_alpha', 2, 8192 + 2 * 34)]:
        view = tensors[f'blk.0.{key}.weight']
        assert (view.dims, view.offset) == ((32, rows), offset)
        assert origins[view.name] in packed()


@pytest.mark.parametrize('defect', ['missing', 'ambiguous', 'shape'])
def test_malformed_pair_does_not_partially_replace_sources(defect):
    tensors = packed()
    if defect == 'missing':
        del tensors['blk.0.ssm_beta_alpha.weight']
    elif defect == 'ambiguous':
        tensors['blk.0.ssm_alpha.weight'] = tensors['blk.0.ssm_beta_alpha.weight']
    else:
        tensors['blk.0.ssm_beta_alpha.weight'] = tensors['blk.0.attn_qkv_gate.weight']
    before = tensors.copy()
    with pytest.raises(gguf.GGUFError):
        gguf.split_qwen35_projections(tensors, 0)
    assert tensors == before


@pytest.mark.parametrize("layers,total", [(12, 342), (24, 678), (32, 902), (61, 1714)])
def test_rwkv_world_gguf_inventory_and_missing_fused_lanes(layers, total):
    arch = "rwkv7"
    meta = {"rwkv7.block_count": layers}
    assert gguf.gguf_ck_metadata_key(arch, "feed_forward_length") == "rwkv7.feed_forward_length"
    assert gguf.gguf_ck_metadata_key(arch, "wkv_head_size") == "rwkv7.wkv.head_size"
    empty = gguf.gguf_ck_tensor_inventory_report(arch, meta, [])
    assert empty["expected_tensors"] == total
    names = set(empty["missing_tensors"])
    # The source stores the six shifts as one tensor, even in the last block.
    last = f"blk.{layers - 1}.time_mix_lerp_fused.weight"
    assert {last, "token_embd_norm.bias", "blk.0.channel_mix_key.weight",
            "blk.0.time_mix_v1.weight", "blk.0.attn_norm_2.weight"} <= names
    assert gguf.gguf_ck_tensor_inventory_report(arch, meta, names)["status"] == "complete"
    names.remove(last)
    names.add(f"blk.{layers}.time_mix_lerp_fused.weight")
    broken = gguf.gguf_ck_tensor_inventory_report(arch, meta, names)
    assert broken["status"] == "incomplete"
    assert broken["missing_tensors"] == [last]
    assert len(broken["undeclared_tensors"]) == 1
    assert "inventory_only" in gguf.gguf_ck_conversion_blocker(arch)


def test_world_packed_shifts_follow_publisher_lane_order():
    meta = {"rwkv7.embedding_length": 768, "rwkv7.block_count": 2}
    tensors = {}
    for layer in range(2):
        name = f"blk.{layer}.time_mix_lerp_fused.weight"
        tensors[name] = gguf.TensorInfo(name, (768, 1, 1, 6), gguf.GGML_TYPE_F32, 256 + 32768 * layer)
    views = gguf.packed_vector_views("rwkv7", meta, tensors)
    assert len(views) == 12
    for layer in range(2):
        for lane, suffix in enumerate("rwkvag"):
            view = views[f"rwkv7.blocks.{layer}.att.x_{suffix}"]
            assert view.dims == (768,)
            assert view.offset == 256 + 32768 * layer + lane * 3072
    assert len(tensors) == 2


@pytest.mark.parametrize("defect", ["width", "order", "dtype", "collision", "offset"])
def test_world_packed_shifts_reject_invalid_binding(defect):
    meta = {"rwkv7.embedding_length": 768, "rwkv7.block_count": 1}
    name = "blk.0.time_mix_lerp_fused.weight"
    dims = {"width": (512, 1, 1, 6), "order": (6, 1, 1, 768)}.get(defect, (768, 1, 1, 6))
    dtype = gguf.GGML_TYPE_F16 if defect == "dtype" else gguf.GGML_TYPE_F32
    tensors = {name: gguf.TensorInfo(name, dims, dtype, -1 if defect == "offset" else 0)}
    if defect == "collision":
        tensors["rwkv7.blocks.0.att.x_a"] = tensors[name]
    with pytest.raises(gguf.GGUFError):
        gguf.packed_vector_views("rwkv7", meta, tensors)
