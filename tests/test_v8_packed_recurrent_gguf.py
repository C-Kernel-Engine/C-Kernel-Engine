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
