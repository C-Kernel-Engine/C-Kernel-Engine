"""Gemma 4 E2B has both 6144 and 12288 channel FFNs."""
from io import BytesIO
import pytest
from version.v8.scripts import convert_gguf_to_bump_v8 as conv


@pytest.mark.parametrize("dtype", [conv.GGML_TYPE_Q4_K, conv.GGML_TYPE_Q6_K, conv.GGML_TYPE_F32])
def test_gemma4_ffn_padding(dtype):
    narrow = conv.ggml_row_bytes(dtype, 6144)
    wide = conv.ggml_row_bytes(dtype, 12288)
    zeros = bytes(wide - narrow)
    first, second = b"a" * narrow, b"b" * narrow
    src = BytesIO(b"!" + first + second)
    down = BytesIO()
    conv.copy_ffn_rows(src, 1, down, 2, narrow, wide)
    assert down.getvalue() == first + zeros + second + zeros
    gate_up = BytesIO()
    for offset in (1, 1 + narrow):
        conv.copy_ffn_rows(src, offset, gate_up, 1, narrow, wide)
    assert gate_up.getvalue() == first + zeros + second + zeros
    full = BytesIO()
    conv.copy_ffn_rows(src, 1, full, 1, wide, wide)
    assert full.getvalue() == first + second


@pytest.mark.parametrize("rows,src,dst", [(2, 3, 4), (1, 4, 3), (0, 2, 3), (1, 0, 4)])
def test_ffn_invalid_or_short(rows, src, dst):
    with pytest.raises(conv.GGUFError):
        conv.copy_ffn_rows(BytesIO(b"abc"), 0, BytesIO(), rows, src, dst)
