import ctypes as C
import json
from pathlib import Path

import pytest

from tests.bienenelfe_replay.runtime import compile_c
from tests.bienenelfe_replay.svg import extract_svg
from version.v8.bienenelfe.granite import Granite, layout, emit

DOC = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "version/v8/bienenelfe/evidence/granite_config.json"
    ).read_text()
)


def test_granite_native_cache(tmp_path):
    config = Granite(DOC)
    slots = list(layout(config))
    assert len(slots) == len({name for name, _, _ in slots}) == 586
    lib = compile_c(config, 1, tmp_path, 16)
    lib.ck_cache_bytes.restype = C.c_size_t
    assert lib.ck_cache_bytes() >= 36 * 3072 * 128 * 8
    assert lib.ck_decode(None, 0, 0, 0, None, 0, None, 0) != 0
    with pytest.raises(ValueError):
        emit(config, 8193)
    with pytest.raises(ValueError):
        compile_c(config, 2, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("layer_types", ["attention"] * 40),
        ("mamba_d_state", 64),
        ("attention_multiplier", 1),
        ("tie_word_embeddings", False),
    ],
)
def test_granite_rejects_incompatible_layout(key, value):
    with pytest.raises(ValueError):
        Granite({**DOC, key: value})


def test_fenced_svg():
    assert extract_svg("```xml\n<svg></svg>\n```") == "<svg></svg>"
    with pytest.raises(ValueError):
        extract_svg("<svg>")
