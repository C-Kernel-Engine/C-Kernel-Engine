import numpy as np
import pytest

from tests.bienenelfe_replay.gguf_parity import compare
from tests.bienenelfe_replay.svg import validate_svg


def test_decode_checks_entire_row():
    a = np.array([3.0, 2.0, 1.0])
    assert compare(a, a)["max_abs"] == 0
    b = np.array([3.0, 2.0, -1.0])
    r = compare(a, b)
    assert r["top"] == r["reference_top"] and r["cosine"] < 0.999
    for invalid in (a[:2], np.zeros(3), np.array([3.0, 2.0, np.nan])):
        with pytest.raises(ValueError):
            compare(a, invalid)


@pytest.mark.parametrize(
    "mutation",
    ['<text y="435">Generated C</text>', "<rect><text>Generated C</text></rect>"],
)
def test_reject_hidden_label(mutation):
    doc = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="400"><text>Kernel</text><text>Compiler</text><text>Model</text>'
        + mutation
        + "</svg>"
    )
    with pytest.raises(ValueError, match="outside|inside"):
        validate_svg(doc)


def test_inkling_final_channel():
    from tests.bienenelfe_replay.inkling_svg import final_svg

    class Tokenizer:
        def token_to_id(self, token):
            return {
                "<|content_text|>": 4,
                "<|content_model_end_sampling|>": 6,
                "<|end_message|>": 10,
            }[token]

        def decode(self, ids, skip_special_tokens):
            assert ids == [22] and not skip_special_tokens
            return '<svg xmlns="http://www.w3.org/2000/svg"><text>Kernel</text><text>Compiler</text><text>Generated C</text><text>CPU</text></svg>'

    ids = [1, 8, 11, 10, 1, 4, 22, 10, 6]
    assert final_svg(Tokenizer(), ids).startswith("<svg")
    for broken in (ids[:4], ids[:-1], ids[:-2] + [6], ids + ids):
        with pytest.raises(ValueError):
            final_svg(Tokenizer(), broken)


def test_stored_diagrams():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "version/v8/bienenelfe/evidence"
    for name in ("cke-v8", "inkling", "marco"):
        validate_svg((folder / f"{name}.svg").read_text())


def test_preface_is_opt_in():
    from tests.bienenelfe_replay.svg import extract_svg

    raw = "Here is the requested diagram.\n<svg></svg>"
    assert extract_svg(raw) == raw
    assert extract_svg(raw, allow_preface=True) == "<svg></svg>"
    with pytest.raises(ValueError):
        extract_svg("<html>" + raw, allow_preface=True)
