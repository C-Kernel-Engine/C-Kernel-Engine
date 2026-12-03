"""Standalone Docling reader and repeated-page recovery on one loaded plan."""

import os
from pathlib import Path

import pytest

from tests.test_v8_granite_docling_receipt import FIXTURE, receipt_cells
from version.v8.scripts.granite_docling_reader_v8 import Reader, checked_file


def test_rejects_unpinned_checkpoint_asset(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected Docling checkpoint asset"):
        checked_file(tmp_path, "tokenizer.json", "0" * 64)


def test_released_reader_reuses_plan_after_invalid_input(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_READER_CHECKPOINT")
    if not root:
        pytest.skip("optional full Docling checkpoint not configured")
    pytest.importorskip("tokenizers")
    reader = Reader(Path(root), tmp_path)
    a = reader.read(FIXTURE / "receipt.png", 128)
    plan = reader.decoder
    with pytest.raises(OSError):
        reader.read(FIXTURE / "receipt.schema.json", 128)
    b = reader.read(FIXTURE / "cheque.png", 128)
    repeated = reader.read(FIXTURE / "receipt.png", 128)
    assert reader.decoder is plan
    assert a["stop"] == b["stop"] == repeated["stop"] == "eos"
    assert a["token_ids"] == repeated["token_ids"]
    assert a["text"] == repeated["text"]
    assert b["token_ids"] != a["token_ids"]
    assert receipt_cells(a["text"]) == ("NORTH MARKET", [
        ("DATE", "2026-11-28"), ("OAT MILK", "4.25"), ("RYE BREAD", "5.50"), ("PEARS", "3.00"),
        ("SUBTOTAL", "12.75"), ("TAX", "0.64"), ("TOTAL", "13.39"),
    ])
    assert "MIRA CHEN" in b["text"] and "$27.50" in b["text"]
