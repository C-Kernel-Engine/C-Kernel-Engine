"""Offline oracle comparison. Never imported by the candidate runner."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from version.v8.scripts.true_bpe_v8 import ByteBPE


def test_byte_bpe():
    if "LING_TOKENIZER" not in os.environ:
        pytest.skip("set LING_TOKENIZER to the pinned tokenizer.json")
    blob = Path(os.environ["LING_TOKENIZER"]).read_bytes()
    assert (
        hashlib.sha256(blob).hexdigest()
        == "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"
    )
    from tokenizers import Tokenizer

    oracle = Tokenizer.from_str(blob.decode())
    cke = ByteBPE(json.loads(blob), gpt2=True)
    for text in [
        "Hello",
        "Hello is a",
        "hello1234.567",
        "UCLAapPle",
        "你好，世界！",
        " \n   Hello!",
        "Hello世界",
        "How’s it going?",
        "<|startoftext|>",
        "BP 120/80 mmHg",
        "日本語テスト",
        "can't I'LL we're",
        "10μg/mL",
        "abc123 中文 456",
        "🫀 + ❤️",
        "NaCl 0.9%\r\n",
        "北京，Shanghai!",
    ]:
        ids = oracle.encode(text, add_special_tokens=False).ids
        assert cke.encode(text).ids == ids, text
        assert cke.decode(ids) == oracle.decode(ids), text
