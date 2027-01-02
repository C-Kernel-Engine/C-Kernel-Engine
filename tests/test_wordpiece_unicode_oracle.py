"""Freeze an uncased BERT normalization table from an independent publisher oracle.

Regenerate with tokenizers==0.22.2 installed using
python -m tests.test_wordpiece_unicode_oracle > /tmp/wordpiece_unicode.tsv
and compare against version/v8/contracts/wordpiece_unicode.tsv before updating.
"""
from pathlib import Path

import pytest


def _rule(ch, normalize, split):
    # Probe both sides so an isolated punctuation or ideograph differs from
    # a word character. Decomposition can replace one scalar with several.
    normalized = normalize(ch)
    if not normalized:
        return "WP_DROP", ""
    if normalized == " ":
        return "WP_SPACE", ""
    parts = split("a" + normalized + "b")
    if len(parts) == 1:
        return None if normalized == ch else ("WP_WORD", normalized)
    if len(parts) != 3 or parts[0][0] != "a" or parts[-1][0] != "b":
        raise ValueError(f"unsupported WordPiece decomposition of U+{ord(ch):04X}")
    isolated = parts[1][0]
    return "WP_SINGLE", "" if isolated == ch else isolated


def oracle_table():
    # Use the same Unicode tables as the validated publisher profile. The
    # Python standard library may classify newer marks differently.
    from tokenizers import __version__
    from tokenizers.normalizers import BertNormalizer
    from tokenizers.pre_tokenizers import BertPreTokenizer

    if __version__ != "0.22.2":
        raise ValueError("expected tokenizers==0.22.2 for the pinned WordPiece oracle")
    normalize = BertNormalizer(clean_text=True, handle_chinese_chars=True,
                               strip_accents=None, lowercase=True).normalize_str
    split = BertPreTokenizer().pre_tokenize_str
    rows = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        rule = _rule(chr(cp), normalize, split)
        if not rule:
            continue
        if rows and rows[-1][1] + 1 == cp and rows[-1][2] == rule:
            rows[-1][1] = cp
        else:
            rows.append([cp, cp, rule])
    lines = [
        "# Uncased BERT, tokenizers 0.22.2. Scalars outside the table pass unchanged.",
        "# first_hex\tlast_hex\taction\treplacement_hex (- keeps the input for SINGLE)",
    ]
    for first, last, (kind, mapped) in rows:
        if 0xAC00 <= first <= 0xD7A3:
            if first == 0xAC00:
                lines.append("AC00\tD7A3\tHANGUL_NFD\t-")
            continue
        values = " ".join(f"{ord(ch):04X}" for ch in mapped) or "-"
        lines.append(f"{first:04X}\t{last:04X}\t{kind[3:]}\t{values}")
    return "\n".join(lines) + "\n"


def test_frozen_header(tmp_path):
    import hashlib
    from version.v8.scripts.wordpiece_unicode_v8 import write_unicode_header

    generated = tmp_path / "wordpiece_unicode.h"
    write_unicode_header(generated)
    assert hashlib.sha256(generated.read_bytes()).hexdigest() == (
        "45c8caf7b07bb094868c75ef0ce84bf20528f4e5984bee89445c9691cfb63886")


def test_oracle_table():
    if pytest.importorskip("tokenizers").__version__ != "0.22.2":
        pytest.skip("use tokenizers==0.22.2 for exhaustive Unicode regeneration")
    table = Path(__file__).parents[1] / "version/v8/contracts/wordpiece_unicode.tsv"
    assert table.read_text(encoding="ascii") == oracle_table()


if __name__ == "__main__":
    print(oracle_table(), end="")
