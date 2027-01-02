"""Render the frozen uncased WordPiece contract into a native lookup table."""
import hashlib
from pathlib import Path


TABLE = Path(__file__).resolve().parents[1] / "contracts/wordpiece_unicode.tsv"
SHA256 = "d6066789e3b40454c16a442ec5bfeaf76c7331b61f7b8f62c077997893a48a9d"


def _rules():
    text = TABLE.read_text(encoding="ascii")
    if hashlib.sha256(text.encode("ascii")).hexdigest() != SHA256:
        raise ValueError("unexpected WordPiece Unicode contract digest")
    for row in text.splitlines():
        if row.startswith("#"):
            continue
        low, high, kind, replacement = row.split("\t")
        first, last = int(low, 16), int(high, 16)
        if kind == "HANGUL_NFD":
            # Unicode canonical Hangul decomposition, 21 vowels and 28 finals.
            for cp in range(first, last + 1):
                syllable, final = divmod(cp - 0xAC00, 28)
                initial, vowel = divmod(syllable, 21)
                mapped = [0x1100 + initial, 0x1161 + vowel]
                if final:
                    mapped.append(0x11A7 + final)
                yield cp, cp, "WORD", mapped
        else:
            mapped = [] if replacement == "-" else [int(v, 16) for v in replacement.split()]
            yield first, last, kind, mapped


def write_unicode_header(path):
    lines = [
        "/* Uncased WordPiece, tokenizers 0.22.2. Generated at export. */",
        "typedef struct { uint32_t first, last, kind, mapped[3]; } WPRule;",
        "static const WPRule wp_rules[] = {",
    ]
    for first, last, kind, mapped in _rules():
        values = ",".join(map(str, mapped)) or "0"
        lines.append(f"    {{{first},{last},WP_{kind},{{{values}}}}},")
    Path(path).write_text("\n".join([*lines, "};", ""]), encoding="ascii")
