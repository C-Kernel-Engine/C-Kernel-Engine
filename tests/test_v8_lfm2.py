from version.v8.scripts.lfm2_v8 import decoder
from version.v8.scripts.checked_sequence_v8 import compile_sequence, read, V8
from version.v8.scripts.validate_generated_entry_v8 import validate_entry


def miniature():
    spec = read(V8 / "circuits/components/lfm2.json")
    spec["dimensions"].update(width=64, dense_width=128, vocab=128, heads=4, kv_heads=2, head_width=16)
    spec["pattern"] = ["conv", "full_attention"]
    return decoder(context=4, template=spec)


def test_generated(tmp_path):
    seq = miniature()
    layout, _, _, lib, run = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    from tests.checked_text_fixture import verify_steps

    verify_steps(seq, layout, run, tmp_path)


def test_preflight_before_compilation(tmp_path):
    import pytest
    from version.v8.scripts.build_checked_text_v8 import build_entry

    seq = miniature()
    seq.rules["gated_fir_checked"]["phases"]["prefill"]["contract_id"] = "missing_arithmetic"
    with pytest.raises(ValueError, match="missing_arithmetic"):
        build_entry(tmp_path, tmp_path, seq, None, None, None, None, None)
    assert not (tmp_path / "base").exists()


def test_checked_byte_bpe(tmp_path):
    import ctypes
    import json
    import subprocess
    from version.v8.scripts.build_lfm2_v8 import SOURCES, write_tokens
    from version.v8.scripts.build_checked_text_v8 import byte_alphabet

    library = tmp_path / "bpe.so"
    subprocess.run(
        [
            "gcc",
            "-std=gnu11",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Iinclude",
            *("src/tokenizer/" + n for n in SOURCES),
            "-o",
            library,
        ],
        check=True,
    )
    vocab = byte_alphabet()
    merges = [["č", "Ċ"], ["1", "1"], ["11", "1"], ["11", "11"], ["a", "B"], ["B", "'"], ["'", "m"]]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    data = dict(model=dict(vocab=vocab, merges=merges), added_tokens=[])
    (tmp_path / "tokenizer.json").write_text(json.dumps(data))
    write_tokens(tmp_path, tmp_path)
    lib = ctypes.CDLL(str(library))
    lib.ck_rank_load(bytes(tmp_path / "tokens.bin"))
    ids = (ctypes.c_int * 16)()
    assert lib.ck_rank_encode(b"aB'm\r\n1111", ids, len(ids)) == 5
    assert list(ids[:5]) == [260, 262, 256, 258, 49]
    assert lib.ck_rank_encode(b"1111", ids, 1) < 0
    assert lib.ck_rank_encode(b"\xff", ids, len(ids)) < 0
