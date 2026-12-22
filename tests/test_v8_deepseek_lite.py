from version.v8.scripts.deepseek_lite_v8 import decoder
from version.v8.scripts.checked_sequence_v8 import compile_sequence, read, V8
from version.v8.scripts.validate_generated_entry_v8 import validate_entry


def miniature():
    spec = read(V8 / "circuits/components/deepseek_lite.json")
    spec.update(layers=2)
    spec["dimensions"].update(
        width=64,
        dense_width=128,
        vocab=128,
        heads=2,
        latent=32,
        nope=16,
        rope=16,
        value=16,
        experts=4,
        top_k=2,
        expert_width=32,
        shared_width=64,
    )
    return decoder(context=4, template=spec)


def test_generated(tmp_path):
    seq = miniature()
    layout, _, _, lib, run = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    from tests.checked_text_fixture import verify_steps

    verify_steps(seq, layout, run, tmp_path)
    from version.v8.scripts.xray_checked_sequence_v8 import inspect_sequence

    restored, _, _ = inspect_sequence(tmp_path, lambda context: miniature())
    assert restored.d["context"] == 4


def test_checked_dimensions_and_banks():
    import pytest

    seq = decoder(128)
    assert len(seq.states) == 27
    assert sum("*" in v for v in seq.names.values()) == 26 * 3
    assert seq.d["top_k"] == 6 and seq.d["experts"] == 64
    with pytest.raises(ValueError):
        decoder(4097)


def test_ordered_class_splits(tmp_path):
    import ctypes
    import json
    import subprocess
    from version.v8.scripts.build_deepseek_lite_v8 import SOURCES, tokenizer
    from version.v8.scripts.build_checked_text_v8 import byte_alphabet

    vocab = byte_alphabet()
    splits = [
        {"pattern": {"Regex": r}} for r in ("[\r\n]", r"\s?[A-Za-z]+", r"\s?[!-/]+", r"\s+$", "[一-龥]+")
    ]
    merges = ["Ġ a", "Ġa b", "1 2", "č Ċ", "a b", "a !"]
    for item in merges:
        a, b = item.split()
        vocab[a + b] = len(vocab)
    data = dict(
        model=dict(vocab=vocab, merges=merges), added_tokens=[], pre_tokenizer=dict(pretokenizers=splits)
    )
    (tmp_path / "tokenizer.json").write_text(json.dumps(data))
    tokenizer(tmp_path, tmp_path)
    path = tmp_path / "bpe.so"
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-DCK_ISOLATED_BPE",
            "-Iinclude",
            "-I",
            tmp_path,
            *("src/tokenizer/" + name for name in SOURCES),
            "-o",
            path,
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(path))
    lib.ck_rank_load(bytes(tmp_path / "tokens.bin"))
    ids = (ctypes.c_int * 16)()
    n = lib.ck_rank_encode(b" ab12\r\na!", ids, len(ids))
    assert ids[:n] == [257, 49, 50, 13, 10, 97, 33]
    assert lib.ck_rank_encode(b"\xf4\x90\x80\x80", ids, len(ids)) < 0


def test_router_keeps_mass_outside_top_k():
    import torch
    from tests.wide_decoder_reference import expected

    ids, routes = expected("full_softmax_topk", [torch.zeros(1, 4), {"A": 2}], [])
    assert ids.tolist() == [[0, 1]]
    assert routes.tolist() == [[0.25, 0.25]]
