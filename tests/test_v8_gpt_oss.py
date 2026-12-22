"""Exercise the generated sink-attention and routed MXFP4 graph."""

from version.v8.scripts.gpt_oss_v8 import decoder
from version.v8.scripts.checked_sequence_v8 import compile_sequence, read, V8
from version.v8.scripts.validate_generated_entry_v8 import validate_entry


def miniature():
    spec = read(V8 / "circuits/components/gpt_oss.json")
    spec["dimensions"].update(
        width=64, dense_width=32, vocab=128, heads=4, kv_heads=2, head_width=16, top_k=2, sliding=2
    )
    spec["variants"]["20b"].update(experts=4, layers=2)
    return decoder(context=4, template=spec)


def test_generated(tmp_path):
    seq = miniature()
    layout, _, _, lib, run = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    from tests.checked_text_fixture import verify_steps
    verify_steps(seq, layout, run, tmp_path)


def test_o200k_rank_zero_and_numeric_direction(tmp_path):
    import ctypes
    import struct
    import subprocess

    library = tmp_path / "ranks.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-DCK_O200K",
            "-Iinclude",
            "src/tokenizer/rank_bpe.c",
            "-o",
            library,
        ],
        check=True,
    )
    path = tmp_path / "tokens.bin"
    with path.open("wb") as f:
        for i in range(200019):
            data = (
                bytes([i])
                if i < 256
                else {
                    256: b"11",
                    257: b"111",
                    258: b"1111",
                    259: b"!!",
                    260: b"'m",
                    261: b"I'm",
                    262: b"'L",
                    263: b"'LL",
                    264: b"I'LL",
                    199998: b"!!!",
                }.get(i, b"\x00" + i.to_bytes(4, "little"))
            )
            if i == 0:
                data = b"!"
            if i == 33:
                data = b"\0"
            f.write(struct.pack("<I", len(data)) + data)
    lib = ctypes.CDLL(str(library))
    lib.ck_rank_load(bytes(path))
    buf = (ctypes.c_int * 8)()
    assert lib.ck_rank_encode(b"!1111", buf, len(buf)) == 3
    assert list(buf[:3]) == [0, 257, 49]
    assert lib.ck_rank_encode(b"!!!", buf, len(buf)) == 2
    assert list(buf[:2]) == [259, 0]
    assert lib.ck_rank_encode(b"1111", buf, 1) == -1
    assert lib.ck_rank_encode(b"I'm I'LL", buf, len(buf)) == 3
    assert list(buf[:3]) == [261, 32, 264]


def test_final_channel_only():
    import pytest
    from server.checked_chat import HarmonyChat

    chat = HarmonyChat(None, "gpt-oss")
    hidden = [(200005, b""), (123, b""), (200008, b""), (4, b"private")]
    final = [(200005, b""), (17196, b"final"), (200008, b""), (0, b"!")]
    assert chat.finish({}, [], (), hidden)[0]["content"] == ""
    msg, stop = chat.finish({}, [], (), hidden + final + [(200002, b"")])
    assert msg == {"role": "assistant", "content": "!"} and stop == "stop"
    with pytest.raises(ValueError):
        chat.finish({}, [], (), hidden + [(200012, b"")])
    with pytest.raises(ValueError):
        chat.prepare(dict(model="gpt-oss", tools=[{}], messages=[]))


def test_packed_shapes_and_windows():
    from version.v8.scripts.build_gpt_oss_v8 import packed_views
    import pytest

    for variant, layers, experts in (("20b", 24, 32), ("120b", 36, 128)):
        seq = decoder(variant, context=257)
        windows = [n["params"]["W"] for n in seq.graph.ops if n["op"] == "sink_gqa_step_checked"]
        assert windows == [128, 257] * (layers // 2)
        assert len(seq.states) == layers and seq.d["experts"] == experts
    seq = miniature()
    items = {}
    for name, (shape, dtype) in seq.graph.weights.items():
        physical = shape
        if dtype == "I8":
            physical = [4, 64, 2 if ".mlp1_" in name else 1]
            if name.endswith(".blocks"):
                physical.append(16)
        elif name.endswith((".sinks", ".bias")):
            physical = shape[1:]
        items[name] = None, 0, 0, physical, dtype
    packed_views(seq, items)
    items["block.0.mlp.mlp1_weight.blocks"][3][:] = [4, 2, 64, 16]
    with pytest.raises(ValueError, match="mlp1_weight"):
        packed_views(seq, items)
    with pytest.raises(ValueError, match="context"):
        decoder(context=4097)
