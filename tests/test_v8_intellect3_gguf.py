"""Packed source import and complete generated token-to-logit execution."""

import ctypes
from contextlib import contextmanager
from functools import partial
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import socket
import sys
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from tests.test_v8_intellect3_decoder_block import q5_k_blocks, reference_attention, reference_routed_ffn
from tests.test_v8_intellect3_routed_mlp import q8_0_blocks, reference_mlp
from tests.test_v8_q3_k_projection import packed_blocks, q5_1_blocks
from version.v8.scripts.build_intellect3_text_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import GGUFError, TensorInfo
from version.v8.scripts.intellect3_gguf_v8 import (
    bind_entries, build_plan, direct_shard_plan, mapped_shards, materialize, read_sources, token_logits,
)
from version.v8.scripts.intellect3_chat_v8 import PublisherChat, generate_request
from version.v8.scripts import intellect3_chat_v8, intellect3_gguf_v8


class TestChatTokens:
    __test__ = False
    stop_ids = frozenset({15, 16})

    @staticmethod
    def decode(ids):
        return ",".join(map(str, ids))


@pytest.mark.parametrize("stop", [15, 16, None])
def test_text_budget_and_stops(stop):
    calls = []

    def rows(ids, *, greedy_steps):
        for predicted in [0, 7, stop if stop is not None else 8, 9][:len(ids) + greedy_steps]:
            calls.append(predicted)
            scores = np.zeros(17, np.float32)
            scores[predicted] = 1
            yield scores

    prompt = ("rendered", [2, 3])
    with pytest.raises(ValueError, match="capacity"):
        generate_request(TestChatTokens(), prompt, 3, 3, rows)
    assert calls == []
    result = generate_request(TestChatTokens(), prompt, 4, 3, rows)
    assert result["finish_reason"] == ("length" if stop is None else "stop")
    assert result["stop_token_id"] == stop
    assert result["generated_ids"] == ([7, 8, 9] if stop is None else [7])
    assert len(calls) == (4 if stop is None else 3)


def test_direct_text_cli_uses_a_single_resident_mapping(tmp_path, monkeypatch, capsys):
    one, two = tmp_path / "one.gguf", tmp_path / "two.gguf"
    one.touch()
    two.touch()
    maps, calls = [], []
    plan = {"entries": [], "template": {}, "config": {"vocab_size": 17}}

    class Chat(TestChatTokens):
        def __init__(self, _assets, _metadata):
            pass

        def prepare(self, prompt):
            return prompt, [int(prompt)]

    @contextmanager
    def mapped(*_args):
        maps.append(object())
        yield maps[-1]

    def rows(_run, arena, _layout, _vocab, _expert_count, ids, *, greedy_steps):
        calls.append((arena, ids, greedy_steps))
        yield np.arange(17, dtype=np.float32)

    monkeypatch.setattr(intellect3_chat_v8, "PublisherChat", Chat)
    monkeypatch.setattr(intellect3_gguf_v8, "read_sources", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(intellect3_gguf_v8, "build_plan", lambda *_: (plan, []))
    monkeypatch.setattr(intellect3_gguf_v8, "direct_shard_plan", lambda *_: (plan, ()))
    monkeypatch.setattr(intellect3_gguf_v8, "compile_native_graph", lambda *a, **k: (None,) * 5)
    monkeypatch.setattr(intellect3_gguf_v8, "mapped_shards", mapped)
    monkeypatch.setattr(intellect3_gguf_v8, "token_logits", rows)
    monkeypatch.setattr(sys, "argv", [
        "reader", str(one), str(two), "--build-dir", str(tmp_path / "build"),
        "--direct-map", "--chat-assets", str(tmp_path), "--capacity", "4",
        "--max-new-tokens", "1", "--prompt", "2", "--prompt", "3", "--prompt", "2",
    ])
    intellect3_gguf_v8.main()
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()][1:]
    assert len(maps) == 1
    assert calls == [(maps[0], [2], 0), (maps[0], [3], 0), (maps[0], [2], 0)]
    assert [r["prompt_ids"] for r in reports] == [[2], [3], [2]]
    assert all(r["finish_reason"] == "stop" and r["stop_token_id"] == 16 for r in reports)


@pytest.mark.parametrize("cancel_after", [0, 1, 2, 3])
def test_cancel_between_native_calls(cancel_after):
    calls, emitted, closed = [], [], []

    def rows(ids, *, greedy_steps):
        try:
            for position in range(len(ids) + greedy_steps):
                calls.append(position)
                yield np.array([0, 1], np.float32)
        finally:
            closed.append(True)

    reply = generate_request(
        TestChatTokens(), ("rendered", [2, 3]), 4, 3, rows,
        should_cancel=lambda: len(calls) >= cancel_after, on_token=emitted.append,
    )
    assert reply["finish_reason"] == "cancelled"
    assert reply["stop_token_id"] is None
    assert reply["consumed_positions"] == cancel_after
    assert len(calls) == cancel_after
    assert bool(closed) == (cancel_after > 0)
    assert emitted == reply["generated_ids"] == ([1] if cancel_after == 3 else [])


def test_loopback_disconnect_and_recovery():
    uvicorn = pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    tokenizers = pytest.importorskip("tokenizers")
    from version.v8.scripts.intellect3_loopback_v8 import make_app

    class Chat:
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"OK": 0, "YES": 1, "stop": 2}))
        stop_ids = frozenset({2})

        def prepare(self, prompt):
            return prompt, [int(prompt == "B")]

        def decode(self, ids):
            return self.tokenizer.decode(ids)

    calls = []
    closed = threading.Event()
    in_native_call = threading.Event()
    release_native = threading.Event()

    def rows(ids, *, greedy_steps):
        calls.append([])
        run = calls[-1]
        try:
            for index in range(len(ids) + greedy_steps):
                if index == 1 and ids[0] == 1:
                    in_native_call.set()
                    assert release_native.wait(timeout=5)
                elif index:
                    time.sleep(0.05)
                run.append(index)
                scores = np.zeros(3)
                scores[2 if index and ids[0] == 0 else ids[0]] = 1
                yield scores
        finally:
            closed.set()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(make_app(Chat(), 32, rows), log_level="error"))
        runner = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        runner.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            with httpx.Client(base_url=base, timeout=5) as client:
                first = client.post("/generate", json={"prompt": "A", "max_new_tokens": 8})
                assert first.status_code == 200 and "text/event-stream" in first.headers["content-type"]
                first_events = [json.loads(line[6:]) for line in first.text.splitlines()
                                if line.startswith("data: ")]
                assert first_events[0] == {"id": 0, "text": "OK"}
                assert first_events[-1]["stop_token_id"] == 2
                closed.clear()
                with client.stream("POST", "/generate", json={"prompt": "B", "max_new_tokens": 32}) as r:
                    assert next(r.iter_lines()) == "event: token"
                    assert in_native_call.wait(timeout=3)
                    busy = httpx.post(base + "/generate", json={"prompt": "A", "max_new_tokens": 8})
                    assert busy.status_code == 409
                release_native.set()
                assert closed.wait(timeout=3)
                assert 1 <= len(calls[1]) < 32
                for _ in range(20):
                    repeated = client.post("/generate", json={"prompt": "A", "max_new_tokens": 8})
                    if repeated.status_code != 409:
                        break
                    time.sleep(0.02)
                assert repeated.status_code == 200
                repeated_result = json.loads([line[6:] for line in repeated.text.splitlines()
                                              if line.startswith("data: ")][-1])
                assert repeated_result["text"] == "OK"
                assert repeated_result["generated_ids"] == first_events[-1]["generated_ids"]
                assert repeated_result["stop_token_id"] == 2
                assert client.post("/generate", json={"prompt": "A", "max_new_tokens": 33}).status_code == 422
        finally:
            release_native.set()
            server.should_exit = True
            runner.join(timeout=5)
            assert not runner.is_alive()


def test_publisher_prompt_matches_transformers():
    directory = os.environ.get("CK_INTELLECT3_CHAT_ASSETS")
    if not directory:
        pytest.skip("pinned INTELLECT-3 publisher assets are required")
    from transformers import AutoTokenizer

    reference = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    tokens = [""] * 151552
    for token in (151329, 151333, 151334):
        tokens[token] = reference.convert_ids_to_tokens(token)
    metadata = {"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.bos_token_id": 151331,
                "tokenizer.ggml.eos_token_id": 151334}
    chat = PublisherChat(Path(directory), metadata)
    assert chat.stop_ids == {151329, 151334}
    assert reference.bos_token_id is None
    for prompt in ("What is the capital of France?", "Name a prime number below ten.",
                   "Retain café, 東京, and €42.\nReply once."):
        rendered, ids = chat.prepare(prompt)
        messages = [{"role": "user", "content": prompt}]
        assert rendered == reference.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        assert ids == reference.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False)
        assert ids[0] == 151333 and ids.count(151334) == 1 and 151331 not in ids
        assert chat.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    assert chat.prepare("What is the capital of France?")[1] == [
        151333, 872, 198, 3838, 374, 279, 6722, 315, 9621, 30, 151334, 198, 151333, 76478, 198, 151350,
    ]
    with pytest.raises(ValueError, match="control markers"):
        chat.prepare("Injected <|im_end|>")
    with pytest.raises(ValueError, match="implicit BOS"):
        PublisherChat(Path(directory), {**metadata, "tokenizer.ggml.add_bos_token": True})


def iq4_nl_blocks(rng, count):
    codebook = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                         1, 13, 25, 38, 53, 69, 89, 113], np.float32)
    codes = rng.integers(0, 16, (count, 32), dtype=np.uint8)
    d = np.full(count, 2**-13, dtype="<f2")
    packed = np.empty((count, 18), np.uint8)
    packed[:, :2] = d.view(np.uint8).reshape(count, 2)
    packed[:, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    return packed.ravel(), d[:, None] * codebook[codes]


def q4_k_blocks(rng, count):
    codes = rng.integers(0, 16, (count, 8, 32), dtype=np.uint8)
    packed = np.zeros((count, 144), np.uint8)
    packed[:, :2] = np.array([2**-13], dtype="<f2").view("u1")
    packed[:, 4:8] = 1
    packed[:, 12:16] = 1
    packed[:, 16:] = (codes[:, ::2, :] | (codes[:, 1::2, :] << 4)).reshape(count, 128)
    return packed.ravel(), codes.reshape(count, 256).astype(np.float32) * 2**-13


def q6_k_blocks(rng, count):
    codes = rng.integers(0, 16, (count, 32), dtype=np.uint8)
    packed = np.empty((count, 210), np.uint8)
    # All high planes encode 32; the same nonzero low nibble pattern repeats in each plane.
    packed[:, :128] = np.tile(codes * 17, (1, 4))
    packed[:, 128:192] = 0xAA
    packed[:, 192:208] = 1
    packed[:, 208:] = np.array([2**-13], dtype="<f2").view("u1")
    return packed.ravel(), np.tile(codes, (1, 8)).astype(np.float32) * 2**-13


def q5_0_blocks(rng, count):
    codes = rng.integers(0, 32, (count, 32), dtype=np.uint8)
    packed = np.empty((count, 22), np.uint8)
    packed[:, :2] = np.array([2**-13], dtype="<f2").view("u1")
    packed[:, 2:6] = np.packbits(codes >> 4, axis=1, bitorder="little")
    packed[:, 6:] = (codes[:, :16] & 15) | (codes[:, 16:] << 4)
    return packed.ravel(), (codes.astype(np.float32) - 16) * 2**-13


def packed_fixture(schema):
    rng = np.random.default_rng(702)
    shards = [io.BytesIO(), io.BytesIO()]
    types = {
        "Q3_K": (11, 256, packed_blocks, slice(-2, None)),
        "Q4_K": (12, 256, q4_k_blocks, slice(0, 4)),
        "Q6_K": (14, 256, q6_k_blocks, slice(-2, None)),
        "Q5_0": (6, 32, q5_0_blocks, slice(0, 2)),
        "Q5_K": (13, 256, q5_k_blocks, slice(0, 4)),
        "Q5_1": (7, 32, q5_1_blocks, slice(0, 4)),
        "Q8_0": (8, 32, q8_0_blocks, slice(0, 2)),
        "IQ4_NL": (20, 32, iq4_nl_blocks, slice(0, 2)),
    }
    tensors, sources, dense = {}, {}, {}
    for index, (name, (shape, dtype)) in enumerate(schema.items()):
        source = index % 2
        offset = shards[source].tell()
        if dtype == "F32":
            ggml = 0
            values = rng.normal(1 if "norm.weight" in name else 0, 0.05, shape).astype("<f4")
            raw = values
        else:
            ggml, block, pack, scale_bytes = types[dtype]
            count = int(np.prod(shape)) // block
            raw, values = pack(rng, count)
            # Keep 46 random residual updates well conditioned without zeroing any branch.
            if dtype != "Q8_0":
                raw.reshape(count, -1)[:, scale_bytes].view("<f2")[:] /= 8
                values /= 8
        shards[source].write(raw.tobytes())
        tensors[name] = TensorInfo(name, tuple(reversed(shape)), ggml, offset)
        sources[name] = (source, offset)
        dense[name] = values.reshape(shape)
    return shards, tensors, sources, dense


def test_released_shard_directories_compile_all_layers(tmp_path):
    directory = os.environ.get("CK_INTELLECT3_GGUF_HEADERS")
    if not directory:
        pytest.skip("pinned GGUF directory prefixes are required")
    sizes = (39937505568, 14853442304)
    heads = [(Path(directory) / f"shard{i}.header").read_bytes() for i in (1, 2)]
    assert [hashlib.sha256(head).hexdigest() for head in heads] == [
        "22e98003476a5579cfa95feb37baea6339cde1570b9f9f8f2ebc1b851fedea56",
        "995cf20d51e77295aaffe6c8a28f173eb0d7fa70e3ea04587d4c0bb84a7da556",
    ]
    tensors, _ = read_sources([io.BytesIO(head) for head in heads], sizes)
    source, formats = build_plan(tensors, 4)
    assert formats.count(("IQ4_NL", ("Q5_K", "Q5_K", "Q5_1"))) == 23
    assert formats.count(("Q5_1", ("Q8_0", "Q8_0", "Q8_0"))) == 22
    assert len(source["entries"]) == 780
    assert sum(entry["size"] for entry in source["entries"]) == 54781585920
    with pytest.raises(GGUFError, match="split order"):
        read_sources([io.BytesIO(head) for head in reversed(heads)], sizes)
    with pytest.raises(GGUFError, match="truncated GGUF payload"):
        read_sources([io.BytesIO(head) for head in heads], (sizes[0], 1 << 20))
    layout, calls, _, _, _ = compile_native_graph(tmp_path, source, source["template"])
    assert len(calls["operations"]) == 1011
    assert layout["memory"]["arena"]["total_size"] >= 54781585920


def test_released_q4km_shard_directories_compile_all_layers(tmp_path):
    directory = os.environ.get("CK_INTELLECT3_Q4KM_HEADERS")
    if not directory:
        pytest.skip("pinned Q4_K_M GGUF directory prefixes are required")
    heads = [(Path(directory) / f"shard{i}.header").read_bytes() for i in (1, 2)]
    assert [hashlib.sha256(head).hexdigest() for head in heads] == [
        "a9c603a91275d7f3a068dd0ee5c1ab4a14ab378b04f1851448f920da814e4f51",
        "828bcda6f7d62e0bd5fb1c8835740c3a3b0159e1f0ce8da8a5a35ba3e91b9bfa",
    ]
    tensors, sources = read_sources([io.BytesIO(head) for head in heads], (39831461024, 31526631264))
    source, formats = build_plan(tensors, 4)
    assert formats.count(("Q5_0", ("Q6_K", "Q6_K", "Q8_0"))) == 23
    assert formats.count(("Q8_0", ("Q8_0", "Q8_0", "Q8_0"))) == 22
    assert len(source["entries"]) == 780
    assert sum(entry["size"] for entry in source["entries"]) == 71348730368
    bad = dict(tensors)
    up = "blk.1.ffn_up_exps.weight"
    bad[up] = replace(bad[up], ggml_type=11)
    with pytest.raises(GGUFError, match="gate/up storage must match"):
        build_plan(bad, 4)
    source, spans = direct_shard_plan(source, sources)
    layout, calls, _, _, _ = compile_native_graph(tmp_path, source, source["template"])
    providers = [op["call_abi"]["kernel_id"] for op in calls["operations"]]
    assert len(providers) == 1011
    assert providers.count("routed_swiglu_experts_checked_q4_k_q5_0") == 23
    assert providers.count("routed_swiglu_experts_checked_q4_k_q8_0") == 22
    assert providers[0] == "embedding_lookup_q4_k_checked_f32"
    assert providers[-1] == "linear_rows_q6_k_checked_f32"
    assert layout["memory"]["arena"]["activations_base"] >= max(start + end for start, end in spans)


@pytest.mark.parametrize("q4km", [False, True], ids=["q3xl", "q4km"])
def test_all_46_generated_blocks_import_and_run_token_io(tmp_path, q4km):
    width, heads, kv, dim, rotary, experts, vocab = 256, 8, 2, 32, 16, 10, 17
    if q4km:
        formats = [("Q5_0", ("Q6_K", "Q6_K", "Q8_0")), ("Q8_0", ("Q8_0",) * 3)]
        kwargs = dict(routed_gate_formats=["Q4_K"] * 45, embedding_type="Q4_K", output_type="Q6_K",
                      dense_types=("Q4_K", "Q4_K", "Q8_0"),
                      attention_formats=[{"q": "Q4_K", "k": "Q8_0", "v": "Q6_K" if i % 2 else "Q4_K",
                                          "output": "Q5_K"} for i in range(46)])
    else:
        formats = [("Q5_1", ("Q8_0",) * 3), ("IQ4_NL", ("Q5_K", "Q5_K", "Q5_1"))]
        kwargs = {}
    formats = [formats[layer % 2] for layer in range(45)]
    graph, config, schema = build_circuit(
        3, formats, vocab=vocab, width=width, heads=heads, kv_heads=kv,
        dim=dim, rotary=rotary, experts=experts, inner=256, dense_inner=288, **kwargs)
    shards, tensors, sources, dense = packed_fixture(schema)
    entries = bind_entries(tensors, schema)
    with pytest.raises(GGUFError, match="missing=.*attn_q.bias"):
        bind_entries({k: v for k, v in tensors.items() if k != "blk.3.attn_q.bias"}, schema)
    changed = dict(tensors)
    down = "blk.2.ffn_down_exps.weight"
    changed[down] = replace(changed[down], ggml_type=11)
    with pytest.raises(GGUFError, match="blk.2.ffn_down_exps.weight"):
        bind_entries(changed, schema)
    plan = {"config": config, "template": graph, "entries": entries, "quant_summary": {}}
    layout, calls, _, _, run = compile_native_graph(tmp_path, plan, graph)
    providers = [op["call_abi"]["kernel_id"] for op in calls["operations"]]
    assert len(providers) == 1011
    if q4km:
        assert providers.count("routed_swiglu_experts_checked_q4_k_q8_0") == 22
        assert providers.count("routed_swiglu_experts_checked_q4_k_q5_0") == 23
        assert providers[0] == "embedding_lookup_q4_k_checked_f32"
        assert providers[-1] == "linear_rows_q6_k_checked_f32"
    else:
        assert providers.count("routed_swiglu_experts_checked_q3_k_iq4_nl") == 22
        assert providers.count("routed_swiglu_experts_checked_q3_k_q5_1") == 23
        assert providers[0] == "embedding_lookup_q8_0_checked_f32"
        assert providers[-1] == "linear_rows_q8_0_checked_f32"
    path = tmp_path / "arena.bin"
    materialize(path, layout, shards, sources)

    tokens = (2, 11)
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
        arena = (ctypes.c_uint8 * len(mapped)).from_buffer(mapped)
        try:
            actual = list(token_logits(run, arena, layout, vocab, experts, tokens))
            with pytest.raises(ValueError, match="outside the vocabulary"):
                list(token_logits(run, arena, layout, vocab, experts, (vocab,)))
            np.testing.assert_array_equal(list(token_logits(run, arena, layout, vocab, experts, tokens)), actual)
        finally:
            del arena

    keys, values = [[] for _ in range(46)], [[] for _ in range(46)]
    for pos, (token, logits) in enumerate(zip(tokens, actual, strict=True)):
        x = dense["token_embd.weight"][token].copy()
        for layer in range(46):
            def get(role, eid=None):
                matrix = dense[f"blk.{layer}.{role}"]
                return matrix if eid is None else matrix[eid]

            _, _, residual, ffn = reference_attention(
                x, pos, keys[layer], values[layer], get, heads=heads, kv_heads=kv, dim=dim, rotary=rotary)
            if layer:
                _, update = reference_routed_ffn(ffn, get)
            else:
                update = reference_mlp(ffn, *(get(f"ffn_{role}.weight") for role in ("gate", "up", "down")))
            x = residual + update
        x = x.astype(np.float64)
        x = (x / np.sqrt(np.mean(x * x) + 1e-5) * dense["output_norm.weight"]).astype(np.float32)
        expected = (dense["output.weight"].astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(logits, expected, rtol=3e-5, atol=2e-5)
        assert logits.argmax() == expected.argmax()
        print(f"position={pos}, argmax={logits.argmax()}, max_abs={np.max(np.abs(logits - expected)):.9g}")


@pytest.mark.parametrize("q4km", [False, True], ids=["q3xl", "q4km"])
def test_direct_shard_arena_runs_without_copying_the_packed_payload(tmp_path, q4km):
    if q4km:
        formats = [("Q5_0", ("Q6_K", "Q6_K", "Q8_0")), ("Q8_0", ("Q8_0",) * 3)]
        kwargs = dict(routed_gate_formats=["Q4_K"] * 2, embedding_type="Q4_K", output_type="Q6_K",
                      dense_types=("Q4_K", "Q4_K", "Q8_0"),
                      attention_formats=[{"q": "Q4_K", "k": "Q8_0", "v": storage, "output": "Q5_K"}
                                         for storage in ("Q6_K", "Q4_K", "Q6_K")])
    else:
        formats = [("IQ4_NL", ("Q5_K", "Q5_K", "Q5_1"))]
        kwargs = {}
    graph, config, schema = build_circuit(
        4, formats, vocab=17, width=256, heads=8,
        kv_heads=2, dim=32, rotary=16, experts=10, inner=256, dense_inner=288, **kwargs)
    streams, tensors, sources, _ = packed_fixture(schema)
    copied = {"config": config, "template": graph, "entries": bind_entries(tensors, schema),
              "quant_summary": {}}
    mapped, spans = direct_shard_plan(copied, sources)
    assert spans[1][0] % mmap.PAGESIZE == 0
    assert any(end % mmap.PAGESIZE != 0 for _, end in spans)
    direct_dir, copy_dir = tmp_path / "direct", tmp_path / "copy"
    direct_dir.mkdir()
    copy_dir.mkdir()
    layout, _, _, library, run = compile_native_graph(
        direct_dir, mapped, graph, runtime_sources=("src/runtime/checked_shard_arena.c",),
        extra_exports=("ck_map_shard_arena", "ck_unmap_shard_arena"))
    copied_layout, _, _, _, copied_run = compile_native_graph(copy_dir, copied, graph)
    destination = tmp_path / "copied.bin"
    materialize(destination, copied_layout, streams, sources)
    paths = [tmp_path / f"shard{i}.bin" for i in range(2)]
    for path, stream in zip(paths, streams, strict=True):
        path.write_bytes(stream.getvalue())
    with paths[0].open("rb") as one, paths[1].open("rb") as two:
        with mapped_shards(library, layout, mapped, (one, two), spans) as arena:
            result = list(token_logits(run, arena, layout, 17, 10, (2, 11), greedy_steps=2))
            rows = partial(token_logits, run, arena, layout, 17, 10)
            chat = TestChatTokens()
            chat.stop_ids = frozenset({int(result[1].argmax())})
            first = generate_request(chat, ("A", [2, 11]), 4, 3, rows)
            assert first["finish_reason"] == "stop"
            chat.stop_ids = frozenset()
            other = generate_request(chat, ("B", [1, 4, 6]), 4, 2, rows)
            assert other["finish_reason"] == "length"
            emitted = []
            cancelled = generate_request(chat, ("B", [1, 4, 6]), 4, 2, rows,
                                         on_token=emitted.append, should_cancel=lambda: bool(emitted))
            assert cancelled["finish_reason"] == "cancelled"
            assert len(emitted) == 1 and cancelled["consumed_positions"] == 3
            chat.stop_ids = frozenset({first["stop_token_id"]})
            repeated = generate_request(chat, ("A", [2, 11]), 4, 3, rows)
            for key in ("prompt_ids", "generated_ids", "finish_reason", "stop_token_id"):
                assert repeated[key] == first[key]
            repeated_rows = list(rows([2, 11], greedy_steps=2))
            np.testing.assert_array_equal(repeated_rows, result)
        with (tmp_path / "truncated.bin").open("w+b") as truncated:
            with pytest.raises(OSError, match="could not reserve"):
                with mapped_shards(library, layout, mapped, (one, truncated), spans):
                    pass
    with destination.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as alloc:
        arena = (ctypes.c_uint8 * len(alloc)).from_buffer(alloc)
        try:
            expected = list(token_logits(copied_run, arena, copied_layout, 17, 10, (2, 11), greedy_steps=2))
        finally:
            del arena
    np.testing.assert_array_equal(result, expected)
    for path, stream in zip(paths, streams, strict=True):
        assert path.read_bytes() == stream.getvalue()
