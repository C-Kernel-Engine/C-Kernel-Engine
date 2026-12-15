"""Pinned DR-Tulu2 BF16 logits, native tokenization, and repeated requests."""
import ctypes as C
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest


REVISION = "bde87918a2252548660c1ed7cdb46bc87fc341d9"
SHARDS = {
    "model-00001-of-00002.safetensors": "aec8c5bacb9e5ec27289a4a3c9cbf2ea7e20b1062c71520887066cb4d3a7f8e9",
    "model-00002-of-00002.safetensors": "ba6c29063750b76d5796b91bc9c9d509667ed7206d7c1ccbdbe263e92ad85c3e",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search this test's offline reference index.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}}
PLAIN = [{"role": "user", "content": "What is 17 plus 25? Give just the number."}]
RESULT = [
    {"role": "user", "content": "Search the index for Lake Merin and give its documented depth in meters. Answer briefly."},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "search", "arguments": {"query": "Lake Merin depth"}}},
    ]},
    {"role": "tool", "content": "Offline reference: Lake Merin's maximum depth is 163 meters."},
]


def longer_prompt():
    passages = (
        "The camera adapter supplies calibrated image tensors. The stage validates the layout and preserves camera order.",
        "The decoder publishes final hidden rows and verifies dimensions. Each layer uses the provider selected by the circuit.",
        "The action scheduler uses a bounded sequence of denoising steps and reports elapsed time separately from initialization.",
        "The recorded replay contains synchronized observations. Reporting compares actions with the reference trajectory.",
        "Runtime packaging records the weight checksum, the generated code, and the architecture. Requests reset recurrent state.",
    )
    lines = [f"Note {i + 1}. {passages[i % len(passages)]}" for i in range(32)]
    lines.insert(13, "The unique ORCHID release identifier for this run is 731.")
    return [{"role": "user", "content": "\n".join(lines) +
             "\nWhat is the ORCHID release identifier? Answer only with the number."}]


def _fits_long_replay(config):
    # 823 input tokens, then three teacher-forced decode calls.
    return config["context_length"] >= 823 + 3


@pytest.mark.parametrize("context,chunk,expected", [
    (512, 512, False), (825, 512, False), (826, 512, True), (4096, 512, True), (4096, 1024, True),
])
def test_long_replay_uses_runtime_capacity(context, chunk, expected):
    assert _fits_long_replay({"context_length": context, "prefill_chunk_length": chunk}) is expected


def test_pinned_dr_tulu2_prefill_decode_and_reset():
    checkpoint = os.getenv("CK_DR_TULU2_CHECKPOINT")
    runtime = os.getenv("CK_DR_TULU2_RUNTIME")
    if not checkpoint or not runtime:
        pytest.skip("configure CK_DR_TULU2_CHECKPOINT and CK_DR_TULU2_RUNTIME for the pinned BF16 replay")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    checkpoint, runtime = Path(checkpoint), Path(runtime)
    for basename, expected in SHARDS.items():
        with (checkpoint / basename).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected, basename

    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval()
    cases = [(PLAIN, None, 3), (RESULT, [SEARCH], 12)]
    prefill = json.loads((runtime / "layout_prefill.json").read_text())["config"]
    chunk = prefill.get("prefill_chunk_length") or prefill["context_length"]
    if _fits_long_replay(prefill):
        cases.append((longer_prompt(), None, 4))
    # The original and strict wordings exercise different first-token margins.
    # Render the tools independently of the server, with decoded arguments.
    from server.tests.test_dr_tulu2_text_http import _research_history, _search_tools
    research_start = len(cases)
    for strict in (False, True):
        history = _research_history(strict=strict)
        for entry in history:
            for call in entry.get("tool_calls", []):
                function = call["function"]
                function["arguments"] = json.loads(function["arguments"])
        cases.append((history, _search_tools(), 4))
        follow_up = history + [
            {"role": "assistant", "content": "179"},
            {"role": "user", "content": "What was the original depth? Only the integer."},
        ]
        cases.append((follow_up, _search_tools(), 4))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        reference = []
        for messages, tools, limit in cases:
            prompt = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = np.array(tokenizer.encode(prompt, add_special_tokens=False), dtype=np.int32)
            logits, tokens = [], []
            with torch.inference_mode():
                out = model(input_ids=torch.tensor(ids[None], dtype=torch.long), use_cache=True, logits_to_keep=1)
                for index in range(limit):
                    row = out.logits[0, -1].float().numpy().copy()
                    logits.append(row)
                    token = int(np.argmax(row))
                    tokens.append(token)
                    if index + 1 < limit:
                        out = model(
                            input_ids=torch.tensor([[token]]), use_cache=True,
                            past_key_values=out.past_key_values, logits_to_keep=1,
                        )
            reference.append((prompt.encode(), ids, np.asarray(logits), tokens))
    finally:
        torch.set_num_threads(previous_threads)
    del model

    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    library = C.CDLL(str(runtime / "libmodel.so"))

    def bind(name, args, result=C.c_int):
        function = getattr(library, name)
        function.argtypes = args
        function.restype = result
        return function

    init = bind("ck_model_init_with_manifest", [C.c_char_p, C.c_char_p])
    free = bind("ck_model_free", [], None)
    reset = bind("ck_model_kv_cache_reset", [], None)
    encode = bind("ck_model_encode_prompt_ids", [C.c_char_p, C.c_int, ints, C.c_int])
    embed = bind("ck_model_embed_tokens", [ints, C.c_int])
    forward = bind("ck_model_forward", [floats])
    decode = bind("ck_model_decode", [C.c_int32, floats])
    try:
        assert init(bytes(runtime / "weights.bump"), bytes(runtime / "weights_manifest.map")) == 0
        first = None
        for case in (*range(len(reference)), 0):
            prompt, ids, expected, greedy = reference[case]
            encoded = np.empty(ids.size, dtype=np.int32)
            row = np.empty(expected.shape[1], dtype=np.float32)
            assert encode(prompt, len(prompt), encoded, encoded.size) == len(ids)
            np.testing.assert_array_equal(encoded, ids)
            reset()
            start = time.perf_counter()
            assert embed(ids, ids.size) == 0 and forward(row) == 0
            prefill_ms = (time.perf_counter() - start) * 1000
            actual = [row.copy()]
            for token in greedy[:-1]:
                assert decode(token, row) == 0
                actual.append(row.copy())
            actual = np.asarray(actual)
            assert np.isfinite(actual).all()
            error = float(np.max(np.abs(actual - expected)))
            cosines = np.sum(actual * expected, axis=1) / (
                np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
            )
            print({"prompt_tokens": len(ids), "max_logit_error": error, "minimum_cosine": float(cosines.min()),
                   "prefill_ms": prefill_ms, "prefill_chunk_length": chunk,
                   "crosses_chunk_boundary": len(ids) > chunk})
            assert error <= 0.5
            assert np.all(cosines >= 0.9995)
            np.testing.assert_array_equal(np.argmax(actual, axis=1), greedy)
            if case >= research_start:
                assert greedy[-1] == tokenizer.eos_token_id
            if case == research_start:
                assert len(ids) == 417
                # The earlier math reduction promoted 760 by one BF16 step.
                # Keep the exact reference tie as well as the greedy ID check.
                assert expected[0, 16] == expected[0, 760] == expected[0].max()
                np.testing.assert_array_equal(actual[0, [16, 760]], expected[0, [16, 760]])
            if case == 2 and case < research_start:
                assert len(ids) == 823 and greedy == [22, 18, 16, 248046]
            if case == 0:
                assert greedy == [19, 17, 248046]
                if first is not None:
                    np.testing.assert_array_equal(first, actual)
                first = actual
    finally:
        free()
