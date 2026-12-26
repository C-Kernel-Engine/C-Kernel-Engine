"""Weight-free regression for NVIDIA Nemotron-Labs-Cascade-3-30B-A3B discussion 17.

Frozen with Transformers 5.13.0 at 382ac0c782af4bf77e1648df08cbfd219b99dcf1.
The offline fixture keeps original IDs and merge ancestors for the two prompts.
Set CK_CASCADE3_TOKENIZER_DIR to that local HF snapshot to also exercise the
publisher template, live Transformers oracle and complete vocabulary.
"""
from array import array
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
import build_ir_v8
import convert_gguf_to_bump_v8 as converter


def read_cascade_directory(path, cases):
    """Accept the first 8 MiB or the full netprojects Q4_K_M GGUF at
    1e443b6bc2cc4c25bed7d9ad8c081e7bc5a6af76. No tensor payload is read.
    """
    from server.chat_render import render_selected_template

    with open(path, "rb") as stream:
        assert hashlib.sha256(stream.read(7903616)).hexdigest() == (
            "bad7bbbc3e78248c818c858fd034cabf25ba4254789ffd45d83623380f291e47"
        )
        stream.seek(0)
        reader = converter.GGUFReader(stream)
        assert stream.read(4) == b"GGUF" and reader.u32() == 3
        tensors, keys = reader.u64(), reader.u64()
        meta, directory, start = converter.read_gguf_directory(reader, keys, tensors, None)
    assert len(directory) == 401 and start == 7903616
    # Validate declared ranges against the pinned publisher object size.
    converter.validate_gguf_payload(directory, start, meta.get("general.alignment", 32),
                                    24515137664, require_known_sizes=True)
    arch = meta["general.architecture"]
    assert arch == "nemotron_h_moe"
    assert meta[f"{arch}.expert_count"] == 128
    kinds = []
    for layer in range(meta[f"{arch}.block_count"]):
        prefix = f"blk.{layer}."
        suffixes = {k.removeprefix(prefix) for k in directory if k.startswith(prefix)}
        kinds.append(converter.gguf_ck_layer_kind_from_map(arch, suffixes))
    assert Counter(kinds) == {"attention": 6, "moe": 23, "mamba": 23}
    assert meta["tokenizer.ggml.add_bos_token"] is False
    assert meta["tokenizer.ggml.bos_token_id"] == 1
    for case in cases:
        assert render_selected_template(meta["tokenizer.chat_template"], case["messages"]) == case["prompt"]
    return meta


@pytest.fixture(scope="module")
def cascade():
    data = json.loads((ROOT / "tests/fixtures/v8/cascade3_chat.json").read_text())
    if directory := os.getenv("CK_CASCADE3_TOKENIZER_DIR"):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        from server.chat_render import render_selected_template

        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        # Chat templates bypass post-processing. Check the raw backend too
        # so that the original conflicting tokenizer.json cannot pass silently.
        backend = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        assert backend.encode("Hello").ids == backend.encode("Hello", add_special_tokens=False).ids
        for case in data["cases"]:
            messages = case["messages"]
            prompt = render_selected_template(tokenizer.chat_template, messages)
            assert prompt == case["prompt"]
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False,
                enable_thinking=False, add_generation_prompt=True,
            )
            assert ids == case["ids"]
        doc = json.loads((Path(directory) / "tokenizer.json").read_text())
        data["vocab"] = doc["model"]["vocab"]
        data["special"] = [item["id"] for item in doc["added_tokens"]]
        data["merges"] = [" ".join(pair) for pair in doc["model"]["merges"]]

    vocab = data["vocab"]
    size = max(vocab.values()) + 1
    tokens = [f"<unused_{i}>" for i in range(size)]
    types = [1] * size
    for token, index in vocab.items():
        tokens[index] = token
    for index in data["special"]:
        types[index] = 4
    metadata = {
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": data["merges"],
    }
    if path := os.getenv("CK_CASCADE3_GGUF"):
        metadata = read_cascade_directory(path, data["cases"])
        size = len(metadata["tokenizer.ggml.tokens"])
    offsets, strings, merges, _, types = converter.load_tokenizer_from_gguf(metadata, size)
    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT, check=True)
    return data["cases"], offsets, strings, merges, types


@pytest.mark.parametrize("auto_bos", [True, False], ids=["stale-gguf", "fixed-gguf"])
def test_cascade3_chat_ids(cascade, auto_bos, tmp_path, monkeypatch):
    cases, offsets, strings, merges, types = cascade
    circuit = json.loads((ROOT / "version/v8/circuits/nemotron_h.json").read_text())
    contract = build_ir_v8._resolve_tokenizer_contract(circuit, {}, {
        "tokenizer_contract": {"tokenizer_type": "bpe", "source": "gguf_metadata"},
    })
    special = converter._extract_special_tokens_from_meta({
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.add_bos_token": auto_bos,
    })
    assert special["add_bos_token"] is auto_bos
    generated = build_ir_v8._generate_tokenizer_c_code(
        "bpe", vocab_size=len(offsets), num_merges=len(merges) // 3,
        special_tokens=special, tokenizer_contract=contract, has_vocab_types=True,
    )
    # Compile the actual initialization and caller-owned prompt API used by
    # prefix checkpoints. Only the weight-free model container is synthetic.
    encoder = re.search(r"CK_EXPORT int ck_model_encode_prompt_ids\([^)]*\) \{.*?\n\}",
                        generated["api_functions"], re.S).group()
    bump = array("i", offsets + merges).tobytes() + bytes(types) + strings
    source = f"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tokenizer/true_bpe.h>
#define CK_EXPORT
#define W_VOCAB_OFFSETS 0
#define W_VOCAB_MERGES {4 * len(offsets)}
#define W_VOCAB_TYPES {4 * (len(offsets) + len(merges))}
#define W_VOCAB_STRINGS (W_VOCAB_TYPES + {len(types)})
static struct {{ CKTrueBPE *tokenizer; unsigned char *bump; }} model, *g_model = &model;
{encoder}
int main(int argc, char **argv) {{
    model.bump = malloc({len(bump)});
    if (!model.bump || fread(model.bump, 1, {len(bump)}, stdin) != {len(bump)}) return 1;
    {generated["init"]}
    for (int i = 1; i < argc; i++) {{
        int32_t ids[512];
        int n = ck_model_encode_prompt_ids(argv[i], -1, ids, 512);
        if (n <= 0) return 2;
        for (int j = 0; j < n; j++) printf("%d ", ids[j]);
        puts("");
    }}
    {generated["free"]}
    free(model.bump);
    return 0;
}}
"""
    exe = tmp_path / "encode"
    subprocess.run(["cc", "-Iinclude", "-x", "c", "-", "-Lbuild", "-lckernel_tokenizer",
                    f"-Wl,-rpath,{ROOT / 'build'}", "-o", exe],
                   cwd=ROOT, input=source, text=True, check=True)
    monkeypatch.delenv("CK_DISABLE_FULL_BPE_TOKENIZER", raising=False)
    lines = subprocess.check_output([exe, *(c["prompt"] for c in cases)], input=bump).splitlines()
    for case, line in zip(cases, lines, strict=True):
        assert case["ids"][0] == 10  # <|im_start|>, never <s> (1)
        assert list(map(int, line.split())) == case["ids"]
