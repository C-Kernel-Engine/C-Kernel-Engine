"""Compile a pinned tokenizer and optional fixed-question text adapter into CKE."""
import hashlib
import json
from pathlib import Path
import subprocess

from version.v8.scripts.true_bpe_v8 import NEMOTRON_TOKENIZER_SHA256

ROOT = Path(__file__).resolve().parents[3]


def literal(value):
    # Octal escaping also prevents trigraphs and C source injection.
    return '"' + ''.join(f'\\{b:03o}' for b in value) + '"'


def text_assets(model, prefix, suffixes, manifest):
    """CKTEXT01 uses little-endian uint32 fields and NUL-terminated UTF-8 strings."""
    data = bytearray(b"CKTEXT01")

    def string(value):
        if "\0" in value:
            raise ValueError("embedded NUL in text assets")
        data.extend(value.encode() + b"\0")

    def number(value):
        data.extend(value.to_bytes(4, "little"))

    vocab = model["model"]["vocab"]
    string(manifest["identity"])
    number(manifest["rows"])
    number(manifest["questions"])
    number(len(vocab))
    for i, (name, token) in enumerate(sorted(vocab.items(), key=lambda x: x[1])):
        if i != token:
            raise ValueError("non-contiguous token IDs")
        string(name)
    merges = model["model"]["merges"]
    number(len(merges))
    for a, b in merges:
        for s in (a, b, a+b):
            number(vocab[s])
    number(len(model["added_tokens"]))
    for t in model["added_tokens"]:
        number(t["id"])
        number(int(t["special"]))
    string(prefix)
    for row in suffixes:
        number(len(row))
        for token in row:
            number(int(token))
    return data


def compile_text(tokenizer, output, *, plan=None, static=False):
    data = tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != NEMOTRON_TOKENIZER_SHA256:
        raise ValueError("unverified tokenizer")
    model = json.loads(data)
    prefix, suffixes, manifest = plan or ("", [], dict(
        identity="", rows=0, questions=0, vocab=len(model["model"]["vocab"])))
    payload = text_assets(model, prefix, suffixes, manifest)
    output.mkdir(parents=True, exist_ok=True)
    if plan:
        (output/"text.bin").write_bytes(payload)
        manifest["text_sha256"] = hashlib.sha256(payload).hexdigest()
    with (output/"text_data.h").open("w") as f:
        print("static const unsigned char text_data[] =", file=f)
        for pos in range(0, len(payload), 512):
            print(literal(payload[pos:pos+512]), file=f)
        print(";", file=f)
        print("static const char identity[] = " + literal(manifest["identity"].encode()) + ";", file=f)
        for key in ("rows", "questions", "vocab"):
            print(f"#define PLAN_{key} {int(manifest[key])}ULL", file=f)
        if plan:
            print("#define DECISION 1", file=f)
            for key in ("library_sha256", "arena_sha256"):
                print(f"static const char {key}[] = " + literal(manifest[key].encode()) + ";", file=f)
            print(f'#define PLAN_arena_bytes {int(manifest["arena_bytes"])}ULL', file=f)
            print(f'#define PLAN_labels {len(manifest["labels"])}', file=f)
            for key in ("token_rows", "positions", "full_ranges", "answer_rows", "scores"):
                print(f'#define AT_{key} {int(manifest["offsets"][key])}ULL', file=f)
    src = ROOT / "version/v8/src"
    cc = ["cc", "-O2", "-I", str(ROOT/"include"), "-I", str(output.resolve())]
    loader = []
    if plan:
        # Reuse the native host's verified-fd loader and discard unused CLI sections.
        loader = ["-DCK_CLI_V8_NO_MAIN", "-DCK_NATIVE_DECISION", "-ffunction-sections",
               "-fdata-sections", "-Wl,--gc-sections", src/"ck_cli_v8.c"]
    files = [ROOT/"src/tokenizer"/f"{s}.c" for s in ("true_bpe", "hash_table", "murmurhash3", "memory_pool")]
    sources = [src/"ck_text_main_v8.c", src/"ck_text_input_v8.c", *files]
    subprocess.run(cc + loader + sources + ["-ldl", "-lm", "-o", output/"ck-text"], check=True)
    if static:
        extra = []
        if plan:
            record = json.loads((output/'build-identity.json').read_text())
            obj = output/'generated.o'
            if (record.get("embedded_runtime_build_identity") != "VERIFIED" or
                    record.get("build_identity_sha256") != manifest["identity"] or
                    record.get("object_sha256") != hashlib.sha256(obj.read_bytes()).hexdigest()):
                raise ValueError("unverified model object")
            extra = [obj]
        from version.v8.scripts.certify_independent_deployment_v8 import STATIC_LINK_FLAGS, check_static
        binary = output/'ck-text-static'
        subprocess.run(cc + [*STATIC_LINK_FLAGS, '-DCK_STATIC_MODEL',
                             *sources, *extra, '-pthread', '-lm',
                             '-o', binary], check=True)
        check_static(binary)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    compile_text(args.tokenizer, args.output, static=args.static)
