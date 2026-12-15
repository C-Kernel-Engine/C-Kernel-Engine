"""Check pinned MTP tensor names, shapes and storage types without downloading weights.

Use --fetch to populate a local metadata cache. Cache files are untrusted inputs.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

SOURCES = Path(__file__).resolve().parents[1] / "version/v8/regression/mtp_sources.json"
LIMIT = 2 << 20
WIDTHS = {"BF16": 2, "I64": 8, "F32": 4, "F8_E4M3": 1}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key}")
        obj[key] = value
    return obj


def read(cache, row, filename, fetch):
    if not re.fullmatch(r"[\w.-]+\.(?:safetensors|json)", filename):
        raise ValueError(f"invalid shard {filename}")
    header = filename.endswith(".safetensors")
    folder = cache / row["repo"] / row["revision"]
    path = folder / (filename + ".head" if header else filename)
    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{filename}"
        with tempfile.NamedTemporaryFile(dir=folder) as tmp:
            cmd = [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "60",
                "--max-filesize",
                str(LIMIT if header else 32 << 20),
            ]
            if header:
                cmd += ["--range", f"0-{LIMIT-1}"]
            subprocess.run([*cmd, url, "-o", tmp.name], check=True)
            tmp.seek(0)
            raw = tmp.read()
    else:
        raw = path.read_bytes()
    if header:
        end = 8 + int.from_bytes(raw[:8], "little")
        if end > min(LIMIT, len(raw)):
            raise ValueError(f"truncated header {filename}")
        raw = raw[:end]
    data = json.loads(raw[8:] if header else raw, object_pairs_hook=unique)
    if fetch:
        path.write_bytes(raw)
    return data


def validate(row, config, entries):
    for path, expected in row.get("settings", {}).items():
        actual = config
        for field in path.split("."):
            actual = actual[field]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"incompatible MTP setting {path}")
    text = config.get("text_config", config)
    if (
        text["num_hidden_layers"] != row["layers"]
        or config.get("backbone_hidden_size", text["hidden_size"]) != row["width"]
    ):
        raise ValueError("wrong target width or layer count")
    if not row["prefix"]:
        if (
            config["architectures"] != ["Gemma4AssistantForCausalLM"]
            or entries["pre_projection.weight"]["shape"] != [text["hidden_size"], 2 * row["width"]]
            or entries["post_projection.weight"]["shape"] != [row["width"], text["hidden_size"]]
        ):
            raise ValueError("incompatible assistant projections")
    signature = []
    for key, item in sorted(entries.items()):
        dtype, shape = item["dtype"], item["shape"]
        size = WIDTHS[dtype]
        for dim in shape:
            if type(dim) is not int or dim <= 0:
                raise ValueError(f"invalid dimension {key}")
            size *= dim
        start, end = item["data_offsets"]
        if type(start) is not int or type(end) is not int or start < 0 or end - start != size:
            raise ValueError(f"invalid byte range {key}")
        signature.append((key, dtype, shape))
    digest = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
    if len(entries) != row["tensors"] or digest != row["signature"]:
        raise ValueError(f"unexpected draft tensor names, shapes or types ({len(entries)} entries, {digest})")
    return Counter(v["dtype"] for v in entries.values())


def audit(row, cache, fetch):
    def load(name):
        return read(cache, row, name, fetch)

    config = load("config.json")
    prefix = row["prefix"]
    entries = {}
    if prefix:
        mapping = load("model.safetensors.index.json")["weight_map"]
        selected = {k: v for k, v in mapping.items() if k.startswith(prefix)}
        for shard in sorted(set(selected.values())):
            data = load(shard)
            for k in data:
                if k.startswith(prefix) and selected.get(k) != shard:
                    raise ValueError(f"unindexed or misplaced tensor {k}")
            entries.update({k: data[k] for k, v in selected.items() if v == shard})
    else:
        entries = load("model.safetensors")
        entries.pop("__metadata__", None)
    return validate(row, config, entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/mtp-sources"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--repo", action="append", choices=[r["repo"] for r in json.loads(SOURCES.read_text())])
    args = parser.parse_args()
    failed = False
    for row in json.loads(SOURCES.read_text()):
        if args.repo and row["repo"] not in args.repo:
            continue
        result = {"repo": row["repo"], "revision": row["revision"], "scope": "draft_metadata_only"}
        if "purpose" in row:
            result["purpose"] = row["purpose"]
        try:
            result["dtypes"] = audit(row, args.cache, args.fetch)
            result["status"] = "pass"
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            result.update(status="fail", error=str(exc))
            failed = True
        print(json.dumps(result), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
