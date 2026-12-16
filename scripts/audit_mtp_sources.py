"""Check pinned MTP tensor names, shapes and storage types without downloading weights.

Use --fetch to populate a local metadata cache. Cache files are untrusted inputs.
Use --checkpoint with one --repo to check local weights and optionally export a companion.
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
WIDTHS = {"BF16": 2, "I64": 8, "F32": 4, "F8_E4M3": 1, "U8": 1}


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


def validate_config(row, config):
    if "model_type" in row and config.get("model_type") != row["model_type"]:
        raise ValueError("wrong model type for draft contract")
    text = config[row["text_key"]] if "text_key" in row else config.get("text_config", config)
    layers = text.get("num_hidden_layers")
    if row.get("layer_schedule"):
        schedule = text[row["layer_schedule"]]
        if not isinstance(schedule, list) or not schedule or any(type(x) is not str for x in schedule):
            raise ValueError("invalid backbone schedule")
        if layers is not None and (type(layers) is not int or layers != len(schedule)):
            raise ValueError("conflicting backbone length")
        layers = len(schedule)
    if (
        type(layers) is not int
        or type(text["hidden_size"]) is not int
        or type(config.get("backbone_hidden_size", 0)) is not int
        or layers != row["layers"]
        or config.get("backbone_hidden_size", text["hidden_size"]) != row["width"]
    ):
        raise ValueError("wrong target width or layer count")
    return text


def validate(row, config, entries):
    text = validate_config(row, config)
    for path, expected in row.get("settings", {}).items():
        actual = config
        for field in path.split("."):
            actual = actual[field]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"incompatible MTP setting {path}")
    if "draft_class" in row:
        if config.get("architectures") != [row["draft_class"]]:
            raise ValueError("incompatible standalone draft architecture")
    elif not row["prefix"]:
        if (
            config["architectures"] != [row.get("assistant_class", "Gemma4AssistantForCausalLM")]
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
    if prefix and not row.get("single_file"):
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
        entries = {k: v for k, v in entries.items() if k != "__metadata__" and k.startswith(prefix)}
    return validate(row, config, entries)


def local_drafts(row, folder):
    """Index local byte ranges without loading the decoder or trusting its layer flags."""
    index = folder / "model.safetensors.index.json"
    prefix = row["prefix"]

    def canonical(name):
        if prefix == "mtp." and name.startswith("model.mtp."):
            return name.removeprefix("model.")
        return name

    indexed = {}
    if index.exists():
        mapping = json.loads(index.read_bytes(), object_pairs_hook=unique)["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("invalid weight map")
        for name, shard in mapping.items():
            names = indexed.setdefault(shard, set())
            if canonical(name).startswith(prefix):
                names.add(name)
    else:
        indexed["model.safetensors"] = None

    entries, spans = {}, {}
    for shard, expected in sorted(indexed.items()):
        if not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"invalid shard {shard}")
        path = folder / shard
        with path.open("rb") as src:
            size = int.from_bytes(src.read(8), "little")
            if not 0 < size <= 32 << 20:
                raise ValueError(f"invalid header length in {shard}")
            header = json.loads(src.read(size), object_pairs_hook=unique)
            header.pop("__metadata__", None)
            if expected is not None:
                actual = {name for name in header if canonical(name).startswith(prefix)}
                if actual != expected:
                    raise ValueError(f"draft index disagrees with {shard}: {min(actual ^ expected)}")
            cursor = 0
            for name, item in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
                start, end = item["data_offsets"]
                if type(start) is not int or type(end) is not int or start != cursor or end < start:
                    raise ValueError(f"invalid or overlapping range for {name}")
                cursor = end
                key = canonical(name)
                if not key.startswith(prefix):
                    continue
                if key in entries:
                    raise ValueError(f"duplicate draft tensor {key}")
                entries[key] = item
                spans[key] = (path, 8 + size + start, end - start)
            if src.seek(0, 2) != 8 + size + cursor:
                raise ValueError(f"wrong payload length in {shard}")
    return entries, spans


def preserve(row, entries, spans, output):
    """Write canonical tensor names and original storage bytes without replacing any file."""
    offset = 0
    header = {
        "__metadata__": {
            "contract_repo": row["repo"],
            "contract_revision": row["revision"],
            "contract_signature": row["signature"],
        }
    }
    for key in sorted(entries):
        length = spans[key][2]
        header[key] = dict(entries[key], data_offsets=[offset, offset + length])
        offset += length
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=output.parent) as dst:
        preamble = len(raw).to_bytes(8, "little") + raw
        dst.write(preamble)
        digest.update(preamble)
        for key in sorted(entries):
            path, start, remaining = spans[key]
            with path.open("rb") as src:
                src.seek(start)
                while remaining:
                    chunk = src.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ValueError(f"truncated tensor {key}")
                    dst.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
        dst.flush()
        output.hardlink_to(dst.name)
    return digest.hexdigest()


def inspect_local(row, folder, output=None):
    result = dict(repo=row["repo"], contract_revision=row["revision"], scope="local_draft_weights",
                  execution="unverified", preserved=False)
    try:
        config = json.loads((folder / "config.json").read_bytes(), object_pairs_hook=unique)
        entries, spans = local_drafts(row, folder)
        result["detected_tensors"] = len(entries)
        if not entries:
            validate_config(row, config)
            return dict(result, status="missing")
        result["dtypes"] = validate(row, config, entries)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError) as exc:
        return dict(result, status="incompatible", error=str(exc))
    if output:
        try:
            result["sha256"] = preserve(row, entries, spans, output)
        except (ValueError, OSError) as exc:
            return dict(result, status="export_failed", error=str(exc))
        result.update(preserved=True, output=str(output))
    return dict(result, status="detected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true",
                        help="List draft contracts or inspect a local checkpoint without fetching or exporting")
    parser.add_argument("--cache", type=Path, default=Path("build/mtp-sources"))
    parser.add_argument("--fetch", action="store_true")
    rows = json.loads(SOURCES.read_text(), object_pairs_hook=unique)
    parser.add_argument("--repo", action="append", choices=[r["repo"] for r in rows])
    parser.add_argument("--checkpoint", type=Path, help="Inspect one local Safetensors directory against --repo")
    parser.add_argument("--companion-out", type=Path, help="Preserve validated draft tensors in a new Safetensors file")
    args = parser.parse_args()
    if args.discover:
        if args.fetch or args.companion_out:
            parser.error("MTP discovery is read-only")
        if not args.checkpoint:
            for row in rows:
                if not args.repo or row["repo"] in args.repo:
                    print(json.dumps(dict(scope="draft_contract", repo=row["repo"],
                                          contract_revision=row["revision"], model_type=row["model_type"],
                                          expected_tensors=row["tensors"], prefix=row["prefix"],
                                          status="uninspected", execution="unverified")))
            return 0
    if args.companion_out and not args.checkpoint:
        parser.error("--companion-out requires --checkpoint")
    if args.checkpoint:
        if args.fetch or len(args.repo or []) != 1:
            parser.error("--checkpoint requires one --repo and no --fetch")
        row = next(r for r in rows if r["repo"] == args.repo[0])
        result = inspect_local(row, args.checkpoint, args.companion_out)
        print(json.dumps(result))
        if result["status"] == "missing":
            return int(args.companion_out is not None)
        return int(result["status"] != "detected")
    failed = False
    for row in rows:
        if args.repo and row["repo"] not in args.repo:
            continue
        result = {"repo": row["repo"], "revision": row["revision"], "scope": "draft_metadata_only"}
        if "purpose" in row:
            result["purpose"] = row["purpose"]
        try:
            result["dtypes"] = audit(row, args.cache, args.fetch)
            result["status"] = "pass"
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError) as exc:
            result.update(status="fail", error=str(exc))
            failed = True
        print(json.dumps(result), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
