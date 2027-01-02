"""Bind checked graph ports to the native WordPiece worker ABI."""
import json
from pathlib import Path
import re
import shutil

from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle
from version.v8.scripts.checked_execution_exports_v8 import load_exports
from version.v8.scripts.wordpiece_unicode_v8 import write_unicode_header


def resolve_embedding(package, sha, serving_contract):
    hashes = json.loads((package / "embedding.json").read_text())
    assets = ["arena.bin", "vocab.txt", "generated.so", "layout.json", "circuit.json", "profile.json"]
    if hashes != {name: sha(package / name) for name in assets}:
        raise ValueError("embedding package digest mismatch")
    circuit = json.loads((package / "circuit.json").read_text())
    identity = package / "build-identity.json"
    loaded = load_verified_checked_bundle(package / "generated.so", identity, sha(identity))
    exports = load_exports(package, loaded)
    profile = json.loads((package / "profile.json").read_text())
    if (profile["circuit_sha256"] != hashes["circuit.json"]
            or any(profile[k] != v for k, v in exports["properties"].items())):
        raise ValueError("inconsistent embedding build")
    worker = dict(circuit=circuit["name"], provider="wordpiece_embeddings",
                  files=dict(encoder_weights="arena.bin", lexicon="vocab.txt"),
                  assets=["arena.bin", "vocab.txt", "profile.json"],
                  reports=[], match={}, probe=["--probe"], package_circuit="circuit.json")
    service = serving_contract(worker, circuit)
    size = exports["arena_bytes"]
    batch, tokens = profile["batch"], profile["capacity"]
    width = circuit["contract"]["runtime_invariants"]["width"]
    entry = exports["entries"]["encode"]
    if (any(type(i) is not int for i in (batch, tokens, width, size))
            or not (1 <= batch <= 32 and 2 <= tokens <= 512 and 1 <= width <= 16384)
            or size != (package / "arena.bin").stat().st_size
            or not re.fullmatch(r"ck_[a-zA-Z0-9_]+", entry)
            or [p["c_type"] for p in exports["entry_parameters"]] != ["uint8_t *", "size_t"]):
        raise ValueError("invalid embedding worker entry")
    if exports["ports"]["vectors"]["buffer"] not in exports["entry_writes"][entry]:
        raise ValueError("missing embedding output")
    buffers = exports["ports"]
    offsets = {}
    occupied = []
    for key in ("word_ids", "type_ids", "mask", "vectors"):
        port = buffers[key]
        shape = {"mask": [batch, tokens], "vectors": [batch, width]}.get(key, [batch*tokens])
        count = batch * (width if key == "vectors" else tokens)
        offset = port["offset"]
        end = offset + 4*count
        if (type(offset) is not int or offset < 0 or offset % 4 or end > size
                or port["bytes"] != 4*count or port["shape"] != shape
                or port["dtype"] != ("fp32" if key == "vectors" else "i32")
                or any(offset < right and left < end for left, right in occupied)):
            raise ValueError(f"invalid embedding port {key}")
        offsets[key] = offset
        occupied.append((offset, end))
    service.update(batch=batch, capacity=tokens, dimensions=width, pooling=profile["pooling"])
    worker.update(serving=service, binding=dict(entry=entry, size=size, batch=batch,
                                               tokens=tokens, width=width, **offsets))
    worker["object_digest"] = json.loads(identity.read_text())["object_sha256"]
    return worker


def emit_binding(folder: Path, profile, package, sha):
    binding = profile["binding"]
    entry = binding["entry"]
    obj = folder / "encoder.o"
    shutil.copyfile(package / "generated.o", obj)
    if sha(obj) != profile["object_digest"]:
        raise ValueError("embedding object differs from checked build")
    write_unicode_header(folder / "wordpiece_unicode.h")
    (folder / "embedding_ports.h").write_text(
        f"extern int {entry}(uint8_t *, size_t);\n" +
        "static const EmbeddingPorts ports = {\n" +
        f"    .entry = {entry},\n" +
        "".join(f"    .{k} = {v},\n" for k, v in binding.items() if k != "entry") + "};\n")
    return "src/tokenizer/wordpiece.c version/v8/src/ck_worker_embeddings_v8.c " + str(
        obj.relative_to(Path(__file__).resolve().parents[3]))
