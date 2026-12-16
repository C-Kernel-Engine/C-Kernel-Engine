"""Replay two pinned GLM draft input stages. Network access requires --fetch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from scripts import audit_mtp_sources as sources
from version.v8.scripts.checked_circuit_authoring_v8 import nextn_f32_ingress
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


# Full projection and norm weights, first four rows only for the embedding table.
DIGESTS = {
    "zai-org/GLM-4.7-Flash": {
        "eh_proj": "8aa0d53717e4b439d10960e2b7de2747c4c6c837aee0c2068c4e06e4d90a697e",
        "embed_tokens": "15e9f978f1990c27066c605b53f0095e6104e217b8898363374c6d944d66a3d4",
        "enorm": "0451f6d6c9193608d73e50f30672dccc7e26251fb5021d4573df00949e4a9d3a",
        "hnorm": "eeb5848006c285b0805308aa67c4a2126cfe3771c47ba66bc73abae62d4034f5"
    },
    "zai-org/GLM-4.5-Air": {
        "eh_proj": "7bb6bc2f661b142ebc3782b00724f533d43d1006195934c2300dfb4ab9c8a662",
        "embed_tokens": "85b7746363e8604fd4178ab7fe59dd0707a431b620f913a182adc0469da4e485",
        "enorm": "7d962fa8150bec3b3c308646f3d2ec1b548449528c8690b96f721bf29edcb2a8",
        "hnorm": "00c8800c70426c22208305b527d94492e05d4947f048b7d7b6070afea3298d68"
    }
}


def load(row, cache, fetch):
    sources.audit(row, cache, fetch)
    repo, rev, w = row["repo"], row["revision"], row["width"]
    folder = cache / repo / rev
    mapping = sources.read(cache, row, "model.safetensors.index.json", False)["weight_map"]
    result = {}
    for role, digest in DIGESTS[repo].items():
        key = row["prefix"] + role + ".weight"
        shard = mapping[key]
        entry = sources.read(cache, row, shard, False)[key]
        shape = {"embed_tokens": [4, w], "eh_proj": [w, 2*w]}.get(role, [w])
        if entry["dtype"] != "BF16" or (role != "embed_tokens" and entry["shape"] != shape):
            raise ValueError(f"unexpected storage for {key}")
        offset, end = entry["data_offsets"]
        size = int(np.prod(shape)) * 2
        if end - offset < size or (role == "embed_tokens" and entry["shape"][-1] != w):
            raise ValueError(f"invalid span for {key}")
        path = folder / (digest + ".bf16")
        if fetch:
            begin = (folder / (shard + ".head")).stat().st_size + offset
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}?download=true&start={offset}"
            data = subprocess.check_output([
                "curl", "-fsSL", "--retry", "2", "--max-time", "150", "--range",
                f"{begin}-{begin+size-1}", "--max-filesize", str(size), url])
        else:
            data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"payload mismatch for {key}")
        if fetch:
            path.write_bytes(data)
        result[key] = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).float().reshape(shape)
    return result


def replay(row, tensors):
    prefix, w = row["prefix"], row["width"]
    eps = row["settings"]["rms_norm_eps"]
    g = nextn_f32_ingress(4, w, eps, prefix)
    embedding = tensors[prefix + "embed_tokens.weight"].clone()
    embedding[0].zero_()  # position zero mask supplied at the boundary
    hidden = torch.randn(4, w, generator=torch.Generator().manual_seed(1604))
    e = F.rms_norm(embedding, (w,), tensors[prefix + "enorm.weight"], eps)
    h = F.rms_norm(hidden, (w,), tensors[prefix + "hnorm.weight"], eps)
    joined = torch.cat([e, h], dim=-1)
    output = F.linear(joined, tensors[prefix + "eh_proj.weight"])
    weights = {k: tensors[k].numpy() for k in g.weights}
    with TemporaryDirectory() as tmp:
        fn, arena, view, lib = compile_checked_weight_graph(Path(tmp), g.circuit, weights, g.weights)
        view("embedding")[:] = embedding.numpy()
        view("hidden")[:] = hidden.numpy()
        if fn(arena, len(arena)) != 0:
            raise RuntimeError("generated projection failed")
        errors = {}
        for key, ref in (("enorm", e), ("hnorm", h), ("joined", joined), ("projected", output)):
            actual = view(key)
            if not np.isfinite(actual).all():
                raise ValueError(f"nonfinite {key}")
            np.testing.assert_allclose(actual, ref.numpy(), rtol=1e-5, atol=1e-5, err_msg=key)
            errors[key] = float(np.max(np.abs(actual - ref.numpy())))
        print(json.dumps(dict(repo=row["repo"], revision=row["revision"], max_abs=errors)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/mtp-sources"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rows = {r["repo"]: r for r in json.loads(sources.SOURCES.read_text())}
    for repo in DIGESTS:
        replay(rows[repo], load(rows[repo], args.cache, args.fetch))
