"""Run the generated NextN input projection against PyTorch and gguf-py.

Use a Qwen3.5-4B MTP GGUF, a fresh output directory and llama.cpp f3e182816
built with shared libraries. The capture program is a test-only CPU oracle.

    L=/path/to/llama.cpp
    g++ -std=c++17 -I"$L/include" -I"$L/ggml/include" -I"$L/src" tests/capture_qwen35_nextn.cpp -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -o build/capture
    ids=$(build/capture "$GGUF" 'What is the capital of France?' build/target.f32)
    python -m tests.replay_qwen35_nextn --gguf "$GGUF" --ids $ids --hidden build/target.f32 --output build/ingress

The reference supplies token embeddings and target hidden rows. Generated C
runs the two norms, feature concatenation and Q8_0 projection. Draft attention,
the FFN and acceptance are outside this test.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.qwen35_nextn_v8 import load_ingress


def replay(path, folder, ids, hidden_path):
    import torch
    import gguf

    with path.open("rb") as source:
        graph, payloads, mapping, eps = load_ingress(source, len(ids))
    weights = {
        key: np.frombuffer(payloads[key], dtype="<f4" if storage == "F32" else np.uint8)
        for key, (_, storage) in graph.weights.items()
    }
    width = graph.weights["nextn.enorm"][0][0]
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    table = tensors[mapping["shared"]["embedding"]]
    if not ids or min(ids) < 0 or max(ids) >= table.data.shape[0]:
        raise ValueError("invalid token IDs")
    embedding = gguf.dequantize(table.data[ids], table.tensor_type)
    if hidden_path:
        hidden = np.fromfile(hidden_path, dtype="<f4").reshape(len(ids), width)
    else:
        hidden = np.random.default_rng(1620).standard_normal(embedding.shape, dtype=np.float32)
    if hidden.shape != (len(ids), width) or hidden.dtype != np.float32 or not np.isfinite(hidden).all():
        raise ValueError("hidden rows must be finite FP32 [tokens, width]")
    folder.mkdir(parents=True, exist_ok=False)
    fn, arena, view, lib = compile_checked_weight_graph(folder, graph.circuit, weights, graph.weights)
    view("embedding")[:] = embedding
    view("hidden")[:] = hidden
    code = fn(arena, len(arena))
    if code:
        raise RuntimeError(f"generated ingress returned {code}")

    def reference(role):
        t = tensors[f"blk.{mapping['decoder_layers']}.nextn.{role}.weight"]
        return torch.from_numpy(gguf.dequantize(t.data, t.tensor_type).copy())

    def norm(value, role):
        return torch.nn.functional.rms_norm(torch.from_numpy(value), (width,), reference(role), eps)

    e = norm(embedding, "enorm")
    h = norm(hidden, "hnorm")
    joined = torch.cat((e, h), dim=1)
    projected = torch.nn.functional.linear(joined, reference("eh_proj"))
    report = dict(
        artifact=path.name,
        token_ids=ids,
        width=width,
        projection="Q8_0",
        hidden=str(hidden_path or "synthetic"),
        blockers=mapping["target_conversion_blockers"],
        max_abs={},
    )
    for key, expected in (("enorm", e), ("hnorm", h), ("joined", joined), ("projected", projected)):
        actual = torch.from_numpy(view(key))
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise ValueError(f"nonfinite {key}")
        report["max_abs"][key] = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=2e-4 if key == "projected" else 1e-5, rtol=1e-5)
    (folder / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", default=[45, 1234, 98765])
    parser.add_argument(
        "--hidden",
        type=Path,
        help="Raw little-endian FP32 post-norm target states aligned to the next token IDs",
    )
    args = parser.parse_args()
    replay(args.gguf, args.output, args.ids, args.hidden)
