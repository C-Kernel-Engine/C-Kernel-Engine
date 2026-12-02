"""Build the released TabPFN v1 classifier for a fixed training/query row split."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, select_contiguous_sgemm
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

CHECKPOINT_SHA256 = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"


def circuit(train, queries, *, sgemm=False, fast_fp32=False, packed_fp32=False):
    if train < 2 or queries < 1 or train + queries > 1000:
        raise ValueError("require at least two training rows, one query and at most 1000 total rows")
    rows = train + queries
    width, inner, heads = 512, 1024, 4
    g = Graph("tabpfn_v1", rows, width, heads, inner)
    g.buffers["input"]["shape"] = [rows, 100]
    g.buffers["labels"] = {"shape": [rows, 2]}
    g.project("features", "external:input", 100, width, "encoder")
    # Input columns are (class index, is_training_row). Query embeddings stay zero.
    g.project("label_embedding", "external:labels", 2, width, "masked_label")
    g.add("encoded", "features", "label_embedding", width)
    source = "encoded"

    def gelu(name, x):
        count = rows * inner
        g.op(name, "gelu", "gelu_rows_erf_checked_f32", {"input": x}, inner, {
            "gelu_input_elements": count, "gelu_input_stride": inner,
            "gelu_output_elements": count, "gelu_output_stride": inner,
            "gelu_scratch_elements": count, "gelu_rows": rows, "gelu_channels": inner,
        }, M=rows, C=inner, Q=count)

    for i in range(12):
        layer = f"transformer_encoder.layers.{i}."
        prefix = f"layer{i}_"
        for port in ("q", "k", "v"):
            g.project(prefix + port, source, width, width, layer + port,
                      rows=rows if port == "q" else train)
        count = rows * width
        scratch = train + count
        g.op(prefix + "attention", "attention_cross_token_major_checked",
             "attention_cross_token_major_checked_f32",
             dict(query=prefix+"q", key=prefix+"k", value=prefix+"v"), width, {
                 "query_elements": count, "key_elements": train*width,
                 "value_elements": train*width, "output_elements": count,
                 "scratch_elements": scratch, "query_tokens": rows,
                 "memory_tokens": train, "heads": heads, "head_dim": width//heads,
             }, Q=rows, S=train, H=heads, D=width//heads, X=scratch)
        g.project(prefix+"project", prefix+"attention", width, width, layer+"self_attn.out_proj")
        g.add(prefix+"res1", source, prefix+"project", width)
        g.norm(prefix+"norm1", prefix+"res1", width, layer+"norm1")
        g.project(prefix+"ff1", prefix+"norm1", width, inner, layer+"linear1")
        gelu(prefix+"gelu", prefix+"ff1")
        g.project(prefix+"ff2", prefix+"gelu", inner, width, layer+"linear2")
        g.add(prefix+"res2", prefix+"norm1", prefix+"ff2", width)
        source = prefix+"norm2"
        g.norm(source, prefix+"res2", width, layer+"norm2")
    g.project("decoded", source, width, inner, "decoder.0")
    gelu("decoder_gelu", "decoded")
    g.project("logits", "decoder_gelu", inner, 10, "decoder.2")
    if fast_fp32 or packed_fp32:
        for op in g.ops:
            if op["kernel"] == "attention_cross_token_major_checked_f32":
                op["kernel"] = "attention_cross_sgemm_checked_f32"
                params = op["params"]
                params["X"] = params["Q"] * (params["S"] + params["H"] * params["D"])
                params["call_constants"]["scratch_elements"] = params["X"]
            elif op["kernel"] == "gelu_rows_erf_checked_f32":
                op["kernel"] = "gelu_rows_vector_erf_checked_f32"
    if sgemm or fast_fp32 or packed_fp32:
        for op in g.ops:
            if op["kernel"] == "linear_rows_checked_f32":
                select_contiguous_sgemm(op)
                n, k = op["params"]["N"], op["params"]["K"]
                if packed_fp32 and n % 32 == 0 and k >= 32:
                    op["kernel"] = "linear_rows_panel32_checked_f32"
                    name = op["weight_refs"]["weight"]
                    packed = name + ".panel32"
                    del g.weights[name]
                    op["weight_refs"]["weight"] = g.weight(packed, n // 32, 2, k, 16)
    if packed_fp32:
        row_providers = {
            "layernorm_rows_checked_param_epsilon_f32": "layernorm_rows_pool_checked_param_epsilon_f32",
            "attention_cross_sgemm_checked_f32": "attention_cross_sgemm_pool_checked_f32",
            "gelu_rows_vector_erf_checked_f32": "gelu_rows_vector_erf_pool_checked_f32",
        }
        for op in g.ops:
            op["kernel"] = row_providers.get(op["kernel"], op["kernel"])
    return g.finish()


def import_weights(path):
    import torch
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("expected the pinned PriorLabs v1 epoch-42 checkpoint")
    state, _, _ = torch.load(path, map_location="cpu", weights_only=True)
    weights = {k.removeprefix("module."): v.numpy() for k, v in state.items()}
    weights.pop("criterion.weight")  # training loss only
    weights["masked_label.weight"] = np.column_stack((
        weights.pop("y_encoder.weight"), weights.pop("y_encoder.bias")))
    weights["masked_label.bias"] = np.zeros(512, dtype=np.float32)
    for i in range(12):
        prefix = f"transformer_encoder.layers.{i}."
        for part in ("weight", "bias"):
            packed = weights.pop(prefix+"self_attn.in_proj_"+part)
            for port, block in zip("qkv", np.split(packed, 3)):
                weights[prefix+port+"."+part] = block
    return weights


def build(folder, path, train, queries, *, sgemm=False, fast_fp32=False, packed_fp32=False, target_isa="portable"):
    graph = circuit(train, queries, sgemm=sgemm, fast_fp32=fast_fp32, packed_fp32=packed_fp32)
    weights = import_weights(path)
    for name in graph.weights:
        if name.endswith(".panel32"):
            source = weights.pop(name.removesuffix(".panel32"))
            n, k = source.shape
            weights[name] = source.reshape(n // 32, 2, 16, k).transpose(0, 1, 3, 2).copy()
    folder.mkdir(parents=True, exist_ok=False)
    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph.circuit, weights, graph.weights, target_isa=target_isa,
        preserve_activations=("input", "labels", "logits") if packed_fp32 else None)
    layout = json.loads((folder / "layout.json").read_text())
    offsets = {b["name"]: b["abs_offset"] for b in layout["memory"]["activations"]["buffers"]}
    (folder / "weights.arena").write_bytes(memoryview(arena))
    import subprocess
    flags = [f"-D{name}={value}" for name, value in {
        "TRAIN": train, "QUERIES": queries, "ARENA_BYTES": len(arena),
        "INPUT_OFFSET": offsets["input"], "LABEL_OFFSET": offsets["labels"],
        "OUTPUT_OFFSET": offsets["logits"]}.items()]
    subprocess.run(["cc", "-O2", *flags, str(Path(__file__).with_name("tabpfn_classify.c")),
                    "-L", str(folder), "-Wl,-rpath,$ORIGIN", "-l:generated.so",
                    "-lm", "-o", str(folder/"classify")], check=True)
    return run, arena, view


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train", type=int, required=True)
    p.add_argument("--queries", type=int, required=True)
    p.add_argument("--sgemm", action="store_true", help="select LP64 CBLAS; set CK_BLAS_LIBRARY at inference")
    p.add_argument("--fast-fp32", action="store_true", help="use LP64 SGEMM projections/attention and vector erf")
    p.add_argument("--packed-fp32", action="store_true", help="pack dense projection weights once at build time")
    p.add_argument("--target-isa", choices=("portable", "avx2_fma", "avx512_vnni"), default="portable")
    args = p.parse_args()
    build(args.output, args.checkpoint, args.train, args.queries, sgemm=args.sgemm, fast_fp32=args.fast_fp32,
          packed_fp32=args.packed_fp32, target_isa=args.target_isa)
