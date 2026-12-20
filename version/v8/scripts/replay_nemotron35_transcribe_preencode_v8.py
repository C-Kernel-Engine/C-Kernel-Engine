"""Replay one PEE pre-encoder projection from caller-supplied frame-major features."""

import argparse
import json
from pathlib import Path

import numpy as np

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_F16, GGML_TYPE_F32, GGUFError, GGUFReader, ggml_tensor_bytes,
    read_gguf_directory, validate_gguf_payload,
)


def read_projection(path, branch):
    if branch not in ("asr", "diar"):
        raise ValueError("expected asr or diar branch")
    keys = tuple(f"pee.{branch}.{key}" for key in ("feat_in", "subsampling_factor", "d_model"))
    name = f"{branch}.pre_encode.proj.weight"
    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise GGUFError("expected GGUF v3")
        tensor_count, key_count = reader.u64(), reader.u64()
        meta, tensors, start = read_gguf_directory(
            reader, key_count, tensor_count, {*keys, "general.architecture", "general.alignment"}
        )
        if meta.get("general.architecture") != "pee":
            raise GGUFError("expected the PEE encoder, not a decoder checkpoint")
        geometry = tuple(meta.get(key) for key in keys)
        if any(type(value) is not int or value < 1 for value in geometry):
            raise GGUFError(f"{branch}: invalid PEE projection geometry")
        features, factor, width = geometry
        if name not in tensors or tensors[name].dims != (features * factor, width):
            raise GGUFError(f"{name}: missing or incompatible projection")
        tensor = tensors[name]
        if tensor.ggml_type not in (GGML_TYPE_F16, GGML_TYPE_F32):
            raise GGUFError(f"{name}: expected F16 or F32 source storage")
        validate_gguf_payload(tensors, start, meta.get("general.alignment", 32), reader.file_size(),
                              require_known_sizes=True)
        reader.seek(start + tensor.offset)
        data = stream.read(ggml_tensor_bytes(tensor))
        if len(data) != ggml_tensor_bytes(tensor):
            raise GGUFError(f"{name}: truncated projection")
    storage = "F16" if tensor.ggml_type == GGML_TYPE_F16 else "F32"
    weights = np.frombuffer(data, dtype="<f2" if storage == "F16" else "<f4")
    # Widening is exact; this replay does not claim execution by a packed FP16 provider.
    return features, factor, weights.astype(np.float32).reshape(width, features * factor), storage


def run_projection(build_dir, features, factor, weights):
    if type(factor) is not int or factor < 1:
        raise ValueError("expected a positive stacking factor")
    if (features.ndim != 2 or min(features.shape) < 1 or features.dtype != np.float32
            or not np.isfinite(features).all()):
        raise ValueError("expected nonempty finite frame-major FP32 features")
    frames, channels = features.shape
    rows = (frames + factor - 1) // factor
    width, inner = weights.shape
    if inner != channels * factor:
        raise ValueError("feature and projection widths disagree")
    graph = Graph("pee_preencode", rows, inner, 1, width)
    graph.buffers["projection"] = {"shape": [rows, width]}
    node = linear("projection", "external:input", "projection", inner, width, rows, "preencode")
    node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                weight_refs={"weight": "preencode.weight"})
    del node["params"]["call_constants"]["linear_bias_elements"]
    graph.ops.append(node)
    build_dir.mkdir()
    run, arena, view, _ = compile_checked_weight_graph(
        build_dir, graph.finish().circuit, {"preencode.weight": weights},
        {"preencode.weight": ([width, inner], "F32")},
    )
    packed = view("input").reshape(rows * factor, channels)
    packed[:frames] = features
    packed[frames:] = 0
    status = run(arena, len(arena))
    if status:
        raise RuntimeError(f"generated pre-encoder projection failed: {status}")
    return view("projection").copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--branch", choices=("asr", "diar"), required=True)
    parser.add_argument("--features", type=Path, required=True,
                        help="FP32 .npy features at the selected branch's pre-encoder input")
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    channels, factor, weights, storage = read_projection(args.encoder, args.branch)
    features = np.load(args.features, allow_pickle=False)
    if not isinstance(features, np.ndarray) or features.ndim != 2 or features.shape[1] != channels:
        parser.error(f"expected a frame-major .npy array with {channels} channels")
    result = run_projection(args.build_dir, features, factor, weights)
    with args.output.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)
    print(json.dumps({"scope": "preencode_only", "branch": args.branch, "input_frames": features.shape[0],
                      "output_shape": list(result.shape), "source_weight_dtype": storage,
                      "execution_weight_dtype": "F32", "transcription": "not_tested"}))


if __name__ == "__main__":
    main()
