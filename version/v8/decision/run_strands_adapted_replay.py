"""Replay encoded Strands questions through the generated backbone and pointer head."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from version.v8.decision.build_strands_pointer_head import build_circuit
from version.v8.decision.prepare_strands_bf16_backbone import digest
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.deltanet_prefill_profiles_v8 import compile_prefill_manifest, fp32_qk_prefill_manifest


WIDTH, POINTER = 2048, 768
HEAD_SHA256 = "ace56742545b505e6fae34ada85c8edbeedb23ba8974d8680aebe0380d6083a1"
IP = C.POINTER(C.c_int32)


def build_backbone(weights, output, context):
    manifest = json.loads((weights / "weights_manifest.json").read_text())
    config = manifest["config"]
    if tuple(config.get(key) for key in ("embed_dim", "num_layers", "recurrent_qkv_weight_dtype")) != (WIDTH, 24, "bf16"):
        raise ValueError("expected the released Strands BF16 text geometry")
    prepared = fp32_qk_prefill_manifest(
        manifest, graph_name="qwen35_causal_triangular",
        recurrent_contract="gated_deltanet_grouped_chunk64_fp32_qk_bf16_beta_triangular",
    )
    return compile_prefill_manifest(prepared, output, context)


def unpack_requests(tokens, mask, option_indices, counts, *, context):
    if (tokens.ndim != 2 or tokens.dtype.kind not in "iu" or tokens.shape != mask.shape
            or option_indices.ndim != 2 or option_indices.shape[0] != tokens.shape[0]
            or counts.shape != (tokens.shape[0],) or not 1 <= len(counts) <= 24
            or option_indices.dtype.kind not in "iu" or counts.dtype.kind not in "iu"):
        raise ValueError("invalid encoded question shapes")
    for ids, visible, options, count in zip(tokens, mask, option_indices, counts, strict=True):
        used = int(np.count_nonzero(visible))
        if (not 1 <= used <= context or not np.all(visible[:used] == 1) or np.any(visible[used:])
                or not 1 <= count <= min(24, len(options))
                or np.any(options[:count] < 0) or np.any(options[:count] >= used)
                or np.any(ids[:used] < 0) or np.any(ids[:used] >= 248320)):
            raise ValueError("invalid token capacity, padding or option positions")
        yield np.ascontiguousarray(ids[:used], dtype=np.int32), options[:count].astype(np.intp)


class Session:
    """One loaded backbone with one reusable checked pointer geometry."""

    def __init__(self, bundle, weights, head, folder):
        from safetensors.numpy import load_file
        from server.serving_bundle import verify_runtime_dependencies

        if digest(head) != HEAD_SHA256:
            raise ValueError("unexpected Strands pointer weights")
        manifest = json.loads((bundle / "weights_manifest.json").read_text())
        if manifest.get("template", {}).get("name") != "qwen35_causal_triangular":
            raise ValueError("expected the checked causal Strands prefill bundle")
        library = bundle / "libmodel.so"
        verify_runtime_dependencies({"runtime_dependencies": [
            "mkl_sgemm", "mkl_strsm", "mkl_vsexp", "sleef_expf16_u10", "sleef_log1pf16_u10",
        ]}, native_library=library)
        lib = C.CDLL(str(library))
        for name, args, result in (
            ("init_with_manifest", [C.c_char_p, C.c_char_p], C.c_int),
            ("embed_tokens", [IP, C.c_int], C.c_int), ("get_context_window", [], C.c_int),
            ("kv_cache_reset", [], None), ("free", [], None), ("get_active_tokens", [], C.c_int),
            ("get_named_activation_ptr", [C.c_char_p], C.c_size_t),
            ("get_named_activation_nbytes", [C.c_char_p], C.c_ssize_t),
        ):
            call = getattr(lib, "ck_model_" + name)
            call.argtypes, call.restype = args, result
        if lib.ck_model_init_with_manifest(os.fsencode(weights / "weights.bump"),
                                           os.fsencode(bundle / "weights_manifest.map")):
            lib.ck_model_free()
            raise RuntimeError("generated Strands backbone initialization failed")
        self.lib = lib
        self.head = None
        self.head_dir = None
        self.geometry = None
        self.folder = folder
        try:
            self.context = lib.ck_model_get_context_window()
            self.weights = load_file(head)
            folder.mkdir(parents=True, exist_ok=False)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.lib is not None:
            self.lib.ck_model_free()
            self.lib = None
        if self.head_dir is not None:
            self.head = None
            self.head_dir.cleanup()
            self.head_dir = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _head(self, questions, options):
        geometry = questions, options
        if geometry != self.geometry:
            graph, config, schema = build_circuit(*geometry, WIDTH, POINTER)
            build = TemporaryDirectory(prefix="head-", dir=self.folder)
            try:
                head = compile_checked_weight_graph(
                    Path(build.name), graph, self.weights, schema, source_config=config,
                )
            except BaseException:
                build.cleanup()
                raise
            self.head = head
            if self.head_dir is not None:
                self.head_dir.cleanup()
            self.head_dir = build
            self.geometry = geometry
        return self.head

    def replay(self, packet):
        lib = self.lib
        if lib is None:
            raise RuntimeError("Strands session is closed")
        requests = list(unpack_requests(
            *(packet[name] for name in ("input_ids", "attention_mask", "opt_idx", "n_slots")),
            context=self.context,
        ))
        counts = [len(indices) for _, indices in requests]
        run, arena, view, _ = self._head(len(requests), sum(counts))
        decide, choices = view("decide"), view("option")
        offset = 0
        for question, (tokens, indices) in enumerate(requests):
            lib.ck_model_kv_cache_reset()
            if (lib.ck_model_embed_tokens(tokens.ctypes.data_as(IP), len(tokens))
                    or lib.ck_model_get_active_tokens() != len(tokens)):
                raise RuntimeError("generated Strands prefill failed")
            payload, size = b"embedded_input", len(tokens) * WIDTH
            address = lib.ck_model_get_named_activation_ptr(payload)
            if not address or lib.ck_model_get_named_activation_nbytes(payload) < size * 4:
                raise RuntimeError("generated Strands hidden rows unavailable")
            hidden = np.ctypeslib.as_array((C.c_float * size).from_address(address)).reshape(-1, WIDTH)
            decide[question] = hidden[-1]
            choices[offset:offset + len(indices)] = hidden[indices]
            offset += len(indices)
        view("owner", np.int32)[:] = np.repeat(np.arange(len(counts)), counts)
        if run(arena, len(arena)):
            raise RuntimeError("generated Strands head failed")
        return {"counts": counts, "scores": view("scores").copy(), "decide": decide.copy(), "options": choices.copy()}


def replay(bundle, weights, head, folder, packet):
    with Session(bundle, weights, head, folder) as session:
        return session.replay(packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    run = commands.add_parser("replay")
    for name in ("weights", "bundle"):
        build.add_argument("--" + name, required=True, type=Path)
        run.add_argument("--" + name, required=True, type=Path)
    build.add_argument("--context", type=int, default=512)
    for name in ("head", "request", "build-dir"):
        run.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(build_backbone(args.weights, args.bundle, args.context))
    else:
        with np.load(args.request, allow_pickle=False) as packet:
            result = replay(args.bundle, args.weights, args.head, args.build_dir, packet)
        print(json.dumps({"counts": result["counts"], "scores": result["scores"].tolist()}))


if __name__ == "__main__":
    main()
