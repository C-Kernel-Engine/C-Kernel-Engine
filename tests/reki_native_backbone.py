"""Exercise the generated vision and positioned decoder components on LIBERO."""
import ctypes as C
from pathlib import Path
from time import perf_counter

import numpy as np

from version.v8.scripts.numeric_parity_qwen3vl_mmproj_v8 import _run_generated_encoder


I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def _bind(library, name, args, result=C.c_int):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function


def recorded_backbone(packet, vision, decoder):
    # The publisher packs each image in 2x2 tiled patch order. Reassemble the
    # same preprocessed pixels into the generated encoder's CHW input.
    wall_start = perf_counter()
    embeddings = []
    for pixels in packet["pixels"].reshape(2, 256, 768):
        chw = pixels.reshape(8, 8, 2, 2, 3, 16, 16).transpose(4, 0, 2, 5, 1, 3, 6)
        image = np.ascontiguousarray(chw).ravel()
        values = _run_generated_encoder(
            model_so=vision / "libencoder_v8.so", weights_bump=vision / "weights.bump",
            manifest_map=vision / "weights_manifest.map", layout_path=vision / "layout.json",
            planar_image=image, output_name="vision_output",
        )
        embeddings.append(np.asarray(values).reshape(64, 2048))
    image_time = perf_counter() - wall_start
    library = C.CDLL(str(decoder / "libmodel.so"))
    initialize = _bind(library, "ck_model_init_with_manifest", [C.c_char_p, C.c_char_p])
    free = _bind(library, "ck_model_free", [], None)
    embed_text = _bind(library, "ck_model_embed_tokens_at", [I32, C.c_int, C.c_int])
    embed_visual = _bind(library, "ck_model_write_embeddings_ex", [F32, C.c_int, C.c_int, C.c_int])
    run = _bind(library, "ck_model_prefill_positioned_features", [C.c_int, I32, C.c_size_t, F32, C.c_size_t])

    tokens = packet["tokens"][0].astype(np.int32)
    # Each vision start marker precedes one fixed-size image placeholder span.
    starts = np.flatnonzero(tokens == 248053) + 1
    assert len(starts) == len(embeddings) == 2
    for start in starts:
        assert np.all(tokens[start:start + 64] == 248056)
        assert tokens[start + 64] == 248054
    positions = np.zeros((4, tokens.size), dtype=np.int32)
    positions[:3] = packet["positions"][:, 0]

    try:
        assert initialize(bytes(decoder / "weights.bump"), bytes(decoder / "weights_manifest.map")) == 0

        def predict(rows):
            assert embed_text(tokens, tokens.size, 0) == tokens.size
            for start, values in zip(starts, rows, strict=True):
                assert embed_visual(values, 64, 2048, int(start)) == 64
            out = np.full((tokens.size, 2048), np.nan, dtype=np.float32)
            # Rejection must leave the caller's output and staged input intact.
            assert run(tokens.size, positions, positions.size - 1, out, out.size) < 0
            assert np.isnan(out).all()
            start = perf_counter()
            assert run(tokens.size, positions, positions.size, out, out.size) == 0
            assert np.isfinite(out).all()
            return out, perf_counter() - start

        first, first_time = predict(embeddings)
        swapped, _ = predict(embeddings[::-1])
        repeat, repeat_time = predict(embeddings)
        np.testing.assert_array_equal(first, repeat)
        assert np.max(np.abs(first - swapped)) > 0.1
        return first, {"two_camera_load_and_encoder_seconds": image_time,
                       "decoder_prefill_seconds": [first_time, repeat_time]}
    finally:
        free()


def replay_in_native_process(packet_path, vision, decoder, graph, arena, checkpoints):
    """Stage test input and launch a C-only consumer of the three generated files."""
    import json
    import subprocess

    root = Path(__file__).resolve().parents[1]
    memory = json.loads((graph / "layout.json").read_text())["memory"]
    buffers = {item["name"]: item for item in memory["activations"]["buffers"]}
    assert memory["arena"]["total_size"] == len(arena)
    assert buffers["vlm"]["dtype"] == "bf16" and buffers["vlm"]["size"] == 182 * 2048 * 2
    action_rows = [buffers[name] for name in checkpoints]
    assert all(row["dtype"] == "fp32" and row["size"] == 10 * 32 * 4 for row in action_rows)
    offsets = ", ".join(str(row["abs_offset"]) for row in action_rows)
    (graph / "reki_replay_layout.h").write_text(
        f"#define REPLAY_ARENA_BYTES {len(arena)}\n"
        f"#define REPLAY_VLM_OFFSET {buffers['vlm']['abs_offset']}\n"
        f"#define REPLAY_ACTION_BYTES {action_rows[0]['size']}\n"
        f"static const size_t replay_action_offsets[] = {{{offsets}}};\n"
    )
    executable = graph / "reki-native-replay"
    subprocess.run([
        "cc", "-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I", str(root / "include"), "-I", str(graph),
        str(root / "tests/fixtures/reki_connected_replay.c"), "-ldl", "-o", str(executable),
    ], check=True)
    request = graph / "request.bin"
    with np.load(packet_path, allow_pickle=False) as packet, request.open("wb") as target:
        tokens = packet["tokens"][0].astype(np.int32)
        positions = np.zeros((4, tokens.size), dtype=np.int32)
        positions[:3] = packet["positions"][:, 0]
        tokens.tofile(target)
        positions.tofile(target)
        (np.flatnonzero(tokens == 248053) + 1).astype(np.int32).tofile(target)
        for pixels in packet["pixels"].reshape(2, 256, 768):
            chw = pixels.reshape(8, 8, 2, 2, 3, 16, 16).transpose(4, 0, 2, 5, 1, 3, 6)
            chw.tofile(target)
    arena_file = graph / "arena.bin"
    with arena_file.open("wb") as target:
        target.write(arena)
    result = graph / "trajectory.bin"
    subprocess.run([
        str(executable), str(vision / "libencoder_v8.so"), str(vision / "weights.bump"),
        str(vision / "weights_manifest.map"), str(decoder / "libmodel.so"), str(decoder / "weights.bump"),
        str(decoder / "weights_manifest.map"), str(graph / "generated.so"), str(arena_file),
        str(request), str(result),
    ], check=True, timeout=180)
    return np.fromfile(result, dtype=np.float32).reshape(len(checkpoints), 10, 32)
