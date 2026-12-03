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
