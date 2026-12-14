"""Additional map-declared GGML graph comparisons. Run after building matrix_ggml.so."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np

from test_provider_matrix import MAPS, ROOT, packed_weights, q8_roundtrip

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


def call(fn, *args, oracle=False):
    fn.argtypes = [
        P
        if isinstance(a, np.ndarray) or a is None
        else F
        if isinstance(a, float)
        else I
        for a in args
    ]
    fn.restype = I if oracle else None
    result = fn(*(a.ctypes.data if isinstance(a, np.ndarray) else a for a in args))
    if result:
        raise ValueError(f"{fn.__name__} failed with status {result}")


def inject(lib, oracle, rng):
    x, b, w = (
        rng.standard_normal(shape, dtype=np.float32)
        for shape in [(7, 4, 129), (7, 129), (7, 4)]
    )
    out, ref = (np.full_like(x, np.nan) for _ in range(2))
    call(lib.hyper_stream_inject_f32, x, b, w, out, 7, 4, 129)
    call(oracle.matrix_inject, x, b, w, ref, 7, 4, 129, oracle=True)
    return [(out, ref)]


def rope(lib, oracle, rng):
    results = []
    cos, sin = (np.full((1029, 32), np.nan, np.float32) for _ in range(2))
    call(
        lib.rope_precompute_cache_llama_cpu, cos, sin, 1029, 128, 10000.0, 64, None, 1.0
    )
    for pos in (1, 127, 1028):
        q, k = (rng.standard_normal((n, 128), dtype=np.float32) for n in (8, 2))
        for x in (q, k):
            ref = np.full_like(x, np.nan)
            call(oracle.matrix_rope, x, ref, len(x), 128, 64, pos, oracle=True)
            results.append((x, ref))
        call(
            lib.rope_forward_qk_pairwise_llama_cpu,
            q,
            k,
            cos,
            sin,
            8,
            2,
            1,
            128,
            128,
            pos,
            64,
        )
    return results


def prefill(lib, oracle, rng):
    # Q5_0 Q/K, Q8_0 V and a Q5_0 output projection. One KV head for two queries.
    tokens, width = 8, 64
    x, res = (
        rng.standard_normal((tokens, width), dtype=np.float32) * np.float32(0.125)
        for _ in range(2)
    )
    gamma = np.ones(width, np.float32)
    q, k, v, o = [
        packed_weights(rng, fmt, n, width)
        for fmt, n in (("q5_0", 64), ("q5_0", 32), ("q8_0", 32), ("q5_0", 64))
    ]
    out = np.full_like(x, np.nan)
    key, value = (np.full((1, tokens, 32), np.nan, np.float32) for _ in range(2))
    size = lib.mega_fused_attention_prefill_scratch_size
    size.restype = ct.c_size_t
    scratch = np.zeros(size(tokens, 64, 2, 32), np.uint8)
    call(
        lib.mega_fused_attention_prefill,
        out,
        x,
        res,
        gamma,
        q[0],
        None,
        11,
        k[0],
        None,
        11,
        v[0],
        None,
        9,
        o[0],
        None,
        11,
        key,
        value,
        None,
        None,
        0,
        tokens,
        tokens,
        width,
        width,
        2,
        1,
        32,
        32,
        1e-5,
        scratch,
    )
    z = q8_roundtrip(
        x / np.sqrt(np.mean(x.astype(float) ** 2, axis=1, keepdims=True) + 1e-5)
    )

    def project(w):
        return np.ascontiguousarray(
            (z @ w[1].T).reshape(tokens, -1, 32).transpose(1, 0, 2), dtype=np.float32
        )

    qref, kref, vref = map(project, (q, k, v))
    flash = np.full_like(out, np.nan)
    call(oracle.matrix_flash, qref, kref, vref, flash, tokens, 2, 1, 32, oracle=True)
    return [(key, kref), (value, vref), (out, res + q8_roundtrip(flash) @ o[1].T)]


CASES = {
    "hyper_stream_inject_f32": (inject, 5e-7),
    "rope_forward_qk_pairwise_llama_cpu": (rope, 0),
    "mega_fused_attention_prefill": (prefill, 1e-4),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=CASES)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    rows = []
    os.environ["CK_Q8_0_OUTPROJ"] = "1"
    build = ROOT / os.getenv("CK_BUILD_DIR", "build")
    lib = ct.CDLL(str(build / "libckernel_engine.so"))
    oracle = ct.CDLL(str(build / "matrix_ggml.so"))
    for name in [args.provider] if args.provider else CASES:
        fn, limit = CASES[name]
        data = json.loads((MAPS / (name + ".json")).read_text())
        if data["impl"]["function"] != name:
            raise ValueError("changed provider binding " + name)
        checks = fn(lib, oracle, np.random.default_rng(481))
        for out, ref in checks:
            if not np.isfinite(out).all() or not np.isfinite(ref).all():
                raise ValueError(f"nonfinite {name}")
            if not limit:
                np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
            else:
                np.testing.assert_allclose(out, ref, atol=limit, rtol=0)
        row = dict(
            provider=name,
            oracle="ggml",
            max_abs=max(float(np.max(abs(a - b))) for a, b in checks),
            atol=limit,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
