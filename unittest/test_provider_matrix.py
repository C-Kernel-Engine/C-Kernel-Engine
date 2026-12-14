"""Deterministic native provider probes. The reference never calls CKE unpackers."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "version/v8/kernel_maps"
F = np.float32
H = "attention_forward_causal_head_major_gqa_flash_strided"
D = "attention_forward_decode_head_major_gqa_flash_sliding"
ATTENTION = [
    base + suffix for base in (H, H + "_sliding", D) for suffix in ("", "_gemma4")
]
EMBED = [
    "embedding_forward_" + dt
    for dt in ("fp32", "bf16_fp32", "q4_k", "q6_k", "q5_0", "q8_0")
]
QUANT = [
    "quantize_" + mode + dt for mode in ("batch_", "row_") for dt in ("q8_0", "q8_k")
]
GRAD = ["gradient_" + op + "_f32" for op in ("accumulate", "scale", "clip_norm")]
LINEAR = [
    "gemm_blocked_serial",
    "gemm_nt_q4_k_q8_k",
    "gemm_nt_q6_k_q8_k",
    "gemm_nt_q5_0_q8_0",
    "gemv_q4_k_q8_k",
    "gemv_q6_k_q8_k",
    "gemv_q5_0",
    "gemv_q5_1",
    "gemv_q5_0_q8_0",
    "gemv_q8_0_q8_0",
]
ROTARY = [
    "rope_forward_qk",
    "rope_forward_qk_split",
    "rope_forward_qk_gemma4",
    "mrope_qk_imrope_positions",
]
PROVIDERS = (
    ATTENTION
    + EMBED
    + QUANT
    + GRAD
    + LINEAR
    + ROTARY
    + ["ck_residual_add_token_major", "rmsnorm_forward", "swiglu_forward"]
)


def packed_weights(rng, dtype, n, k):
    """Encode known integer lanes and compute their values before serialization."""
    if dtype == "fp32":
        w = rng.standard_normal((n, k), dtype=F) / F(16)
        return w, w.astype(float)
    if dtype == "bf16_fp32":
        w = rng.integers(-100, 101, (n, k)).astype(F) / F(128)
        return (w.view(np.uint32) >> 16).astype(np.uint16), w.astype(float)
    block = 256 if dtype.endswith("_k") else 32
    values = []
    raw = bytearray()
    for i in range(n * k // block):
        scale = (1 + i % 3) / 256
        if dtype == "q4_k":
            from sys import path

            if str(ROOT / "scripts") not in path:
                path.insert(0, str(ROOT / "scripts"))
            from q4_k_quantize import pack_q4_k_scales

            lanes = rng.integers(0, 16, (8, 32), dtype=np.uint8)
            sc, mins = rng.integers(1, 64, (2, 8)).tolist()
            raw.extend(struct.pack("<ee", scale / 32, scale / 16))
            raw.extend(pack_q4_k_scales(sc, mins))
            raw.extend((lanes[::2] | (lanes[1::2] << 4)).tobytes())
            v = lanes * np.array(sc)[:, None] * (scale / 32) - np.array(mins)[
                :, None
            ] * (scale / 16)
        elif dtype == "q6_k":
            lanes = rng.integers(0, 64, (2, 4, 32), dtype=np.uint8)
            sc = rng.integers(-32, 32, 16, dtype=np.int8)
            raw.extend(((lanes[:, :2] & 15) | (lanes[:, 2:] << 4)).tobytes())
            raw.extend(
                np.bitwise_or.reduce(
                    [(lanes[:, j] >> 4) << (2 * j) for j in range(4)]
                ).tobytes()
            )
            raw.extend(sc.tobytes() + struct.pack("<e", scale / 32))
            v = (lanes.astype(float).reshape(16, 16) - 32) * sc[:, None] * (scale / 32)
        elif dtype.startswith("q5_"):
            lanes = rng.integers(0, 32, 32, dtype=np.uint8)
            raw.extend(struct.pack("<e", scale))
            if dtype == "q5_1":
                raw.extend(struct.pack("<e", -9 * scale))
            raw.extend(np.packbits(lanes >> 4, bitorder="little").tobytes())
            raw.extend(((lanes[:16] & 15) | (lanes[16:] << 4)).tobytes())
            v = (lanes.astype(float) - (9 if dtype == "q5_1" else 16)) * scale
        elif dtype == "q8_0":
            lanes = rng.integers(-127, 128, 32, dtype=np.int8)
            raw.extend(struct.pack("<e", scale) + lanes.tobytes())
            v = lanes * scale
        else:
            raise ValueError(dtype)
        values.extend(v.ravel())
    return np.frombuffer(raw, dtype=np.uint8), np.array(values).reshape(n, k)


def activations(rng, m, k, is_k):
    # Unique signed extremum, exact binary scale. Exercise both signs and block sums.
    size = 256 if is_k else 32
    lanes = rng.integers(-126, 127, (m * k // size, size), dtype=np.int16)
    lanes[:, 0] = -127
    x = lanes.copy()
    raw = bytearray()
    for i, row in enumerate(lanes):
        if i % 2:
            x[i] *= -1
        scale = (-1 if is_k and i % 2 else 1) / 128
        raw.extend(struct.pack("<f" if is_k else "<e", scale))
        raw.extend((row if is_k else x[i]).astype(np.int8).tobytes())
        if is_k:
            raw.extend(row.reshape(16, 16).sum(axis=1).astype("<i2").tobytes())
    return x.astype(F).reshape(m, k) / F(128), np.frombuffer(raw, dtype=np.uint8)


def fixture(name):
    rng = np.random.default_rng(113)

    def rand(*dims):
        return rng.standard_normal(dims, dtype=F) * F(0.25)

    def empty(*dims):
        return np.full(dims, np.nan, dtype=F)

    if name in QUANT:
        m, k = (7 if "batch" in name else 1), 512
        x, ref = activations(rng, m, k, name.endswith("_k"))
        out = np.bitwise_not(ref)
        return [x, out, *([m] if m > 1 else []), k], [(out, ref)]
    if name in LINEAR:
        m, n, k = (1 if name.startswith("gemv") else 7), 33, 512
        dt = next(
            (s for s in ("q4_k", "q6_k", "q5_0", "q5_1", "q8_0") if s in name), "fp32"
        )
        w, decoded = packed_weights(rng, dt, n, k)
        x, a = activations(rng, m, k, name.endswith("q8_k"))
        if name in ("gemv_q5_0", "gemv_q5_1", "gemm_blocked_serial"):
            a = x
        out = empty(m, n)
        ref = x.astype(float) @ decoded.T
        if m == 1:
            return [out, w, a, n, k], [(out, ref)]
        bias = rand(n)
        return [a, w, bias, out, m, n, k], [(out, ref + bias)]
    if name in EMBED:
        dt = name.removeprefix("embedding_forward_")
        w, decoded = packed_weights(rng, dt, 9, 512)
        ids = np.array([8, 2, 0, 2, 6], dtype=np.int32)
        out = empty(5, 512)
        return [ids, 5, 9, w, None, out, 512, 512, 5, 0], [(out, decoded[ids])]
    if name in GRAD:
        x, y = rand(517), rand(517)
        if "accumulate" in name:
            return [x, y, x.size], [(x, x.astype(float) + y)]
        factor = 0.375
        if "clip" in name:
            factor /= np.linalg.norm(x.astype(float))
        return [x, x.size, 0.375], [(x, x.astype(float) * factor)]
    if name in ATTENTION:
        decode = name.startswith(D)
        q, k, v = rand(4, 7, 32), rand(2, 11, 32), rand(2, 11, 32)
        if decode:
            q = q[:, -1:].copy()
        out = empty(*q.shape)
        ref = np.empty_like(q, dtype=float)
        window = 3 if "sliding" in name else 7
        for h in range(4):
            for t in range(q.shape[1]):
                end = 7 if decode else t + 1
                idx = slice(max(0, end - window), end)
                scores = k[h // 2, idx].astype(float) @ q[h, t]
                if "gemma4" not in name:
                    scores /= math.sqrt(32)
                probs = np.exp(scores - scores.max())
                ref[h, t] = (probs / probs.sum()) @ v[h // 2, idx]
        dims = [11, 32, 32] if decode else [32, 32, 11]
        return [
            q,
            k,
            v,
            out,
            4,
            2,
            7,
            *dims,
            *([window] if "sliding" in name else []),
        ], [(out, ref)]
    if name in ROTARY:
        q, k = rand(4, 7, 48), rand(2, 7, 48)
        dims = [4, 2, 7, 48, 48]
        freq = 10000.0 ** (-np.arange(24) / 24)
        if name.startswith("mrope"):
            pos = np.arange(28, dtype=np.int32).reshape(4, 7)
            angles = pos[np.arange(24) % 3].T * freq
            args = [
                q,
                k,
                pos,
                *dims,
                48,
                8,
                8,
                8,
                0,
                2048,
                10000.0,
                1.0,
                0.0,
                1.0,
                32.0,
                1.0,
            ]
        else:
            cache = np.arange(10)[:, None] * freq
            angles = cache[3:]
            if name.endswith("gemma4"):
                args = [q, k, None, 0, *dims, 3, 48, 10000.0]
            else:
                args = [
                    q,
                    k,
                    np.cos(cache).astype(F),
                    np.sin(cache).astype(F),
                    *dims,
                    3,
                ]
                if name == "rope_forward_qk":
                    args.append(48)

        def rotate(x):
            a, b = np.split(x, 2, axis=-1)
            c, s = np.cos(angles), np.sin(angles)
            return np.concatenate((a * c - b * s, a * s + b * c), axis=-1)

        return args, [(q, rotate(q)), (k, rotate(k))]
    x, y, out = rand(7, 256), rand(7, 256), empty(7, 256)
    if name == "ck_residual_add_token_major":
        return [x, y, out, 7, 256], [(out, x.astype(float) + y)]
    if name == "swiglu_forward":
        return [np.concatenate((x, y), axis=1), out, 7, 256], [
            (out, x.astype(float) * y / (1 + np.exp(-x.astype(float))))
        ]
    if name == "rmsnorm_forward":
        ref = (
            x
            * y[0]
            / np.sqrt(np.mean(x.astype(float) ** 2, axis=1, keepdims=True) + 1e-5)
        )
        return [x, y[0], out, None, 7, 256, 256, 1e-5], [(out, ref)]
    raise ValueError(name)


# Never call a new or substituted ABI using a stale fixture.
SYMBOLS = {
    "gemm_nt_q4_k_q8_k": "gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch",
    "gemv_q4_k_q8_k": "gemv_q4_k_q8_k_repacked_parallel_dispatch",
    "gemv_q5_1": "gemv_q5_1_q8_1",
    "embedding_forward_fp32": "embedding_forward",
    "rope_forward_qk": "rope_forward_qk_with_rotary_dim",
    "rope_forward_qk_split": "rope_forward_qk",
    "rope_forward_qk_gemma4": "rope_forward_qk_split_direct_f32",
    "ck_residual_add_token_major": "ck_residual_add_token_major_parallel_dispatch",
    "rmsnorm_forward": "rmsnorm_forward_parallel_dispatch",
}


LEGACY = {
    "ck_attention_project_head_major_quant": "probe_attention",
    "ck_qkv_project_head_major_quant": "probe_qkv",
    "mega_fused_attention_decode_q5_0": "mega_fused_attention_decode_q5_0_parallel_simd",
}
FUSED = [
    "fused_rmsnorm_qkv_prefill_head_major_quant",
    "mega_fused_attention_decode",
    "mega_fused_outproj_mlp_prefill",
]
PROVIDERS.extend([*LEGACY, *FUSED])
SYMBOLS.update(
    mega_fused_attention_decode="mega_fused_attention_decode_workspace",
    mega_fused_attention_decode_q5_0=LEGACY["mega_fused_attention_decode_q5_0"],
)


def q8_roundtrip(x):
    rows = x.reshape(-1, 32).astype(F)
    peak = np.max(np.abs(rows), axis=1, keepdims=True)
    factor = np.divide(F(127), peak, out=np.zeros_like(peak), where=peak != 0)
    return (
        np.rint(rows * factor) * (peak / F(127)).astype(np.float16).astype(float)
    ).reshape(x.shape)


def fusion_case(name, lib):
    rng = np.random.default_rng(615)

    def rand(*shape):
        return rng.standard_normal(shape, dtype=F) * F(0.0625)

    def scratch(*dims):
        size = getattr(lib, name + "_scratch_size")
        size.restype = ct.c_size_t
        count = size(*dims)
        if not count:
            raise ValueError("invalid scratch size")
        return np.zeros(count, dtype=np.uint8)

    def norm(x):
        return x / np.sqrt(np.mean(x.astype(float) ** 2, axis=-1, keepdims=True) + 1e-5)

    def weights(dt, n=64, k=64):
        return packed_weights(rng, dt, n, k)

    x = rand(4, 64)
    gamma = np.ones(64, F)
    out = np.full_like(x, np.nan)
    if name == "ck_attention_project_head_major_quant":
        a, w, b = rand(2, 4, 32), rand(2, 64, 32), rand(64)
        ref = sum(h.astype(float) @ m.T for h, m in zip(a, w)) + b
        return [a, w, b, out, np.zeros_like(out), 4, 64, 2, 32], [(out, ref)]
    if name in ("ck_qkv_project_head_major_quant", FUSED[0]):
        fused = name == FUSED[0]
        matrices = [weights("q8_0" if fused else "fp32") for _ in range(3)]
        values = q8_roundtrip(norm(x)) if fused else x
        checks = [
            (
                np.full((2, 4, 32), np.nan, F),
                (values @ w.T).reshape(4, 2, 32).transpose(1, 0, 2),
            )
            for _, w in matrices
        ]
        outputs = [a for a, _ in checks]
        if fused:
            args = [
                x,
                gamma,
                *[a for w, _ in matrices for a in (w, None, 9)],
                *outputs,
                4,
                64,
                64,
                2,
                2,
                32,
                32,
                4,
                1e-5,
                scratch(64),
            ]
        else:
            args = [x, *[w for w, _ in matrices], *outputs, 4, 64, 2, 32]
        return args, checks
    if name == FUSED[2]:
        a = rand(2, 4, 32)
        wo, o = weights("q8_0", 128, 32)
        w1, u = weights("q8_0", 512, 64)
        w2, d = weights("q4_k", 64, 256)
        h = x + sum(
            b @ m.T
            for b, m in zip(q8_roundtrip(a), o.reshape(64, 2, 32).transpose(1, 0, 2))
        )
        gate, up = np.split(q8_roundtrip(norm(h)) @ u.T, 2, axis=1)
        y = gate * up / (1 + np.exp(-gate))
        scale = np.take_along_axis(y, np.argmax(abs(y), axis=1)[:, None], axis=1) / -127
        ref = h + (np.rint(y / scale) * scale) @ d.T
        args = [
            out,
            a,
            x,
            gamma,
            wo,
            None,
            9,
            w1,
            None,
            9,
            w2,
            None,
            7,
            4,
            64,
            64,
            2,
            32,
            256,
            256,
            1e-5,
            scratch(4, 64, 2, 32, 256),
        ]
        return args, [(out, ref)]
    # First decode step. With a single KV entry softmax must return V.
    packed = name in LEGACY
    dt = "q5_0" if packed else "fp32"
    wq, _ = weights(dt)
    wk, k = weights(dt)
    wv, v = weights("q8_0" if packed else dt)
    wo, o = weights(dt)
    key, value = np.full(64, np.nan, F), np.full(64, np.nan, F)
    z = norm(x[0])
    common = [
        key,
        value,
        np.ones(32, F),
        np.zeros(32, F),
        0,
        64,
        64,
        1,
        1,
        64,
        64,
        1,
        1e-5,
    ]
    if packed:
        args = [
            out[0],
            x[0],
            x[1],
            wq,
            wk,
            wv,
            wo,
            gamma,
            None,
            None,
            None,
            None,
            *common,
            np.zeros(512, F),
            0,
            1,
        ]
        z = q8_roundtrip(z)
    else:
        args = [
            out[0],
            x[0],
            x[1],
            gamma,
            wq,
            None,
            wk,
            None,
            wv,
            None,
            wo,
            None,
            *common,
            np.zeros(128, F),
            512,
            np.zeros(128, F),
            512,
        ]
    val = v @ z
    ref = x[1] + o @ (q8_roundtrip(val) if packed else val)
    return args, [(out[0], ref), (key, k @ z), (value, val)]


BACKWARD = ["gemv_" + dt + "_backward" for dt in ("q4_k", "q5_0", "q8_0")]
PROVIDERS.extend(BACKWARD)


def backward_case(name):
    rng = np.random.default_rng(393)
    m, k = 33, 512
    w, decoded = packed_weights(rng, name[5:-9], m, k)
    dy = rng.standard_normal(m, dtype=F) / F(8)
    dx = np.full(k, np.nan, F)
    return [dx, w, dy, m, k], [(dx, dy.astype(float) @ decoded)]


GGML_CASES = ATTENTION + QUANT + ["gemm_nt_q5_0_q8_0"]


def ggml_reference(ggml, name, args):
    if name == "gemm_nt_q5_0_q8_0":
        x, w, b, out, m, n, k = args
        result = np.full_like(out, np.nan)
        fn = ggml.matrix_q5
        fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
        fn.restype = ct.c_int
        if fn(w.ctypes.data, x.ctypes.data, b.ctypes.data, result.ctypes.data, m, n, k):
            raise ValueError("GGML Q5_0 execution failed")
        return result
    if name in QUANT:
        result = np.bitwise_not(args[1])
        ggml.matrix_quantize.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
        ggml.matrix_quantize.restype = None
        ggml.matrix_quantize(
            args[0].ctypes.data,
            result.ctypes.data,
            args[0].size,
            int(name.endswith("_k")),
        )
        return result
    if name not in ATTENTION:
        raise ValueError("no GGML oracle for " + name)
    q, k, v = args[:3]
    result = np.full_like(q, np.nan)
    window = 3 if "sliding" in name else 7
    fn = ggml.matrix_attention
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_float]
    fn.restype = ct.c_int
    for h in range(q.shape[0]):
        for t in range(q.shape[1]):
            end = 7 if name.startswith(D) else t + 1
            start = max(end - window, 0)
            rc = fn(
                q[h, t].ctypes.data,
                k[h // 2, start].ctypes.data,
                v[h // 2, start].ctypes.data,
                result[h, t].ctypes.data,
                end - start,
                32,
                1 if "gemma4" in name else 32**-0.5,
            )
            if rc:
                raise ValueError(f"GGML execution failed: {rc}")
    return result


def host_contract(lib):
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    features = {
        k.strip(): v.strip()
        for k, v in (line.split(":", 1) for line in cpu.splitlines() if ":" in line)
    }
    isa = lib.ck_quantize_row_q8_k_provider_name
    isa.restype = ct.c_char_p
    return dict(
        machine=platform.machine(),
        host=platform.node(),
        cpu=features.get("model name", features.get("CPU part")),
        flags=features.get("flags", features.get("Features")),
        q8k_provider=isa().decode(),
        affinity=sorted(os.sched_getaffinity(0)),
        threads=os.getenv("CK_NUM_THREADS"),
        omp=os.getenv("OMP_NUM_THREADS"),
        fixtures=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def check_baseline(current, baseline, limit):
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("invalid timing budget")
    if not current.get("host") or current["host"] != baseline.get("host"):
        raise ValueError("different CPU, ISA, thread, affinity or fixture contract")

    def index(report):
        rows = report["rows"]
        result = {}
        for row in rows:
            name = row["provider"]
            samples = row["samples_ns"]
            if (
                "error" in row
                or name in result
                or len(samples) != 15
                or any(type(s) is not int or s <= 0 for s in samples)
                or row["median_ns"] != statistics.median(samples)
                or type(row["max_abs"]) not in (float, int)
                or not 0 <= row["max_abs"] <= row["atol"]
            ):
                raise ValueError("invalid baseline evidence for " + name)
            result[name] = row
        if not result:
            raise ValueError("empty timing inventory")
        return result

    now, old = index(current), index(baseline)
    if now.keys() != old.keys():
        raise ValueError("provider inventory mismatch")
    failures = []
    for name, row in now.items():
        if any(
            row[key] != old[name][key]
            for key in ("symbol", "shape", "atol", "oracle", "quant")
        ):
            raise ValueError("changed measurement contract for " + name)
        ratio = row["median_ns"] / old[name]["median_ns"]
        row["time_ratio"] = ratio
        if ratio > 1 + limit / 100:
            failures.append(f"{name} {row['shape']} {ratio:.3f}x baseline time")
    if failures:
        raise ValueError("timing regression: " + ", ".join(failures))


def probe(lib, name, repeats, ggml=None):
    if name in BACKWARD:
        symbol = name
    else:
        data = json.loads((MAPS / (name + ".json")).read_text())
        symbol = data["impl"]["function"]
    if name in LINEAR or name in QUANT:
        dt = next(
            (s for s in ("q4_k", "q6_k", "q5_0", "q5_1", "q8_0") if s in name), "fp32"
        )
        activation = (
            "q8_k"
            if name.endswith("q8_k")
            else "q8_0"
            if name.endswith("q8_0")
            else "fp32"
        )
        expected = (
            ("fp32", activation, activation)
            if name in QUANT
            else (dt, activation, "fp32")
        )
        actual = tuple(data["quant"].get(k) for k in ("weight", "activation", "output"))
        if actual != expected:
            raise ValueError(f"{name} dtype mismatch: {actual}, expected {expected}")
    if symbol != SYMBOLS.get(name, name):
        raise ValueError(f"{name}: changed ABI {symbol}")
    fn = getattr(lib, LEGACY.get(name, symbol))
    if name in BACKWARD:
        args, checks = backward_case(name)
    elif name in LEGACY or name in FUSED:
        args, checks = fusion_case(name, lib)
    else:
        args, checks = fixture(name)
    if ggml is not None:
        checks.append((checks[0][0], ggml_reference(ggml, name, args)))
    atol = (
        0
        if name in QUANT
        else 1e-6
        if name in GRAD or name == "ck_residual_add_token_major"
        else 1e-5
    )
    fn.restype = ct.c_float if name == "gradient_clip_norm_f32" else None
    fn.argtypes = [
        ct.c_void_p
        if isinstance(a, np.ndarray) or a is None
        else ct.c_float
        if isinstance(a, float)
        else ct.c_int
        for a in args
    ]
    if name == "mega_fused_attention_decode":
        fn.argtypes = fn.argtypes[:-4] + [ct.c_void_p, ct.c_size_t] * 2
    if name in GRAD:
        types = fn.argtypes.copy()
        types[-1 if "accumulate" in name else 1] = ct.c_size_t
        fn.argtypes = types
    native = [a.ctypes.data if isinstance(a, np.ndarray) else a for a in args]
    initial = [a.copy() for a, _ in checks]
    times = []
    maximum = 0.0
    for run in range(2 + repeats):
        for (a, _), orig in zip(checks, initial):
            a[:] = orig
        start = time.perf_counter_ns()
        result = fn(*native)
        elapsed = time.perf_counter_ns() - start
        if run >= 2:
            times.append(elapsed)
        if name == "gradient_clip_norm_f32":
            np.testing.assert_allclose(
                result, np.linalg.norm(initial[0].astype(float)), atol=1e-6
            )
        for i, (a, b) in enumerate(checks):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("nonfinite output")
            if a.dtype == np.uint8:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=0, atol=atol)
            maximum = max(maximum, float(np.max(np.abs(a.astype(float) - b))))
            if run and a.tobytes() != first[i]:
                raise ValueError("nondeterministic output")
        if not run:
            first = [a.tobytes() for a, _ in checks]
    return dict(
        provider=name,
        symbol=symbol,
        quant=data.get("quant")
        if name not in BACKWARD
        else {"weight": name[5:-9], "gradient": "fp32"},
        shape=[a for a in args if isinstance(a, int)],
        max_abs=maximum,
        atol=atol,
        oracle="numpy+ggml" if ggml else "numpy",
        median_ns=statistics.median(times) if times else None,
        samples_ns=times,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=PROVIDERS)
    p.add_argument("--bench", action="store_true", default=os.getenv("CK_PROVIDER_BENCH") == "1")
    p.add_argument("--json", type=Path)
    p.add_argument("--ggml", action="store_true")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--max-regression-pct", type=float, default=20)
    args = p.parse_args()
    if args.baseline and (
        not args.bench or (args.json and args.json.resolve() == args.baseline.resolve())
    ):
        p.error("use --bench with a separate baseline path")
    if args.bench and any(
        int(os.getenv(env, "0")) < 1 for env in ("CK_NUM_THREADS", "OMP_NUM_THREADS")
    ):
        p.error("set CK_NUM_THREADS and OMP_NUM_THREADS for comparable times")
    build = ROOT / os.getenv("CK_BUILD_DIR", "build")
    lib = ct.CDLL(str(build / "libckernel_engine.so"), mode=ct.RTLD_GLOBAL)
    ggml = ct.CDLL(str(build / "matrix_ggml.so")) if args.ggml else None
    selected = [args.provider] if args.provider else GGML_CASES if ggml else PROVIDERS
    if any(name in LEGACY for name in selected):
        lib = ct.CDLL(str(build / "probes.so"))
    rows = []
    for name in selected:
        try:
            row = probe(lib, name, 15 if args.bench else 0, ggml)
        except Exception as e:
            row = dict(provider=name, error=str(e))
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    report = dict(
        host=host_contract(lib),
        rows=rows,
        library_sha256=hashlib.sha256(
            (build / "libckernel_engine.so").read_bytes()
        ).hexdigest(),
    )
    try:
        if args.baseline:
            check_baseline(
                report, json.loads(args.baseline.read_text()), args.max_regression_pct
            )
    finally:
        if args.json:
            args.json.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(any("error" in r for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
