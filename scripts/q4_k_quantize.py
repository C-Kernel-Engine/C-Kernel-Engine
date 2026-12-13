"""
Q4_K (K-quants) encoder
======================

This module implements an *offline* float32 -> Q4_K packer that produces
`block_q4_K`-compatible bytes consumed by the engine's `dequant_q4_k_*` and
`gemm_nt_q4_k` kernels.

Notes / constraints
-------------------
  - Q4_K is a block format: 256 values per block, with 8 sub-blocks of 32.
  - The runtime dequantizes with:
        w = (d * sc[sub]) * q - (dmin * m[sub])
    where q is an unsigned nibble. A byte holds lanes i and i+32.
  - This encoder is *not* intended to be bit-identical to any external tool's
    quantizer. The goal is correctness and reasonable error for generating
    weights compatible with the engine kernels.
"""

from __future__ import annotations

import struct
from typing import Iterable, Iterator, Sequence

import numpy as np

QK_K = 256
SUB_BLOCK = 32
SUB_BLOCKS = 8
SCALES_BYTES = 12
BLOCK_BYTES = 144


def _fp16_round_to_f32(x: float) -> float:
    return float(np.float16(x).astype(np.float32))


def _fp16_bits(x: float) -> int:
    return int(np.float16(x).view(np.uint16).item())


def pack_q4_k_scales(sc: Sequence[int], m: Sequence[int]) -> bytes:
    if len(sc) != 8 or len(m) != 8:
        raise ValueError("Q4_K expects 8 scale and 8 min values")
    out = bytearray(SCALES_BYTES)
    for i in range(4):
        out[i] = int(sc[i]) | ((int(sc[i + 4]) >> 4) << 6)
        out[i + 4] = int(m[i]) | ((int(m[i + 4]) >> 4) << 6)
        out[i + 8] = (int(sc[i + 4]) & 15) | ((int(m[i + 4]) & 15) << 4)
    return bytes(out)


def _encode_factors(values: np.ndarray):
    unit = _fp16_round_to_f32(float(values.max()) / 63)
    if not np.isfinite(unit):
        raise ValueError("Q4_K scale exceeds FP16 range")
    if unit == 0:
        return unit, np.zeros(SUB_BLOCKS, dtype=np.uint8)
    codes = np.rint(values / unit).clip(0, 63)
    return unit, np.maximum(codes, values > 0).astype(np.uint8)


def quantize_q4_k_block(values_256: np.ndarray) -> bytes:
    """
    Quantize 256 float32 values into one `block_q4_K` (144 bytes).
    """
    v = np.asarray(values_256, dtype=np.float32).reshape(-1)
    if v.size != QK_K:
        raise ValueError("Q4_K block must have 256 values")

    if not np.isfinite(v).all():
        raise ValueError("Q4_K requires finite weights")
    groups = v.reshape(SUB_BLOCKS, SUB_BLOCK)
    offsets = np.maximum(0, -groups.min(axis=1))
    scales = (np.maximum(0, groups.max(axis=1)) + offsets) / 15
    d_f, sc_u8 = _encode_factors(scales)
    dmin_f, m_u8 = _encode_factors(offsets)

    # Quantize against the rounded factors the runtime will actually decode.
    step = d_f * sc_u8.astype(np.float32)[:, None]
    shifted = groups + dmin_f * m_u8.astype(np.float32)[:, None]
    levels = np.divide(shifted, step, out=np.zeros_like(groups), where=step > 0)
    codes = np.rint(levels).clip(0, 15).astype(np.uint8)
    qs = codes[::2] | (codes[1::2] << 4)

    header = struct.pack("<H", _fp16_bits(d_f)) + struct.pack("<H", _fp16_bits(dmin_f))
    scales = pack_q4_k_scales(sc_u8.tolist(), m_u8.tolist())
    out = header + scales + qs.tobytes()
    if len(out) != BLOCK_BYTES:
        raise AssertionError("internal error: Q4_K block must be 144 bytes")
    return out


def iter_q4_k_row_bytes(values: np.ndarray) -> Iterator[bytes]:
    """
    Yield `block_q4_K` bytes for a row whose length is a multiple of 256.
    """
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    if v.size % QK_K != 0:
        raise ValueError("Q4_K rows must be a multiple of 256 elements")
    for b in range(v.size // QK_K):
        yield quantize_q4_k_block(v[b * QK_K : (b + 1) * QK_K])


def quantize_q4_k_row(values: np.ndarray) -> bytes:
    return b"".join(iter_q4_k_row_bytes(values))


def quantize_q4_k_rows(rows: Iterable[np.ndarray]) -> Iterator[bytes]:
    for row in rows:
        yield quantize_q4_k_row(row)
