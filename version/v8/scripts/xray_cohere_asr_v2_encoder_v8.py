#!/usr/bin/env python3
from __future__ import annotations

"""Run Cohere ASR v2 encoder blocks through CKE kernels against a pinned X-Ray fixture.

This bring-up driver intentionally starts from the reference subsampler output.
It isolates the transformer/convolution blocks while the BF16 Conv2D frontend is
being certified separately. It is not the final end-to-end inference entry point.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np


F32P = ctypes.POINTER(ctypes.c_float)
U16P = ctypes.POINTER(ctypes.c_uint16)


def f32(value: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(value, dtype=np.float32)


def f32p(value: np.ndarray):
    return value.ctypes.data_as(F32P)


def u16p(value: np.ndarray):
    return value.ctypes.data_as(U16P)


def bf16_to_f32(value: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(value, dtype=np.uint16).astype(np.uint32)
    return np.ascontiguousarray((raw << 16).view(np.float32))


def bf16_round(value: np.ndarray) -> np.ndarray:
    value = f32(value)
    raw = value.view(np.uint32)
    rounded = raw + np.uint32(0x7FFF) + ((raw >> 16) & np.uint32(1))
    return np.ascontiguousarray(((rounded >> 16) << 16).view(np.float32))


def identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def compare(actual: np.ndarray, reference: np.ndarray) -> dict[str, object]:
    actual = f32(actual)
    reference = f32(reference)
    if actual.shape != reference.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "reference_shape": list(reference.shape),
        }
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    actual_bits = actual.view(np.uint32)
    reference_bits = reference.view(np.uint32)
    return {
        "shape_match": True,
        "finite": bool(np.isfinite(actual).all()),
        "bit_exact": bool(np.array_equal(actual_bits, reference_bits)),
        "different_values": int(np.count_nonzero(actual_bits != reference_bits)),
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
    }


class BumpWeights:
    def __init__(self, directory: Path, *, weights_path: Path | None = None):
        self.directory = directory.resolve()
        self.path = weights_path.resolve() if weights_path else self.directory / "weights.bump"
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = self.directory / "weights_manifest.json"
        self.manifest_path = manifest_path
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.config = manifest.get("config", {})
        entries = manifest.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{manifest_path}: missing tensor entries")
        self.entries = {str(entry["name"]): entry for entry in entries}
        if len(self.entries) != len(entries):
            raise ValueError(f"{manifest_path}: duplicate tensor names")
        with self.path.open("rb") as stream:
            if stream.read(8) != b"BUMPWGT5":
                raise ValueError(f"{self.path}: expected BUMPWGT5")
        # One mapping owns the file descriptor. A mapping per tensor exceeds
        # common RLIMIT_NOFILE values on the 1,827-tensor 2B checkpoint.
        self._blob = np.memmap(self.path, mode="r", dtype=np.uint8)
        self._raw: dict[str, np.ndarray] = {}
        self._float: dict[str, np.ndarray] = {}

    def raw_bf16(self, name: str) -> np.ndarray:
        if name in self._raw:
            return self._raw[name]
        entry = self.entries[name]
        if entry["dtype"] != "bf16":
            raise ValueError(f"{name}: expected bf16, found {entry['dtype']}")
        shape = tuple(int(size) for size in entry["shape"])
        value = np.ndarray(
            dtype=np.uint16,
            buffer=self._blob,
            offset=int(entry["file_offset"]),
            shape=shape,
            order="C",
        )
        self._raw[name] = value
        return value

    def get(self, name: str) -> np.ndarray:
        if name not in self._float:
            self._float[name] = bf16_to_f32(self.raw_bf16(name))
        return self._float[name]


class Kernels:
    def __init__(self, engine_path: Path, audio_path: Path):
        self.engine_path = engine_path.resolve()
        self.audio_path = audio_path.resolve()
        self.engine = ctypes.CDLL(str(self.engine_path))
        self.audio = ctypes.CDLL(str(self.audio_path))

        self.engine.gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace.argtypes = [
            F32P, ctypes.c_void_p, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            U16P, ctypes.c_size_t, U16P, ctypes.c_size_t, U16P, ctypes.c_size_t,
        ]
        self.engine.gemm_nt_f32_llama_production_parallel_dispatch.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.rmsnorm_forward_pytorch_bf16_storage.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self.engine.swiglu_forward_pytorch_bf16_storage.argtypes = [
            F32P, F32P, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.recurrent_silu_forward_pytorch_bf16_storage.argtypes = [
            F32P, F32P, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.recurrent_silu_forward.argtypes = [
            F32P, F32P, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.gelu_pytorch_erf_f32_inplace.argtypes = [
            F32P, ctypes.c_size_t,
        ]
        self.engine.ck_residual_add_token_major_bf16_storage.argtypes = [
            F32P, F32P, F32P, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.qk_norm_forward_pytorch_bf16_storage.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float,
        ]
        self.engine.rope_forward_qk_split_direct_muse_pytorch_bf16_storage.argtypes = [
            F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float,
        ]
        self.engine.attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            F32P, ctypes.c_size_t, F32P, ctypes.c_size_t,
        ]
        self.engine.attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace.restype = ctypes.c_int
        self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes.restype = ctypes.c_size_t
        self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace.restype = ctypes.c_int

        self.audio.audio_conv1d_channel_major_grouped_f32.argtypes = [
            F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.audio.audio_conv1d_channel_major_grouped_f32.restype = ctypes.c_int
        self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace_bytes.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace_bytes.restype = ctypes.c_size_t
        self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace.argtypes = [
            F32P, ctypes.c_void_p, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace.restype = ctypes.c_int
        self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace_bytes.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
        ]
        self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace_bytes.restype = ctypes.c_size_t
        self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace.argtypes = [
            F32P, ctypes.c_void_p, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace.restype = ctypes.c_int
        self.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        self.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes.restype = ctypes.c_size_t
        self.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace.argtypes = [
            F32P, *([ctypes.c_void_p] * 33), F32P,
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ]
        self.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace.restype = ctypes.c_int
        self.audio.audio_glu_split_channel_major_f32.argtypes = [
            F32P, F32P, ctypes.c_int, ctypes.c_int,
        ]
        self.audio.audio_masked_group_norm_channel_major_f32.argtypes = [
            F32P, ctypes.POINTER(ctypes.c_uint8), F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self.audio.audio_masked_group_norm_channel_major_f32.restype = ctypes.c_int
        self.audio.audio_subframe_expand_add_f32.argtypes = [
            F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.audio.audio_subframe_expand_add_f32.restype = ctypes.c_int
        self.audio.audio_scaled_residual_add_f32.argtypes = [
            F32P, F32P, ctypes.c_float, F32P, ctypes.c_size_t,
        ]
        self.audio.audio_scaled_residual_add_f32.restype = ctypes.c_int
        self.audio.audio_apply_frame_mask_channel_major_f32.argtypes = [
            F32P, ctypes.POINTER(ctypes.c_uint8), F32P,
            ctypes.c_int, ctypes.c_int,
        ]
        self.audio.audio_apply_frame_mask_channel_major_f32.restype = ctypes.c_int
        self.audio.audio_glu_split_channel_major_f32.restype = ctypes.c_int
        self.audio.audio_batch_norm_inference_channel_major_f32.argtypes = [
            F32P, F32P, F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self.audio.audio_batch_norm_inference_channel_major_f32.restype = ctypes.c_int
        self.audio.audio_batch_norm_inference_channel_major_pytorch_bf16_storage.argtypes = [
            F32P, F32P, F32P, F32P, F32P, F32P,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self.audio.audio_batch_norm_inference_channel_major_pytorch_bf16_storage.restype = ctypes.c_int

    def provenance(self) -> dict[str, object]:
        loaded = Path("/proc/self/maps").read_text(encoding="utf-8")
        return {
            name: {
                **identity(path),
                "present_in_process_maps": str(path) in loaded,
            }
            for name, path in (("engine", self.engine_path), ("audio", self.audio_path))
        }

    def gemm(
        self, value: np.ndarray, weight_bf16: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        value = f32(value)
        weight_bf16 = np.ascontiguousarray(weight_bf16, dtype=np.uint16)
        rows, inner = value.shape
        output_size = int(weight_bf16.shape[0])
        if weight_bf16.shape != (output_size, inner):
            raise ValueError(f"GEMM mismatch: {value.shape} x {weight_bf16.shape}")
        result = np.empty((rows, output_size), np.float32)
        input_stage = np.empty(rows * inner, np.uint16)
        output_stage = np.empty(rows * output_size, np.uint16)
        bias_stage = np.empty(output_size, np.uint16)
        bias_value = f32(bias) if bias is not None else None
        self.engine.gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace(
            f32p(value), ctypes.c_void_p(weight_bf16.ctypes.data),
            f32p(bias_value) if bias_value is not None else None,
            f32p(result), rows, output_size, inner,
            u16p(input_stage), input_stage.nbytes,
            u16p(output_stage), output_stage.nbytes,
            u16p(bias_stage), bias_stage.nbytes,
        )
        return result

    def gemm_f32(
        self, value: np.ndarray, weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        value = f32(value)
        weight = f32(weight)
        rows, inner = value.shape
        output_size = int(weight.shape[0])
        if weight.shape != (output_size, inner):
            raise ValueError(f"FP32 GEMM mismatch: {value.shape} x {weight.shape}")
        bias_value = f32(bias) if bias is not None else None
        result = np.empty((rows, output_size), dtype=np.float32)
        self.engine.gemm_nt_f32_llama_production_parallel_dispatch(
            f32p(value), f32p(weight),
            f32p(bias_value) if bias_value is not None else None,
            f32p(result), rows, output_size, inner,
        )
        return result

    def rmsnorm(self, value: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        value = f32(value)
        rows, width = value.shape
        result = np.empty_like(value)
        self.engine.rmsnorm_forward_pytorch_bf16_storage(
            f32p(value), f32p(f32(weight)), f32p(result), None,
            rows, width, width, ctypes.c_float(eps),
        )
        return result

    def swiglu(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        packed = np.ascontiguousarray(np.concatenate((gate, up), axis=-1))
        result = np.empty_like(gate)
        self.engine.swiglu_forward_pytorch_bf16_storage(
            f32p(packed), f32p(result), gate.shape[0], gate.shape[1],
        )
        return result

    def silu(self, value: np.ndarray) -> np.ndarray:
        value = f32(value)
        result = np.empty_like(value)
        rows = value.shape[0] if value.ndim > 1 else 1
        width = value.size // rows
        self.engine.recurrent_silu_forward_pytorch_bf16_storage(
            f32p(value), f32p(result), rows, width,
        )
        return result

    def silu_f32(self, value: np.ndarray) -> np.ndarray:
        value = f32(value)
        result = np.empty_like(value)
        rows = value.shape[0] if value.ndim > 1 else 1
        width = value.size // rows
        self.engine.recurrent_silu_forward(
            f32p(value), f32p(result), rows, width,
        )
        return result

    def gelu_f32(self, value: np.ndarray) -> np.ndarray:
        result = f32(value).copy()
        self.engine.gelu_pytorch_erf_f32_inplace(f32p(result), result.size)
        return result

    def masked_group_norm(
        self, value: np.ndarray, frame_mask: np.ndarray,
        weight: np.ndarray, bias: np.ndarray, epsilon: float,
    ) -> np.ndarray:
        value = f32(value)
        mask = np.ascontiguousarray(frame_mask, dtype=np.uint8)
        weight, bias = f32(weight), f32(bias)
        channels, frames = value.shape
        if mask.shape != (frames,):
            raise ValueError(f"mask shape {mask.shape} does not match {frames} frames")
        result = np.empty_like(value)
        status = self.audio.audio_masked_group_norm_channel_major_f32(
            f32p(value), mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            f32p(weight), f32p(bias), f32p(result), channels, frames,
            ctypes.c_float(epsilon),
        )
        if status != 0:
            raise RuntimeError(f"masked group norm failed with status {status}")
        return result

    def subframe_expand(
        self, value: np.ndarray, embeddings: np.ndarray,
        output_frames: int,
    ) -> np.ndarray:
        value, embeddings = f32(value), f32(embeddings)
        tokens, channels = value.shape
        subframes = embeddings.shape[0]
        if embeddings.shape[1] != channels:
            raise ValueError("subframe embedding width mismatch")
        result = np.empty((channels, output_frames), dtype=np.float32)
        status = self.audio.audio_subframe_expand_add_f32(
            f32p(value), f32p(embeddings), f32p(result),
            tokens, channels, subframes, output_frames,
        )
        if status != 0:
            raise RuntimeError(f"subframe expansion failed with status {status}")
        return result

    def residual_f32(self, residual: np.ndarray, branch: np.ndarray) -> np.ndarray:
        residual, branch = f32(residual), f32(branch)
        if residual.shape != branch.shape:
            raise ValueError("FP32 residual shape mismatch")
        result = np.empty_like(residual)
        status = self.audio.audio_scaled_residual_add_f32(
            f32p(residual), f32p(branch), ctypes.c_float(1.0),
            f32p(result), result.size,
        )
        if status != 0:
            raise RuntimeError(f"FP32 residual add failed with status {status}")
        return result

    def apply_frame_mask(
        self, value: np.ndarray, frame_mask: np.ndarray,
    ) -> np.ndarray:
        value = f32(value)
        mask = np.ascontiguousarray(frame_mask, dtype=np.uint8)
        channels, frames = value.shape
        if mask.shape != (frames,):
            raise ValueError("frame mask shape mismatch")
        result = np.empty_like(value)
        status = self.audio.audio_apply_frame_mask_channel_major_f32(
            f32p(value), mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            f32p(result), channels, frames,
        )
        if status != 0:
            raise RuntimeError(f"frame mask failed with status {status}")
        return result

    def residual(self, residual: np.ndarray, branch: np.ndarray) -> np.ndarray:
        residual, branch = f32(residual), f32(branch)
        result = np.empty_like(residual)
        self.engine.ck_residual_add_token_major_bf16_storage(
            f32p(residual), f32p(branch), f32p(result),
            residual.shape[0], residual.shape[1],
        )
        return result

    def attention(
        self, query: np.ndarray, key: np.ndarray, value: np.ndarray,
    ) -> np.ndarray:
        query, key, value = f32(query), f32(key), f32(value)
        heads, query_tokens, head_dim = query.shape
        kv_heads, kv_tokens, _ = key.shape
        result = np.empty_like(query)
        workspace_bytes = int(
            self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
                query_tokens, kv_tokens, head_dim,
            )
        )
        workspace = np.empty(workspace_bytes + 64, np.uint8)
        status = self.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
            f32p(query), f32p(key), f32p(value), f32p(result),
            heads, kv_heads, query_tokens, kv_tokens,
            head_dim, head_dim, kv_tokens,
            ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
        )
        if status != 1:
            raise RuntimeError(f"BF16 attention rejected contract: {status}")
        return result

    def conv1d(
        self, value: np.ndarray, weight_bf16: np.ndarray, bias: np.ndarray,
        groups: int, padding: int,
    ) -> np.ndarray:
        value, bias = f32(value), f32(bias)
        weight_bf16 = np.ascontiguousarray(weight_bf16, dtype=np.uint16)
        if weight_bf16.ndim == 2:
            weight_bf16 = weight_bf16[:, :, None]
        out_channels, _, kernel = weight_bf16.shape
        frames = value.shape[1]
        output_frames = frames + 2 * padding - kernel + 1
        result = np.empty((out_channels, output_frames), np.float32)
        workspace_bytes = int(
            self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace_bytes(
                value.shape[0], out_channels, frames, kernel,
                1, padding, groups, output_frames,
            )
        )
        workspace = np.empty(workspace_bytes + 64, np.uint8)
        status = self.engine.audio_conv1d_channel_major_pytorch_onednn_3_12_bf16_storage_workspace(
            f32p(value), ctypes.c_void_p(weight_bf16.ctypes.data),
            f32p(bias), f32p(result),
            value.shape[0], out_channels, frames, kernel,
            1, padding, groups, output_frames,
            ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
        )
        if status != 0:
            raise RuntimeError(f"Conv1D failed: {status}")
        return result

    def conv1d_f32(
        self, value: np.ndarray, weight: np.ndarray, bias: np.ndarray,
        padding: int, dilation: int = 1,
    ) -> np.ndarray:
        value, weight, bias = f32(value), f32(weight), f32(bias)
        if weight.ndim == 2:
            weight = weight[:, :, None]
        out_channels, input_channels, kernel = weight.shape
        if value.shape[0] != input_channels or dilation <= 0:
            raise ValueError("FP32 Conv1D input or dilation mismatch")
        if dilation != 1:
            expanded_kernel = (kernel - 1) * dilation + 1
            expanded = np.zeros(
                (out_channels, input_channels, expanded_kernel), dtype=np.float32
            )
            expanded[:, :, ::dilation] = weight
            weight = expanded
            kernel = expanded_kernel
        frames = value.shape[1]
        output_frames = frames + 2 * padding - kernel + 1
        result = np.empty((out_channels, output_frames), dtype=np.float32)
        status = self.audio.audio_conv1d_channel_major_grouped_f32(
            f32p(value), f32p(weight), f32p(bias), f32p(result),
            input_channels, out_channels, frames, kernel, 1, padding, 1,
            output_frames,
        )
        if status != 0:
            raise RuntimeError(f"FP32 Conv1D failed: {status}")
        return result

    def conv2d(
        self, value: np.ndarray, weight_bf16: np.ndarray, bias: np.ndarray,
        stride: int, padding: int, groups: int,
    ) -> np.ndarray:
        value, bias = f32(value), f32(bias)
        weight_bf16 = np.ascontiguousarray(weight_bf16, dtype=np.uint16)
        out_channels, _, kernel_height, kernel_width = weight_bf16.shape
        _, input_height, input_width = value.shape
        output_height = (input_height + 2 * padding - kernel_height) // stride + 1
        output_width = (input_width + 2 * padding - kernel_width) // stride + 1
        result = np.empty((out_channels, output_height, output_width), np.float32)
        workspace_bytes = int(
            self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace_bytes(
                value.shape[0], out_channels, input_height, input_width,
                kernel_height, kernel_width, stride, stride, padding, padding,
                groups, output_height, output_width,
            )
        )
        workspace = np.empty(workspace_bytes + 64, np.uint8)
        status = self.engine.audio_conv2d_nchw_pytorch_onednn_3_12_bf16_storage_workspace(
            f32p(value), ctypes.c_void_p(weight_bf16.ctypes.data),
            f32p(bias), f32p(result), value.shape[0], out_channels,
            input_height, input_width, kernel_height, kernel_width,
            stride, stride, padding, padding, groups, output_height, output_width,
            ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
        )
        if status != 0:
            raise RuntimeError(f"Conv2D failed: {status}")
        return result


class EncoderSession:
    def __init__(self, weights: BumpWeights, kernels: Kernels):
        self.w = weights
        self.k = kernels
        config = weights.config
        self.width = int(config.get("hidden_size", 768))
        self.heads = int(config.get("num_heads", 8))
        self.head_dim = int(config.get("head_dim", self.width // self.heads))
        self.intermediate = int(config.get("intermediate_size", 3 * self.width))
        self.num_layers = int(config.get("num_layers", 24))
        self.eps = float(config.get("rms_eps", 2.44140625e-10))
        self.reference = None
        self.stage_xray: list[dict[str, object]] = []

    def record(self, stage: str, actual: np.ndarray, reference_name: str) -> None:
        if self.reference is None or reference_name not in self.reference:
            return
        expected = self.reference[reference_name]
        if expected.ndim > actual.ndim and expected.shape[0] == 1:
            expected = expected[0]
        self.stage_xray.append({
            "stage": stage,
            "reference_tensor": reference_name,
            **compare(actual, expected),
        })

    def linear(self, value: np.ndarray, name: str, bias: bool = True) -> np.ndarray:
        bias_name = name.removesuffix(".weight") + ".bias"
        bias_value = self.w.get(bias_name) if bias and bias_name in self.w.entries else None
        return self.k.gemm(value, self.w.raw_bf16(name), bias_value)

    def subsampler(self, features: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        features = f32(features)
        attention_mask = np.asarray(attention_mask, dtype=np.bool_)
        if features.ndim != 2 or attention_mask.shape != (features.shape[0],):
            raise ValueError("subsampler expects [frames, mel] and [frames]")
        hidden = np.ascontiguousarray(
            (features * attention_mask[:, None].astype(np.float32))[None, :, :]
        )
        current_length = int(attention_mask.sum())
        conv_specs = (
            (0, 2, 1, 1),
            (2, 2, 1, 256),
            (3, 1, 0, 1),
            (5, 2, 1, 256),
            (6, 1, 0, 1),
        )
        activation_layers = {0: 1, 3: 4, 6: 7}
        for index, stride, padding, groups in conv_specs:
            prefix = f"encoder.pre_encode.conv.{index}"
            hidden = self.k.conv2d(
                hidden, self.w.raw_bf16(prefix + ".weight"),
                self.w.get(prefix + ".bias"), stride, padding, groups,
            )
            current_length = (current_length + 2 * padding -
                              self.w.raw_bf16(prefix + ".weight").shape[-1]) // stride + 1
            if current_length < hidden.shape[1]:
                hidden[:, current_length:, :] = 0.0
            self.record(
                f"subsampler.layers.{index}", hidden,
                f"encoder_module__subsampler__layers__{index}",
            )
            if index in activation_layers:
                activation_index = activation_layers[index]
                hidden = self.k.silu(hidden)
                self.record(
                    f"subsampler.layers.{activation_index}", hidden,
                    f"encoder_module__subsampler__layers__{activation_index}",
                )
        tokens = np.ascontiguousarray(
            hidden.transpose(1, 0, 2).reshape(hidden.shape[1], -1)
        )
        output = self.linear(tokens, "encoder.pre_encode.out.weight")
        self.record("subsampler.linear", output, "encoder_module__subsampler__linear")
        self.record("subsampler", output, "encoder_module__subsampler")
        return output

    def feed_forward(self, value: np.ndarray, prefix: str) -> np.ndarray:
        gate = self.linear(value, prefix + ".gate_proj.weight")
        up = self.linear(value, prefix + ".up_proj.weight")
        module = "encoder_module__" + prefix.removeprefix("encoder.").replace(".", "__")
        self.record(prefix + ".gate_proj", gate, module + "__gate_proj")
        self.record(prefix + ".up_proj", up, module + "__up_proj")
        hidden = self.k.swiglu(gate, up)
        result = self.linear(hidden, prefix + ".down_proj.weight")
        self.record(prefix + ".down_proj", result, module + "__down_proj")
        return result

    def self_attention(self, value: np.ndarray, prefix: str) -> np.ndarray:
        tokens = value.shape[0]
        query = self.linear(value, prefix + ".linear_q.weight", bias=False)
        key = self.linear(value, prefix + ".linear_k.weight", bias=False)
        val = self.linear(value, prefix + ".linear_v.weight", bias=False)
        module = "encoder_module__" + prefix.removeprefix("encoder.").replace(".", "__")
        self.record(prefix + ".q_proj", query, module + "__q_proj")
        self.record(prefix + ".k_proj", key, module + "__k_proj")
        self.record(prefix + ".v_proj", val, module + "__v_proj")
        query = np.ascontiguousarray(query.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        key = np.ascontiguousarray(key.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        val = np.ascontiguousarray(val.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        self.k.engine.qk_norm_forward_pytorch_bf16_storage(
            f32p(query), f32p(key),
            f32p(self.w.get(prefix + ".q_norm.weight")),
            f32p(self.w.get(prefix + ".k_norm.weight")),
            self.heads, self.heads, tokens, self.head_dim,
            ctypes.c_float(self.eps),
        )
        self.record(
            prefix + ".q_norm",
            np.ascontiguousarray(query.transpose(1, 0, 2)),
            module + "__q_norm",
        )
        self.record(
            prefix + ".k_norm",
            np.ascontiguousarray(key.transpose(1, 0, 2)),
            module + "__k_norm",
        )
        self.k.engine.rope_forward_qk_split_direct_muse_pytorch_bf16_storage(
            f32p(query), f32p(key), None, 0,
            self.heads, self.heads, tokens, self.head_dim, self.head_dim,
            0, self.head_dim, ctypes.c_float(10000.0),
        )
        self.record(prefix + ".rope_q", query, module + "__rope_q")
        self.record(prefix + ".rope_k", key, module + "__rope_k")
        attended = self.k.attention(query, key, val)
        attended = np.ascontiguousarray(attended.transpose(1, 0, 2).reshape(tokens, self.width))
        self.record(prefix + ".attention_output", attended, module + "__o_proj__input")
        result = self.linear(attended, prefix + ".linear_out.weight")
        self.record(prefix + ".o_proj", result, module + "__o_proj")
        return result

    def convolution(self, value: np.ndarray, prefix: str) -> np.ndarray:
        channels = np.ascontiguousarray(value.T)
        hidden = self.k.conv1d(
            channels,
            self.w.raw_bf16(prefix + ".pointwise_conv1.weight"),
            self.w.get(prefix + ".pointwise_conv1.bias"),
            1, 0,
        )
        module = "encoder_module__" + prefix.removeprefix("encoder.").replace(".", "__")
        self.record(prefix + ".pointwise_conv1", hidden, module + "__pointwise_conv1")
        gated = np.empty((self.width, hidden.shape[1]), np.float32)
        status = self.k.audio.audio_glu_split_channel_major_f32(
            f32p(hidden), f32p(gated), self.width, hidden.shape[1],
        )
        if status != 0:
            raise RuntimeError(f"GLU failed: {status}")
        gated = bf16_round(gated)
        hidden = self.k.conv1d(
            gated,
            self.w.raw_bf16(prefix + ".depthwise_conv.weight"),
            self.w.get(prefix + ".depthwise_conv.bias"),
            self.width, 4,
        )
        self.record(prefix + ".depthwise_conv", hidden, module + "__depthwise_conv")
        normalized = np.empty_like(hidden)
        status = self.k.audio.audio_batch_norm_inference_channel_major_pytorch_bf16_storage(
            f32p(hidden),
            f32p(self.w.get(prefix + ".batch_norm.running_mean")),
            f32p(self.w.get(prefix + ".batch_norm.running_var")),
            f32p(self.w.get(prefix + ".batch_norm.weight")),
            f32p(self.w.get(prefix + ".batch_norm.bias")),
            f32p(normalized), self.width, hidden.shape[1], ctypes.c_float(1.0e-5),
        )
        if status != 0:
            raise RuntimeError(f"BatchNorm failed: {status}")
        self.record(prefix + ".batch_norm", normalized, module + "__norm")
        activated = self.k.silu(normalized)
        self.record(prefix + ".activation", activated, module + "__activation")
        output = self.k.conv1d(
            activated,
            self.w.raw_bf16(prefix + ".pointwise_conv2.weight"),
            self.w.get(prefix + ".pointwise_conv2.bias"),
            1, 0,
        )
        self.record(prefix + ".pointwise_conv2", output, module + "__pointwise_conv2")
        return np.ascontiguousarray(output.T)

    def block(self, value: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"encoder.layers.{layer}"
        module = "encoder_module__" + prefix.removeprefix("encoder.").replace(".", "__")
        normalized = self.k.rmsnorm(value, self.w.get(prefix + ".norm_feed_forward1.weight"), self.eps)
        self.record(prefix + ".norm_feed_forward1", normalized, module + "__norm_feed_forward1")
        branch = self.feed_forward(normalized, prefix + ".feed_forward1")
        value = self.k.residual(value, bf16_round(branch * np.float32(0.5)))

        normalized = self.k.rmsnorm(value, self.w.get(prefix + ".norm_self_att.weight"), self.eps)
        self.record(prefix + ".norm_self_att", normalized, module + "__norm_self_att")
        value = self.k.residual(value, self.self_attention(normalized, prefix + ".self_attn"))

        normalized = self.k.rmsnorm(value, self.w.get(prefix + ".norm_conv.weight"), self.eps)
        self.record(prefix + ".norm_conv", normalized, module + "__norm_conv")
        value = self.k.residual(value, self.convolution(normalized, prefix + ".conv"))

        normalized = self.k.rmsnorm(value, self.w.get(prefix + ".norm_feed_forward2.weight"), self.eps)
        self.record(prefix + ".norm_feed_forward2", normalized, module + "__norm_feed_forward2")
        branch = self.feed_forward(normalized, prefix + ".feed_forward2")
        return self.k.residual(value, bf16_round(branch * np.float32(0.5)))

    def compound_block(self, value: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"encoder.layers.{layer}"
        names = [
            ".norm_feed_forward1.weight",
            ".feed_forward1.gate_proj.weight",
            ".feed_forward1.gate_proj.bias",
            ".feed_forward1.up_proj.weight",
            ".feed_forward1.up_proj.bias",
            ".feed_forward1.down_proj.weight",
            ".feed_forward1.down_proj.bias",
            ".norm_self_att.weight",
            ".self_attn.linear_q.weight",
            ".self_attn.linear_k.weight",
            ".self_attn.linear_v.weight",
            ".self_attn.q_norm.weight",
            ".self_attn.k_norm.weight",
            ".self_attn.linear_out.weight",
            ".self_attn.linear_out.bias",
            ".norm_conv.weight",
            ".conv.pointwise_conv1.weight",
            ".conv.pointwise_conv1.bias",
            ".conv.depthwise_conv.weight",
            ".conv.depthwise_conv.bias",
            ".conv.batch_norm.running_mean",
            ".conv.batch_norm.running_var",
            ".conv.batch_norm.weight",
            ".conv.batch_norm.bias",
            ".conv.pointwise_conv2.weight",
            ".conv.pointwise_conv2.bias",
            ".norm_feed_forward2.weight",
            ".feed_forward2.gate_proj.weight",
            ".feed_forward2.gate_proj.bias",
            ".feed_forward2.up_proj.weight",
            ".feed_forward2.up_proj.bias",
            ".feed_forward2.down_proj.weight",
            ".feed_forward2.down_proj.bias",
        ]
        tensors = [self.w.raw_bf16(prefix + suffix) for suffix in names]
        value = f32(value)
        result = np.empty_like(value)
        workspace_bytes = int(
            self.k.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace_bytes(
                value.shape[0], self.width, self.intermediate, self.heads,
                self.head_dim, 9,
            )
        )
        if workspace_bytes <= 0:
            raise RuntimeError("compound FastConformer workspace query failed")
        workspace = np.empty(workspace_bytes, dtype=np.uint8)
        status = self.k.engine.audio_fastconformer_block_pytorch_bf16_storage_workspace(
            f32p(value),
            *(ctypes.c_void_p(tensor.ctypes.data) for tensor in tensors),
            f32p(result), ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
            value.shape[0], self.width, self.intermediate, self.heads,
            self.head_dim, 9, ctypes.c_float(self.eps), ctypes.c_float(1.0e-5),
        )
        if status != 0:
            raise RuntimeError(f"compound FastConformer block failed: {status}")
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--from-input-features", action="store_true")
    parser.add_argument(
        "--compound-provider", action="store_true",
        help="execute the source-native BF16 caller-workspace block provider",
    )
    args = parser.parse_args()
    if (args.start_layer < 0 or args.start_layer >= 24 or args.layers < 1 or
            args.start_layer + args.layers > 24):
        raise ValueError("--start-layer/--layers must select layers within [0, 24)")

    started = time.perf_counter()
    weights = BumpWeights(args.model)
    kernels = Kernels(args.engine, args.audio_lib)
    fixture = np.load(args.reference)
    session = EncoderSession(weights, kernels)
    session.reference = fixture
    if args.from_input_features:
        if args.start_layer != 0:
            raise ValueError("--from-input-features requires --start-layer 0")
        value = session.subsampler(
            fixture["input_features"][0], fixture["attention_mask"][0]
        )
    else:
        value = f32(fixture[f"encoder_hidden_{args.start_layer:02d}"][0])
    checkpoints = []
    for layer in range(args.start_layer, args.start_layer + args.layers):
        layer_started = time.perf_counter()
        value = (
            session.compound_block(value, layer)
            if args.compound_provider else session.block(value, layer)
        )
        reference = fixture[f"encoder_hidden_{layer + 1:02d}"][0]
        checkpoints.append({
            "layer": layer,
            "wall_seconds": time.perf_counter() - layer_started,
            **compare(value, reference),
        })
    footer = {}
    if args.start_layer + args.layers == 24:
        value = session.k.rmsnorm(
            value, session.w.get("encoder.final_norm.weight"), session.eps
        )
        footer["encoder_final_norm"] = compare(
            value, fixture["encoder_last_hidden_state"][0]
        )
        bridge = session.k.gemm(
            value, session.w.raw_bf16("transf_decoder._decoder.encoder_bridge.weight")
        )
        footer["encoder_bridge"] = compare(bridge, fixture["encoder_bridge"][0])

    reference_report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    report = {
        "schema": "cke.cohere_asr_v2.encoder_xray.v1",
        "status": "pass" if (
            all(row.get("finite") for row in checkpoints) and
            (not args.compound_provider or
             all(row.get("bit_exact") for row in checkpoints)) and
            all(row.get("finite") for row in footer.values())
        ) else "fail",
        "scope": (
            "CKE compound source-native BF16 encoder blocks seeded from pinned reference subsampler output"
            if args.compound_provider else
            "CKE encoder blocks seeded from pinned reference subsampler output"
        ),
        "limitations": (
            [
                "The generated BF16 Conv2D subsampler is certified separately and is not executed by this driver",
                "oneDNN object creation is outside the allocation-free tensor-scratch claim",
                "This report starts from a pinned encoder input; generated-C stitching is certified separately",
            ]
            if args.compound_provider else
            [
                "BF16 Conv2D subsampler not executed by this driver",
                "Conv1D and BatchNorm currently use FP32 audio providers with explicit BF16 storage boundaries",
            ]
        ),
        "model": {
            "weights": identity(weights.path),
            "manifest": identity(weights.manifest_path),
        },
        "runtime": kernels.provenance(),
        "reference": {
            "tensors": identity(args.reference),
            "report": identity(args.reference_report),
            "transformers_revision": reference_report["reference"]["transformers_revision"],
        },
        "layers": checkpoints,
        "compound_provider": args.compound_provider,
        "footer": footer,
        "layer0_stages": session.stage_xray,
        "first_non_bit_exact_stage": next(
            (row["stage"] for row in session.stage_xray if not row.get("bit_exact")), None
        ),
        "first_non_bit_exact_layer": next(
            (row["layer"] for row in checkpoints if not row.get("bit_exact")), None
        ),
        "wall_seconds": time.perf_counter() - started,
        "pid": os.getpid(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
