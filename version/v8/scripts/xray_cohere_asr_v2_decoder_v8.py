#!/usr/bin/env python3
"""X-Ray Cohere ASR v2 Nano forced-history decoder against pinned PyTorch."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np

from xray_cohere_asr_v2_encoder_v8 import (
    BumpWeights,
    Kernels,
    bf16_to_f32,
    compare,
    f32,
    f32p,
    identity,
)


def f32_to_bf16_bits(value: np.ndarray) -> np.ndarray:
    value = f32(value)
    raw = value.view(np.uint32)
    rounded = raw + np.uint32(0x7FFF) + ((raw >> 16) & np.uint32(1))
    return np.ascontiguousarray((rounded >> 16).astype(np.uint16))


class DecoderSession:
    def __init__(
        self, weights: BumpWeights, kernels: Kernels, fixture,
        capture_stages: bool = True,
    ):
        self.w = weights
        self.k = kernels
        self.fixture = fixture
        self.capture_stages = capture_stages
        config = weights.config
        self.width = int(config.get("decoder_hidden_size", 1024))
        self.heads = int(config.get("decoder_num_heads", 8))
        self.kv_heads = int(config.get("decoder_num_kv_heads", 4))
        self.head_dim = int(config.get("decoder_head_dim", 128))
        self.num_layers = int(config.get("decoder_num_layers", 4))
        self.rope_theta = float(config.get("decoder_rope_theta", 10000.0))
        self.eps = float(config.get("rms_eps", 2.44140625e-10))
        self.stages: list[dict[str, object]] = []
        causal = self.k.engine.attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace
        causal.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ]
        causal.restype = ctypes.c_int

    def record(self, stage: str, value: np.ndarray, reference: str) -> None:
        if not self.capture_stages:
            return
        expected = self.fixture[reference]
        if expected.ndim > value.ndim and expected.shape[0] == 1:
            expected = expected[0]
        self.stages.append({
            "stage": stage,
            "reference_tensor": reference,
            **compare(value, expected),
        })

    def linear(self, value: np.ndarray, name: str) -> np.ndarray:
        return self.k.gemm(value, self.w.raw_bf16(name))

    def qk_norm(
        self, query: np.ndarray, key: np.ndarray,
        q_weight: np.ndarray, k_weight: np.ndarray,
    ) -> None:
        if query.shape[1] != key.shape[1]:
            query[:] = self.k.rmsnorm(
                query.reshape(-1, self.head_dim), q_weight, self.eps
            ).reshape(query.shape)
            key[:] = self.k.rmsnorm(
                key.reshape(-1, self.head_dim), k_weight, self.eps
            ).reshape(key.shape)
            return
        self.k.engine.qk_norm_forward_pytorch_bf16_storage(
            f32p(query), f32p(key), f32p(q_weight), f32p(k_weight),
            query.shape[0], key.shape[0], query.shape[1], self.head_dim,
            ctypes.c_float(self.eps),
        )

    def attention(
        self, query: np.ndarray, key: np.ndarray, value: np.ndarray,
        causal: bool,
    ) -> np.ndarray:
        query, key, value = f32(query), f32(key), f32(value)
        heads, q_tokens, _ = query.shape
        kv_heads, kv_tokens, _ = key.shape
        result = np.empty_like(query)
        workspace_bytes = int(
            self.k.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
                q_tokens, kv_tokens, self.head_dim
            )
        )
        workspace = np.empty(workspace_bytes + 64, np.uint8)
        if causal:
            if q_tokens != kv_tokens:
                raise ValueError("forced-history causal attention expects equal Q/K lengths")
            status = self.k.engine.attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace(
                f32p(query), f32p(key), f32p(value), f32p(result),
                heads, kv_heads, q_tokens, self.head_dim, self.head_dim,
                ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
            )
        else:
            status = self.k.engine.attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
                f32p(query), f32p(key), f32p(value), f32p(result),
                heads, kv_heads, q_tokens, kv_tokens, self.head_dim,
                self.head_dim, kv_tokens,
                ctypes.c_void_p(workspace.ctypes.data), workspace.nbytes,
            )
        if status != 1:
            raise RuntimeError(f"attention rejected contract: {status}")
        return result

    def self_attention(self, hidden: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"transf_decoder._decoder.layers.{layer}.self_attention"
        ref = f"decoder_module__layers__{layer}__self_attn"
        tokens = hidden.shape[0]
        query = self.linear(hidden, prefix + ".q_proj.weight")
        key = self.linear(hidden, prefix + ".k_proj.weight")
        value = self.linear(hidden, prefix + ".v_proj.weight")
        self.record(prefix + ".q_proj", query, ref + "__q_proj")
        self.record(prefix + ".k_proj", key, ref + "__k_proj")
        self.record(prefix + ".v_proj", value, ref + "__v_proj")
        query = np.ascontiguousarray(query.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        key = np.ascontiguousarray(key.reshape(tokens, self.kv_heads, self.head_dim).transpose(1, 0, 2))
        value = np.ascontiguousarray(value.reshape(tokens, self.kv_heads, self.head_dim).transpose(1, 0, 2))
        self.qk_norm(
            query, key, self.w.get(prefix + ".q_norm.weight"),
            self.w.get(prefix + ".k_norm.weight"),
        )
        self.record(prefix + ".q_norm", query.transpose(1, 0, 2), ref + "__q_norm")
        self.record(prefix + ".k_norm", key.transpose(1, 0, 2), ref + "__k_norm")
        self.k.engine.rope_forward_qk_split_direct_muse_pytorch_bf16_storage(
            f32p(query), f32p(key), None, 0, self.heads, self.kv_heads,
            tokens, self.head_dim, self.head_dim, 0, self.head_dim,
            ctypes.c_float(self.rope_theta),
        )
        self.record(prefix + ".rope_q", query, ref + "__rope_q")
        self.record(prefix + ".rope_k", key, ref + "__rope_k")
        attended = self.attention(query, key, value, True)
        attended = np.ascontiguousarray(
            attended.transpose(1, 0, 2).reshape(tokens, self.width)
        )
        self.record(prefix + ".attention_output", attended, ref + "__o_proj__input")
        output = self.linear(attended, prefix + ".o_proj.weight")
        self.record(prefix + ".o_proj", output, ref + "__o_proj")
        return output

    def cross_attention(
        self, hidden: np.ndarray, encoder: np.ndarray, layer: int,
    ) -> np.ndarray:
        prefix = f"transf_decoder._decoder.layers.{layer}.cross_attention"
        ref = f"decoder_module__layers__{layer}__encoder_attn"
        q_tokens, kv_tokens = hidden.shape[0], encoder.shape[0]
        query = self.linear(hidden, prefix + ".q_proj.weight")
        key = self.linear(encoder, prefix + ".k_proj.weight")
        value = self.linear(encoder, prefix + ".v_proj.weight")
        self.record(prefix + ".q_proj", query, ref + "__q_proj")
        self.record(prefix + ".k_proj", key, ref + "__k_proj")
        self.record(prefix + ".v_proj", value, ref + "__v_proj")
        query = np.ascontiguousarray(query.reshape(q_tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        key = np.ascontiguousarray(key.reshape(kv_tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        value = np.ascontiguousarray(value.reshape(kv_tokens, self.heads, self.head_dim).transpose(1, 0, 2))
        self.qk_norm(
            query, key, self.w.get(prefix + ".q_norm.weight"),
            self.w.get(prefix + ".k_norm.weight"),
        )
        self.record(prefix + ".q_norm", query.transpose(1, 0, 2), ref + "__q_norm")
        self.record(prefix + ".k_norm", key.transpose(1, 0, 2), ref + "__k_norm")
        attended = self.attention(query, key, value, False)
        attended = np.ascontiguousarray(
            attended.transpose(1, 0, 2).reshape(q_tokens, self.width)
        )
        self.record(prefix + ".attention_output", attended, ref + "__o_proj__input")
        output = self.linear(attended, prefix + ".o_proj.weight")
        self.record(prefix + ".o_proj", output, ref + "__o_proj")
        return output

    def block(self, hidden: np.ndarray, encoder: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"transf_decoder._decoder.layers.{layer}"
        ref = f"decoder_module__layers__{layer}"
        normalized = self.k.rmsnorm(hidden, self.w.get(prefix + ".self_norm.weight"), self.eps)
        self.record(prefix + ".self_norm", normalized, ref + "__input_layernorm")
        hidden = self.k.residual(hidden, self.self_attention(normalized, layer))
        normalized = self.k.rmsnorm(hidden, self.w.get(prefix + ".cross_norm.weight"), self.eps)
        self.record(prefix + ".cross_norm", normalized, ref + "__post_attention_layernorm")
        hidden = self.k.residual(hidden, self.cross_attention(normalized, encoder, layer))
        normalized = self.k.rmsnorm(hidden, self.w.get(prefix + ".ffn_norm.weight"), self.eps)
        self.record(prefix + ".ffn_norm", normalized, ref + "__final_layernorm")
        gate = self.linear(normalized, prefix + ".ffn.gate_proj.weight")
        up = self.linear(normalized, prefix + ".ffn.up_proj.weight")
        self.record(prefix + ".ffn.gate_proj", gate, ref + "__mlp__gate_proj")
        self.record(prefix + ".ffn.up_proj", up, ref + "__mlp__up_proj")
        activated = self.k.swiglu(gate, up)
        output = self.linear(activated, prefix + ".ffn.down_proj.weight")
        self.record(prefix + ".ffn.down_proj", output, ref + "__mlp__down_proj")
        hidden = self.k.residual(hidden, output)
        self.record(prefix, hidden, ref)
        return hidden

    def run(
        self, ids: np.ndarray | None = None, encoder: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if ids is None:
            ids = np.asarray(self.fixture["decoder_input_ids"][0], dtype=np.int64)
        else:
            ids = np.asarray(ids, dtype=np.int64)
        embedding = bf16_to_f32(
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight")[ids]
        )
        self.record("decoder.embedding", embedding, "decoder_module__embed_tokens")
        encoder = f32(self.fixture["encoder_bridge"][0] if encoder is None else encoder)
        hidden = embedding
        for layer in range(self.num_layers):
            hidden = self.block(hidden, encoder, layer)
        hidden = self.k.rmsnorm(
            hidden, self.w.get("transf_decoder._decoder.final_norm.weight"), self.eps
        )
        self.record("decoder.final_norm", hidden, "decoder_module__norm")
        logits = self.k.gemm(
            hidden,
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight"),
        )
        return hidden, logits


class CachedDecoderSession(DecoderSession):
    """Prompt prefill plus one-token decode with session-owned KV state."""

    def __init__(
        self, weights: BumpWeights, kernels: Kernels, fixture,
        cache_capacity: int = 4096,
    ) -> None:
        super().__init__(weights, kernels, fixture, capture_stages=False)
        if cache_capacity <= 0:
            raise ValueError("cache_capacity must be positive")
        self.cache_capacity = cache_capacity
        self.position = 0
        self.k_cache = [
            np.empty((self.kv_heads, cache_capacity, self.head_dim), dtype=np.uint16)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            np.empty((self.kv_heads, cache_capacity, self.head_dim), dtype=np.uint16)
            for _ in range(self.num_layers)
        ]
        self.cross_key: list[np.ndarray] = []
        self.cross_value: list[np.ndarray] = []
        self.encoder: np.ndarray | None = None

    def _self_qkv(
        self, hidden: np.ndarray, layer: int, position_offset: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prefix = f"transf_decoder._decoder.layers.{layer}.self_attention"
        tokens = hidden.shape[0]
        query = self.linear(hidden, prefix + ".q_proj.weight")
        key = self.linear(hidden, prefix + ".k_proj.weight")
        value = self.linear(hidden, prefix + ".v_proj.weight")
        query = np.ascontiguousarray(
            query.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2)
        )
        key = np.ascontiguousarray(
            key.reshape(tokens, self.kv_heads, self.head_dim).transpose(1, 0, 2)
        )
        value = np.ascontiguousarray(
            value.reshape(tokens, self.kv_heads, self.head_dim).transpose(1, 0, 2)
        )
        self.qk_norm(
            query, key, self.w.get(prefix + ".q_norm.weight"),
            self.w.get(prefix + ".k_norm.weight"),
        )
        self.k.engine.rope_forward_qk_split_direct_muse_pytorch_bf16_storage(
            f32p(query), f32p(key), None, 0, self.heads, self.kv_heads,
            tokens, self.head_dim, self.head_dim, position_offset, self.head_dim,
            ctypes.c_float(self.rope_theta),
        )
        return query, key, value

    def _cross_kv(self, encoder: np.ndarray, layer: int) -> tuple[np.ndarray, np.ndarray]:
        prefix = f"transf_decoder._decoder.layers.{layer}.cross_attention"
        tokens = encoder.shape[0]
        key = self.linear(encoder, prefix + ".k_proj.weight")
        value = self.linear(encoder, prefix + ".v_proj.weight")
        key = np.ascontiguousarray(
            key.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2)
        )
        value = np.ascontiguousarray(
            value.reshape(tokens, self.heads, self.head_dim).transpose(1, 0, 2)
        )
        key[:] = self.k.rmsnorm(
            key.reshape(-1, self.head_dim),
            self.w.get(prefix + ".k_norm.weight"), self.eps,
        ).reshape(key.shape)
        return key, value

    def _cross_query(self, hidden: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"transf_decoder._decoder.layers.{layer}.cross_attention"
        query = self.linear(hidden, prefix + ".q_proj.weight")
        query = np.ascontiguousarray(
            query.reshape(hidden.shape[0], self.heads, self.head_dim).transpose(1, 0, 2)
        )
        query[:] = self.k.rmsnorm(
            query.reshape(-1, self.head_dim),
            self.w.get(prefix + ".q_norm.weight"), self.eps,
        ).reshape(query.shape)
        return query

    def _finish_block(
        self, hidden: np.ndarray, cross_output: np.ndarray, layer: int,
    ) -> np.ndarray:
        prefix = f"transf_decoder._decoder.layers.{layer}"
        hidden = self.k.residual(hidden, cross_output)
        normalized = self.k.rmsnorm(
            hidden, self.w.get(prefix + ".ffn_norm.weight"), self.eps
        )
        gate = self.linear(normalized, prefix + ".ffn.gate_proj.weight")
        up = self.linear(normalized, prefix + ".ffn.up_proj.weight")
        output = self.linear(
            self.k.swiglu(gate, up), prefix + ".ffn.down_proj.weight"
        )
        return self.k.residual(hidden, output)

    def prefill(self, ids: np.ndarray, encoder: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0 or ids.size > self.cache_capacity:
            raise ValueError("prompt length is outside cache capacity")
        self.encoder = f32(encoder)
        self.position = int(ids.size)
        embedding = bf16_to_f32(
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight")[ids]
        )
        hidden = embedding
        self.cross_key.clear()
        self.cross_value.clear()
        for layer in range(self.num_layers):
            prefix = f"transf_decoder._decoder.layers.{layer}"
            normalized = self.k.rmsnorm(
                hidden, self.w.get(prefix + ".self_norm.weight"), self.eps
            )
            query, key, value = self._self_qkv(normalized, layer, 0)
            self.k_cache[layer][:, : ids.size] = f32_to_bf16_bits(key)
            self.v_cache[layer][:, : ids.size] = f32_to_bf16_bits(value)
            attended = self.attention(query, key, value, True)
            attended = np.ascontiguousarray(
                attended.transpose(1, 0, 2).reshape(ids.size, self.width)
            )
            hidden = self.k.residual(
                hidden, self.linear(attended, prefix + ".self_attention.o_proj.weight")
            )
            normalized = self.k.rmsnorm(
                hidden, self.w.get(prefix + ".cross_norm.weight"), self.eps
            )
            cross_key, cross_value = self._cross_kv(self.encoder, layer)
            self.cross_key.append(cross_key)
            self.cross_value.append(cross_value)
            query = self._cross_query(normalized, layer)
            attended = self.attention(query, cross_key, cross_value, False)
            attended = np.ascontiguousarray(
                attended.transpose(1, 0, 2).reshape(ids.size, self.width)
            )
            cross_output = self.linear(
                attended, prefix + ".cross_attention.o_proj.weight"
            )
            hidden = self._finish_block(hidden, cross_output, layer)
        hidden = self.k.rmsnorm(
            hidden, self.w.get("transf_decoder._decoder.final_norm.weight"), self.eps
        )
        return self.k.gemm(
            hidden,
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight"),
        )

    def decode(self, token_id: int) -> np.ndarray:
        if self.encoder is None or self.position <= 0:
            raise RuntimeError("prefill must run before decode")
        if self.position >= self.cache_capacity:
            raise RuntimeError("decoder KV cache capacity exceeded")
        hidden = bf16_to_f32(
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight")[
                np.asarray([token_id], dtype=np.int64)
            ]
        )
        for layer in range(self.num_layers):
            prefix = f"transf_decoder._decoder.layers.{layer}"
            normalized = self.k.rmsnorm(
                hidden, self.w.get(prefix + ".self_norm.weight"), self.eps
            )
            query, key, value = self._self_qkv(normalized, layer, self.position)
            self.k_cache[layer][:, self.position : self.position + 1] = f32_to_bf16_bits(key)
            self.v_cache[layer][:, self.position : self.position + 1] = f32_to_bf16_bits(value)
            # With a single query every cached key is causally visible, so the
            # already validated cross/GQA SDPA provider is the exact operation.
            # This avoids the legacy MKL-only decode provider and keeps all KV
            # storage session-owned. A generated host can bind persistent FP32
            # views instead of materializing these diagnostic Python views.
            key_history = bf16_to_f32(
                self.k_cache[layer][:, : self.position + 1]
            )
            value_history = bf16_to_f32(
                self.v_cache[layer][:, : self.position + 1]
            )
            attended = self.attention(
                query, key_history, value_history, False
            )
            attended = np.ascontiguousarray(
                attended.transpose(1, 0, 2).reshape(1, self.width)
            )
            hidden = self.k.residual(
                hidden, self.linear(attended, prefix + ".self_attention.o_proj.weight")
            )
            normalized = self.k.rmsnorm(
                hidden, self.w.get(prefix + ".cross_norm.weight"), self.eps
            )
            query = self._cross_query(normalized, layer)
            attended = self.attention(
                query, self.cross_key[layer], self.cross_value[layer], False
            )
            attended = np.ascontiguousarray(
                attended.transpose(1, 0, 2).reshape(1, self.width)
            )
            cross_output = self.linear(
                attended, prefix + ".cross_attention.o_proj.weight"
            )
            hidden = self._finish_block(hidden, cross_output, layer)
        self.position += 1
        hidden = self.k.rmsnorm(
            hidden, self.w.get("transf_decoder._decoder.final_norm.weight"), self.eps
        )
        return self.k.gemm(
            hidden,
            self.w.raw_bf16("transf_decoder._decoder.embedding.token_embedding.weight"),
        )[0]


def run_compound_blocks(
    weights: BumpWeights, kernels: Kernels, fixture,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]], float, int]:
    """Run the allocation-explicit compound decoder provider for all layers."""
    config = weights.config
    width = int(config.get("decoder_hidden_size", 1024))
    intermediate = int(config.get("decoder_intermediate_size", 3072))
    heads = int(config.get("decoder_num_heads", 8))
    kv_heads = int(config.get("decoder_num_kv_heads", 4))
    head_dim = int(config.get("decoder_head_dim", 128))
    layers = int(config.get("decoder_num_layers", 4))
    epsilon = float(config.get("rms_eps", 2.44140625e-10))
    rope_theta = float(config.get("decoder_rope_theta", 10000.0))
    ids = np.asarray(fixture["decoder_input_ids"][0], dtype=np.int64)
    hidden = bf16_to_f32(
        weights.raw_bf16(
            "transf_decoder._decoder.embedding.token_embedding.weight"
        )[ids]
    )
    encoder = f32(fixture["encoder_bridge"][0])
    workspace_query = (
        kernels.engine.
        audio_transformer_decoder_block_pytorch_bf16_storage_workspace_bytes
    )
    workspace_query.argtypes = [ctypes.c_int] * 7
    workspace_query.restype = ctypes.c_size_t
    provider = (
        kernels.engine.
        audio_transformer_decoder_block_pytorch_bf16_storage_workspace
    )
    provider.argtypes = (
        [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)] +
        [ctypes.c_void_p] * 18 +
        [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_size_t] +
        [ctypes.c_int] * 7 +
        [ctypes.c_float, ctypes.c_float, ctypes.c_int]
    )
    provider.restype = ctypes.c_int
    workspace_bytes = int(workspace_query(
        ids.size, encoder.shape[0], width, intermediate,
        heads, kv_heads, head_dim,
    ))
    if workspace_bytes <= 0:
        raise RuntimeError("compound decoder provider returned no workspace")
    workspace = np.empty(workspace_bytes, dtype=np.uint8)
    output = np.empty_like(hidden)
    comparisons: list[dict[str, object]] = []
    started = time.perf_counter()
    for layer in range(layers):
        prefix = f"transf_decoder._decoder.layers.{layer}"
        names = [
            prefix + ".self_norm.weight",
            prefix + ".self_attention.q_proj.weight",
            prefix + ".self_attention.k_proj.weight",
            prefix + ".self_attention.v_proj.weight",
            prefix + ".self_attention.q_norm.weight",
            prefix + ".self_attention.k_norm.weight",
            prefix + ".self_attention.o_proj.weight",
            prefix + ".cross_norm.weight",
            prefix + ".cross_attention.q_proj.weight",
            prefix + ".cross_attention.k_proj.weight",
            prefix + ".cross_attention.v_proj.weight",
            prefix + ".cross_attention.q_norm.weight",
            prefix + ".cross_attention.k_norm.weight",
            prefix + ".cross_attention.o_proj.weight",
            prefix + ".ffn_norm.weight",
            prefix + ".ffn.gate_proj.weight",
            prefix + ".ffn.up_proj.weight",
            prefix + ".ffn.down_proj.weight",
        ]
        raw_weights = [weights.raw_bf16(name) for name in names]
        status = int(provider(
            f32p(hidden), f32p(encoder),
            *(ctypes.c_void_p(value.ctypes.data) for value in raw_weights),
            f32p(output), ctypes.c_void_p(workspace.ctypes.data), workspace_bytes,
            ids.size, encoder.shape[0], width, intermediate,
            heads, kv_heads, head_dim, ctypes.c_float(epsilon),
            ctypes.c_float(rope_theta), 0,
        ))
        expected = f32(fixture[f"decoder_module__layers__{layer}"][0])
        comparisons.append({
            "layer": layer,
            "status": status,
            **compare(output, expected),
        })
        hidden, output = output, hidden
    elapsed = time.perf_counter() - started
    hidden = kernels.rmsnorm(
        hidden,
        weights.get("transf_decoder._decoder.final_norm.weight"),
        epsilon,
    )
    logits = kernels.gemm(
        hidden,
        weights.raw_bf16(
            "transf_decoder._decoder.embedding.token_embedding.weight"
        ),
    )
    return hidden, logits, comparisons, elapsed, workspace_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--audio-lib", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compound-provider", action="store_true",
        help="run the caller-workspace compound decoder block provider",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    weights = BumpWeights(args.model)
    kernels = Kernels(args.engine, args.audio_lib)
    fixture = np.load(args.reference)
    session = DecoderSession(weights, kernels, fixture)
    compound: list[dict[str, object]] = []
    compound_elapsed = 0.0
    compound_workspace = 0
    if args.compound_provider:
        _hidden, logits, compound, compound_elapsed, compound_workspace = (
            run_compound_blocks(weights, kernels, fixture)
        )
    else:
        _hidden, logits = session.run()
    logits_comparison = compare(logits, fixture["forced_prompt_logits"][0])
    report = {
        "schema": "cke.cohere_asr_v2.decoder_xray.v1",
        "status": "pass" if (
            logits_comparison["finite"] and
            all(row["finite"] for row in session.stages) and
            all(row["status"] == 0 and row["bit_exact"] for row in compound)
        ) else "fail",
        "scope": (
            "CKE Nano compound-provider forced-history decoder"
            if args.compound_provider else
            "CKE Nano forced-history decoder over pinned encoder bridge"
        ),
        "model": {"weights": identity(weights.path), "manifest": identity(weights.manifest_path)},
        "runtime": kernels.provenance(),
        "reference": {
            "tensors": identity(args.reference),
            "report": identity(args.reference_report),
        },
        "stages": session.stages,
        "compound_layers": compound,
        "compound_execution": {
            "seconds": compound_elapsed,
            "workspace_bytes": compound_workspace,
        },
        "logits": logits_comparison,
        "first_non_bit_exact_stage": next(
            (row["stage"] for row in session.stages if not row["bit_exact"]), None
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
