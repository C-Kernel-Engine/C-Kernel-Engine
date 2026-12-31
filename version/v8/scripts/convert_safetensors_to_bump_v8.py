#!/usr/bin/env python3
from __future__ import annotations

"""Convert HF safetensors language weights into v8 BUMPWGT5 artifacts.

This is a BUMP-first importer.  GGUF and safetensors are source formats; CK
runtime consumes weights.bump + sidecars.  Supported targets map source tensor
names into CK-internal manifest names so existing v8 IR/codegen can consume
safetensors and GGUF through the same BUMP runtime contract.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nemotron_schedule_v8 import backbone_layers, mixed_weights
from strict_json_v8 import load_unique_json
from convert_gguf_to_bump_v8 import (  # type: ignore
    BUMP_META_FOOTER_MAGIC,
    BUMP_VERSION_V5,
    CACHE_ALIGN,
    CK_DT_BF16,
    CK_DT_FP16,
    CK_DT_FP32,
    CK_DT_NVFP4,
    DATA_START,
    EXT_METADATA_SIZE,
    HEADER_SIZE,
    _canonical_json_bytes,
    _inject_runtime_config_defaults,
    apply_model_contract_overrides,
    build_bumpv5_metadata,
    build_qwen35_execution_plan,
    calculate_manifest_hash,
    calculate_metadata_hash,
    calculate_template_hash,
    inspect_tokenizer_json,
    load_template_for_arch,
    load_tokenizer_json,
    _apply_tokenizer_contract_overrides,
    write_bumpv5_footer,
)


def _effective_attention_scale(
    head_dim: int,
    rope_scaling: dict[str, Any] | None = None,
) -> float:
    if head_dim <= 0:
        raise ValueError("attention head_dim must be positive")
    scale = 1.0 / math.sqrt(float(head_dim))
    rope = rope_scaling if isinstance(rope_scaling, dict) else {}
    rope_type = str(rope.get("rope_type") or rope.get("type") or "default").lower()
    mscale_all_dim = float(rope.get("mscale_all_dim") or 0.0)
    factor = float(rope.get("factor") or 1.0)
    if rope_type not in {"default", "none"} and mscale_all_dim and factor > 1.0:
        mscale = 0.1 * mscale_all_dim * math.log(factor) + 1.0
        scale *= mscale * mscale
    return scale

DTYPE_TO_CK = {
    "F32": ("fp32", CK_DT_FP32, 4),
    "BF16": ("bf16", CK_DT_BF16, 2),
    "F16": ("fp16", CK_DT_FP16, 2),
    "float32": ("fp32", CK_DT_FP32, 4),
    "bfloat16": ("bf16", CK_DT_BF16, 2),
    "float16": ("fp16", CK_DT_FP16, 2),
    # BUMP's fixed dtype byte has no integer metadata code. Small control
    # tensors retain their exact i64 payload and are identified by the v5
    # manifest entry, as tokenizer i32/u8 sidecars already are.
    "I64": ("i64", CK_DT_FP32, 8),
}

SAFETENSORS_CK_MAP_PATH = SCRIPT_DIR.parent / "model_maps" / "safetensors_ck_map.json"
_SAFETENSORS_CK_MAP_CACHE: dict[str, Any] | None = None


def align_up(n: int, a: int = CACHE_ALIGN) -> int:
    return ((int(n) + int(a) - 1) // int(a)) * int(a)


@dataclass(frozen=True)
class TensorRef:
    ck_name: str
    source_names: tuple[str, ...]
    dtype: str | None = None
    role: str | None = None
    synth: str | None = None
    shape: tuple[int, ...] | None = None
    transform: str | None = None
    verified_duplicates: tuple[str, ...] = ()


@dataclass
class HeaderTensor:
    name: str
    dtype: str
    shape: list[int]
    shard: Path


class HashingWriter:
    def __init__(self, f):
        self.f = f
        self.h = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes) -> None:
        self.f.write(data)
        self.h.update(data)
        self.bytes_written += len(data)

    def digest(self) -> bytes:
        return self.h.digest()


def _load_safetensors_headers(model_dir: Path) -> dict[str, HeaderTensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise SystemExit("safetensors package is required") from exc

    index = model_dir / "model.safetensors.index.json"
    weight_map = None
    if index.exists():
        try:
            data = load_unique_json(index)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map or not all(
            isinstance(shard, str) and shard for shard in weight_map.values()
        ):
            raise SystemExit(f"{index}: expected a nonempty tensor-to-shard weight_map")
        files = sorted({model_dir / shard for shard in weight_map.values()})
    else:
        canonical = model_dir / "model.safetensors"
        # Auxiliary safetensors files can contain calibration scales or other
        # publisher metadata rather than model parameters. A canonical
        # unsharded model file is authoritative; multi-file checkpoints must
        # provide an index instead of relying on an ambiguous directory glob.
        candidates = sorted(model_dir.glob("*.safetensors"))
        if canonical.is_file():
            files = [canonical]
        elif len(candidates) == 1:
            files = candidates
        elif len(candidates) > 1:
            raise SystemExit(
                "Ambiguous safetensors checkpoint without "
                "model.safetensors.index.json: found multiple files ("
                + ", ".join(path.name for path in candidates)
                + "). Add an explicit weight_map; auxiliary safetensors are "
                "not implicitly model weights."
            )
        else:
            files = []
    if not files:
        raise SystemExit(f"No safetensors files found in {model_dir}")

    out: dict[str, HeaderTensor] = {}
    for shard in files:
        if not shard.is_file():
            raise SystemExit(f"Missing checkpoint shard: {shard}")
        # Reading header metadata needs no PyTorch tensor allocation.
        with safe_open(shard, framework="np") as sf:
            for key in sf.keys():
                if key in out:
                    raise SystemExit(f"Duplicate tensor {key!r} in {out[key].shard} and {shard}")
                sl = sf.get_slice(key)
                out[key] = HeaderTensor(key, str(sl.get_dtype()), [int(x) for x in sl.get_shape()], shard)

    if weight_map is not None:
        for key, name in weight_map.items():
            if key not in out:
                raise SystemExit(f"{index}: tensor {key!r} missing from {name}")
            if out[key].shard != model_dir / name:
                raise SystemExit(f"{index}: tensor {key!r} assigned to {name}, found in {out[key].shard}")
        extras = out.keys() - weight_map.keys()
        if extras:
            key = min(extras)
            raise SystemExit(f"{index}: unindexed tensor {key!r} in {out[key].shard}")
    return out


def _load_tensor(model_dir: Path, headers: dict[str, HeaderTensor], name: str):
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise SystemExit("safetensors package is required") from exc
    h = headers[name]
    with safe_open(h.shard, framework="pt") as sf:
        return sf.get_tensor(name).detach().cpu().contiguous()


def _torch_to_bytes(t, dtype_policy: str) -> tuple[bytes, str, list[int]]:
    import torch

    shape = [int(x) for x in t.shape]
    if dtype_policy == "i64":
        arr = t.to(dtype=torch.int64).numpy().astype(np.int64, copy=False)
        return arr.tobytes(order="C"), "i64", shape
    if dtype_policy == "fp32":
        arr = t.to(dtype=torch.float32).numpy().astype(np.float32, copy=False)
        return arr.tobytes(order="C"), "fp32", shape
    if dtype_policy == "bf16":
        u16 = t.to(dtype=torch.bfloat16).view(torch.uint16).numpy()
        return u16.tobytes(order="C"), "bf16", shape
    if dtype_policy == "fp16":
        u16 = t.to(dtype=torch.float16).view(torch.uint16).numpy()
        return u16.tobytes(order="C"), "fp16", shape
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes(order="C"), "bf16", shape
    if t.dtype == torch.float16:
        return t.numpy().view(np.uint16).tobytes(order="C"), "fp16", shape
    arr = t.to(dtype=torch.float32).numpy().astype(np.float32, copy=False)
    return arr.tobytes(order="C"), "fp32", shape


def _dtype_code(dtype_name: str) -> int:
    if dtype_name == "fp32":
        return CK_DT_FP32
    if dtype_name == "bf16":
        return CK_DT_BF16
    if dtype_name == "fp16":
        return CK_DT_FP16
    if dtype_name == "nvfp4":
        return CK_DT_NVFP4
    if dtype_name == "i64":
        return CK_DT_FP32
    raise ValueError(f"unsupported dtype {dtype_name}")


def _nvfp4_pack_tensors(weight, scale) -> tuple[bytes, list[int]]:
    """Repack compressed-tensors NVFP4 into CK's 64-value block ABI."""
    import torch

    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise SystemExit(
            f"NVFP4 packed weight must be rank-2 U8, got {weight.dtype} {tuple(weight.shape)}"
        )
    if scale.dtype != torch.float8_e4m3fn:
        raise SystemExit("NVFP4 local scale must use E4M3FN storage")
    if weight.shape[0] <= 0 or weight.shape[1] <= 0 or weight.shape[1] % 32:
        raise SystemExit("NVFP4 requires nonempty rows and input width divisible by 64")
    if scale.ndim != 2 or tuple(scale.shape) != (
        int(weight.shape[0]), int(weight.shape[1]) // 8,
    ):
        raise SystemExit(
            "NVFP4 scale must provide one E4M3 value per 16 weights: "
            f"weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
        )
    # E4M3FN 0x7f is NaN. Only signed zero may have the sign bit set.
    codes = scale.contiguous().view(torch.uint8)
    if torch.any((codes >= 0x7F) & (codes != 0x80)):
        raise SystemExit("NVFP4 local scale must be finite and nonnegative")

    rows = int(weight.shape[0])
    blocks16 = int(scale.shape[1])
    packed16 = weight.reshape(rows, blocks16, 8)
    nibbles = torch.stack(
        (packed16 & 0x0F, packed16 >> 4), dim=-1
    ).reshape(rows, blocks16, 16)
    canonical_pairs = (
        nibbles[:, :, :8] | (nibbles[:, :, 8:] << 4)
    ).to(torch.uint8)
    scale_codes = codes & 0x7F
    blocks64 = blocks16 // 4
    output = torch.cat(
        (
            scale_codes.reshape(rows, blocks64, 4),
            canonical_pairs.reshape(rows, blocks64, 32),
        ),
        dim=-1,
    ).contiguous()
    return output.numpy().tobytes(order="C"), [rows, blocks64 * 64]


def _header_dtype_to_ck(dtype: str) -> tuple[str, int]:
    row = DTYPE_TO_CK.get(str(dtype))
    if row:
        return row[0], row[2]
    return "fp32", 4


def _synth_bytes(kind: str, shape: tuple[int, ...], dtype_policy: str) -> tuple[bytes, str, list[int]]:
    n = int(np.prod(shape, dtype=np.int64))
    if kind == "zeros_fp32":
        return np.zeros(n, dtype=np.float32).tobytes(), "fp32", list(shape)
    if kind == "ones_fp32":
        return np.ones(n, dtype=np.float32).tobytes(), "fp32", list(shape)
    raise ValueError(f"unknown synth tensor kind {kind}")


def _hf_config(model_dir: Path) -> dict[str, Any]:
    p = model_dir / "config.json"
    if not p.exists():
        raise SystemExit(f"Missing config.json in {model_dir}")
    return json.loads(p.read_text(encoding="utf-8"))


def _positive_int_field(value: Any, label: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"RWKV-7 {label} must be a positive integer") from None
    if (
        isinstance(value, bool)
        or not math.isfinite(numeric)
        or int(numeric) != numeric
        or int(numeric) <= 0
    ):
        raise SystemExit(f"RWKV-7 {label} must be a positive integer")
    return int(numeric)


def _rwkv7_release_context(model_dir: Path) -> tuple[int, str] | None:
    """Read the trained context capacity from HF release metadata."""
    path = model_dir / "release-manifest.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"RWKV-7 release-manifest.json is unreadable: {exc}") from None
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    identity = payload.get("identity") if isinstance(payload.get("identity"), dict) else {}
    for label, value in (
        ("release-manifest.metadata.context_length", metadata.get("context_length")),
        (
            "release-manifest.identity.training_context_length",
            identity.get("training_context_length"),
        ),
    ):
        if value is None:
            continue
        return _positive_int_field(value, label), label
    return None


def _rwkv7_hard_context_limit(arch: str) -> int | None:
    """Read the circuit-declared hard context ceiling for RWKV-7."""
    template_name = str(
        _safetensors_arch_contract(arch).get("template") or arch
    ).strip()
    if not template_name:
        return None
    path = REPO_ROOT / "version" / "v8" / "circuits" / f"{template_name}.json"
    if not path.exists():
        return None
    try:
        circuit = load_unique_json(path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"RWKV-7 circuit is unreadable ({path}): {exc}") from None
    contract = circuit.get("contract")
    defaults = contract.get("runtime_defaults") if isinstance(contract, dict) else None
    if not isinstance(defaults, dict) or defaults.get("hard_context_limit") is None:
        return None
    return _positive_int_field(
        defaults.get("hard_context_limit"), "circuit hard_context_limit"
    )


def _rwkv7_resolve_context(
    model_dir: Path,
    text: dict[str, Any],
    hf: dict[str, Any],
    arch: str,
) -> tuple[int, str, int | None]:
    """Resolve the trained context capacity without guessing.

    Precedence: agreeing checkpoint config fields, then HF release metadata.
    A conflict or an entirely missing declaration is a hard failure.
    """
    declared_context: dict[str, int] = {}
    for key in ("inference_ctx_len", "context_length", "max_position_embeddings"):
        raw_value = text.get(key)
        if raw_value is None:
            raw_value = hf.get(key)
        if raw_value is None:
            continue
        declared_context[key] = _positive_int_field(raw_value, f"config field {key}")
    distinct = sorted(set(declared_context.values()))
    if len(distinct) > 1:
        raise SystemExit(
            "RWKV-7 checkpoint config declares conflicting context lengths: "
            f"{declared_context}"
        )
    if distinct:
        context_length = distinct[0]
        context_source = f"config:{next(iter(declared_context))}"
    else:
        release = _rwkv7_release_context(model_dir)
        if release is None:
            raise SystemExit(
                "RWKV-7 checkpoint declares no context length: config.json has no "
                "inference_ctx_len/context_length/max_position_embeddings and "
                "release-manifest.json is missing or has no context metadata. "
                "Refusing to guess a capacity."
            )
        context_length, context_source = release
    hard_limit = _rwkv7_hard_context_limit(arch)
    if hard_limit is not None and context_length > hard_limit:
        raise SystemExit(
            f"RWKV-7 declared context {context_length} exceeds the circuit "
            f"hard_context_limit {hard_limit}"
        )
    return context_length, context_source, hard_limit


def _load_runtime_config_template(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if "config" in data and isinstance(data["config"], dict):
        return dict(data["config"])
    return dict(data)



def _load_safetensors_ck_map() -> dict[str, Any]:
    global _SAFETENSORS_CK_MAP_CACHE
    if _SAFETENSORS_CK_MAP_CACHE is not None:
        return _SAFETENSORS_CK_MAP_CACHE
    if not SAFETENSORS_CK_MAP_PATH.exists():
        _SAFETENSORS_CK_MAP_CACHE = {"version": 0, "architectures": {}}
        return _SAFETENSORS_CK_MAP_CACHE
    data = json.loads(SAFETENSORS_CK_MAP_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{SAFETENSORS_CK_MAP_PATH}: expected JSON object")
    archs = data.get("architectures")
    if archs is None:
        data["architectures"] = {}
    elif not isinstance(archs, dict):
        raise SystemExit(f"{SAFETENSORS_CK_MAP_PATH}: architectures must be an object")
    _SAFETENSORS_CK_MAP_CACHE = data
    return data


def _safetensors_arch_contract(arch: str) -> dict[str, Any]:
    contracts = _load_safetensors_ck_map().get("architectures") or {}
    row = contracts.get(str(arch or "").lower())
    return row if isinstance(row, dict) else {}


def _apply_linear_weight_runtime_config(
    config: dict[str, Any], contract: dict[str, Any], linear_weight_dtype: str
) -> None:
    """Apply precision-sensitive runtime policy declared by the model map."""
    policies = contract.get("runtime_config_by_linear_weight_dtype")
    if policies is None:
        return
    if not isinstance(policies, dict):
        raise SystemExit(
            f"{SAFETENSORS_CK_MAP_PATH}: runtime_config_by_linear_weight_dtype "
            "must be an object"
        )
    selected = policies.get(str(linear_weight_dtype))
    if selected is None:
        selected = policies.get("default")
    if not isinstance(selected, dict):
        raise SystemExit(
            f"{SAFETENSORS_CK_MAP_PATH}: no runtime configuration for "
            f"linear weight dtype {linear_weight_dtype!r}"
        )
    for key, value in selected.items():
        if not isinstance(key, str) or not key:
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: runtime configuration keys "
                "must be non-empty strings"
            )
        config[key] = value


def _apply_vision_numerics_profile(
    config: dict[str, Any], arch: str, profile: str
) -> None:
    if arch not in {"qwen3_vl_vision", "cohere_compass_vision"}:
        if profile != "pytorch_exact":
            raise SystemExit(
                f"--vision-numerics={profile} is only valid for a vision encoder"
            )
        return
    config["image_resize_rounding_policy"] = "ties_to_even"
    if profile == "pytorch_exact":
        config["vision_patch_frontend"] = "integrated_temporal2"
        config["vision_patch_projection_reduction_policy"] = (
            "pytorch_onednn_conv3d_exact"
        )
        config["vision_mrope_reduction_policy"] = "pytorch_mkl_exact"
        config["vision_layernorm_reduction_policy"] = "pytorch_welford_exact"
        config["vision_projection_reduction_policy"] = (
            "pytorch_onednn_brgemm_exact"
        )
        config["vision_attention_reduction_policy"] = "pytorch_amx_exact"
        config["vision_projector_activation_reduction_policy"] = (
            "pytorch_sleef_exact"
        )
        return
    config["vision_patch_frontend"] = "integrated_temporal2"
    config["vision_patch_projection_reduction_policy"] = "native_pair_dot"
    config["vision_mrope_reduction_policy"] = "portable_fp32_reference"
    config["vision_layernorm_reduction_policy"] = "pytorch_welford_exact"
    config["vision_projection_reduction_policy"] = "native_pair_dot"
    config["vision_attention_reduction_policy"] = "portable_tiled_sdpa"
    config["vision_projector_activation_reduction_policy"] = "portable_libm_erf"


def _contract_ignored_source_tensor(
    contract: dict[str, Any], name: str
) -> str | None:
    """Resolve artifact ownership exclusions from a safetensors model map."""
    rules = contract.get("ignored_source_tensors") or []
    if not isinstance(rules, list):
        raise SystemExit(
            f"{SAFETENSORS_CK_MAP_PATH}: ignored_source_tensors must be a list"
        )
    for rule in rules:
        if not isinstance(rule, dict):
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: ignored source rules must be objects"
            )
        reason = rule.get("reason")
        exact = rule.get("exact")
        prefix = rule.get("prefix")
        suffix = rule.get("suffix")
        if not isinstance(reason, str) or not reason:
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: ignored source rules require a reason"
            )
        selectors = int(exact is not None) + int(prefix is not None) + int(suffix is not None)
        if selectors != 1:
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: ignored source rules require "
                "exactly one of exact, prefix, or suffix"
            )
        if exact is not None and name == str(exact):
            return reason
        if prefix is not None and name.startswith(str(prefix)):
            return reason
        if suffix is not None and name.endswith(str(suffix)):
            return reason
    return None


def _contract_source_tensor_role(
    contract: dict[str, Any], name: str
) -> str | None:
    """Classify an owned source tensor using an explicit model-map rule.

    Safetensors is a tensor container, not a promise that every entry is a
    trainable weight.  Importers therefore must not infer ownership from the
    file extension or a broad namespace alone.  The architecture contract
    declares which tensor-name forms are inference inputs and what role each
    form has; unfamiliar entries fail closed in the architecture mapper.
    """
    rules = contract.get("source_tensor_roles") or []
    if not isinstance(rules, list):
        raise SystemExit(
            f"{SAFETENSORS_CK_MAP_PATH}: source_tensor_roles must be a list"
        )
    for rule in rules:
        if not isinstance(rule, dict):
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: source tensor role rules must be objects"
            )
        role = rule.get("role")
        exact = rule.get("exact")
        prefix = rule.get("prefix")
        suffix = rule.get("suffix")
        if role not in {"parameter", "inference_buffer", "linear_weight"}:
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: source tensor role rules require "
                "role parameter, inference_buffer, or linear_weight"
            )
        selectors = int(exact is not None) + int(prefix is not None) + int(suffix is not None)
        if selectors != 1:
            raise SystemExit(
                f"{SAFETENSORS_CK_MAP_PATH}: source tensor role rules require "
                "exactly one of exact, prefix, or suffix"
            )
        if exact is not None and name == str(exact):
            return str(role)
        if prefix is not None and name.startswith(str(prefix)):
            return str(role)
        if suffix is not None and name.endswith(str(suffix)):
            return str(role)
    return None


def _shape_symbol_value(name: str, config: dict[str, Any]) -> int:
    key = str(name)
    if key == "embed_dim":
        return int(config.get("embed_dim") or config.get("hidden_size") or 0)
    if key == "intermediate_size":
        return int(config.get("intermediate_size") or 0)
    if key == "q_dim":
        return int(config.get("num_heads") or config.get("num_attention_heads") or 0) * int(config.get("head_dim") or 0)
    if key == "kv_dim":
        return int(config.get("num_kv_heads") or config.get("num_key_value_heads") or config.get("num_heads") or 0) * int(config.get("head_dim") or 0)
    if key.isdigit():
        return int(key)
    raise SystemExit(f"Unsupported safetensors map shape symbol: {key}")


def _shape_from_spec(spec: Any, config: dict[str, Any]) -> tuple[int, ...]:
    if spec is None:
        return ()
    if not isinstance(spec, list):
        raise SystemExit(f"safetensors map shape must be a list, got {type(spec).__name__}")
    dims: list[int] = []
    for item in spec:
        if isinstance(item, int):
            dims.append(int(item))
            continue
        text = str(item).strip()
        if "*" in text:
            total = 1
            for part in text.split("*"):
                total *= _shape_symbol_value(part.strip(), config)
            dims.append(total)
        else:
            dims.append(_shape_symbol_value(text, config))
    return tuple(dims)


def _first_existing_from_patterns(headers: dict[str, HeaderTensor], patterns: Iterable[str], layer: int | None = None) -> str | None:
    for pattern in patterns:
        name = str(pattern)
        if layer is not None:
            name = name.replace("{L}", str(layer))
        if name in headers:
            return name
    return None


def _refs_from_safetensors_contract(arch: str, config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef] | None:
    contract = _safetensors_arch_contract(arch)
    refs_spec = contract.get("tensor_refs") if isinstance(contract, dict) else None
    if not isinstance(refs_spec, list):
        return None
    num_layers = int(config.get("num_layers") or config.get("num_hidden_layers") or 0)
    refs: list[TensorRef] = []
    for spec in refs_spec:
        if not isinstance(spec, dict):
            raise SystemExit(f"{SAFETENSORS_CK_MAP_PATH}: tensor_refs entries must be objects")
        target = str(spec.get("target") or "")
        if not target:
            raise SystemExit(f"{SAFETENSORS_CK_MAP_PATH}: tensor_refs entry missing target")
        layers: list[int | None]
        if "{L}" in target:
            layers = list(range(num_layers))
        else:
            layers = [None]
        for layer in layers:
            ck_name = target.replace("{L}", str(layer)) if layer is not None else target
            dtype = spec.get("dtype")
            dtype = str(dtype) if dtype is not None else None
            role = spec.get("role")
            role = str(role) if role is not None else None
            transform = spec.get("transform")
            transform = str(transform) if transform is not None else None
            synth = spec.get("synth")
            synth = str(synth) if synth is not None else None
            shape = (
                _shape_from_spec(spec.get("shape"), config)
                if spec.get("shape") is not None
                else None
            )
            sources_raw = spec.get("sources") or []
            if isinstance(sources_raw, str):
                sources_raw = [sources_raw]
            if not isinstance(sources_raw, list):
                raise SystemExit(f"{SAFETENSORS_CK_MAP_PATH}: sources for {ck_name} must be a list")
            if synth:
                refs.append(TensorRef(ck_name, (), dtype=dtype, role=role, synth=synth, shape=shape, transform=transform))
                continue
            combine_mode = str(spec.get("combine") or "").strip().lower()
            if combine_mode in {"concat", "concat_or_single"}:
                named_sources = [str(src).replace("{L}", str(layer)) if layer is not None else str(src) for src in sources_raw]
                if combine_mode == "concat_or_single" and named_sources and named_sources[0] in headers:
                    refs.append(TensorRef(ck_name, (named_sources[0],), dtype=dtype, role=role, transform=transform))
                    continue
                concat_sources = named_sources[1:] if combine_mode == "concat_or_single" else named_sources
                missing = [name for name in concat_sources if name not in headers]
                if missing or not concat_sources:
                    raise SystemExit(f"Missing required safetensors tensor for {ck_name}: tried {named_sources}")
                refs.append(
                    TensorRef(
                        ck_name,
                        tuple(concat_sources),
                        dtype=dtype,
                        role=role,
                        shape=shape,
                        transform=transform,
                    )
                )
                continue
            found = _first_existing_from_patterns(headers, (str(x) for x in sources_raw), layer)
            if found is not None:
                if getattr(headers[found], "dtype", None) in spec.get("preserve_source_dtypes", []):
                    dtype = "preserve"
                refs.append(TensorRef(ck_name, (found,), dtype=dtype, role=role, transform=transform))
                continue
            fallback = spec.get("fallback_synth")
            if fallback:
                refs.append(TensorRef(ck_name, (), dtype=dtype, role=role, synth=str(fallback), shape=shape, transform=transform))
                continue
            if bool(spec.get("optional", False)):
                continue
            raise SystemExit(f"Missing required safetensors tensor for {ck_name}: tried {sources_raw}")
    return refs

def _gemma4_text_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    num_layers = int(config.get("num_layers") or config.get("num_hidden_layers") or 0)
    embed_dim = int(config.get("embed_dim") or config.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or 0)
    per_layer_dim = int(config.get("per_layer_dim") or 0)
    if num_layers <= 0 or embed_dim <= 0 or intermediate <= 0:
        raise SystemExit("Gemma4 config missing num_layers/embed_dim/intermediate_size")
    if per_layer_dim <= 0:
        # HF tensor shape is [vocab, layers, per_layer_dim] or equivalent in current checkpoints.
        h = headers.get("model.language_model.per_layer_projection_norm.weight")
        if h and h.shape:
            per_layer_dim = int(h.shape[-1])
        else:
            raise SystemExit("Gemma4 config missing per_layer_dim and cannot infer it")
        config["per_layer_dim"] = per_layer_dim

    refs: list[TensorRef] = [
        TensorRef("token_emb", ("model.language_model.embed_tokens.weight",)),
        TensorRef("per_layer_token_emb", ("model.language_model.embed_tokens_per_layer.weight",)),
        TensorRef("per_layer_model_proj", ("model.language_model.per_layer_model_projection.weight",)),
        TensorRef("per_layer_proj_norm", ("model.language_model.per_layer_projection_norm.weight",), dtype="fp32"),
        TensorRef("rope_freqs", (), dtype="fp32", synth="ones_fp32", shape=(int(config.get("max_rotary_dim") or config.get("rotary_dim") or 256),)),
    ]
    for layer in range(num_layers):
        p = f"model.language_model.layers.{layer}"
        refs.extend([
            TensorRef(f"layer.{layer}.ln1_gamma", (f"{p}.input_layernorm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.ln2_gamma", (f"{p}.pre_feedforward_layernorm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.post_attention_norm", (f"{p}.post_attention_layernorm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.post_ffn_norm", (f"{p}.post_feedforward_layernorm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.wq", (f"{p}.self_attn.q_proj.weight",)),
            TensorRef(f"layer.{layer}.bq", (), dtype="fp32", synth="zeros_fp32", shape=(int(config.get("layer_q_dim", [embed_dim])[layer]) if isinstance(config.get("layer_q_dim"), list) else embed_dim,)),
            TensorRef(f"layer.{layer}.q_norm", (f"{p}.self_attn.q_norm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.wk", (f"{p}.self_attn.k_proj.weight",)),
            TensorRef(f"layer.{layer}.bk", (), dtype="fp32", synth="zeros_fp32", shape=(int(config.get("layer_kv_dim", [embed_dim])[layer]) if isinstance(config.get("layer_kv_dim"), list) else int(config.get("num_key_value_heads", config.get("num_kv_heads", 2))) * int(config.get("head_dim", 256)),)),
            TensorRef(f"layer.{layer}.k_norm", (f"{p}.self_attn.k_norm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.wv", (f"{p}.self_attn.v_proj.weight",)),
            TensorRef(f"layer.{layer}.bv", (), dtype="fp32", synth="zeros_fp32", shape=(int(config.get("layer_kv_dim", [embed_dim])[layer]) if isinstance(config.get("layer_kv_dim"), list) else int(config.get("num_key_value_heads", config.get("num_kv_heads", 2))) * int(config.get("head_dim", 256)),)),
            TensorRef(f"layer.{layer}.wo", (f"{p}.self_attn.o_proj.weight",)),
            TensorRef(f"layer.{layer}.bo", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
            TensorRef(f"layer.{layer}.w1", (f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight")),
            TensorRef(f"layer.{layer}.b1", (), dtype="fp32", synth="zeros_fp32", shape=(2 * intermediate,)),
            TensorRef(f"layer.{layer}.w2", (f"{p}.mlp.down_proj.weight",)),
            TensorRef(f"layer.{layer}.b2", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
            TensorRef(f"layer.{layer}.per_layer_inp_gate", (f"{p}.per_layer_input_gate.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.per_layer_proj", (f"{p}.per_layer_projection.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.per_layer_post_norm", (f"{p}.post_per_layer_input_norm.weight",), dtype="fp32"),
            TensorRef(f"layer.{layer}.layer_output_scale", (f"{p}.layer_scalar",), dtype="fp32"),
        ])
    refs.extend([
        TensorRef("final_ln_weight", ("model.language_model.norm.weight",), dtype="fp32"),
        TensorRef("final_ln_bias", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
    ])
    if "model.language_model.lm_head.weight" in headers:
        refs.append(TensorRef("output.weight", ("model.language_model.lm_head.weight",)))
    elif "lm_head.weight" in headers:
        refs.append(TensorRef("output.weight", ("lm_head.weight",)))
    return refs


def _scaled_fp8_moe_refs(
    layer: int, prefix: str, headers: dict[str, HeaderTensor], *,
    experts: int, width: int, expert_width: int,
) -> list[TensorRef]:
    mlp = f"{prefix}.mlp"
    result = []
    for role, source in (
        ("moe_router", "gate.weight"),
        ("moe_shared_gate", "shared_expert.gate_proj.weight"),
        ("moe_shared_up", "shared_expert.up_proj.weight"),
        ("moe_shared_down", "shared_expert.down_proj.weight"),
        ("moe_shared_router", "shared_expert_gate.weight"),
    ):
        key = _require_existing(headers, (f"{mlp}.{source}",), f"layer {layer} {role}")
        result.append(TensorRef(f"layer.{layer}.{role}", (key,)))

    for projection, shape in (("gate", (expert_width, width)), ("up", (expert_width, width)),
                              ("down", (width, expert_width))):
        names = []
        for index in range(experts):
            key = f"{mlp}.experts.{index}.{projection}_proj.weight"
            names.extend((_require_existing(headers, (key,), key),
                          _require_existing(headers, (key + "_scale_inv",), key + "_scale_inv")))
        result.append(TensorRef(f"layer.{layer}.moe_expert_{projection}", tuple(names),
                                dtype="bf16", shape=(experts, *shape),
                                transform="block_scaled_e4m3fn_bf16"))
    return result


def packed_weight_bytes(shape, dtype):
    block, size = {"F32": (1, 4), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q8_K": (256, 292)}[dtype]
    if shape[-1] % block:
        raise ValueError(f"{dtype} requires complete {block}-element rows")
    return math.prod(shape) // block * size


def _packed_half_scale(x):
    with np.errstate(over="ignore"):
        s = x.astype("<f2")
    s[(s == 0) & (x > 0)] = np.finfo(np.float16).smallest_subnormal
    if not np.isfinite(s).all():
        raise ValueError("unrepresentable packed scale")
    return s


def pack_weight_rows(a, dtype):
    """Encode complete rows for checked F32, Q8_0 and Q4_K weight slots."""
    if dtype == "F32":
        return a
    size = packed_weight_bytes(a.shape, dtype)
    if dtype == "Q8_0":
        x = a.reshape(-1, 32)
        scale = _packed_half_scale(np.abs(x).max(axis=1, keepdims=True)/127)
        out = np.empty((size//34, 34), "u1")
        out[:, :2] = scale.view("u1")
        out[:, 2:] = np.rint(x / np.where(scale == 0, 1, scale)).clip(-127, 127).astype("i1")
        return out
    # Eight affine groups per K block. Pack the upper two scale bits into the
    # first eight bytes, with the low nibbles of groups 4..7 sharing a byte.
    x = a.reshape(-1, 8, 32)
    lo = np.maximum(-x.min(axis=2), 0)
    scales = (np.maximum(x.max(axis=2), 0) + lo)/15
    out = np.empty((size//144, 144), "u1")

    def encode(values, offset):
        d = _packed_half_scale(values.max(axis=1, keepdims=True)/63)
        out[:, offset:offset+2] = d.view("u1")
        codes = np.rint(values/np.where(d == 0, 1, d)).clip(0, 63).astype("u1")
        out[:, 4+offset*2:8+offset*2] = codes[:, :4] | ((codes[:, 4:] >> 4) << 6)
        return codes, (codes*d.astype("f4"))[:, :, None]

    s, step = encode(scales, 0)
    m, bias = encode(lo, 2)
    out[:, 12:16] = (s[:, 4:] & 15) | (m[:, 4:] << 4)
    q = np.rint((x+bias)/np.where(step == 0, 1, step)).clip(0, 15).astype("u1")
    out[:, 16:] = (q[:, ::2] | (q[:, 1::2] << 4)).reshape(-1, 128)
    return out


def fp32_table(values):
    """Materialize fixed circuit constants as a dense FP32 tensor."""
    return np.asarray(values, dtype=np.float32)


def zero_table(rows: int, width: int):
    """Neutral FP32 table for an absent additive embedding component."""
    return np.zeros((rows, width), dtype=np.float32)


def is_causal_triangle(mask, size):
    """Check the legacy persisted mask before replacing it with key ranges."""
    return mask.shape == (1, 1, size, size) and np.array_equal(
        mask[0, 0], np.tri(size, dtype=np.float32))


def dense_checkpoint_reader(folder: Path):
    """Read named dense parameters through the converter's storage policies."""
    headers = _load_safetensors_headers(folder)

    def read(name: str, storage: str):
        policy, dtype = {"BF16": ("bf16", np.uint16), "F32": ("fp32", np.float32)}[storage]
        value = _load_tensor(folder, headers, name)
        if not value.is_floating_point():
            raise ValueError(f"expected floating point tensor {name}")
        payload, _, shape = _torch_to_bytes(value, policy)
        return np.frombuffer(payload, dtype=dtype).reshape(shape)

    return headers.keys(), read


def bf16_row_reader(folder: Path, *, fp32_suffixes: tuple[str, ...] = (), expand_e4m3=None):
    """Stream BF16 rows with optional FP32 exceptions and block-scaled E4M3 expansion."""
    headers = _load_safetensors_headers(folder)
    shards = {}
    for path in {item.shard for item in headers.values()}:
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            shards[path] = (8 + length, json.loads(f.read(length)))

    def raw_tensor(key, shape, storage, dtype):
        item = headers[key]
        base, tensors = shards[item.shard]
        start, end = tensors[key]["data_offsets"]
        if item.shape != shape or item.dtype != storage or end-start != np.dtype(dtype).itemsize*math.prod(shape):
            raise ValueError(f"unexpected {storage} layout for {key}")
        return np.memmap(item.shard, mode="r", offset=base+start, dtype=dtype, shape=tuple(shape))

    def read(key, shape):
        fp32 = key.endswith(fp32_suffixes)
        if expand_e4m3 is not None and not fp32 and headers[key].dtype == "F8_E4M3":
            if len(shape) != 2:
                raise ValueError("expected a block-scaled matrix")
            scales = raw_tensor(key+"_scale_inv", [(n+127)//128 for n in shape], "F32", "<f4")
            yield from expand_e4m3(raw_tensor(key, shape, "F8_E4M3", "u1"), scales)
            return
        storage, dtype = ("F32", "<f4") if fp32 else ("BF16", "<u2")
        raw = raw_tensor(key, shape, storage, dtype)
        for i in range(0, len(raw), 1024):
            batch = raw[i:i+1024]
            yield batch if fp32 else (batch.astype("<u4") << 16).view("<f4")

    return read


def pad_projection_channels(matrix, axis, width):
    """Zero-fill a checkpoint projection along the requested per-head axis."""
    padding = [(0, 0)] * matrix.ndim
    padding[axis] = (0, width - matrix.shape[axis])
    return np.pad(matrix, padding)


def collect_checkpoint_matrix(read, key, shape):
    """Join one streamed projection before splitting heads or packing an expert bank."""
    matrix = np.concatenate(list(read(key, shape)))
    if matrix.shape != tuple(shape) or matrix.dtype != "<f4":
        raise ValueError(f"invalid projection layout for {key}")
    return matrix


def _validate_tied_safetensors(first: HeaderTensor, second: HeaderTensor) -> None:
    """Some tied checkpoints serialize both names with identical payloads."""
    def span(stream, tensor):
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
        start, end = header[tensor.name]["data_offsets"]
        return 8 + header_size + start, end - start

    mismatch = f"Qwen3.5 declares tied embeddings but {second.name!r} differs from {first.name!r}"
    if (first.dtype, first.shape) != (second.dtype, second.shape):
        raise ValueError(mismatch)
    with first.shard.open("rb") as a, second.shard.open("rb") as b:
        offset_a, length_a = span(a, first)
        offset_b, length_b = span(b, second)
        if length_a != length_b:
            raise ValueError(mismatch)
        a.seek(offset_a)
        b.seek(offset_b)
        for offset in range(0, length_a, 4 << 20):
            count = min(4 << 20, length_a - offset)
            left, right = a.read(count), b.read(count)
            if len(left) != count or left != right:
                raise ValueError(mismatch)


def _qwen35_text_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    num_layers = int(config.get("num_layers") or config.get("num_hidden_layers") or text.get("num_hidden_layers") or 0)
    embed_dim = int(config.get("embed_dim") or config.get("hidden_size") or text.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or text.get("intermediate_size") or 0)
    num_heads = int(config.get("num_heads") or text.get("num_attention_heads") or 0)
    num_kv_heads = int(config.get("num_kv_heads") or text.get("num_key_value_heads") or 0)
    head_dim = int(config.get("head_dim") or text.get("head_dim") or (embed_dim // max(1, num_heads)))
    if num_layers <= 0 or embed_dim <= 0 or intermediate <= 0 or num_heads <= 0:
        raise SystemExit("Qwen3.5 config missing num_layers/embed_dim/intermediate_size/num_heads")

    embedding_names = (
        "model.language_model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
    )
    if all(name in headers for name in embedding_names):
        raise SystemExit("Ambiguous Qwen3.5 text tensor namespace: both token embeddings are present")
    embedding_name = _require_existing(headers, embedding_names, "token_emb")
    prefix = embedding_name.removesuffix("embed_tokens.weight")
    lm_heads = tuple(name for name in (
        "lm_head.weight", "model.language_model.lm_head.weight", "language_model.lm_head.weight",
    ) if name in headers)
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", True))
    if tied:
        for name in lm_heads:
            _validate_tied_safetensors(headers[embedding_name], headers[name])
    elif lm_heads and lm_heads != (f"{prefix}lm_head.weight",) and lm_heads != ("lm_head.weight",):
        raise ValueError(f"Ambiguous Qwen3.5 untied LM-head tensors: {', '.join(lm_heads)}")
    layer_types = list(config.get("layer_types") or text.get("layer_types") or [])
    if layer_types and len(layer_types) != num_layers:
        raise SystemExit(f"Qwen3.5 layer_types length {len(layer_types)} != num_layers {num_layers}")

    scaled_experts = config.get("moe_expert_source_format") == "block_scaled_e4m3fn_128"
    if scaled_experts:
        experts = int(config["num_experts"])
        expert_width = int(config["moe_intermediate_size"])

    refs: list[TensorRef] = [
        TensorRef("token_emb", (embedding_name,), verified_duplicates=lm_heads if tied else ()),
    ]

    for layer in range(num_layers):
        layer_prefix = f"{prefix}layers.{layer}"
        layer_type = str(layer_types[layer] if layer_types else ("full_attention" if (layer + 1) % 4 == 0 else "linear_attention"))
        refs.extend([
            TensorRef(f"layer.{layer}.attn_norm", (_require_existing(headers, (f"{layer_prefix}.input_layernorm.weight",), f"layer {layer} input norm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.post_attention_norm", (_require_existing(headers, (f"{layer_prefix}.post_attention_layernorm.weight",), f"layer {layer} post attention norm"),), dtype="fp32"),
        ])
        if scaled_experts:
            refs.extend(_scaled_fp8_moe_refs(
                layer, layer_prefix, headers, experts=experts, width=embed_dim, expert_width=expert_width,
            ))
        else:
            refs.extend([
                TensorRef(f"layer.{layer}.ffn_gate", (_require_existing(headers, (f"{layer_prefix}.mlp.gate_proj.weight",), f"layer {layer} gate_proj"),)),
                TensorRef(f"layer.{layer}.ffn_up", (_require_existing(headers, (f"{layer_prefix}.mlp.up_proj.weight",), f"layer {layer} up_proj"),)),
                TensorRef(f"layer.{layer}.ffn_down", (_require_existing(headers, (f"{layer_prefix}.mlp.down_proj.weight",), f"layer {layer} down_proj"),)),
            ])
        if layer_type in {"linear_attention", "recurrent"}:
            refs.extend([
                TensorRef(f"layer.{layer}.attn_qkv", (_require_existing(headers, (f"{layer_prefix}.linear_attn.in_proj_qkv.weight",), f"layer {layer} recurrent qkv"),)),
                TensorRef(f"layer.{layer}.attn_gate", (_require_existing(headers, (f"{layer_prefix}.linear_attn.in_proj_z.weight",), f"layer {layer} recurrent gate"),)),
                TensorRef(f"layer.{layer}.ssm_alpha", (_require_existing(headers, (f"{layer_prefix}.linear_attn.in_proj_a.weight",), f"layer {layer} recurrent alpha"),)),
                TensorRef(f"layer.{layer}.ssm_beta", (_require_existing(headers, (f"{layer_prefix}.linear_attn.in_proj_b.weight",), f"layer {layer} recurrent beta"),)),
                TensorRef(f"layer.{layer}.ssm_conv1d", (_require_existing(headers, (f"{layer_prefix}.linear_attn.conv1d.weight",), f"layer {layer} recurrent conv1d"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_dt_bias", (_require_existing(headers, (f"{layer_prefix}.linear_attn.dt_bias",), f"layer {layer} recurrent dt bias"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_a", (_require_existing(headers, (f"{layer_prefix}.linear_attn.A_log",), f"layer {layer} recurrent A_log"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_norm", (_require_existing(headers, (f"{layer_prefix}.linear_attn.norm.weight",), f"layer {layer} recurrent norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_out", (_require_existing(headers, (f"{layer_prefix}.linear_attn.out_proj.weight",), f"layer {layer} recurrent out"),)),
            ])
        elif layer_type == "full_attention":
            refs.extend([
                TensorRef(f"layer.{layer}.attn_q_gate", (_require_existing(headers, (f"{layer_prefix}.self_attn.q_proj.weight",), f"layer {layer} q_proj"),)),
                TensorRef(f"layer.{layer}.attn_k", (_require_existing(headers, (f"{layer_prefix}.self_attn.k_proj.weight",), f"layer {layer} k_proj"),)),
                TensorRef(f"layer.{layer}.attn_v", (_require_existing(headers, (f"{layer_prefix}.self_attn.v_proj.weight",), f"layer {layer} v_proj"),)),
                TensorRef(f"layer.{layer}.attn_output", (_require_existing(headers, (f"{layer_prefix}.self_attn.o_proj.weight",), f"layer {layer} o_proj"),)),
                TensorRef(f"layer.{layer}.attn_q_norm", (_require_existing(headers, (f"{layer_prefix}.self_attn.q_norm.weight",), f"layer {layer} q_norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.attn_k_norm", (_require_existing(headers, (f"{layer_prefix}.self_attn.k_norm.weight",), f"layer {layer} k_norm"),), dtype="fp32"),
            ])
        else:
            raise SystemExit(f"Unsupported Qwen3.5 layer_type at layer {layer}: {layer_type}")

    refs.append(TensorRef("final_ln_weight", (_require_existing(headers, (f"{prefix}norm.weight",), "final norm"),), dtype="fp32"))
    if lm_heads and not tied:
        refs.append(TensorRef("output.weight", (lm_heads[0],)))
    return refs


def _qwen35_architecture_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and preserve execution metadata shared by Qwen3.5-family checkpoints."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    vision = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
    num_layers = int(text.get("num_hidden_layers") or 0)
    hidden_size = int(text.get("hidden_size") or 0)
    intermediate_size = int(text.get("intermediate_size") or 0)
    num_heads = int(text.get("num_attention_heads") or 0)
    num_kv_heads = int(text.get("num_key_value_heads") or 0)
    head_dim = int(text.get("head_dim") or 0)
    if min(num_layers, hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim) <= 0:
        raise SystemExit("Qwen3.5 config missing required decoder dimensions")

    interval = int(text.get("full_attention_interval") or 4)
    if interval <= 0:
        raise SystemExit("Qwen3.5 full_attention_interval must be positive")
    layer_types = [str(value) for value in (text.get("layer_types") or [])]
    if not layer_types:
        layer_types = [
            "full_attention" if (layer + 1) % interval == 0 else "linear_attention"
            for layer in range(num_layers)
        ]
    if len(layer_types) != num_layers:
        raise SystemExit(
            f"Qwen3.5 layer_types length {len(layer_types)} != num_layers {num_layers}"
        )
    unsupported = sorted(set(layer_types) - {"linear_attention", "recurrent", "full_attention"})
    if unsupported:
        raise SystemExit(f"Unsupported Qwen3.5 layer types: {unsupported}")

    rope = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    partial_rotary_factor = float(
        rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))
    )
    rotary_width = int(head_dim * partial_rotary_factor)
    if rotary_width <= 0 or rotary_width > head_dim or rotary_width % 2:
        raise SystemExit(
            "Qwen3.5 partial rotary width must be positive, even, and no larger than head_dim"
        )
    sections = [int(value) for value in (rope.get("mrope_section") or [])]
    interleaved = bool(rope.get("mrope_interleaved", False))
    if sections and interleaved and 2 * sum(sections) != rotary_width:
        raise SystemExit(
            "Qwen3.5 interleaved M-RoPE sections must describe the configured rotary width"
        )

    mtp_layers = int(text.get("mtp_num_hidden_layers") or 0)
    has_vision = bool(vision) and not bool(config.get("language_model_only", False))
    return {
        "layer_types": layer_types,
        "layer_kinds": [
            "full_attention" if kind == "full_attention" else "recurrent"
            for kind in layer_types
        ],
        "full_attention_interval": interval,
        "rotary_dim": rotary_width,
        "mrope_sections": sections,
        "mrope_n_dims": rotary_width,
        "mrope_interleaved": interleaved,
        "has_vision_encoder": has_vision,
        "vision_arch": "qwen3_vl_vision" if has_vision else "",
        "vision_depth": int(vision.get("depth") or vision.get("num_hidden_layers") or 0),
        "vision_hidden_size": int(vision.get("hidden_size") or 0),
        "vision_output_size": int(vision.get("out_hidden_size") or hidden_size),
        "image_token_id": int(config.get("image_token_id") or 0),
        "video_token_id": int(config.get("video_token_id") or 0),
        "vision_start_token_id": int(config.get("vision_start_token_id") or 0),
        "vision_end_token_id": int(config.get("vision_end_token_id") or 0),
        "has_mtp_assistant": mtp_layers > 0,
        "mtp_num_layers": mtp_layers,
        "mtp_use_dedicated_embeddings": bool(text.get("mtp_use_dedicated_embeddings", False)),
    }


def _qwen4_exp_text_refs(
    config: dict[str, Any], headers: dict[str, HeaderTensor]
) -> list[TensorRef]:
    """Map Qwen3.8 Flash Next text tensors without collapsing its topology."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    num_layers = int(text.get("num_hidden_layers") or 0)
    layer_types = [str(value) for value in (text.get("layer_types") or [])]
    if num_layers <= 0 or len(layer_types) != num_layers:
        raise SystemExit("Qwen4-Exp requires one explicit layer type per decoder layer")

    root = "model.language_model"
    refs: list[TensorRef] = [
        TensorRef("token_emb", (_require_existing(headers, (f"{root}.embed_tokens.weight",), "token embeddings"),)),
        TensorRef("hyper.norm", (_require_existing(headers, (f"{root}.hyper_connection_mixer.hc_norm.weight",), "final hyper-connection norm"),), dtype="fp32"),
        TensorRef("hyper.mix_down", (_require_existing(headers, (f"{root}.hyper_connection_mixer.input_mix_weight_down.weight",), "final hyper-connection down projection"),)),
        TensorRef("hyper.mix_up", (_require_existing(headers, (f"{root}.hyper_connection_mixer.input_mix_weight_up.weight",), "final hyper-connection up projection"),)),
    ]

    for layer, layer_type in enumerate(layer_types):
        pfx = f"{root}.layers.{layer}"
        for stage in ("attn", "mlp"):
            hp = f"{pfx}.{stage}_hyper_connection"
            target = f"layer.{layer}.{stage}_hyper"
            refs.extend([
                TensorRef(f"{target}.norm", (_require_existing(headers, (f"{hp}.hc_norm.weight",), f"layer {layer} {stage} hyper norm"),), dtype="fp32"),
                TensorRef(f"{target}.mix_down", (_require_existing(headers, (f"{hp}.input_mix_weight_down.weight",), f"layer {layer} {stage} hyper mix down"),)),
                TensorRef(f"{target}.mix_up", (_require_existing(headers, (f"{hp}.input_mix_weight_up.weight",), f"layer {layer} {stage} hyper mix up"),)),
                TensorRef(f"{target}.inject", (_require_existing(headers, (f"{hp}.block_inject_weight.weight",), f"layer {layer} {stage} block injection"),)),
            ])

        mlp = f"{pfx}.mlp"
        refs.extend([
            TensorRef(f"layer.{layer}.moe_router", (_require_existing(headers, (f"{mlp}.gate.weight",), f"layer {layer} MoE router"),)),
            TensorRef(f"layer.{layer}.moe_expert_gate_up", (_require_existing(headers, (f"{mlp}.experts.gate_up_proj",), f"layer {layer} packed expert gate/up"),)),
            TensorRef(f"layer.{layer}.moe_expert_down", (_require_existing(headers, (f"{mlp}.experts.down_proj",), f"layer {layer} packed expert down"),)),
            TensorRef(f"layer.{layer}.moe_shared_gate", (_require_existing(headers, (f"{mlp}.shared_expert.gate_proj.weight",), f"layer {layer} shared expert gate"),)),
            TensorRef(f"layer.{layer}.moe_shared_up", (_require_existing(headers, (f"{mlp}.shared_expert.up_proj.weight",), f"layer {layer} shared expert up"),)),
            TensorRef(f"layer.{layer}.moe_shared_down", (_require_existing(headers, (f"{mlp}.shared_expert.down_proj.weight",), f"layer {layer} shared expert down"),)),
            TensorRef(f"layer.{layer}.moe_shared_router", (_require_existing(headers, (f"{mlp}.shared_expert_gate.weight",), f"layer {layer} shared expert router"),)),
        ])

        if layer_type == "linear_attention":
            attn = f"{pfx}.linear_attn"
            refs.extend([
                TensorRef(f"layer.{layer}.attn_qkv", (_require_existing(headers, (f"{attn}.in_proj_qkv.weight",), f"layer {layer} recurrent qkv"),)),
                TensorRef(f"layer.{layer}.attn_gate", (_require_existing(headers, (f"{attn}.in_proj_z.weight",), f"layer {layer} recurrent output gate"),)),
                TensorRef(f"layer.{layer}.ssm_alpha", (_require_existing(headers, (f"{attn}.in_proj_a.weight",), f"layer {layer} recurrent alpha"),)),
                TensorRef(f"layer.{layer}.ssm_beta", (_require_existing(headers, (f"{attn}.in_proj_b.weight",), f"layer {layer} recurrent beta"),)),
                TensorRef(f"layer.{layer}.ssm_conv1d", (_require_existing(headers, (f"{attn}.conv1d.weight",), f"layer {layer} recurrent conv1d"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_dt_bias", (_require_existing(headers, (f"{attn}.dt_bias",), f"layer {layer} recurrent dt bias"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_a", (_require_existing(headers, (f"{attn}.A_log",), f"layer {layer} recurrent A_log"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_norm", (_require_existing(headers, (f"{attn}.norm.weight",), f"layer {layer} recurrent norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ssm_out", (_require_existing(headers, (f"{attn}.out_proj.weight",), f"layer {layer} recurrent output"),)),
            ])
        elif layer_type in {"qwen_sparse_attention", "full_attention"}:
            attn = f"{pfx}.self_attn"
            refs.extend([
                TensorRef(f"layer.{layer}.attn_q_gate", (_require_existing(headers, (f"{attn}.q_proj.weight",), f"layer {layer} sparse q/gate"),)),
                TensorRef(f"layer.{layer}.attn_k", (_require_existing(headers, (f"{attn}.k_proj.weight",), f"layer {layer} sparse k"),)),
                TensorRef(f"layer.{layer}.attn_v", (_require_existing(headers, (f"{attn}.v_proj.weight",), f"layer {layer} sparse v"),)),
                TensorRef(f"layer.{layer}.attn_output", (_require_existing(headers, (f"{attn}.o_proj.weight",), f"layer {layer} sparse output"),)),
                TensorRef(f"layer.{layer}.attn_q_norm", (_require_existing(headers, (f"{attn}.q_norm.weight",), f"layer {layer} q norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.attn_k_norm", (_require_existing(headers, (f"{attn}.k_norm.weight",), f"layer {layer} k norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.index_qk", (_require_existing(headers, (f"{attn}.indexer.index_qk_proj.weight",), f"layer {layer} indexer qk"),)),
                TensorRef(f"layer.{layer}.index_q_norm", (_require_existing(headers, (f"{attn}.indexer.q_layernorm.weight",), f"layer {layer} indexer q norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.index_k_norm", (_require_existing(headers, (f"{attn}.indexer.k_layernorm.weight",), f"layer {layer} indexer k norm"),), dtype="fp32"),
            ])
        else:
            raise SystemExit(f"Unsupported Qwen4-Exp layer type at layer {layer}: {layer_type}")

        ple = f"{pfx}.ple"
        if f"{ple}.key_proj.weight" in headers:
            refs.extend([
                TensorRef(f"layer.{layer}.ple_key", (f"{ple}.key_proj.weight",)),
                TensorRef(f"layer.{layer}.ple_value", (_require_existing(headers, (f"{ple}.value_proj.weight",), f"layer {layer} PLE value"),)),
                TensorRef(f"layer.{layer}.ple_conv", (_require_existing(headers, (f"{ple}.conv1d.weight",), f"layer {layer} PLE conv"),)),
                TensorRef(f"layer.{layer}.ple_norm_key", (_require_existing(headers, (f"{ple}.norm_key.weight",), f"layer {layer} PLE key norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ple_norm_query", (_require_existing(headers, (f"{ple}.norm_query.weight",), f"layer {layer} PLE query norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.ple_norm_conv", (_require_existing(headers, (f"{ple}.norm_conv.weight",), f"layer {layer} PLE conv norm"),), dtype="fp32"),
            ])
            ep = f"{ple}.ple_embedding"
            for suffix in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                refs.append(TensorRef(f"layer.{layer}.ple_{suffix}", (_require_existing(headers, (f"{ep}.{suffix}",), f"layer {layer} PLE {suffix}"),), dtype="i64"))
            shard_prefix = f"{ep}.ngram_embedding.shard_"
            shard_names = sorted(
                (name for name in headers if name.startswith(shard_prefix) and name.endswith(".weight")),
                key=lambda name: int(name[len(shard_prefix):].split(".", 1)[0]),
            )
            expected_shards = int(text.get("split_ngram_parts") or 0)
            if len(shard_names) != expected_shards:
                raise SystemExit(
                    f"Qwen4-Exp layer {layer} PLE has {len(shard_names)} embedding shards; expected {expected_shards}"
                )
            shard_shapes = [headers[name].shape for name in shard_names]
            if any(len(shape) != 2 for shape in shard_shapes):
                raise SystemExit(
                    f"Qwen4-Exp layer {layer} PLE embedding shards must be rank-2"
                )
            embedding_dim = int(shard_shapes[0][1])
            if any(int(shape[1]) != embedding_dim for shape in shard_shapes):
                raise SystemExit(
                    f"Qwen4-Exp layer {layer} PLE embedding shards disagree on embedding dimension"
                )
            total_vocab_size = sum(int(shape[0]) for shape in shard_shapes)
            refs.append(TensorRef(
                f"layer.{layer}.ple_ngram_embedding",
                tuple(shard_names),
                shape=(total_vocab_size, embedding_dim),
            ))

    lm_head = _require_existing(headers, ("lm_head.weight", f"{root}.lm_head.weight"), "language model head")
    refs.append(TensorRef("output.weight", (lm_head,)))
    return refs


def _validate_moe_text_profile(hf, text, headers, profile):
    """Check the released topology and every physical source before packing."""
    if hf.get("model_type") not in {"qwen4_moe", "qwen4_moe_text"}:
        raise SystemExit("Inconsistent MoE root model type")
    for key, expected in profile["text_config"].items():
        if json.dumps(text.get(key), sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise SystemExit(f"Unsupported MoE text configuration: {key}")
    if text.get("norm_topk_prob", True) is not True or hf.get("tie_word_embeddings", False) is not False:
        raise SystemExit("Unsupported MoE routing or tied embeddings")
    interval = text["full_attention_interval"]
    expected = [
        "full_attention" if (layer + 1) % interval == 0 else "linear_attention"
        for layer in range(text["num_hidden_layers"])
    ]
    if text.get("layer_types") != expected:
        raise SystemExit("Unsupported MoE attention schedule")
    for layer in range(len(expected)):
        prefix = f"model.language_model.layers.{layer}.ple."
        if (prefix + "key_proj.weight" in headers) != (layer + 1 in text["ple_layer_ids"]):
            raise SystemExit(f"PLE placement mismatch at layer {layer}")
        if layer + 1 in text["ple_layer_ids"]:
            shards = prefix + "ple_embedding.ngram_embedding."
            if {n for n in headers if n.startswith(shards)} != {
                f"{shards}shard_{i}.weight" for i in range(text["split_ngram_parts"])
            }:
                raise SystemExit(f"Non-contiguous PLE shards at layer {layer}")
    for ref in _qwen4_exp_text_refs(hf, headers):
        key = re.sub(r"^layer\.\d+\.", "layer.", ref.ck_name)
        layout = profile["source_layout_by_target"].get(key)
        for source in ref.source_names:
            header = headers[source]
            if [header.dtype, *header.shape] != layout:
                raise SystemExit(f"Invalid source layout for {source}, expected {layout}")


def _qwen4_exp_architecture_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Validate Qwen3.8 Flash Next topology and retain it for circuit lowering."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    required_positive = (
        "num_hidden_layers", "hidden_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "hc_count", "hc_lowrank",
        "num_experts", "num_experts_per_tok", "moe_intermediate_size",
        "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim",
        "indexer_budget", "indexer_compress_ratio", "ngram_size",
        "split_ngram_parts",
    )
    values = {key: int(text.get(key) or 0) for key in required_positive}
    missing = [key for key, value in values.items() if value <= 0]
    if missing:
        raise SystemExit(f"Qwen4-Exp config missing required positive values: {missing}")
    layer_types = [str(value) for value in (text.get("layer_types") or [])]
    if len(layer_types) != values["num_hidden_layers"]:
        raise SystemExit("Qwen4-Exp layer_types must cover every decoder layer")
    unsupported = sorted(set(layer_types) - {"linear_attention", "qwen_sparse_attention", "full_attention"})
    if unsupported:
        raise SystemExit(f"Unsupported Qwen4-Exp layer types: {unsupported}")
    ple_layer_ids = [int(value) for value in (text.get("ple_layer_ids") or [])]
    if any(layer <= 0 or layer > values["num_hidden_layers"] for layer in ple_layer_ids):
        raise SystemExit("Qwen4-Exp PLE layer ids use one-based decoder insertion points")
    ple_owner_layers = [layer - 1 for layer in ple_layer_ids]
    rotary_dim = int(values["head_dim"] * float(text.get("partial_rotary_factor") or 1.0))
    if rotary_dim <= 0 or rotary_dim % 2:
        raise SystemExit("Qwen4-Exp partial rotary width must be positive and even")
    rope = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    mrope_sections = [int(value) for value in (rope.get("mrope_section") or [])]
    mrope_interleaved = bool(rope.get("mrope_interleaved", False))
    if len(mrope_sections) not in {3, 4}:
        raise SystemExit("Qwen4-Exp M-RoPE requires three or four section widths")
    if 2 * sum(mrope_sections) != rotary_dim:
        raise SystemExit(
            "Qwen4-Exp M-RoPE sections must describe the configured rotary width"
        )
    return {
        **values,
        "layer_types": layer_types,
        "layer_kinds": ["recurrent" if kind == "linear_attention" else "sparse_attention" for kind in layer_types],
        "ple_layer_ids": ple_layer_ids,
        "ple_owner_layers": ple_owner_layers,
        "rotary_dim": rotary_dim,
        "mrope_sections": mrope_sections + ([0] if len(mrope_sections) == 3 else []),
        "mrope_n_dims": rotary_dim,
        "mrope_interleaved": mrope_interleaved,
        "full_attention_interval": int(text.get("full_attention_interval") or 4),
        "norm_topk_prob": bool(text.get("norm_topk_prob", True)),
        "shared_expert_intermediate_size": int(text.get("shared_expert_intermediate_size") or 0),
        "indexer_head_dim": int(text.get("indexer_head_dim") or 0),
        "indexer_n_heads": int(text.get("indexer_n_heads") or 0),
        "indexer_kv_heads": int(text.get("indexer_kv_heads") or 0),
        "ngram_vocab_size_base": int(text.get("ngram_vocab_size_base") or 0),
        "heads_per_ngram": int(text.get("heads_per_ngram") or 0),
        "ple_embed_dim": int(text.get("ple_embed_dim") or 0),
        "ple_conv_kernel_size": int(text.get("ple_conv_kernel_size") or 0),
        "mtp_num_hidden_layers": int(text.get("mtp_num_hidden_layers") or 0),
    }


def _nemotron_backbone(text: dict[str, Any], count: int) -> list[str]:
    try:
        return backbone_layers(text, count)
    except ValueError as exc:
        raise SystemExit(f"Invalid Nemotron-H schedule: {exc}") from exc


def _kimi_vl_text_refs(
    config: dict[str, Any],
    headers: dict[str, HeaderTensor],
    *,
    source_root: str = "language_model.model",
    architecture_label: str = "Kimi-VL",
    include_attention_gate: bool = False,
) -> list[TensorRef]:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    num_layers = int(text.get("num_hidden_layers") or config.get("num_layers") or 0)
    hidden = int(text.get("hidden_size") or config.get("hidden_size") or 0)
    intermediate = int(text.get("intermediate_size") or config.get("intermediate_size") or 0)
    moe_intermediate = int(text.get("moe_intermediate_size") or config.get("moe_intermediate_size") or 0)
    n_experts = int(text.get("n_routed_experts") or config.get("n_routed_experts") or 0)
    n_shared = int(text.get("n_shared_experts") or config.get("n_shared_experts") or 0)
    layer_kinds = list(config.get("layer_kinds") or [])
    if not layer_kinds:
        first_dense = int(text.get("first_k_dense_replace") or 0)
        moe_freq = int(text.get("moe_layer_freq") or 1)
        layer_kinds = ["mla_dense_mlp" if layer < first_dense or (moe_freq > 0 and layer % moe_freq != 0) else "mla_moe" for layer in range(num_layers)]
    if num_layers <= 0 or hidden <= 0 or intermediate <= 0:
        raise SystemExit(f"{architecture_label} config missing num_hidden_layers/hidden_size/intermediate_size")
    if len(layer_kinds) != num_layers:
        raise SystemExit(f"{architecture_label} layer_kinds length {len(layer_kinds)} != num_layers {num_layers}")

    refs: list[TensorRef] = [
        TensorRef("token_emb", (_require_existing(headers, (f"{source_root}.embed_tokens.weight", "model.embed_tokens.weight"), "token_emb"),)),
    ]

    for layer, kind in enumerate(layer_kinds):
        pfx = f"{source_root}.layers.{layer}"
        refs.extend([
            TensorRef(f"layer.{layer}.block_norm", (_require_existing(headers, (f"{pfx}.input_layernorm.weight",), f"layer {layer} input norm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.post_attention_norm", (_require_existing(headers, (f"{pfx}.post_attention_layernorm.weight",), f"layer {layer} post attention norm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.mla_q_proj", (_require_existing(headers, (f"{pfx}.self_attn.q_proj.weight",), f"layer {layer} MLA q_proj"),)),
            TensorRef(f"layer.{layer}.mla_kv_a_proj", (_require_existing(headers, (f"{pfx}.self_attn.kv_a_proj_with_mqa.weight",), f"layer {layer} MLA kv_a_proj_with_mqa"),)),
            TensorRef(f"layer.{layer}.mla_kv_a_norm", (_require_existing(headers, (f"{pfx}.self_attn.kv_a_layernorm.weight",), f"layer {layer} MLA kv_a_layernorm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.mla_kv_b_proj", (_require_existing(headers, (f"{pfx}.self_attn.kv_b_proj.weight",), f"layer {layer} MLA kv_b_proj"),)),
            TensorRef(f"layer.{layer}.mla_out_proj", (_require_existing(headers, (f"{pfx}.self_attn.o_proj.weight",), f"layer {layer} MLA o_proj"),)),
        ])
        if include_attention_gate:
            refs.append(TensorRef(
                f"layer.{layer}.mla_gate_proj",
                (_require_existing(headers, (f"{pfx}.self_attn.gate_proj.weight",), f"layer {layer} MLA gate_proj"),),
            ))
        mlp = f"{pfx}.mlp"
        if kind == "mla_dense_mlp":
            refs.extend([
                TensorRef(f"layer.{layer}.mlp_gate", (_require_existing(headers, (f"{mlp}.gate_proj.weight",), f"layer {layer} dense gate_proj"),)),
                TensorRef(f"layer.{layer}.mlp_up", (_require_existing(headers, (f"{mlp}.up_proj.weight",), f"layer {layer} dense up_proj"),)),
                TensorRef(f"layer.{layer}.mlp_down", (_require_existing(headers, (f"{mlp}.down_proj.weight",), f"layer {layer} dense down_proj"),)),
            ])
        elif kind == "mla_moe":
            if n_experts <= 0:
                raise SystemExit(f"{architecture_label} MoE layer requires n_routed_experts")
            refs.append(TensorRef(f"layer.{layer}.moe_router", (_require_existing(headers, (f"{mlp}.gate.weight",), f"layer {layer} moe router"),), dtype="fp32"))
            correction = _maybe_tensor_ref(headers, f"layer.{layer}.moe_router_bias", (f"{mlp}.gate.e_score_correction_bias",), dtype="fp32")
            if correction is not None:
                refs.append(correction)
            expert_gate_sources: list[str] = []
            expert_up_sources: list[str] = []
            expert_down_sources: list[str] = []
            expert_gate_shape: tuple[int, ...] | None = None
            expert_up_shape: tuple[int, ...] | None = None
            expert_down_shape: tuple[int, ...] | None = None
            for expert in range(n_experts):
                ep = f"{mlp}.experts.{expert}"
                gate = _require_existing(headers, (f"{ep}.gate_proj.weight",), f"layer {layer} expert {expert} gate_proj")
                up = _require_existing(headers, (f"{ep}.up_proj.weight",), f"layer {layer} expert {expert} up_proj")
                down = _require_existing(headers, (f"{ep}.down_proj.weight",), f"layer {layer} expert {expert} down_proj")
                expert_gate_sources.append(gate)
                expert_up_sources.append(up)
                expert_down_sources.append(down)
                if expert_gate_shape is None:
                    expert_gate_shape = tuple([n_experts] + list(headers[gate].shape))
                if expert_up_shape is None:
                    expert_up_shape = tuple([n_experts] + list(headers[up].shape))
                if expert_down_shape is None:
                    expert_down_shape = tuple([n_experts] + list(headers[down].shape))
            refs.extend([
                TensorRef(f"layer.{layer}.moe_expert_gate", tuple(expert_gate_sources), shape=expert_gate_shape),
                TensorRef(f"layer.{layer}.moe_expert_up", tuple(expert_up_sources), shape=expert_up_shape),
                TensorRef(f"layer.{layer}.moe_expert_down", tuple(expert_down_sources), shape=expert_down_shape),
            ])
            sp = f"{mlp}.shared_experts"
            refs.extend([
                TensorRef(f"layer.{layer}.moe_shared_gate", (_require_existing(headers, (f"{sp}.gate_proj.weight",), f"layer {layer} shared gate_proj"),)),
                TensorRef(f"layer.{layer}.moe_shared_up", (_require_existing(headers, (f"{sp}.up_proj.weight",), f"layer {layer} shared up_proj"),)),
                TensorRef(f"layer.{layer}.moe_shared_down", (_require_existing(headers, (f"{sp}.down_proj.weight",), f"layer {layer} shared down_proj"),)),
            ])
        else:
            raise SystemExit(f"Unsupported {architecture_label} layer kind at {layer}: {kind}")

    refs.append(TensorRef("final_ln_weight", (_require_existing(headers, (f"{source_root}.norm.weight", "model.norm.weight"), "final norm"),), dtype="fp32"))
    refs.append(TensorRef("final_ln_bias", (), dtype="fp32", synth="zeros_fp32", shape=(hidden,)))
    lm_head = _first_existing(headers, ("language_model.lm_head.weight", "lm_head.weight", "model.lm_head.weight"))
    if lm_head is not None:
        refs.append(TensorRef("output.weight", (lm_head,)))
    return refs


def _instella_moe_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    adapted = dict(config)
    num_layers = int(text.get("num_hidden_layers") or 0)
    first_dense = int(text.get("first_k_dense_replace") or 0)
    moe_freq = max(1, int(text.get("moe_layer_freq") or 1))
    declared_kinds = list(config.get("layer_kinds") or [])
    if declared_kinds:
        # The runtime circuit uses richer topology names (first FarSkip versus
        # continuation), while tensor mapping only needs dense versus MoE.
        adapted["layer_kinds"] = [
            "mla_dense_mlp" if "dense_mlp" in str(kind) else "mla_moe"
            for kind in declared_kinds
        ]
    else:
        adapted["layer_kinds"] = [
            "mla_dense_mlp"
            if layer < first_dense or (layer - first_dense) % moe_freq != 0
            else "mla_moe"
            for layer in range(num_layers)
        ]
    return _kimi_vl_text_refs(
        adapted,
        headers,
        source_root="model",
        architecture_label="Instella-MoE",
        include_attention_gate=True,
    )


def _command_a_plus_text_refs(
    config: dict[str, Any], headers: dict[str, HeaderTensor]
) -> list[TensorRef]:
    num_layers = int(config.get("num_layers") or config.get("num_hidden_layers") or 0)
    hidden = int(config.get("embed_dim") or config.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or 0)
    n_experts = int(config.get("num_experts") or config.get("n_routed_experts") or 0)
    n_shared = int(config.get("num_shared_experts") or config.get("n_shared_experts") or 0)
    if min(num_layers, hidden, intermediate, n_experts, n_shared) <= 0:
        raise SystemExit("Command A+ config is missing layer, hidden, or expert dimensions")
    root = "model.language_model"
    refs: list[TensorRef] = [
        TensorRef("token_emb", (_require_existing(headers, (f"{root}.embed_tokens.weight",), "token embeddings"),), role="linear_weight")
    ]

    def nvfp4_ref(target: str, projections: list[str], shape: tuple[int, ...]) -> None:
        sources: list[str] = []
        globals_: list[str] = []
        for projection in projections:
            sources.extend([
                _require_existing(headers, (f"{projection}.weight_packed",), f"{target} packed weight"),
                _require_existing(headers, (f"{projection}.weight_scale",), f"{target} block scale"),
            ])
            globals_.append(_require_existing(
                headers, (f"{projection}.weight_global_scale",), f"{target} global scale"
            ))
        refs.append(TensorRef(target, tuple(sources), shape=shape, transform="nvfp4_pack"))
        refs.append(TensorRef(
            f"{target}_scale", tuple(globals_), dtype="fp32",
            shape=(len(projections),), transform="reciprocal_fp32",
        ))

    for layer in range(num_layers):
        pfx = f"{root}.layers.{layer}"
        norm = f"{pfx}.input_layernorm"
        refs.extend([
            TensorRef(f"layer.{layer}.ln1_gamma", (_require_existing(headers, (f"{norm}.weight",), f"layer {layer} norm weight"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.ln1_beta", (_require_existing(headers, (f"{norm}.bias",), f"layer {layer} norm bias"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.wq", (_require_existing(headers, (f"{pfx}.self_attn.q_proj.weight",), f"layer {layer} q_proj"),), role="linear_weight"),
            TensorRef(f"layer.{layer}.wk", (_require_existing(headers, (f"{pfx}.self_attn.k_proj.weight",), f"layer {layer} k_proj"),), role="linear_weight"),
            TensorRef(f"layer.{layer}.wv", (_require_existing(headers, (f"{pfx}.self_attn.v_proj.weight",), f"layer {layer} v_proj"),), role="linear_weight"),
            TensorRef(f"layer.{layer}.wo", (_require_existing(headers, (f"{pfx}.self_attn.o_proj.weight",), f"layer {layer} o_proj"),), role="linear_weight"),
        ])
        bias = _maybe_tensor_ref(headers, f"layer.{layer}.bo", (f"{pfx}.self_attn.o_proj.bias",), dtype="fp32")
        refs.append(bias or TensorRef(f"layer.{layer}.bo", (), dtype="fp32", synth="zeros_fp32", shape=(hidden,)))
        refs.append(TensorRef(
            f"layer.{layer}.moe_router",
            (_require_existing(headers, (f"{pfx}.mlp.gate.weight",), f"layer {layer} router"),),
            role="linear_weight",
        ))
        refs.append(TensorRef(
            f"layer.{layer}.moe_router_bias", (), dtype="fp32",
            synth="zeros_fp32", shape=(n_experts,),
        ))

        experts = [f"{pfx}.mlp.experts.{expert}" for expert in range(n_experts)]
        nvfp4_ref(
            f"layer.{layer}.moe_expert_gate",
            [f"{expert}.gate_proj" for expert in experts],
            (n_experts, intermediate, hidden),
        )
        nvfp4_ref(
            f"layer.{layer}.moe_expert_up",
            [f"{expert}.up_proj" for expert in experts],
            (n_experts, intermediate, hidden),
        )
        nvfp4_ref(
            f"layer.{layer}.moe_expert_down",
            [f"{expert}.down_proj" for expert in experts],
            (n_experts, hidden, intermediate),
        )
        shared = f"{pfx}.mlp.shared_experts"
        shared_intermediate = intermediate * n_shared
        nvfp4_ref(f"layer.{layer}.moe_shared_gate", [f"{shared}.gate_proj"], (shared_intermediate, hidden))
        nvfp4_ref(f"layer.{layer}.moe_shared_up", [f"{shared}.up_proj"], (shared_intermediate, hidden))
        nvfp4_ref(f"layer.{layer}.moe_shared_down", [f"{shared}.down_proj"], (hidden, shared_intermediate))

    refs.extend([
        TensorRef("final_ln_weight", (_require_existing(headers, (f"{root}.norm.weight",), "final norm weight"),), dtype="fp32"),
        TensorRef("final_ln_bias", (_require_existing(headers, (f"{root}.norm.bias",), "final norm bias"),), dtype="fp32"),
    ])
    return refs


def _nemotron_dt_limit(config: dict[str, Any]) -> tuple[float, float]:
    """Return CK runtime dt clamp bounds for Nemotron-H.

    Nemotron-H uses time_step_min/max for initialization only. Runtime forward
    clamps softplus(dt + bias) with time_step_limit; the common (0, inf) limit
    is represented as (0, 0) so the CK kernel disables clamping.
    """
    limit = config.get("time_step_limit")
    if isinstance(limit, (list, tuple)) and len(limit) >= 2:
        lo = float(limit[0] or 0.0)
        try:
            hi = float(limit[1])
        except Exception:
            hi = float("inf")
        if hi == float("inf"):
            return 0.0, 0.0
        return lo, hi
    return 0.0, 0.0

def _nemotron_h_text_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    num_layers = int(text.get("num_hidden_layers") or config.get("num_layers") or 0)
    hidden = int(text.get("hidden_size") or config.get("hidden_size") or 0)
    intermediate = int(text.get("intermediate_size") or config.get("intermediate_size") or 0)
    moe_intermediate = int(text.get("moe_intermediate_size") or intermediate)
    shared_intermediate = int(text.get("moe_shared_expert_intermediate_size") or moe_intermediate)
    n_experts = int(text.get("n_routed_experts") or 0)
    layer_kinds = list(config.get("layer_kinds") or _nemotron_backbone(text, num_layers))
    if num_layers <= 0 or hidden <= 0 or intermediate <= 0:
        raise SystemExit("Nemotron-H config missing num_hidden_layers/hidden_size/intermediate_size")
    if len(layer_kinds) != num_layers:
        raise SystemExit(f"Nemotron-H layer_kinds length {len(layer_kinds)} != num_layers {num_layers}")

    refs: list[TensorRef] = [
        TensorRef("token_emb", (_require_existing(headers, ("backbone.embeddings.weight", "model.embed_tokens.weight"), "token_emb"),)),
    ]

    for layer, kind in enumerate(layer_kinds):
        pfx = f"backbone.layers.{layer}"
        refs.append(TensorRef(f"layer.{layer}.block_norm", (_require_existing(headers, (f"{pfx}.norm.weight",), f"layer {layer} block norm"),), dtype="fp32"))
        mp = f"{pfx}.mixer"
        if kind == "mamba":
            refs.extend([
                TensorRef(f"layer.{layer}.mamba_in_proj", (_require_existing(headers, (f"{mp}.in_proj.weight",), f"layer {layer} mamba in_proj"),)),
                TensorRef(f"layer.{layer}.mamba_conv1d", (_require_existing(headers, (f"{mp}.conv1d.weight",), f"layer {layer} mamba conv1d"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_conv1d_bias", (_require_existing(headers, (f"{mp}.conv1d.bias",), f"layer {layer} mamba conv1d bias"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_dt_bias", (_require_existing(headers, (f"{mp}.dt_bias",), f"layer {layer} mamba dt_bias"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_a", (_require_existing(headers, (f"{mp}.A_log",), f"layer {layer} mamba A_log"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_d", (_require_existing(headers, (f"{mp}.D",), f"layer {layer} mamba D"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_norm", (_require_existing(headers, (f"{mp}.norm.weight",), f"layer {layer} mamba norm"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.mamba_out_proj", (_require_existing(headers, (f"{mp}.out_proj.weight",), f"layer {layer} mamba out_proj"),)),
            ])
        elif kind == "attention":
            refs.extend([
                TensorRef(f"layer.{layer}.attn_q", (_require_existing(headers, (f"{mp}.q_proj.weight",), f"layer {layer} q_proj"),)),
                TensorRef(f"layer.{layer}.attn_k", (_require_existing(headers, (f"{mp}.k_proj.weight",), f"layer {layer} k_proj"),)),
                TensorRef(f"layer.{layer}.attn_v", (_require_existing(headers, (f"{mp}.v_proj.weight",), f"layer {layer} v_proj"),)),
                TensorRef(f"layer.{layer}.attn_o", (_require_existing(headers, (f"{mp}.o_proj.weight",), f"layer {layer} o_proj"),)),
            ])
        elif kind == "mlp":
            refs.extend([
                TensorRef(f"layer.{layer}.mlp_up", (_require_existing(headers, (f"{mp}.up_proj.weight",), f"layer {layer} mlp up_proj"),)),
                TensorRef(f"layer.{layer}.mlp_down", (_require_existing(headers, (f"{mp}.down_proj.weight",), f"layer {layer} mlp down_proj"),)),
            ])
        elif kind == "moe":
            if n_experts <= 0:
                raise SystemExit("Nemotron-H MoE layer requires n_routed_experts")
            refs.extend([
                TensorRef(f"layer.{layer}.moe_router", (_require_existing(headers, (f"{mp}.gate.weight",), f"layer {layer} moe router"),), dtype="fp32"),
                TensorRef(f"layer.{layer}.moe_router_bias", (_require_existing(headers, (f"{mp}.gate.e_score_correction_bias",), f"layer {layer} moe router correction bias"),), dtype="fp32"),
            ])
            for expert in range(n_experts):
                refs.extend([
                    TensorRef(f"layer.{layer}.moe_expert.{expert}.up", (_require_existing(headers, (f"{mp}.experts.{expert}.up_proj.weight",), f"layer {layer} expert {expert} up_proj"),)),
                    TensorRef(f"layer.{layer}.moe_expert.{expert}.down", (_require_existing(headers, (f"{mp}.experts.{expert}.down_proj.weight",), f"layer {layer} expert {expert} down_proj"),)),
                ])
            refs.extend([
                TensorRef(f"layer.{layer}.moe_shared_up", (_require_existing(headers, (f"{mp}.shared_experts.up_proj.weight",), f"layer {layer} shared expert up_proj"),)),
                TensorRef(f"layer.{layer}.moe_shared_down", (_require_existing(headers, (f"{mp}.shared_experts.down_proj.weight",), f"layer {layer} shared expert down_proj"),)),
            ])
        else:
            raise SystemExit(f"Unsupported Nemotron-H layer kind at {layer}: {kind}")

    refs.append(TensorRef("final_ln_weight", (_require_existing(headers, ("backbone.norm_f.weight", "model.norm.weight"), "final norm"),), dtype="fp32"))
    refs.append(TensorRef("final_ln_bias", (), dtype="fp32", synth="zeros_fp32", shape=(hidden,)))
    lm_head = _first_existing(headers, ("lm_head.weight", "backbone.lm_head.weight"))
    if lm_head is not None:
        refs.append(TensorRef("output.weight", (lm_head,)))
    return refs


def _first_existing(headers: dict[str, HeaderTensor], names: Iterable[str]) -> str | None:
    for name in names:
        if name in headers:
            return name
    return None


def _require_existing(headers: dict[str, HeaderTensor], names: Iterable[str], desc: str) -> str:
    found = _first_existing(headers, names)
    if found is None:
        raise SystemExit(f"Missing required safetensors tensor for {desc}: tried {list(names)}")
    return found


def _language_prefix(headers: dict[str, HeaderTensor]) -> str:
    if "model.embed_tokens.weight" in headers:
        return "model."
    if "model.language_model.embed_tokens.weight" in headers:
        return "model.language_model."
    return "model."


def _maybe_tensor_ref(
    headers: dict[str, HeaderTensor],
    ck_name: str,
    source_names: tuple[str, ...],
    *,
    dtype: str | None = None,
) -> TensorRef | None:
    found = _first_existing(headers, source_names)
    if found is None:
        return None
    return TensorRef(ck_name, (found,), dtype=dtype)


def _llama_family_text_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    num_layers = int(config.get("num_layers") or config.get("num_hidden_layers") or 0)
    embed_dim = int(config.get("embed_dim") or config.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or 0)
    num_heads = int(config.get("num_heads") or config.get("num_attention_heads") or 0)
    num_kv_heads = int(config.get("num_kv_heads") or config.get("num_key_value_heads") or num_heads or 0)
    head_dim = int(config.get("head_dim") or (embed_dim // max(1, num_heads)))
    if num_layers <= 0 or embed_dim <= 0 or intermediate <= 0 or num_heads <= 0:
        raise SystemExit("Llama-family config missing num_layers/embed_dim/intermediate_size/num_heads")

    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    prefix = _language_prefix(headers)
    refs: list[TensorRef] = [
        TensorRef("token_emb", (_require_existing(headers, (f"{prefix}embed_tokens.weight", "model.embed_tokens.weight"), "token_emb"),)),
    ]

    for layer in range(num_layers):
        layer_prefix = f"{prefix}layers.{layer}"
        refs.extend([
            TensorRef(f"layer.{layer}.ln1_gamma", (_require_existing(headers, (f"{layer_prefix}.input_layernorm.weight",), f"layer {layer} input norm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.ln2_gamma", (_require_existing(headers, (f"{layer_prefix}.post_attention_layernorm.weight", f"{layer_prefix}.pre_feedforward_layernorm.weight"), f"layer {layer} ffn norm"),), dtype="fp32"),
            TensorRef(f"layer.{layer}.wq", (_require_existing(headers, (f"{layer_prefix}.self_attn.q_proj.weight",), f"layer {layer} q_proj"),)),
            _maybe_tensor_ref(headers, f"layer.{layer}.bq", (f"{layer_prefix}.self_attn.q_proj.bias",), dtype="fp32")
            or TensorRef(f"layer.{layer}.bq", (), dtype="fp32", synth="zeros_fp32", shape=(q_dim,)),
        ])
        q_norm = _maybe_tensor_ref(headers, f"layer.{layer}.q_norm", (f"{layer_prefix}.self_attn.q_norm.weight",), dtype="fp32")
        if q_norm is not None:
            refs.append(q_norm)
        refs.extend([
            TensorRef(f"layer.{layer}.wk", (_require_existing(headers, (f"{layer_prefix}.self_attn.k_proj.weight",), f"layer {layer} k_proj"),)),
            _maybe_tensor_ref(headers, f"layer.{layer}.bk", (f"{layer_prefix}.self_attn.k_proj.bias",), dtype="fp32")
            or TensorRef(f"layer.{layer}.bk", (), dtype="fp32", synth="zeros_fp32", shape=(kv_dim,)),
        ])
        k_norm = _maybe_tensor_ref(headers, f"layer.{layer}.k_norm", (f"{layer_prefix}.self_attn.k_norm.weight",), dtype="fp32")
        if k_norm is not None:
            refs.append(k_norm)
        refs.extend([
            TensorRef(f"layer.{layer}.wv", (_require_existing(headers, (f"{layer_prefix}.self_attn.v_proj.weight",), f"layer {layer} v_proj"),)),
            _maybe_tensor_ref(headers, f"layer.{layer}.bv", (f"{layer_prefix}.self_attn.v_proj.bias",), dtype="fp32")
            or TensorRef(f"layer.{layer}.bv", (), dtype="fp32", synth="zeros_fp32", shape=(kv_dim,)),
            TensorRef(f"layer.{layer}.wo", (_require_existing(headers, (f"{layer_prefix}.self_attn.o_proj.weight",), f"layer {layer} o_proj"),)),
            _maybe_tensor_ref(headers, f"layer.{layer}.bo", (f"{layer_prefix}.self_attn.o_proj.bias",), dtype="fp32")
            or TensorRef(f"layer.{layer}.bo", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
            TensorRef(
                f"layer.{layer}.w1",
                (
                    _require_existing(headers, (f"{layer_prefix}.mlp.gate_proj.weight",), f"layer {layer} gate_proj"),
                    _require_existing(headers, (f"{layer_prefix}.mlp.up_proj.weight",), f"layer {layer} up_proj"),
                ),
            ),
            TensorRef(f"layer.{layer}.b1", (), dtype="fp32", synth="zeros_fp32", shape=(2 * intermediate,)),
            TensorRef(f"layer.{layer}.w2", (_require_existing(headers, (f"{layer_prefix}.mlp.down_proj.weight",), f"layer {layer} down_proj"),)),
            TensorRef(f"layer.{layer}.b2", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
        ])

    refs.extend([
        TensorRef("final_ln_weight", (_require_existing(headers, (f"{prefix}norm.weight", "model.norm.weight"), "final norm"),), dtype="fp32"),
        TensorRef("final_ln_bias", (), dtype="fp32", synth="zeros_fp32", shape=(embed_dim,)),
    ])
    lm_head = _first_existing(headers, ("lm_head.weight", f"{prefix}lm_head.weight", "model.lm_head.weight"))
    if lm_head is not None:
        refs.append(TensorRef("output.weight", (lm_head,)))
    return refs


def _qwen3vl_vision_refs(config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    num_layers = int(config.get("num_layers") or 0)
    hidden = int(config.get("embed_dim") or config.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or config.get("intermediate_dim") or 0)
    patch_dim = int(config.get("patch_dim") or 0)
    if num_layers <= 0 or hidden <= 0 or intermediate <= 0 or patch_dim <= 0:
        raise SystemExit("Qwen3-VL vision config missing num_layers/embed_dim/intermediate_size/patch_dim")

    patch_src = _require_existing(
        headers,
        ("model.visual.patch_embed.proj.weight", "visual.patch_embed.proj.weight"),
        "Qwen3-VL temporal patch projection",
    )
    refs: list[TensorRef] = [
        TensorRef("v.patch_embd.weight", (patch_src,), shape=(hidden, patch_dim), transform="qwen3vl_patch_temporal_0"),
        TensorRef("v.patch_embd.weight.1", (patch_src,), shape=(hidden, patch_dim), transform="qwen3vl_patch_temporal_1"),
        TensorRef(
            "v.patch_embd.bias",
            (_require_existing(headers, ("model.visual.patch_embed.proj.bias", "visual.patch_embed.proj.bias"), "Qwen3-VL patch bias"),),
            dtype="fp32",
        ),
        TensorRef(
            "v.position_embd.weight",
            (_require_existing(headers, ("model.visual.pos_embed.weight", "visual.pos_embed.weight"), "Qwen3-VL position embeddings"),),
            dtype="fp32",
        ),
    ]

    for layer in range(num_layers):
        pfx = f"model.visual.blocks.{layer}"
        refs.extend([
            TensorRef(f"v.blk.{layer}.ln1.weight", (_require_existing(headers, (f"{pfx}.norm1.weight",), f"vision layer {layer} norm1 weight"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.ln1.bias", (_require_existing(headers, (f"{pfx}.norm1.bias",), f"vision layer {layer} norm1 bias"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.ln2.weight", (_require_existing(headers, (f"{pfx}.norm2.weight",), f"vision layer {layer} norm2 weight"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.ln2.bias", (_require_existing(headers, (f"{pfx}.norm2.bias",), f"vision layer {layer} norm2 bias"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.attn_qkv.weight", (_require_existing(headers, (f"{pfx}.attn.qkv.weight",), f"vision layer {layer} qkv weight"),)),
            TensorRef(f"v.blk.{layer}.attn_qkv.bias", (_require_existing(headers, (f"{pfx}.attn.qkv.bias",), f"vision layer {layer} qkv bias"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.attn_out.weight", (_require_existing(headers, (f"{pfx}.attn.proj.weight",), f"vision layer {layer} attention output weight"),)),
            TensorRef(f"v.blk.{layer}.attn_out.bias", (_require_existing(headers, (f"{pfx}.attn.proj.bias",), f"vision layer {layer} attention output bias"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.ffn_up.weight", (_require_existing(headers, (f"{pfx}.mlp.linear_fc1.weight",), f"vision layer {layer} mlp fc1 weight"),)),
            TensorRef(f"v.blk.{layer}.ffn_up.bias", (_require_existing(headers, (f"{pfx}.mlp.linear_fc1.bias",), f"vision layer {layer} mlp fc1 bias"),), dtype="fp32"),
            TensorRef(f"v.blk.{layer}.ffn_down.weight", (_require_existing(headers, (f"{pfx}.mlp.linear_fc2.weight",), f"vision layer {layer} mlp fc2 weight"),)),
            TensorRef(f"v.blk.{layer}.ffn_down.bias", (_require_existing(headers, (f"{pfx}.mlp.linear_fc2.bias",), f"vision layer {layer} mlp fc2 bias"),), dtype="fp32"),
        ])

    refs.extend([
        TensorRef("v.post_ln.weight", (_require_existing(headers, ("model.visual.merger.norm.weight",), "Qwen3-VL merger norm weight"),), dtype="fp32"),
        TensorRef("v.post_ln.bias", (_require_existing(headers, ("model.visual.merger.norm.bias",), "Qwen3-VL merger norm bias"),), dtype="fp32"),
        TensorRef("mm.0.weight", (_require_existing(headers, ("model.visual.merger.linear_fc1.weight",), "Qwen3-VL merger fc1 weight"),)),
        TensorRef("mm.0.bias", (_require_existing(headers, ("model.visual.merger.linear_fc1.bias",), "Qwen3-VL merger fc1 bias"),), dtype="fp32"),
        TensorRef("mm.2.weight", (_require_existing(headers, ("model.visual.merger.linear_fc2.weight",), "Qwen3-VL merger fc2 weight"),)),
        TensorRef("mm.2.bias", (_require_existing(headers, ("model.visual.merger.linear_fc2.bias",), "Qwen3-VL merger fc2 bias"),), dtype="fp32"),
    ])

    deepstack_layer_indices = [int(x) for x in (config.get("deepstack_layer_indices") or [])]
    for compact_idx, layer in enumerate(deepstack_layer_indices):
        pfx = f"model.visual.deepstack_merger_list.{compact_idx}"
        refs.extend([
            TensorRef(f"v.deepstack.{layer}.norm.weight", (_require_existing(headers, (f"{pfx}.norm.weight",), f"deepstack {compact_idx} norm weight"),), dtype="fp32"),
            TensorRef(f"v.deepstack.{layer}.norm.bias", (_require_existing(headers, (f"{pfx}.norm.bias",), f"deepstack {compact_idx} norm bias"),), dtype="fp32"),
            TensorRef(f"v.deepstack.{layer}.fc1.weight", (_require_existing(headers, (f"{pfx}.linear_fc1.weight",), f"deepstack {compact_idx} fc1 weight"),)),
            TensorRef(f"v.deepstack.{layer}.fc1.bias", (_require_existing(headers, (f"{pfx}.linear_fc1.bias",), f"deepstack {compact_idx} fc1 bias"),), dtype="fp32"),
            TensorRef(f"v.deepstack.{layer}.fc2.weight", (_require_existing(headers, (f"{pfx}.linear_fc2.weight",), f"deepstack {compact_idx} fc2 weight"),)),
            TensorRef(f"v.deepstack.{layer}.fc2.bias", (_require_existing(headers, (f"{pfx}.linear_fc2.bias",), f"deepstack {compact_idx} fc2 bias"),), dtype="fp32"),
        ])
    return refs


def _cohere_asr_v2_refs(
    config: dict[str, Any], headers: dict[str, HeaderTensor]
) -> list[TensorRef]:
    """Preserve the released ASR-v2 tensor namespace in the BUMP bundle.

    The circuit uses the publisher names directly because the encoder,
    decoder, and alignment heads have independent layer namespaces. BatchNorm
    counters are training-only control tensors and are covered by the model
    map's explicit ignored-source rule.
    """
    del config
    contract = _safetensors_arch_contract("cohere_asr_v2")
    owned_prefixes = contract.get("owned_source_prefixes") or []
    if not isinstance(owned_prefixes, list) or not owned_prefixes or not all(
        isinstance(prefix, str) and prefix for prefix in owned_prefixes
    ):
        raise SystemExit(
            f"{SAFETENSORS_CK_MAP_PATH}: cohere_asr_v2 requires "
            "nonempty owned_source_prefixes"
        )
    refs: list[TensorRef] = []
    for name, header in sorted(headers.items()):
        if _contract_ignored_source_tensor(contract, name) is not None:
            continue
        if not any(name.startswith(prefix) for prefix in owned_prefixes):
            raise SystemExit(
                "Cohere ASR v2 checkpoint contains a tensor outside its "
                f"owned inference namespaces: {name!r}"
            )
        role = _contract_source_tensor_role(contract, name)
        if role is None:
            raise SystemExit(
                "Cohere ASR v2 checkpoint contains an undeclared tensor "
                f"inside an owned namespace: {name!r}. Add an explicit "
                "source_tensor_roles rule after establishing its inference "
                "semantics."
            )
        if role == "parameter" and name.endswith(".weight") and len(header.shape) >= 2:
            role = "linear_weight"
        refs.append(TensorRef(name, (name,), role=role))
    if not refs:
        raise SystemExit("Cohere ASR v2 checkpoint has no inference tensors")
    return refs


def _infer_arch(hf: dict[str, Any]) -> str:
    text = hf.get("text_config") if isinstance(hf.get("text_config"), dict) else hf
    root_mt = str(hf.get("model_type") or "").lower()
    if root_mt == "fish_omni" and text.get("model_type") == "fish_omni_text":
        return "qwen35"
    if root_mt == "gemma4_assistant":
        return "gemma4_assistant"
    mt = str(text.get("model_type") or hf.get("model_type") or "").lower()
    arch_names = [str(x).lower() for x in (text.get("architectures") or hf.get("architectures") or []) if isinstance(x, str)]
    contracts = (_load_safetensors_ck_map().get("architectures") or {})
    for ck_arch, contract in contracts.items():
        aliases = [str(ck_arch).lower()]
        if isinstance(contract, dict):
            aliases.extend(str(x).lower() for x in contract.get("aliases", []) if isinstance(x, str))
        if mt in aliases or any(name in aliases for name in arch_names):
            return str(ck_arch).lower()
    if "gemma" in mt and "4" in mt:
        return "gemma4"
    if "gemma" in mt and "3" in mt:
        return "gemma3"
    if mt in {"qwen4_exp", "qwen4_exp_text"} or any(
        "qwen4exp" in name or "qwen4_exp" in name for name in arch_names
    ):
        return "qwen4_exp"
    if "qwen3_5" in mt or "qwen3.5" in mt or "qwen35" in mt:
        return "qwen35"
    if "qwen3_vl" in mt or any("qwen3vl" in name or "qwen3_vl" in name for name in arch_names):
        return "qwen3vl"
    if "qwen3" in mt:
        return "qwen3"
    if "qwen2" in mt or mt == "qwen":
        return "qwen2"
    if "glm" in mt:
        return "glm4"
    if "llama" in mt:
        return "llama"
    if "nemotron_h" in mt or "nemotron-h" in mt:
        return "nemotron_h"
    return mt


def _refs_for_arch(arch: str, config: dict[str, Any], headers: dict[str, HeaderTensor]) -> list[TensorRef]:
    mapped_refs = _refs_from_safetensors_contract(arch, config, headers)
    if mapped_refs is not None:
        return mapped_refs
    tensor_mapper = str(_safetensors_arch_contract(arch).get("tensor_mapper") or "").strip().lower()
    if tensor_mapper == "qwen3_vl_vision":
        return _qwen3vl_vision_refs(config, headers)
    if tensor_mapper == "command_a_plus_text":
        return _command_a_plus_text_refs(config, headers)
    if tensor_mapper == "cohere_asr_v2":
        return _cohere_asr_v2_refs(config, headers)
    if arch == "gemma4_assistant":
        return _refs_from_safetensors_contract("gemma4_assistant", config, headers) or _llama_family_text_refs(config, headers)
    if arch == "gemma4":
        return _gemma4_text_refs(config, headers)
    if arch == "qwen35":
        return _qwen35_text_refs(config, headers)
    if arch == "qwen4_exp":
        return _qwen4_exp_text_refs(config, headers)
    if arch == "qwen3_vl_vision":
        return _qwen3vl_vision_refs(config, headers)
    if arch == "nemotron_h":
        return _nemotron_h_text_refs(config, headers)
    if arch == "kimi_vl":
        return _kimi_vl_text_refs(config, headers)
    if arch == "instella_moe":
        return _instella_moe_refs(config, headers)
    if arch in {"llama", "qwen2", "qwen3", "qwen3vl", "gemma3"}:
        return _llama_family_text_refs(config, headers)
    raise SystemExit(f"Unsupported safetensors arch for v8 importer: {arch}")


def _qwen35_decision_config(hf: dict[str, Any], vocab_size: int, *, model_dir: Path | None = None) -> dict[str, Any]:
    overrides = dict(hf.get("modeling_overrides") or {})
    attention = dict(overrides.get("attention") or {})
    sidecar = model_dir / "readout.json" if model_dir is not None else None
    if sidecar is not None and sidecar.is_file():
        declared = load_unique_json(sidecar)
        if not isinstance(declared, dict):
            raise ValueError("readout.json must contain a readout declaration")
        for field in ("readout", "n_slots"):
            if field in declared:
                if field in overrides and (type(overrides[field]) is not type(declared[field])
                                           or overrides[field] != declared[field]):
                    raise ValueError(f"conflicting {field} in config.json and readout.json")
                overrides[field] = declared[field]
        if "attention" in declared:
            masks = {"noncausal": "block_bidirectional", "causal": "causal"}
            mask = masks.get(declared["attention"])
            if mask is None or attention.get("full_attention", mask) != mask:
                raise ValueError("unsupported or conflicting attention in readout.json")
            attention["full_attention"] = mask
            # The legacy sidecar mask describes full attention only.
            attention.setdefault("linear_attention", "causal")
    block = attention.get("full_attention") == "block_bidirectional"
    if not block and "readout" not in overrides and "n_slots" not in overrides:
        return {}
    if not block or attention.get("linear_attention") != "causal":
        raise ValueError("decision readout requires block-bidirectional full attention and causal DeltaNet")
    readout = overrides.get("readout")
    if readout != "slot_lm":
        raise ValueError(f"unsupported decision readout {readout!r}; expected slot_lm")
    capacity = overrides.get("n_slots")
    if type(capacity) is not int or not 1 <= capacity <= min(vocab_size, 2**31 - 1):
        raise ValueError("slot_lm n_slots must be a positive integer within the vocabulary")
    return {
        "decision_attention": "block_bidirectional",
        "decision_readout": readout,
        "decision_slot_capacity": capacity,
    }


def _load_safetensors_template_for_arch(arch: str) -> dict[str, Any]:
    contract = _safetensors_arch_contract(arch)
    template_name = str(contract.get("template") or arch).strip().lower()
    return load_template_for_arch(template_name)


def _build_gemma4_attention_plan_from_hf(text: dict[str, Any], headers: dict[str, HeaderTensor]) -> dict[str, Any]:
    num_layers = int(text.get("num_hidden_layers") or 0)
    if num_layers <= 0:
        raise SystemExit("Gemma4 config missing num_hidden_layers")

    layer_types = [str(x) for x in (text.get("layer_types") or [])]
    if not layer_types:
        interval = int(text.get("full_attention_interval") or 5)
        layer_types = ["full_attention" if (layer + 1) % interval == 0 else "sliding_attention" for layer in range(num_layers)]
    if len(layer_types) != num_layers:
        raise SystemExit(f"Gemma4 layer_types length {len(layer_types)} != num_layers {num_layers}")

    shared_kv_layers = int(text.get("num_kv_shared_layers") or 0)
    if shared_kv_layers < 0 or shared_kv_layers > num_layers:
        raise SystemExit(
            f"Gemma4 num_kv_shared_layers must be between 0 and num_layers "
            f"(got {shared_kv_layers}, num_layers={num_layers})"
        )
    first_shared_kv_layer = num_layers - shared_kv_layers
    full_kv_producer = first_shared_kv_layer - 1
    sliding_kv_producer = first_shared_kv_layer - 2

    sliding_window = int(text.get("sliding_window") or 0)
    num_heads = int(text.get("num_attention_heads") or 0)
    num_kv_heads = int(text.get("num_key_value_heads") or 0)
    default_head_dim = int(text.get("head_dim") or 0)

    overrides = text.get("per_layer_config") or {}
    if not isinstance(overrides, dict):
        raise SystemExit("Gemma4 per_layer_config must be keyed by layer index")
    head_overrides: dict[int, tuple[int, int]] = {}
    for key, record in overrides.items():
        if not str(key).isascii() or not str(key).isdigit():
            raise SystemExit(f"invalid Gemma4 attention layer index {key!r}")
        layer = int(key)
        if layer >= num_layers or layer in head_overrides or not isinstance(record, dict):
            raise SystemExit(f"invalid or duplicate Gemma4 attention layer override {key!r}")
        dim = record.get("head_dim", default_head_dim)
        heads = record.get("num_key_value_heads", num_kv_heads)
        if type(dim) is not int or dim < 1 or type(heads) is not int or heads < 1 or num_heads % heads:
            raise SystemExit(f"invalid Gemma4 head geometry at layer {layer}")
        head_overrides[layer] = (dim, heads)

    rope_params = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    full_rope = rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), dict) else {}
    sliding_rope = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), dict) else {}
    full_partial = float(full_rope.get("partial_rotary_factor", 1.0) or 1.0)
    sliding_partial = float(sliding_rope.get("partial_rotary_factor", 1.0) or 1.0)

    layer_kinds: list[str] = []
    layer_kv_policy: list[str] = []
    layer_kv_source: list[int] = []
    layer_sliding_window: list[int] = []
    layer_rope_kind: list[str] = []
    layer_q_head_dim: list[int] = []
    layer_k_head_dim: list[int] = []
    layer_v_head_dim: list[int] = []
    layer_rotary_dim: list[int] = []
    layer_q_dim: list[int] = []
    layer_kv_dim: list[int] = []
    layer_num_kv_heads: list[int] = []
    layer_attention_plan: list[dict[str, Any]] = []

    for layer, raw_kind in enumerate(layer_types):
        attention_kind = "full" if raw_kind == "full_attention" else "sliding"
        owns_kv = layer < first_shared_kv_layer
        if owns_kv:
            kv_source = layer
        elif attention_kind == "sliding":
            kv_source = sliding_kv_producer
        else:
            kv_source = full_kv_producer
        if kv_source < 0:
            raise SystemExit("Gemma4 shared-KV plan has no producer layer to reuse")

        prefix = f"model.language_model.layers.{layer}.self_attn"
        q = headers.get(f"{prefix}.q_proj.weight")
        k = headers.get(f"{prefix}.k_proj.weight")
        v = headers.get(f"{prefix}.v_proj.weight")
        declared_dim, kv_heads = head_overrides.get(layer, (default_head_dim, num_kv_heads))
        q_dim = int(q.shape[0]) if q and q.shape else num_heads * declared_dim
        k_dim = int(k.shape[0]) if k and k.shape else kv_heads * declared_dim
        v_dim = int(v.shape[0]) if v and v.shape else k_dim
        if layer in head_overrides and (
            q_dim != num_heads * declared_dim or k_dim != kv_heads * declared_dim or v_dim != k_dim
        ):
            raise SystemExit(f"Gemma4 declared head geometry differs from projection widths at layer {layer}")
        q_head_dim = int(q_dim // max(1, num_heads)) if q_dim else declared_dim
        k_head_dim = int(k_dim // max(1, kv_heads)) if k_dim else declared_dim
        v_head_dim = int(v_dim // max(1, kv_heads)) if v_dim else k_head_dim
        partial = full_partial if attention_kind == "full" else sliding_partial
        rotary_dim = int(q_head_dim * partial)

        kind = f"{attention_kind}_attention_kv" if owns_kv else f"{attention_kind}_attention_shared_kv"
        layer_kinds.append(kind)
        layer_kv_policy.append("produce" if owns_kv else "reuse")
        layer_kv_source.append(kv_source)
        layer_sliding_window.append(sliding_window if attention_kind == "sliding" else 0)
        layer_rope_kind.append("full" if attention_kind == "full" else "swa")
        layer_q_head_dim.append(q_head_dim)
        layer_k_head_dim.append(k_head_dim)
        layer_v_head_dim.append(v_head_dim)
        layer_rotary_dim.append(rotary_dim)
        layer_q_dim.append(q_dim)
        layer_kv_dim.append(k_dim)
        layer_num_kv_heads.append(kv_heads)
        layer_attention_plan.append({
            "layer": layer,
            "kind": kind,
            "attention_kind": attention_kind,
            "kv_policy": "produce" if owns_kv else "reuse",
            "kv_source_layer": kv_source,
            "sliding_window": sliding_window if attention_kind == "sliding" else 0,
            "rope_kind": "full" if attention_kind == "full" else "swa",
            "q_head_dim": q_head_dim,
            "k_head_dim": k_head_dim,
            "v_head_dim": v_head_dim,
            "rotary_dim": rotary_dim,
            "q_dim": q_dim,
            "kv_dim": k_dim,
            **({"num_kv_heads": kv_heads} if head_overrides else {}),
        })

    layer_k_cache_offset: list[int] = []
    layer_v_cache_offset: list[int] = []
    kv_cache_token_stride_total = 0
    for heads, k_head, v_head in zip(layer_num_kv_heads, layer_k_head_dim, layer_v_head_dim, strict=True):
        k_elems = heads * int(k_head)
        v_elems = heads * int(v_head)
        layer_k_cache_offset.append(kv_cache_token_stride_total)
        kv_cache_token_stride_total += k_elems
        layer_v_cache_offset.append(kv_cache_token_stride_total)
        kv_cache_token_stride_total += v_elems

    return {
        "layer_types": layer_types,
        "layer_kinds": layer_kinds,
        "hybrid_block_pattern": layer_kinds[:],
        "layer_attention_plan": layer_attention_plan,
        "layer_kv_policy": layer_kv_policy,
        "layer_kv_source": layer_kv_source,
        "layer_sliding_window": layer_sliding_window,
        "layer_rope_kind": layer_rope_kind,
        "layer_q_head_dim": layer_q_head_dim,
        "layer_k_head_dim": layer_k_head_dim,
        "layer_v_head_dim": layer_v_head_dim,
        "layer_rotary_dim": layer_rotary_dim,
        "layer_q_dim": layer_q_dim,
        "layer_kv_dim": layer_kv_dim,
        **({"layer_num_kv_heads": layer_num_kv_heads} if head_overrides else {}),
        "layer_k_cache_offset": layer_k_cache_offset,
        "layer_v_cache_offset": layer_v_cache_offset,
        "kv_cache_layer_stride_variable": True,
        "kv_cache_token_stride_total": kv_cache_token_stride_total,
        "max_q_head_dim": max(layer_q_head_dim) if layer_q_head_dim else 0,
        "max_k_head_dim": max(layer_k_head_dim) if layer_k_head_dim else 0,
        "max_v_head_dim": max(layer_v_head_dim) if layer_v_head_dim else 0,
        "kv_cache_head_dim": max(
            max(layer_k_head_dim) if layer_k_head_dim else 0,
            max(layer_v_head_dim) if layer_v_head_dim else 0,
        ),
        "max_rotary_dim": max(layer_rotary_dim) if layer_rotary_dim else 0,
        "shared_kv_layers": shared_kv_layers,
        "first_shared_kv_layer": first_shared_kv_layer,
    }


_RWKV7_RANK_CONTRACT: dict[str, dict[str, Any]] = {
    "decay_rank": {
        "aliases": (
            "decay_rank",
            "decay_lora_rank",
            "lora_rank_decay",
            "decay_low_rank_dim",
        ),
        "tensors": (("att.w1", -1), ("att.w2", 0)),
    },
    "key_rank": {
        "aliases": (
            "key_rank",
            "iclr_rank",
            "iclr_lora_rank",
            "lora_rank_iclr",
            "a_low_rank_dim",
        ),
        "tensors": (("att.a1", -1), ("att.a2", 0)),
    },
    "value_rank": {
        "aliases": (
            "value_rank",
            "value_residual_mix_lora_rank",
            "lora_rank_value_residual_mix",
            "v_low_rank_dim",
        ),
        "tensors": (("att.v1", -1), ("att.v2", 0)),
    },
    "gate_rank": {
        "aliases": (
            "gate_rank",
            "gate_lora_rank",
            "lora_rank_gate",
            "gate_low_rank_dim",
        ),
        "tensors": (("att.g1", -1), ("att.g2", 0)),
    },
}


def _first_config_value(
    text: dict[str, Any], hf: dict[str, Any], keys: tuple[str, ...]
) -> Any:
    for source in (text, hf):
        for key in keys:
            value = source.get(key)
            if value is not None:
                return value
    return None


def _rwkv7_positive_rank(value: Any, label: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"RWKV-7 {label} must be a positive integer") from None
    if (
        isinstance(value, bool)
        or not math.isfinite(numeric)
        or int(numeric) != numeric
        or int(numeric) <= 0
    ):
        raise SystemExit(f"RWKV-7 {label} must be a positive integer")
    return int(numeric)


def _rwkv7_shape_ranks(
    headers: dict[str, HeaderTensor],
    num_layers: int,
    tensors: tuple[tuple[str, int], ...],
    embed_dim: int,
) -> dict[int, str]:
    """Read authoritative LoRA ranks from checkpoint tensor shapes."""
    found: dict[int, str] = {}
    for layer in range(num_layers):
        for suffix, axis in tensors:
            header = headers.get(f"rwkv7.blocks.{layer}.{suffix}")
            if header is None:
                continue
            shape = list(header.shape or [])
            rank_axis = axis % 2
            if (len(shape) != 2 or any(int(x) <= 0 for x in shape)
                    or int(shape[1 - rank_axis]) != embed_dim):
                raise SystemExit(
                    f"RWKV-7 invalid low-rank tensor geometry: rwkv7.blocks.{layer}.{suffix}{tuple(shape)}"
                )
            value = int(shape[rank_axis])
            found.setdefault(
                value,
                f"rwkv7.blocks.{layer}.{suffix}{tuple(shape)}",
            )
    return found


def _resolve_rwkv7_ranks(
    cfg: dict[str, Any],
    text: dict[str, Any],
    hf: dict[str, Any],
    headers: dict[str, HeaderTensor] | None,
    num_layers: int,
) -> None:
    """Normalize upstream RWKV-7 rank names and validate them against weights.

    Upstream RWKV-7 configs expose the four LoRA ranks under different names
    (``decay_lora_rank``, ``iclr_rank``, ``lora_rank_decay``,
    ``*_low_rank_dim``, ...) and some checkpoints omit them entirely, letting
    the reference implementation derive defaults. CKE's kernel maps always
    consume the canonical names, so resolve those here. Tensor shapes are the
    authoritative source and config values must agree with them.
    """
    for canonical, spec in _RWKV7_RANK_CONTRACT.items():
        configured = {
            _rwkv7_positive_rank(source[key], key)
            for source in (text, hf) for key in spec["aliases"]
            if source.get(key) is not None
        }
        if len(configured) > 1:
            raise SystemExit(f"RWKV-7 {canonical} has conflicting config aliases")
        explicit = next(iter(configured), None)
        shaped = (
            {}
            if headers is None
            else _rwkv7_shape_ranks(headers, num_layers, spec["tensors"], int(cfg["embed_dim"]))
        )
        if len(shaped) > 1:
            raise SystemExit(
                f"RWKV-7 {canonical} is inconsistent across checkpoint tensors: "
                + ", ".join(sorted(shaped.values()))
            )
        derived = next(iter(shaped), None)
        if explicit is not None and derived is not None and explicit != derived:
            raise SystemExit(
                f"RWKV-7 {canonical} config ({explicit}) disagrees with "
                f"checkpoint tensor shape ({derived})"
            )
        resolved = explicit if explicit is not None else derived
        if resolved is None:
            if headers is None:
                # Config-only call sites keep the historical optional behavior.
                continue
            raise SystemExit(
                f"RWKV-7 {canonical} is missing from both config and checkpoint "
                "tensor shapes; add it to config.json or provide the RWKV-7 rank tensors"
            )
        cfg[canonical] = resolved


def _build_config(
    model_dir: Path,
    arch: str,
    config_template: Path | None,
    headers: dict[str, HeaderTensor] | None = None,
) -> dict[str, Any]:
    hf = _hf_config(model_dir)
    base = _load_runtime_config_template(config_template)
    text = hf.get("text_config") if isinstance(hf.get("text_config"), dict) else hf
    cfg = dict(base)
    arch_contract = _safetensors_arch_contract(arch)
    contract_config = (
        arch_contract.get("config")
        if isinstance(arch_contract.get("config"), dict)
        else {}
    )
    for key, value in contract_config.items():
        cfg.setdefault(str(key), value)
    if arch == "parakeet_tdt":
        encoder = hf.get("encoder_config")
        if not isinstance(encoder, dict):
            raise SystemExit("Parakeet TDT config missing encoder_config")
        max_encoder_frames = int(encoder["max_position_embeddings"])
        hop_length = 160
        subsampling_factor = int(encoder["subsampling_factor"])
        max_feature_frames = max_encoder_frames * subsampling_factor
        max_source_frames = (max_feature_frames - 1) * hop_length
        conv_channels = int(encoder["subsampling_conv_channels"])
        subsampling_kernel = int(encoder["subsampling_conv_kernel_size"])
        subsampling_stride = int(encoder["subsampling_conv_stride"])
        stage0_frames = (max_feature_frames + subsampling_stride - 1) // subsampling_stride
        stage0_width = (int(encoder["num_mel_bins"]) + subsampling_stride - 1) // subsampling_stride
        workspace_elements = 2 * conv_channels * stage0_frames * stage0_width
        hidden_size = int(encoder["hidden_size"])
        intermediate_size = int(encoder["intermediate_size"])
        attention_heads = int(encoder["num_attention_heads"])
        block_token_elements = max_encoder_frames * hidden_size
        block_large_elements = max(
            max_encoder_frames * intermediate_size,
            (2 * max_encoder_frames - 1) * hidden_size,
            2 * block_token_elements,
        )
        block_workspace_elements = (
            5 * block_token_elements
            + block_large_elements
            + attention_heads * max_encoder_frames
        )
        cfg.update({
            "num_layers": int(encoder["num_hidden_layers"]),
            "num_hidden_layers": int(encoder["num_hidden_layers"]),
            "embed_dim": int(encoder["hidden_size"]),
            "hidden_size": int(encoder["hidden_size"]),
            "intermediate_size": int(encoder["intermediate_size"]),
            "num_heads": int(encoder["num_attention_heads"]),
            "num_attention_heads": int(encoder["num_attention_heads"]),
            "num_kv_heads": int(encoder["num_key_value_heads"]),
            "num_key_value_heads": int(encoder["num_key_value_heads"]),
            "head_dim": int(encoder["hidden_size"]) // int(encoder["num_attention_heads"]),
            "context_length": int(encoder["max_position_embeddings"]),
            "vocab_size": int(hf["vocab_size"]),
            "blank_token_id": int(hf["blank_token_id"]),
            "decoder_hidden_size": int(hf["decoder_hidden_size"]),
            "num_decoder_layers": int(hf["num_decoder_layers"]),
            "durations": [int(value) for value in hf["durations"]],
            "max_symbols_per_step": int(hf["max_symbols_per_step"]),
            "encoder_config": encoder,
            "audio_activation_profile": "circuit_declared",
            "audio_sample_rate": 16000,
            "audio_max_source_frames": max_source_frames,
            "audio_n_fft": 512,
            "audio_window_length": 400,
            "audio_hop_length": hop_length,
            "audio_power_bins": 257,
            "audio_feature_channels": int(encoder["num_mel_bins"]),
            "audio_feature_frames": max_feature_frames,
            "audio_feature_live_frames": max_feature_frames - 1,
            "audio_subsampling_conv_channels": conv_channels,
            "audio_subsampling_kernel_size": subsampling_kernel,
            "audio_subsampling_stride": subsampling_stride,
            "audio_subsampling_factor": subsampling_factor,
            "audio_subsampling_output_frames": max_encoder_frames,
            "audio_subsampling_workspace_elements": workspace_elements,
            "audio_subsampling_workspace_bytes": workspace_elements * 4,
            "audio_relative_position_frames": 2 * max_encoder_frames - 1,
            "audio_fastconformer_conv_kernel_size": int(encoder["conv_kernel_size"]),
            "audio_fastconformer_layer_norm_epsilon": 1.0e-5,
            "audio_fastconformer_batch_norm_epsilon": 1.0e-5,
            "audio_fastconformer_block_workspace_elements": block_workspace_elements,
            "audio_fastconformer_block_workspace_bytes": block_workspace_elements * 4,
            "audio_encoder_projection_size": int(hf["decoder_hidden_size"]),
            "audio_include_encoder_projection": str(
                cfg.get("artifact_scope") or ""
            ) not in {"audio_subsampling", "audio_encoder_block"},
            "audio_tdt_duration_count": len(hf["durations"]),
            "audio_tdt_joint_output_size": int(hf["vocab_size"]) + len(hf["durations"]),
            "audio_include_tdt_decode": str(cfg.get("artifact_scope") or "") not in {
                "audio_frontend", "audio_subsampling", "audio_encoder_block", "audio_encoder"
            },
            "audio_preemphasis_coefficient": 0.97,
            "audio_log_epsilon": 2.0 ** -24,
            "audio_normalization_epsilon": 1.0e-5,
        })
    if arch == "cohere_asr_v2":
        encoder = hf.get("encoder_config")
        decoder = hf.get("decoder_config")
        alignment = hf.get("alignment_head_config")
        if not all(isinstance(value, dict) for value in (encoder, decoder, alignment)):
            raise SystemExit(
                "Cohere ASR v2 config requires encoder_config, decoder_config, "
                "and alignment_head_config objects"
            )
        processor_path = model_dir / "processor_config.json"
        if not processor_path.is_file():
            raise SystemExit("Cohere ASR v2 checkpoint is missing processor_config.json")
        processor = load_unique_json(processor_path)
        feature = processor.get("feature_extractor")
        if not isinstance(feature, dict):
            raise SystemExit("Cohere ASR v2 processor is missing feature_extractor")
        max_audio_seconds = int(feature.get("max_audio_clip_s") or 0)
        sample_rate = int(feature.get("sampling_rate") or 0)
        hop_length = int(feature.get("hop_length") or 0)
        if min(max_audio_seconds, sample_rate, hop_length) <= 0:
            raise SystemExit("Cohere ASR v2 processor has invalid audio extents")
        max_source_frames = max_audio_seconds * sample_rate
        feature_frames = max_source_frames // hop_length + 1
        subsampling_factor = int(encoder["subsampling_factor"])
        encoder_frames = (feature_frames + subsampling_factor - 1) // subsampling_factor
        encoder_width = int(encoder["hidden_size"])
        encoder_heads = int(encoder["num_attention_heads"])
        decoder_width = int(decoder["hidden_size"])
        decoder_heads = int(decoder["num_attention_heads"])
        subsampling_workspace_bytes = {
            768: 1_209_871_552,
            1280: 1_210_323_136,
        }.get(encoder_width)
        if subsampling_workspace_bytes is None:
            raise SystemExit(
                "Cohere ASR v2 generated subsampling has no certified maximum "
                f"workspace contract for encoder width {encoder_width}"
            )
        # Pinned oneDNN 3.12 workspace query at the processor's maximum 438
        # encoder frames.  The generated entry point re-queries for the live
        # frame count; these values are the planner capacity ceiling.
        block_workspace_bytes = {
            768: 79_897_280,
            1280: 134_760_128,
        }.get(encoder_width)
        if block_workspace_bytes is None:
            raise SystemExit(
                "Cohere ASR v2 generated encoder blocks have no certified "
                f"maximum workspace contract for encoder width {encoder_width}"
            )
        encoder_finalize_workspace_bytes = {
            768: 2_918_464,
            1280: 4_266_048,
        }[encoder_width]
        decoder_token_capacity = int(
            cfg.get("audio_decoder_token_capacity")
            or min(128, int(decoder["max_position_embeddings"]))
        )
        if decoder_token_capacity <= 0 or decoder_token_capacity > int(
            decoder["max_position_embeddings"]
        ):
            raise SystemExit(
                "Cohere ASR v2 decoder token capacity must be positive and "
                "within max_position_embeddings"
            )
        # Pinned oneDNN 3.12 workspace queries at the declared generated
        # decoder capacity and maximum 438 encoder frames. Nano and 2B share
        # the 1024/3072/8q/4kv/128 decoder geometry.
        decoder_geometry = (
            decoder_width,
            int(decoder["intermediate_size"]),
            decoder_heads,
            int(decoder["num_key_value_heads"]),
            int(decoder["head_dim"]),
            encoder_frames,
        )
        decoder_workspaces = {
            128: (16_776_320, 4_984_896),
            256: (27_489_408, 9_965_632),
        }
        if decoder_geometry != (1024, 3072, 8, 4, 128, 438) or (
            decoder_token_capacity not in decoder_workspaces
        ):
            raise SystemExit(
                "Cohere ASR v2 generated decoder has no certified workspace "
                f"contract for geometry {decoder_geometry} and "
                f"token capacity {decoder_token_capacity}"
            )
        decoder_block_workspace_bytes, decoder_finalize_workspace_bytes = (
            decoder_workspaces[decoder_token_capacity]
        )
        cfg.update({
            "model": "cohere_asr_v2",
            "arch": "cohere_asr_v2",
            "model_type": "cohere_asr_v2",
            "num_layers": int(encoder["num_hidden_layers"]),
            "num_hidden_layers": int(encoder["num_hidden_layers"]),
            "embed_dim": encoder_width,
            "hidden_size": encoder_width,
            "intermediate_size": int(encoder["intermediate_size"]),
            "num_heads": encoder_heads,
            "num_attention_heads": encoder_heads,
            "num_kv_heads": encoder_heads,
            "num_key_value_heads": encoder_heads,
            "head_dim": encoder_width // encoder_heads,
            "context_length": int(decoder["max_position_embeddings"]),
            "vocab_size": int(decoder["vocab_size"]),
            "tie_word_embeddings": bool(hf.get("tie_word_embeddings", True)),
            "decoder_start_token_id": int(hf["decoder_start_token_id"]),
            "decoder_num_layers": int(decoder["num_hidden_layers"]),
            "decoder_hidden_size": decoder_width,
            "decoder_intermediate_size": int(decoder["intermediate_size"]),
            "decoder_num_heads": decoder_heads,
            "decoder_num_kv_heads": int(decoder["num_key_value_heads"]),
            "decoder_head_dim": int(decoder["head_dim"]),
            "decoder_context_length": int(decoder["max_position_embeddings"]),
            "encoder_config": encoder,
            "decoder_config": decoder,
            "alignment_head_config": alignment,
            "audio_sample_rate": sample_rate,
            "audio_activation_profile": "circuit_declared",
            "audio_max_clip_seconds": max_audio_seconds,
            "audio_quiet_boundary_search_seconds": int(feature.get("overlap_chunk_second") or 0),
            "audio_max_source_frames": max_source_frames,
            "audio_sample_extent": max_source_frames,
            "audio_preemphasis_coefficient": float(feature["preemphasis"]),
            "audio_dither": float(feature["dither"]),
            "audio_n_fft": int(feature["n_fft"]),
            "audio_window_length": int(feature["win_length"]),
            "audio_hop_length": hop_length,
            "audio_power_bins": int(feature["n_fft"]) // 2 + 1,
            "audio_feature_channels": int(encoder["num_mel_bins"]),
            "audio_feature_frames": feature_frames,
            "audio_feature_live_frames": feature_frames,
            "audio_log_epsilon": 2.0**-24,
            "audio_normalization_epsilon": 1.0e-5,
            "audio_dither_seed": max_source_frames,
            "audio_subsampling_factor": subsampling_factor,
            "audio_subsampling_output_frames": encoder_frames,
            "encoder_memory_length": encoder_frames,
            "dynamic_encoder_memory_length": True,
            "audio_subsampling_conv_channels": int(encoder["subsampling_conv_channels"]),
            "audio_subsampling_kernel_size": int(encoder["subsampling_conv_kernel_size"]),
            "audio_subsampling_stride": int(encoder["subsampling_conv_stride"]),
            "audio_subsampling_workspace_bytes": subsampling_workspace_bytes,
            "audio_fastconformer_block_workspace_bytes": block_workspace_bytes,
            "audio_encoder_finalize_workspace_bytes": encoder_finalize_workspace_bytes,
            "audio_decoder_token_capacity": decoder_token_capacity,
            "audio_transformer_decoder_block_workspace_bytes":
                decoder_block_workspace_bytes,
            "audio_transformer_decoder_finalize_workspace_bytes":
                decoder_finalize_workspace_bytes,
            "audio_fastconformer_conv_kernel_size": int(encoder["conv_kernel_size"]),
            "audio_encoder_projection_size": decoder_width,
            "audio_word_timestamp_layer": int(alignment["word_timestamp_layer"]),
            "audio_word_boundary_layer": int(alignment["word_boundary_layer"]),
            "audio_alignment_vocab_size": int(alignment["vocab_size"]),
            "audio_word_boundary_hidden_size": int(alignment["hidden_size"]),
            "audio_word_boundary_kernel_size": int(alignment["kernel_size"]),
            "audio_word_boundary_dilations": [int(x) for x in alignment["word_boundary_dilations"]],
            "rms_eps": float(encoder["rms_norm_eps"]),
            "rms_norm_eps": float(encoder["rms_norm_eps"]),
            "rope_theta": float(encoder["rope_parameters"]["rope_theta"]),
            "decoder_rope_theta": float(decoder["rope_parameters"]["rope_theta"]),
            "has_qk_norm": True,
            "uses_cross_attention": True,
            "numerical_contract_mode": "pytorch_bf16_storage",
            "production_kernel_heap_allocation": False,
        })
        if str(cfg.get("artifact_scope") or "") in {
            "audio_decoder", "audio_transcription"
        }:
            cfg["external_activation_slots"] = [
                "audio_decoder_token_ids",
                "audio_decoder_encoder",
            ]
    config_builder = str(arch_contract.get("config_builder") or "").strip().lower()
    cfg.setdefault("model", arch)
    cfg.setdefault("model_type", arch)
    cfg.setdefault("num_layers", text.get("num_hidden_layers"))
    cfg.setdefault("num_hidden_layers", text.get("num_hidden_layers"))
    cfg.setdefault("embed_dim", text.get("hidden_size"))
    cfg.setdefault("hidden_size", text.get("hidden_size"))
    cfg.setdefault("intermediate_size", text.get("intermediate_size"))
    cfg.setdefault("num_heads", text.get("num_attention_heads"))
    cfg.setdefault("num_attention_heads", text.get("num_attention_heads"))
    cfg.setdefault("num_kv_heads", text.get("num_key_value_heads"))
    cfg.setdefault("num_key_value_heads", text.get("num_key_value_heads"))
    cfg.setdefault("head_dim", text.get("head_dim") or (int(text.get("hidden_size", 0)) // max(1, int(text.get("num_attention_heads", 1)))))
    cfg.setdefault("vocab_size", text.get("vocab_size"))
    cfg.setdefault("context_length", text.get("max_position_embeddings") or text.get("sliding_window"))
    for token_key in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        token_value = text.get(token_key)
        if token_value is None:
            token_value = hf.get(token_key)
        if isinstance(token_value, (list, tuple)):
            token_value = token_value[0] if token_value else None
        if token_value is not None:
            cfg.setdefault(token_key, int(token_value))
    rope_params = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    full_rope = rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), dict) else {}
    sliding_rope = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), dict) else {}
    rope_parameters = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    cfg.setdefault("rope_theta", full_rope.get("rope_theta", rope_parameters.get("rope_theta", text.get("rope_theta", 1000000.0))))
    cfg.setdefault("rope_theta_swa", sliding_rope.get("rope_theta", 10000.0))
    mrope_sections_raw = rope_parameters.get("mrope_section") or []
    rope_interleaved = bool(rope_parameters.get("mrope_interleaved", False))
    if mrope_sections_raw:
        cfg.setdefault("rope_layout", "multi_section_1d")
    else:
        cfg.setdefault("rope_layout", "pairwise" if rope_interleaved else "split")
    cfg.setdefault("rope_param_mode", "per_layer_direct")
    cfg.setdefault("rms_eps", text.get("rms_norm_eps", text.get("rms_norm_epsilon", 1e-6)))
    cfg.setdefault("rms_norm_eps", cfg.get("rms_eps"))
    cfg.setdefault(
        "tie_word_embeddings",
        bool(text.get("tie_word_embeddings", hf.get("tie_word_embeddings", True))),
    )
    if arch in {"whisper_encoder", "whisper_decoder"}:
        embed_dim = int(hf.get("d_model") or 0)
        is_encoder = arch == "whisper_encoder"
        num_heads = int(
            hf.get("encoder_attention_heads" if is_encoder else "decoder_attention_heads")
            or 0
        )
        context_length = int(
            hf.get("max_source_positions" if is_encoder else "max_target_positions")
            or 0
        )
        feature_channels = int(hf.get("num_mel_bins") or 0)
        num_layers = int(
            hf.get("encoder_layers" if is_encoder else "decoder_layers")
            or hf.get("num_hidden_layers")
            or 0
        )
        intermediate_size = int(
            hf.get("encoder_ffn_dim" if is_encoder else "decoder_ffn_dim")
            or 0
        )
        if min(
            embed_dim,
            num_heads,
            context_length,
            feature_channels,
            num_layers,
            intermediate_size,
        ) <= 0:
            raise SystemExit(f"{arch} config is missing required dimensions")
        if embed_dim % num_heads != 0:
            raise SystemExit(
                f"{arch} d_model={embed_dim} is not divisible by heads={num_heads}"
            )
        contract = _safetensors_arch_contract(arch)
        contract_cfg = (
            contract.get("config") if isinstance(contract.get("config"), dict) else {}
        )
        cfg.update(contract_cfg)
        cfg.update(
            {
                "num_layers": num_layers,
                "num_hidden_layers": num_layers,
                "embed_dim": embed_dim,
                "hidden_size": embed_dim,
                "intermediate_size": intermediate_size,
                "num_heads": num_heads,
                "num_attention_heads": num_heads,
                "num_kv_heads": num_heads,
                "num_key_value_heads": num_heads,
                "head_dim": embed_dim // num_heads,
                "context_length": context_length,
                "attention_scale": 1.0 / math.sqrt(float(embed_dim // num_heads)),
                "rms_eps": 1.0e-5,
                "prefer_q8_activation": False,
                "numerical_contract_mode": "production",
                "tie_word_embeddings": bool(hf.get("tie_word_embeddings", True)),
                "vocab_size": 1 if is_encoder else int(hf.get("vocab_size") or 0),
            }
        )
        if is_encoder:
            cfg.update(
                {
                    "audio_sample_rate": 16000,
                    "audio_sample_extent": context_length * 2 * 160,
                    "audio_max_source_frames": context_length * 2 * 160 * 3,
                    "audio_resample_radius": 16,
                    "audio_n_fft": 400,
                    "audio_hop_length": 160,
                    "audio_power_bins": 201,
                    "audio_feature_channels": feature_channels,
                    "audio_feature_frames": context_length * 2,
                    "audio_conv1_output_channels": embed_dim,
                    "audio_conv2_output_channels": embed_dim,
                    "audio_conv1_kernel_size": 3,
                    "audio_conv1_stride": 1,
                    "audio_conv1_padding": 1,
                    "audio_conv1_output_frames": context_length * 2,
                    "audio_conv1_elements": embed_dim * context_length * 2,
                    "audio_conv2_kernel_size": 3,
                    "audio_conv2_stride": 2,
                    "audio_conv2_padding": 1,
                    "audio_conv2_output_frames": context_length,
                    "audio_conv2_elements": embed_dim * context_length,
                }
            )
        else:
            cfg.update(
                {
                    "encoder_memory_length": int(hf.get("max_source_positions") or 0),
                    "decoder_start_token_id": int(hf.get("decoder_start_token_id") or 0),
                    "eos_token_id": int(hf.get("eos_token_id") or 0),
                    "pad_token_id": int(hf.get("pad_token_id") or 0),
                    "uses_cross_attention": True,
                }
            )
    if arch == "nemotron_h":
        if mixed_weights(hf) or mixed_weights(text):
            raise SystemExit("Nemotron-H mixed-precision checkpoint mapping is not implemented")
        layer_kinds = _nemotron_backbone(text, int(cfg.get("num_layers") or 0))
        mamba_num_heads = int(text.get("mamba_num_heads") or 0)
        mamba_head_dim = int(text.get("mamba_head_dim") or 0)
        ssm_state_size = int(text.get("ssm_state_size") or 0)
        ssm_group_count = int(text.get("n_groups") or 0)
        ssm_conv_kernel = int(text.get("conv_kernel") or 0)
        ssm_inner_size = mamba_num_heads * mamba_head_dim
        mamba_conv_dim = ssm_inner_size + 2 * ssm_group_count * ssm_state_size
        mamba_projection_size = ssm_inner_size + mamba_conv_dim + mamba_num_heads
        cfg.update({
            "model": "nemotron_h",
            "arch": "nemotron_h",
            "model_type": "nemotron_h",
            "layer_kinds": layer_kinds,
            "hybrid_block_pattern": layer_kinds[:],
            "layer_state_policy": ["mamba2" if k == "mamba" else "none" for k in layer_kinds],
            "layer_attention_policy": ["full_attention" if k == "attention" else "none" for k in layer_kinds],
            "layer_recurrent_policy": ["mamba2" if k == "mamba" else "none" for k in layer_kinds],
            "layer_moe_policy": ["routed_relu2" if k == "moe" else "none" for k in layer_kinds],
            "layer_mlp_policy": ["relu2" if k == "mlp" else "none" for k in layer_kinds],
            "layer_kv_policy": ["attention_kv_cache" if k == "attention" else "none" for k in layer_kinds],
            "intermediate_dim": int(text.get("intermediate_size") or 0),
            "mamba_num_heads": mamba_num_heads,
            "mamba_head_dim": mamba_head_dim,
            "ssm_state_size": ssm_state_size,
            "ssm_conv_kernel": ssm_conv_kernel,
            "ssm_projection_layout": "mamba2_v_qk_dt",
            "ssm_conv_history_mode": "kernel_width",
            "recurrent_state_layout": "heads_head_dim_state",
            "ssm_group_count": ssm_group_count,
            "mamba_norm_group_size": int(ssm_inner_size // ssm_group_count) if ssm_group_count else int(mamba_head_dim),
            "chunk_size": int(text.get("chunk_size") or 0),
            "mamba_dt_min": _nemotron_dt_limit(text)[0],
            "mamba_dt_max": _nemotron_dt_limit(text)[1],
            "ssm_inner_size": ssm_inner_size,
            "ssm_conv_channels": mamba_conv_dim,
            "ssm_conv_history": max(ssm_conv_kernel, 0),
            "recurrent_num_heads": mamba_num_heads,
            "recurrent_head_dim": mamba_head_dim,
            "recurrent_state_heads": mamba_num_heads,
            "recurrent_state_rows": mamba_head_dim,
            "recurrent_state_cols": ssm_state_size,
            "mamba_conv_dim": mamba_conv_dim,
            "mamba_projection_size": mamba_projection_size,
            "moe_intermediate_size": int(text.get("moe_intermediate_size") or 0),
            "moe_shared_expert_intermediate_size": int(text.get("moe_shared_expert_intermediate_size") or 0),
            "n_routed_experts": int(text.get("n_routed_experts") or 0),
            "num_experts_per_tok": int(text.get("num_experts_per_tok") or 0),
            "n_group": int(text.get("n_group") or text.get("n_groups") or 0),
            "topk_group": int(text.get("topk_group") or 0),
            "norm_topk_prob": bool(text.get("norm_topk_prob", True)),
            "routed_scaling_factor": float(text.get("routed_scaling_factor") or 1.0),
            "rope_layout": "split",
            "rope_theta": float(text.get("rope_theta") or 10000.0),
            "rope_freq_base": float(text.get("rope_theta") or 10000.0),
            "use_rope_freq_factors": 0,
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "has_qk_norm": False,
            "prefill_policy": "batched",
        })

    if arch in {"kimi_vl", "instella_moe"}:
        rope_scaling = text.get("rope_scaling") if isinstance(text.get("rope_scaling"), dict) else {}
        first_dense = int(text.get("first_k_dense_replace") or 0)
        moe_freq = int(text.get("moe_layer_freq") or 1)
        num_layers = int(cfg.get("num_layers") or 0)
        layer_kinds = []
        for layer in range(num_layers):
            if layer < first_dense or (moe_freq > 0 and layer % moe_freq != 0):
                layer_kinds.append("mla_dense_mlp")
            else:
                layer_kinds.append("mla_moe")
        if arch == "instella_moe":
            farskip_start = int(text.get("farskip_start_idx") or 0)
            farskip_end = min(
                int(text.get("farskip_end_idx") or num_layers - 1),
                num_layers - 1,
            )
            first_farskip = True
            for layer, kind in enumerate(layer_kinds):
                if not bool(text.get("farskip", False)):
                    continue
                if not farskip_start <= layer <= farskip_end:
                    continue
                if kind == "mla_dense_mlp":
                    layer_kinds[layer] = "mla_gated_farskip_dense_mlp"
                elif kind == "mla_moe":
                    layer_kinds[layer] = (
                        "mla_gated_farskip_moe_first"
                        if first_farskip
                        else "mla_gated_farskip_moe"
                    )
                    first_farskip = False
            layer_kinds = [
                "mla_gated_dense_mlp" if kind == "mla_dense_mlp" else kind
                for kind in layer_kinds
            ]
        qk_nope = int(text.get("qk_nope_head_dim") or 0)
        qk_rope = int(text.get("qk_rope_head_dim") or 0)
        v_head = int(text.get("v_head_dim") or 0)
        cfg.update({
            "model": arch,
            "arch": arch,
            "model_type": arch,
            "layer_kinds": layer_kinds,
            "hybrid_block_pattern": layer_kinds[:],
            "layer_attention_policy": ["mla" for _ in layer_kinds],
            "layer_moe_policy": ["routed_swiglu" if "moe" in k else "none" for k in layer_kinds],
            "layer_mlp_policy": ["swiglu" if "dense_mlp" in k else "none" for k in layer_kinds],
            "layer_kv_policy": ["compressed_mla_kv" for _ in layer_kinds],
            "intermediate_dim": int(text.get("intermediate_size") or cfg.get("intermediate_size") or 0),
            "moe_intermediate_size": int(text.get("moe_intermediate_size") or 0),
            "n_shared_experts": int(text.get("n_shared_experts") or 0),
            "n_routed_experts": int(text.get("n_routed_experts") or 0),
            "num_experts_per_tok": int(text.get("num_experts_per_tok") or 0),
            "n_group": int(text.get("n_group") or 0),
            "topk_group": int(text.get("topk_group") or 0),
            "norm_topk_prob": bool(text.get("norm_topk_prob", True)),
            "router_num_groups": int(text.get("n_group") or 0),
            "router_topk_group": int(text.get("topk_group") or 0),
            "router_norm_topk_prob": 1 if bool(text.get("norm_topk_prob", True)) else 0,
            "routed_scaling_factor": float(text.get("routed_scaling_factor") or 1.0),
            "scoring_func": str(text.get("scoring_func") or "sigmoid"),
            "topk_method": str(text.get("topk_method") or "noaux_tc"),
            "kv_lora_rank": int(text.get("kv_lora_rank") or 0),
            "q_lora_rank": text.get("q_lora_rank"),
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "v_head_dim": v_head,
            "head_dim": qk_nope + qk_rope,
            "attention_scale": _effective_attention_scale(
                qk_nope + qk_rope, rope_scaling
            ),
            "rotary_dim": qk_rope,
            "mla_q_head_dim": qk_nope + qk_rope,
            "mla_k_head_dim": qk_nope + qk_rope,
            "mla_v_head_dim": v_head,
            "rope_layout": (
                "partial_interleaved_yarn"
                if arch == "instella_moe" and bool(text.get("rope_interleave", False))
                else "partial_pairwise_concat"
            ),
            "rope_theta": float(text.get("rope_theta") or 10000.0),
            "rope_freq_base": float(text.get("rope_theta") or 10000.0),
            "rope_scaling_type": str(rope_scaling.get("type") or "none"),
            "rope_scaling_factor": float(rope_scaling.get("factor") or 1.0),
            "rope_original_context_length": int(
                rope_scaling.get("original_max_position_embeddings")
                or text.get("max_position_embeddings")
                or cfg.get("context_length")
                or 0
            ),
            "rope_beta_fast": float(rope_scaling.get("beta_fast") or 0.0),
            "rope_beta_slow": float(rope_scaling.get("beta_slow") or 0.0),
            "rope_mscale": float(rope_scaling.get("mscale") or 1.0),
            "rope_mscale_all_dim": float(rope_scaling.get("mscale_all_dim") or 1.0),
            "has_attention_biases": False,
            "has_qk_norm": bool(text.get("qk_layernorm", False)) if arch == "instella_moe" else False,
            "gated_attention": bool(text.get("gated_attention", False)),
            "farskip": bool(text.get("farskip", False)),
            "farskip_start_idx": int(text.get("farskip_start_idx") or 0),
            "farskip_end_idx": int(text.get("farskip_end_idx") or num_layers - 1),
            "attn_only_farskip": bool(text.get("attn_only_farskip", False)),
            "mlp_only_farskip": bool(text.get("mlp_only_farskip", False)),
            "rope_interleave": bool(text.get("rope_interleave", False)),
            "rope_scaling": rope_scaling or None,
            "moe_shared_intermediate_size": int(text.get("moe_intermediate_size") or 0) * int(text.get("n_shared_experts") or 0),
            "prefill_policy": "batched",
        })

    if arch == "gemma4_assistant":
        headers = _load_safetensors_headers(model_dir)
        num_layers = int(cfg.get("num_layers") or 0)
        layer_types = [str(x) for x in (text.get("layer_types") or [])]
        if not layer_types and num_layers > 0:
            layer_types = ["full_attention" if layer == num_layers - 1 else "sliding_attention" for layer in range(num_layers)]
        layer_kinds = [
            "full_attention_q_only_k_eq_v" if kind == "full_attention" else "sliding_attention_q_only_k_eq_v"
            for kind in layer_types
        ]
        layer_q_dim: list[int] = []
        layer_o_input_dim: list[int] = []
        layer_q_norm_dim: list[int] = []
        layer_q_head_dim: list[int] = []
        layer_rotary_dim: list[int] = []
        for layer in range(num_layers):
            q = headers.get(f"model.layers.{layer}.self_attn.q_proj.weight")
            o = headers.get(f"model.layers.{layer}.self_attn.o_proj.weight")
            qn = headers.get(f"model.layers.{layer}.self_attn.q_norm.weight")
            layer_q_dim.append(int(q.shape[0]) if q and q.shape else int(cfg.get("num_heads") or 0) * int(cfg.get("head_dim") or 0))
            layer_o_input_dim.append(int(o.shape[1]) if o and len(o.shape) >= 2 else layer_q_dim[-1])
            layer_q_norm_dim.append(int(qn.shape[0]) if qn and qn.shape else int(cfg.get("head_dim") or 0))
            q_head = layer_q_norm_dim[-1]
            layer_q_head_dim.append(q_head)
            layer_rotary_dim.append(q_head)
        rope_params = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
        full_rope = rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), dict) else {}
        sliding_rope = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), dict) else {}
        cfg.update({
            "model": "gemma4_assistant",
            "arch": "gemma4_assistant",
            "model_type": "gemma4_assistant",
            "assistant_role": "mtp_drafter",
            "backbone_hidden_size": int(hf.get("backbone_hidden_size") or 0),
            "attention_k_eq_v": bool(text.get("attention_k_eq_v", True)),
            "num_kv_heads": int(cfg.get("num_heads") or text.get("num_attention_heads") or 0),
            "num_key_value_heads": int(cfg.get("num_heads") or text.get("num_attention_heads") or 0),
            "hidden_activation": str(text.get("hidden_activation") or "gelu_pytorch_tanh"),
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "global_head_dim": int(text.get("global_head_dim") or cfg.get("head_dim") or 0),
            "num_global_key_value_heads": int(text.get("num_global_key_value_heads") or 0),
            "num_kv_shared_layers": int(text.get("num_kv_shared_layers") or num_layers),
            "layer_types": layer_types,
            "layer_kinds": layer_kinds,
            "hybrid_block_pattern": layer_kinds[:],
            "layer_attention_policy": [
                "q_only_full_attention" if kind.startswith("full") else "q_only_sliding_attention"
                for kind in layer_kinds
            ],
            "layer_kv_policy": ["q_equals_k_equals_v" for _ in layer_kinds],
            "layer_recurrent_policy": ["none" for _ in layer_kinds],
            "layer_state_policy": ["none" for _ in layer_kinds],
            "layer_moe_policy": ["none" for _ in layer_kinds],
            "layer_mlp_policy": ["gelu_pytorch_tanh" for _ in layer_kinds],
            "layer_rope_kind": ["full" if kind.startswith("full") else "sliding" for kind in layer_kinds],
            "layer_sliding_window": [int(text.get("sliding_window") or 0) if not kind.startswith("full") else 0 for kind in layer_kinds],
            "layer_q_dim": layer_q_dim,
            "layer_o_input_dim": layer_o_input_dim,
            "layer_q_norm_dim": layer_q_norm_dim,
            "layer_q_head_dim": layer_q_head_dim,
            "layer_k_head_dim": layer_q_head_dim[:],
            "layer_v_head_dim": layer_q_head_dim[:],
            "layer_rotary_dim": layer_rotary_dim,
            "rope_layout": "split",
            "rope_param_mode": "per_layer_direct",
            "rope_theta": float(full_rope.get("rope_theta", cfg.get("rope_theta", 1000000.0)) or 1000000.0),
            "rope_theta_swa": float(sliding_rope.get("rope_theta", cfg.get("rope_theta_swa", 10000.0)) or 10000.0),
            "rope_partial_rotary_factor": float(full_rope.get("partial_rotary_factor", 1.0) or 1.0),
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "has_qk_norm": True,
            "has_k_norm": False,
            "prefill_policy": "batched",
            "tie_word_embeddings": bool(hf.get("tie_word_embeddings", text.get("tie_word_embeddings", True))),
            "use_ordered_embeddings": bool(hf.get("use_ordered_embeddings", False)),
            "assistant_pre_projection": True,
            "assistant_post_projection": True,
            "assistant_projection_mode": "mtp_bridge",
            "assistant_layer_scalar_mode": "layer_output_scale",
            "standalone_text_inference_supported": False,
        })

    if arch == "gemma4":
        headers = _load_safetensors_headers(model_dir)
        attention_plan = _build_gemma4_attention_plan_from_hf(text, headers)
        cfg.update({
            "model": "gemma4",
            "arch": "gemma4",
            "model_type": "gemma4",
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "has_qk_norm": True,
            "prefill_policy": "batched",
            "gemma4_per_layer_embedding": True,
            "rope_layout": "split",
            "rope_param_mode": "per_layer_direct",
            "num_kv_shared_layers": int(text.get("num_kv_shared_layers") or 0),
            "sampler_defaults": {"repeat_penalty": 1.05, "repeat_last_n": 64},
        })
        cfg.update(attention_plan)

    if arch == "glm4":
        partial_key = "partial_rotary_factor"
        contract = _safetensors_arch_contract("glm4")
        contract_cfg = contract.get("config") if isinstance(contract.get("config"), dict) else {}
        if isinstance(contract_cfg.get("partial_rotary_factor_key"), str):
            partial_key = str(contract_cfg["partial_rotary_factor_key"])
        partial = float(text.get(partial_key, text.get("partial_rotary_factor", 1.0)) or 1.0)
        head_dim_value = int(cfg.get("head_dim") or 0)
        rotary_dim = int(head_dim_value * partial) if head_dim_value > 0 else int(cfg.get("rotary_dim") or 0)
        cfg.update({k: v for k, v in contract_cfg.items() if k != "partial_rotary_factor_key"})
        cfg.update({
            "model": "glm4",
            "arch": "glm4",
            "model_type": "glm4",
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "attn_out_dim": int(cfg.get("num_heads") or 0) * head_dim_value,
            "rotary_dim": rotary_dim,
            "partial_rotary_factor": partial,
            "max_seq_len": int(cfg.get("context_length") or 0),
            "rms_eps": float(text.get("rms_norm_eps", cfg.get("rms_eps", 1e-5)) or 1e-5),
            "rms_norm_eps": float(text.get("rms_norm_eps", cfg.get("rms_eps", 1e-5)) or 1e-5),
            "rope_theta": float(text.get("rope_theta", cfg.get("rope_theta", 10000.0)) or 10000.0),
            "rope_freq_base": float(text.get("rope_theta", cfg.get("rope_theta", 10000.0)) or 10000.0),
            "has_attention_biases": bool(text.get("attention_bias", True)),
            "has_qk_norm": False,
            "prefill_policy": "batched",
        })


    if config_builder == "muse_glimmer_text":
        layer_types = [str(kind) for kind in (text.get("layer_types") or [])]
        layer_rope_theta = [float(value) for value in (text.get("layer_rope_theta") or [])]
        num_layers = int(cfg.get("num_layers") or 0)
        if len(layer_types) != num_layers:
            raise SystemExit(
                f"Muse-Glimmer layer_types has {len(layer_types)} entries for {num_layers} layers"
            )
        if len(layer_rope_theta) != num_layers:
            raise SystemExit(
                "Muse-Glimmer layer_rope_theta must declare one independent "
                f"value per layer; got {len(layer_rope_theta)} for {num_layers} layers"
            )
        unsupported = sorted(set(layer_types) - {"sliding_attention", "full_attention"})
        if unsupported:
            raise SystemExit(f"Muse-Glimmer has unsupported layer types: {unsupported}")
        head_dim = int(cfg.get("head_dim") or 0)
        num_heads = int(cfg.get("num_heads") or 0)
        num_kv_heads = int(cfg.get("num_kv_heads") or 0)
        attention_width = num_heads * head_dim
        kv_width = num_kv_heads * head_dim
        sliding_window = int(text.get("sliding_window") or 0)
        cfg.update({
            "model": "muse_glimmer_text",
            "arch": "muse_glimmer_text",
            "model_type": "muse_glimmer_text",
            "layer_types": layer_types,
            "layer_kinds": layer_types[:],
            "hybrid_block_pattern": layer_types[:],
            "layer_attention_policy": layer_types[:],
            "layer_mlp_policy": ["swiglu" for _ in layer_types],
            "layer_kv_policy": ["attention_kv_cache" for _ in layer_types],
            "layer_sliding_window": [
                sliding_window if kind == "sliding_attention" else 0
                for kind in layer_types
            ],
            "layer_rope_kind": [
                "swa" if theta != 0.0 else "none" for theta in layer_rope_theta
            ],
            "layer_rotary_dim": [head_dim if theta != 0.0 else 0 for theta in layer_rope_theta],
            "layer_q_dim": [attention_width for _ in layer_types],
            "layer_attention_output_dim": [attention_width for _ in layer_types],
            "layer_attention_gate_dim": [attention_width for _ in layer_types],
            "attn_out_dim": attention_width,
            "attn_gate_dim": attention_width,
            "q_dim": attention_width,
            "k_dim": kv_width,
            "v_dim": kv_width,
            "rotary_dim": head_dim,
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "sliding_window": sliding_window,
            "rope_theta": float(rope_parameters.get("rope_theta") or 500000.0),
            "rope_theta_swa": float(rope_parameters.get("rope_theta") or 500000.0),
            "rope_freq_base": float(rope_parameters.get("rope_theta") or 500000.0),
            "rms_eps": float(text.get("rms_norm_eps") or 1.0e-5),
            "rms_norm_eps": float(text.get("rms_norm_eps") or 1.0e-5),
            "post_norm_eps": float(text.get("post_norm_eps") or 1.0e-8),
            "qk_scale_factor": float(text.get("qk_scale_factor") or 1.0),
            "attention_scale": float(head_dim ** -0.5),
            "logit_scale": float(text.get("output_multiplier") or 1.0),
            "final_logit_softcapping": float(text.get("final_logit_softcapping") or 0.0),
            "has_qk_norm": True,
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "decoder_norm_storage_boundary": "bf16",
            "decoder_residual_storage_boundary": "bf16",
            "decode_kv_cache_dtype": "fp32",
            "prefer_q8_activation": False,
            "prefill_policy": "batched",
        })

    if config_builder == "cohere2_text":
        sliding_rope = (
            rope_parameters.get("sliding_attention")
            if isinstance(rope_parameters.get("sliding_attention"), dict)
            else {}
        )
        layer_kinds = [str(kind) for kind in (text.get("layer_types") or [])]
        num_layers = int(cfg.get("num_layers") or 0)
        if not layer_kinds and num_layers > 0:
            layer_kinds = [
                "full_attention" if (layer + 1) % 4 == 0 else "sliding_attention"
                for layer in range(num_layers)
            ]
        if len(layer_kinds) != num_layers:
            raise SystemExit(
                f"{arch} layer_types has {len(layer_kinds)} entries for {num_layers} layers"
            )
        mrope = [int(value) for value in (sliding_rope.get("mrope_section") or [])]
        head_dim = int(cfg.get("head_dim") or 0)
        cfg.update({
            "model": arch,
            "arch": arch,
            "model_type": arch,
            "layer_kinds": layer_kinds,
            "hybrid_block_pattern": layer_kinds[:],
            "layer_attention_policy": layer_kinds[:],
            "layer_mlp_policy": ["parallel_swiglu" for _ in layer_kinds],
            "layer_kv_policy": ["attention_kv_cache" for _ in layer_kinds],
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "attn_out_dim": int(cfg.get("num_heads") or 0) * head_dim,
            "rotary_dim": head_dim,
            "max_seq_len": int(cfg.get("context_length") or 0),
            "rms_eps": float(text.get("layer_norm_eps", cfg.get("rms_eps", 1e-5)) or 1e-5),
            "rms_norm_eps": float(text.get("layer_norm_eps", cfg.get("rms_eps", 1e-5)) or 1e-5),
            "sliding_window": int(text.get("sliding_window") or 0),
            "logit_scale": float(text.get("logit_scale") or 1.0),
            "rope_layout": "multi_section_1d",
            "rope_param_mode": "per_layer_direct",
            "rope_theta": float(sliding_rope.get("rope_theta") or 10000.0),
            "rope_freq_base": float(sliding_rope.get("rope_theta") or 10000.0),
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "has_qk_norm": False,
            "prefill_policy": "batched",
            "image_token_id": int(hf.get("image_token_id") or 0),
            "video_token_id": int(hf.get("video_token_id") or 0),
            "num_deepstack_layers": len((hf.get("vision_config") or {}).get("deepstack_visual_indexes") or []),
        })
        if mrope:
            cfg["mrope_sections"] = mrope + ([0] if len(mrope) == 3 else [])
            cfg["mrope_n_dims"] = head_dim or sum(mrope)
            cfg["mrope_interleaved"] = bool(sliding_rope.get("mrope_interleaved", False))

    if arch == "cohere_command_a_plus_text":
        raw_layer_kinds = [str(kind) for kind in (text.get("layer_types") or [])]
        cfg.update({
            "model": arch,
            "arch": arch,
            "model_type": arch,
            "layer_kinds": [f"moe_{kind}" for kind in raw_layer_kinds],
            "hybrid_block_pattern": [f"moe_{kind}" for kind in raw_layer_kinds],
            "layer_attention_policy": raw_layer_kinds,
            "layer_mlp_policy": ["parallel_routed_and_shared_swiglu" for _ in raw_layer_kinds],
            "n_routed_experts": int(text.get("num_experts") or 0),
            "num_experts": int(text.get("num_experts") or 0),
            "num_experts_per_tok": int(text.get("num_experts_per_tok") or 0),
            "experts_per_tok": int(text.get("num_experts_per_tok") or 0),
            "n_shared_experts": int(text.get("num_shared_experts") or 0),
            "num_shared_experts": int(text.get("num_shared_experts") or 0),
            "moe_intermediate_size": int(text.get("intermediate_size") or 0),
            "moe_shared_expert_intermediate_size": int(text.get("intermediate_size") or 0) * int(text.get("num_shared_experts") or 0),
            "router_num_groups": 1,
            "router_topk_group": 1,
            "router_norm_topk_prob": 1 if bool(text.get("norm_topk_prob", True)) else 0,
            "routed_scaling_factor": 1.0,
            "scoring_func": str(text.get("expert_selection_fn") or "sigmoid"),
            "moe_shared_combination_scale": 0.5 if str(text.get("shared_expert_combination_strategy") or "sum") == "average" else 1.0,
            "rope_layout": "pairwise",
            "rope_theta": float(text.get("rope_theta") or 50000.0),
            "rope_freq_base": float(text.get("rope_theta") or 50000.0),
            "rotary_dim": int(cfg.get("head_dim") or 0),
            "prefer_q8_0_contract": True,
            "prefill_policy": "batched",
        })

    if arch == "qwen3vl":
        rope_scaling = text.get("rope_scaling") if isinstance(text.get("rope_scaling"), dict) else {}
        rope_params_effective = rope_scaling or rope_parameters
        mrope = list(rope_params_effective.get("mrope_section") or [])
        cfg.update({
            "model": "qwen3vl",
            "arch": "qwen3vl",
            "model_type": "qwen3vl",
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "attn_out_dim": int(cfg.get("num_heads") or 0) * int(cfg.get("head_dim") or 0),
            "rotary_dim": int(cfg.get("head_dim") or 0),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "rope_layout": "multi_section_1d" if mrope else "pairwise",
            "rope_param_mode": "per_layer_direct",
            "rope_theta": float(text.get("rope_theta", cfg.get("rope_theta", 5000000.0)) or 5000000.0),
            "rope_freq_base": float(text.get("rope_theta", cfg.get("rope_theta", 5000000.0)) or 5000000.0),
            "has_attention_biases": bool(text.get("attention_bias", False)),
            "has_qk_norm": True,
            "prefill_policy": "batched",
            "image_token_id": int(hf.get("image_token_id") or 0),
            "video_token_id": int(hf.get("video_token_id") or 0),
            "vision_start_token_id": int(hf.get("vision_start_token_id") or 0),
            "vision_end_token_id": int(hf.get("vision_end_token_id") or 0),
            "num_deepstack_layers": len((hf.get("vision_config") or {}).get("deepstack_visual_indexes") or []),
            "decoder_norm_storage_boundary": "bf16",
            "decoder_norm_reduction_policy": "pytorch_avx2_cascade_exact",
            "decoder_qk_norm_reduction_policy": "pytorch_avx2_cascade_exact",
            "decoder_projection_reduction_policy": "pytorch_onednn_brgemm_exact",
            "decoder_residual_storage_boundary": "bf16",
            "decoder_mrope_storage_boundary": "pytorch_bf16_exact",
            "decoder_swiglu_storage_boundary": "pytorch_bf16_exact",
            "decode_kv_cache_dtype": "bf16",
        })
        if mrope:
            cfg["mrope_sections"] = [int(v) for v in mrope] + ([0] if len(mrope) == 3 else [])
            cfg["mrope_n_dims"] = int(cfg.get("head_dim") or sum(int(v) for v in mrope))
            cfg["mrope_interleaved"] = bool(rope_params_effective.get("mrope_interleaved", False))

    if arch == "qwen3_vl_vision" or config_builder == "qwen3_vl_vision":
        vision = hf.get("vision_config") if isinstance(hf.get("vision_config"), dict) else {}
        headers = _load_safetensors_headers(model_dir)
        hidden = int(vision.get("hidden_size") or 0)
        num_heads = int(vision.get("num_heads") or vision.get("num_attention_heads") or 0)
        head_dim = int(hidden // max(1, num_heads)) if hidden else 0
        depth = int(vision.get("depth") or vision.get("num_hidden_layers") or 0)
        patch_size = int(vision.get("patch_size") or 16)
        temporal_patch_size = int(vision.get("temporal_patch_size") or 2)
        channels = int(vision.get("num_channels") or vision.get("in_channels") or 3)
        pos_rows = int(vision.get("num_position_embeddings") or 0)
        pos_header = headers.get("model.visual.pos_embed.weight")
        if pos_header and pos_header.shape:
            pos_rows = int(pos_header.shape[0])
        grid = int(round(pos_rows ** 0.5)) if pos_rows > 0 else 0
        if grid * grid != pos_rows:
            grid = pos_rows
        merge = int(vision.get("spatial_merge_size") or hf.get("spatial_merge_size") or 2)
        merge_factor = merge * merge
        projector_in = hidden * merge_factor
        merger_fc1 = headers.get("model.visual.merger.linear_fc1.weight")
        merger_fc2 = headers.get("model.visual.merger.linear_fc2.weight")
        projector_hidden = int(merger_fc1.shape[0]) if merger_fc1 and merger_fc1.shape else projector_in
        projector_out = int(vision.get("out_hidden_size") or (merger_fc2.shape[0] if merger_fc2 and merger_fc2.shape else text.get("hidden_size") or 0))
        deepstack_layers = [int(x) for x in (vision.get("deepstack_visual_indexes") or vision.get("deepstack_layer_indices") or [])]
        preproc = {}
        preproc_path = model_dir / "preprocessor_config.json"
        if preproc_path.exists():
            try:
                preproc = json.loads(preproc_path.read_text(encoding="utf-8"))
            except Exception:
                preproc = {}
        preproc_size = preproc.get("size") if isinstance(preproc.get("size"), dict) else {}
        image_min_pixels = int(
            preproc.get("min_pixels")
            or preproc_size.get("shortest_edge")
            or 0
        )
        image_max_pixels = int(
            preproc.get("max_pixels")
            or preproc_size.get("longest_edge")
            or 0
        )
        if head_dim > 0:
            axis_pairs = max(1, head_dim // 4)
            # Vision M-RoPE has two spatial axes. Keep the four-slot ABI, but
            # do not populate decoder-only time/extra sections.
            vision_mrope_sections = [axis_pairs, axis_pairs, 0, 0]
        else:
            vision_mrope_sections = [1, 1, 0, 0]
        cfg.update({
            "model": arch,
            "arch": arch,
            "model_type": arch,
            "num_layers": depth,
            "num_hidden_layers": depth,
            "embed_dim": hidden,
            "hidden_size": hidden,
            "intermediate_size": int(vision.get("intermediate_size") or 0),
            "intermediate_dim": int(vision.get("intermediate_size") or 0),
            "num_heads": num_heads,
            "num_attention_heads": num_heads,
            "num_kv_heads": num_heads,
            "num_key_value_heads": num_heads,
            "head_dim": head_dim,
            "attn_out_dim": hidden,
            "q_dim": hidden,
            "k_dim": hidden,
            "v_dim": hidden,
            "context_length": pos_rows,
            "max_seq_len": pos_rows,
            "vocab_size": int(text.get("vocab_size") or 0),
            "n_vocab": int(text.get("vocab_size") or 0),
            "image_size": int(grid * patch_size) if grid > 0 else int(preproc.get("size", {}).get("shortest_edge", 0) or 0),
            "image_height": int(grid * patch_size) if grid > 0 else 0,
            "image_width": int(grid * patch_size) if grid > 0 else 0,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "vision_channels": channels,
            "patch_dim": channels * patch_size * patch_size,
            "vision_grid_h": grid,
            "vision_grid_w": grid,
            "position_grid_size": grid,
            "position_interpolation_policy": "align_corners_bilinear",
            "vision_position_storage_boundary": "bf16",
            "vision_num_patches": pos_rows,
            "spatial_merge_size": merge,
            "spatial_merge_factor": merge_factor,
            "vision_merged_tokens": int(pos_rows // max(1, merge_factor)),
            "projector_in_dim": projector_in,
            "projector_hidden_dim": projector_hidden,
            "projector_out_dim": projector_out,
            "projector_total_out_dim": int(projector_out * (1 + len(deepstack_layers))),
            "projection_dim": projector_out,
            "deepstack_layer_indices": deepstack_layers,
            "num_deepstack_layers": len(deepstack_layers),
            "image_mean": [float(v) for v in preproc.get("image_mean", [0.48145466, 0.4578275, 0.40821073])[:3]],
            "image_std": [float(v) for v in preproc.get("image_std", [0.26862954, 0.26130258, 0.27577711])[:3]],
            "image_min_pixels": image_min_pixels,
            "image_max_pixels": image_max_pixels,
            "preproc_image_size": int(preproc_size.get("shortest_edge", 0) or 0),
            "image_resize_factor": int(patch_size * merge),
            "image_resize_preserve_aspect": not bool(preproc.get("default_to_square", True)),
            "rope_layout": "multi_section_2d",
            "vision_mrope_sections": vision_mrope_sections,
            "vision_mrope_n_dims": max(1, int(head_dim)),
            "vision_patch_projection_reduction_policy": "pytorch_onednn_conv3d_exact",
            "vision_patch_frontend": "integrated_temporal2",
            "vision_mrope_storage_boundary": "bf16",
            "vision_mrope_reduction_policy": "pytorch_mkl_exact",
            "vision_layernorm_storage_boundary": "bf16",
            "vision_layernorm_reduction_policy": "pytorch_welford_exact",
            "vision_projection_storage_boundary": "bf16",
            "vision_projection_reduction_policy": "pytorch_onednn_brgemm_exact",
            "vision_attention_storage_boundary": "bf16",
            "vision_residual_storage_boundary": "bf16",
            "vision_activation_storage_boundary": "bf16",
            "vision_mrope_freq_base": 10000.0,
            "vision_mrope_freq_scale": 1.0,
            "vision_mrope_ext_factor": 0.0,
            "vision_mrope_attn_factor": 1.0,
            "vision_mrope_beta_fast": 32.0,
            "vision_mrope_beta_slow": 1.0,
            "vision_mrope_original_context_length": 32768,
            "prefer_q8_activation": False,
            "has_vision_encoder": True,
            "dtype": "bf16",
        })
        if arch == "cohere_compass_vision" and "resample" in preproc:
            resample = preproc["resample"]
            # Hugging Face serializes Pillow's integer resampling enum.
            algorithms = {2: "bilinear", 3: "bicubic"}
            if type(resample) is not int or resample not in algorithms:
                raise SystemExit(f"unsupported Cohere Compass image resampling mode: {resample!r}")
            cfg["image_resize_algorithm"] = algorithms[resample]

    if arch == "qwen4_exp":
        if headers is None:
            headers = _load_safetensors_headers(model_dir)
        if any(str(value).lower() in {"qwen4_moe", "qwen4_moe_text", "qwen4moeforconditionalgeneration"}
               for value in (hf.get("model_type"), text.get("model_type"),
                             *(hf.get("architectures") or []), *(text.get("architectures") or []))):
            _validate_moe_text_profile(hf, text, headers, arch_contract["moe_text_profile"])
            cfg["source_model_type"] = text["model_type"]
        architecture = _qwen4_exp_architecture_metadata(hf)
        recurrent_qkv_weight_dtypes = {
            _header_dtype_to_ck(header.dtype)[0]
            for name, header in headers.items()
            if name.endswith(".linear_attn.in_proj_qkv.weight")
        }
        if len(recurrent_qkv_weight_dtypes) > 1:
            raise SystemExit(
                "Qwen4-Exp recurrent QKV projection weights must use one "
                "storage dtype; found "
                f"{sorted(recurrent_qkv_weight_dtypes)}"
            )
        recurrent_qkv_weight_dtype = (
            next(iter(recurrent_qkv_weight_dtypes))
            if recurrent_qkv_weight_dtypes
            else ""
        )
        layer_types = list(architecture["layer_types"])
        layer_kinds = list(architecture["layer_kinds"])
        circuit_layer_kinds = [
            f"{kind}_ple" if layer in architecture["ple_owner_layers"] else kind
            for layer, kind in enumerate(layer_kinds)
        ]
        execution_plan: list[dict[str, Any]] = []
        for layer, kind in enumerate(layer_kinds):
            recurrent = kind == "recurrent"
            execution_plan.append({
                "layer": layer,
                "kind": kind,
                "state_policy": "recurrent_state" if recurrent else "kv_cache",
                "attention_policy": "none" if recurrent else "qsa_sparse",
                "recurrent_policy": "deltanet" if recurrent else "none",
                "kv_policy": "none" if recurrent else "produce",
                "ple": layer in architecture["ple_owner_layers"],
            })
        cfg.update({
            "model": "qwen4_exp",
            "arch": "qwen4_exp",
            "model_type": "qwen4_exp",
            "intermediate_size": int(architecture["moe_intermediate_size"]),
            "intermediate_dim": int(architecture["moe_intermediate_size"]),
            "n_routed_experts": int(architecture["num_experts"]),
            "experts_per_tok": int(architecture["num_experts_per_tok"]),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "rotary_dim": int(architecture["rotary_dim"]),
            "mrope_sections": list(architecture["mrope_sections"]),
            "mrope_n_dims": int(architecture["mrope_n_dims"]),
            "mrope_interleaved": bool(architecture["mrope_interleaved"]),
            "layer_types": layer_types,
            "layer_kinds": layer_kinds,
            "circuit_layer_kinds": circuit_layer_kinds,
            "layer_execution_plan": execution_plan,
            "layer_state_policy": [row["state_policy"] for row in execution_plan],
            "layer_attention_policy": [row["attention_policy"] for row in execution_plan],
            "layer_recurrent_policy": [row["recurrent_policy"] for row in execution_plan],
            "layer_kv_policy": [row["kv_policy"] for row in execution_plan],
            "has_qk_norm": True,
            "has_attention_biases": False,
            "prefill_policy": "batched",
            "recurrent_state_physical_layout": "head_key_value_contiguous",
            "ssm_conv_kernel": int(text.get("linear_conv_kernel_dim") or 4),
            "ssm_state_size": int(architecture["linear_key_head_dim"]),
            "ssm_group_count": int(architecture["linear_num_key_heads"]),
            "ssm_time_step_rank": int(architecture["linear_num_value_heads"]),
            "ssm_inner_size": int(architecture["linear_num_value_heads"] * architecture["linear_value_head_dim"]),
            "q_dim": int(architecture["linear_num_key_heads"] * architecture["linear_key_head_dim"]),
            "k_dim": int(architecture["linear_num_key_heads"] * architecture["linear_key_head_dim"]),
            "v_dim": int(architecture["linear_num_value_heads"] * architecture["linear_value_head_dim"]),
            "ssm_conv_channels": int(
                2 * architecture["linear_num_key_heads"] * architecture["linear_key_head_dim"]
                + architecture["linear_num_value_heads"] * architecture["linear_value_head_dim"]
            ),
            "recurrent_num_heads": int(architecture["linear_num_value_heads"]),
            "recurrent_head_dim": int(architecture["linear_value_head_dim"]),
            "attn_out_dim": int(architecture["num_attention_heads"] * int(text.get("head_dim") or 0)),
            "attn_q_gate_proj_dim": int(2 * architecture["num_attention_heads"] * int(text.get("head_dim") or 0)),
            "qsa_index_proj_dim": int(
                (architecture["indexer_n_heads"] + architecture["indexer_kv_heads"])
                * architecture["indexer_head_dim"]
            ),
            "qsa_selection_width": int(
                architecture["indexer_budget"] + architecture["indexer_compress_ratio"] - 1
            ),
            "qsa_block_topk": int(
                architecture["indexer_budget"] // architecture["indexer_compress_ratio"]
            ),
            "ple_ngram_heads": int((architecture["ngram_size"] - 1) * architecture["heads_per_ngram"]),
            "ple_token_history": int(architecture["ngram_size"] - 1),
            "ple_ngram_head_dim": int(
                architecture["ple_embed_dim"]
                // ((architecture["ngram_size"] - 1) * architecture["heads_per_ngram"])
            ),
            "ple_conv_history": int(
                (architecture["ple_conv_kernel_size"] - 1) * architecture["ngram_size"]
            ),
            "ple_eos_token_id": int(cfg.get("eos_token_id") or 0),
            "decoder_norm_storage_boundary": "bf16",
            "decoder_residual_storage_boundary": "bf16",
            "decode_kv_cache_dtype": "bf16",
            **architecture,
        })
        if recurrent_qkv_weight_dtype:
            cfg["recurrent_qkv_weight_dtype"] = recurrent_qkv_weight_dtype

    if arch == "qwen35":
        decision = _qwen35_decision_config(hf, int(cfg.get("vocab_size") or 0), model_dir=model_dir)
        cfg.update(decision)
        architecture = _qwen35_architecture_metadata(hf)
        headers = _load_safetensors_headers(model_dir)
        q_gate_proj_dim = 0
        attn_out_dim = 0
        recurrent_q_dim = int(text.get("linear_num_key_heads", 0) or 0) * int(text.get("linear_key_head_dim", 0) or 0)
        recurrent_k_dim = recurrent_q_dim
        recurrent_v_dim = int(text.get("linear_num_value_heads", 0) or 0) * int(text.get("linear_value_head_dim", 0) or 0)
        recurrent_qkv_weight_dtypes: set[str] = set()
        ssm_time_step_rank = 0
        for name, h in headers.items():
            if name.endswith(".self_attn.q_proj.weight") and len(h.shape) >= 2:
                q_gate_proj_dim = int(h.shape[0])
                if q_gate_proj_dim % 2 == 0:
                    attn_out_dim = q_gate_proj_dim // 2
            elif name.endswith(".linear_attn.in_proj_qkv.weight") and len(h.shape) >= 2:
                recurrent_qkv_weight_dtypes.add(_header_dtype_to_ck(h.dtype)[0])
                total = int(h.shape[0])
                if recurrent_q_dim <= 0 or recurrent_k_dim <= 0 or recurrent_v_dim <= 0:
                    recurrent_q_dim = total // 3
                    recurrent_k_dim = total // 3
                    recurrent_v_dim = total - recurrent_q_dim - recurrent_k_dim
            elif name.endswith(".linear_attn.in_proj_a.weight") and len(h.shape) >= 2:
                ssm_time_step_rank = max(ssm_time_step_rank, int(h.shape[0]))
        if attn_out_dim <= 0:
            attn_out_dim = int(text.get("num_attention_heads", cfg.get("num_heads", 0))) * int(text.get("head_dim", cfg.get("head_dim", 0)))
        if q_gate_proj_dim <= 0:
            q_gate_proj_dim = attn_out_dim * 2
        if ssm_time_step_rank <= 0:
            ssm_time_step_rank = int(text.get("linear_num_key_heads") or text.get("linear_num_value_heads") or 0)
        if len(recurrent_qkv_weight_dtypes) > 1:
            raise SystemExit(
                "Qwen3.5 recurrent QKV projection weights must use one storage dtype; "
                f"found {sorted(recurrent_qkv_weight_dtypes)}"
            )
        recurrent_qkv_weight_dtype = (
            next(iter(recurrent_qkv_weight_dtypes))
            if recurrent_qkv_weight_dtypes
            else ""
        )

        layer_types = list(architecture["layer_types"])
        layer_kinds = list(architecture["layer_kinds"])
        execution_plan = build_qwen35_execution_plan(layer_kinds)
        cfg.update({
            "model": "qwen35",
            "arch": "qwen35",
            "model_type": "qwen35",
            "attn_out_dim": int(attn_out_dim),
            "attn_q_gate_proj_dim": int(q_gate_proj_dim),
            "intermediate_dim": int(cfg.get("intermediate_size") or 0),
            "max_seq_len": int(cfg.get("context_length") or 0),
            "rotary_dim": int(architecture["rotary_dim"]),
            "mrope_sections": list(architecture["mrope_sections"]),
            "mrope_n_dims": int(architecture["mrope_n_dims"]),
            "mrope_interleaved": bool(architecture["mrope_interleaved"]),
            "has_qk_norm": any(kind == "full_attention" for kind in layer_kinds),
            "has_attention_biases": False,
            "layer_types": layer_types,
            "layer_kinds": layer_kinds,
            "hybrid_block_pattern": layer_kinds[:],
            "layer_execution_plan": execution_plan["layer_execution_plan"],
            "layer_state_policy": execution_plan["layer_state_policy"],
            "layer_attention_policy": execution_plan["layer_attention_policy"],
            "layer_recurrent_policy": execution_plan["layer_recurrent_policy"],
            "layer_kv_policy": execution_plan["layer_kv_policy"],
            "prefill_policy": "batched",
            "recurrent_state_physical_layout": (
                "head_key_value_contiguous"
                if recurrent_qkv_weight_dtype == "bf16"
                else "head_value_key_contiguous"
            ),
            "full_attention_interval": int(architecture["full_attention_interval"]),
            "ssm_conv_kernel": int(text.get("linear_conv_kernel_dim") or 4),
            "ssm_state_size": int(text.get("linear_key_head_dim") or max(1, recurrent_q_dim)),
            "ssm_group_count": int(text.get("linear_num_key_heads") or max(1, recurrent_q_dim // max(1, int(text.get("linear_key_head_dim") or recurrent_q_dim)))),
            "ssm_time_step_rank": int(ssm_time_step_rank),
            "ssm_inner_size": int(recurrent_v_dim),
            "q_dim": int(recurrent_q_dim),
            "k_dim": int(recurrent_k_dim),
            "v_dim": int(recurrent_v_dim),
            "gate_dim": int(ssm_time_step_rank),
            "ssm_conv_channels": int(recurrent_q_dim + recurrent_k_dim + recurrent_v_dim),
            "recurrent_num_heads": int(ssm_time_step_rank),
            "recurrent_head_dim": int(recurrent_v_dim // max(1, ssm_time_step_rank)) if ssm_time_step_rank else int(text.get("linear_key_head_dim") or 0),
            "sampler_defaults": {"repeat_penalty": 1.12, "repeat_last_n": 96, "no_repeat_ngram_size": 4},
        })
        if recurrent_qkv_weight_dtype:
            cfg["recurrent_qkv_weight_dtype"] = recurrent_qkv_weight_dtype
        if recurrent_qkv_weight_dtype == "bf16":
            cfg.update({
                "decoder_norm_storage_boundary": "bf16",
                "decoder_norm_reduction_policy": "pytorch_avx2_cascade_exact",
                "decoder_qk_norm_reduction_policy": "pytorch_avx2_cascade_exact",
                "decoder_projection_reduction_policy": "pytorch_onednn_brgemm_exact",
                "decoder_residual_storage_boundary": "bf16",
                "decoder_swiglu_storage_boundary": "pytorch_bf16_exact",
                "decode_kv_cache_dtype": "bf16",
            })
        if hf.get("model_type") == "fish_omni":
            if text.get("model_type") != "fish_omni_text":
                raise SystemExit("Fish Omni checkpoint requires a fish_omni_text backbone")
            quant = hf.get("quantization_config")
            if (not isinstance(quant, dict) or quant.get("quant_method") != "bsgemm-moe"
                    or quant.get("weight_block_size") != [128, 128]):
                raise SystemExit("Fish Omni requires the 128x128 block-scaled E4M3FN expert checkpoint")
            experts, active, inner, shared = (int(text.get(key) or 0) for key in (
                "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"))
            if not 1 <= active <= experts or min(inner, shared) <= 0:
                raise SystemExit("Fish Omni checkpoint has invalid MoE geometry")
            cfg.update({
                "artifact_scope": "fish_omni_text_backbone",
                "source_profile": "fish_omni_text",
                "prepared_embedding_decode": True,
                "moe_expert_source_format": "block_scaled_e4m3fn_128",
                "mlp_execution_mode": "qwen35moe",
                "n_routed_experts": experts,
                "num_experts": experts,
                "experts_per_tok": active,
                "num_experts_per_tok": active,
                "moe_intermediate_size": inner,
                "moe_shared_expert_intermediate_size": shared,
                "router_norm_topk_prob": bool(text.get("norm_topk_prob", True)),
                "routed_scaling_factor": 1.0,
            })
        cfg.update({
            key: architecture[key]
            for key in (
                "has_vision_encoder",
                "vision_arch",
                "vision_depth",
                "vision_hidden_size",
                "vision_output_size",
                "image_token_id",
                "video_token_id",
                "vision_start_token_id",
                "vision_end_token_id",
                "has_mtp_assistant",
                "mtp_num_layers",
                "mtp_use_dedicated_embeddings",
            )
        })
        mrope = list(rope_parameters.get("mrope_section") or [])
        if mrope:
            cfg["mrope_sections"] = [int(v) for v in mrope] + ([0] if len(mrope) == 3 else [])
            # Qwen3.5 may rotate only a fraction of each attention head. Keep
            # the validated architecture width instead of expanding M-RoPE
            # back to the full head dimension.
            cfg["mrope_n_dims"] = int(
                cfg.get("rotary_dim")
                or cfg.get("head_dim")
                or cfg.get("hidden_size", 0)
                // max(1, int(cfg.get("num_attention_heads", 1)))
                or 2 * sum(int(v) for v in mrope)
            )
    if arch == "rwkv7":
        num_layers = int(
            text.get("num_hidden_layers") or hf.get("num_hidden_layers") or 0
        )
        hidden_size = int(text.get("hidden_size") or hf.get("hidden_size") or 0)
        if num_layers <= 0 or hidden_size <= 0:
            raise SystemExit("RWKV-7 config missing num_hidden_layers/hidden_size")
        head_size_value = _first_config_value(text, hf, ("head_size", "head_dim"))
        head_size = int(head_size_value or 0)
        num_heads = int(
            text.get("num_heads")
            or text.get("num_attention_heads")
            or hf.get("num_heads")
            or (hidden_size // head_size if head_size > 0 else 0)
        )
        if head_size <= 0:
            if num_heads <= 0 or hidden_size % num_heads != 0:
                raise SystemExit("RWKV-7 config missing a consistent head_size/num_heads")
            head_size = hidden_size // num_heads
        if num_heads <= 0:
            num_heads = hidden_size // head_size
        if num_heads * head_size != hidden_size:
            raise SystemExit(
                "RWKV-7 head geometry mismatch: "
                f"num_heads({num_heads}) * head_size({head_size}) != hidden_size({hidden_size})"
            )
        hidden_ratio_value = text.get("hidden_ratio")
        if hidden_ratio_value is None:
            hidden_ratio_value = hf.get("hidden_ratio")
        intermediate_size = int(
            text.get("intermediate_size") or hf.get("intermediate_size") or 0
        )
        if intermediate_size <= 0:
            if hidden_ratio_value is None:
                raise SystemExit(
                    "RWKV-7 config missing intermediate_size/hidden_ratio"
                )
            expanded = hidden_size * float(hidden_ratio_value)
            if not math.isfinite(expanded) or expanded <= 0 or not expanded.is_integer():
                raise SystemExit("RWKV-7 hidden_ratio must produce a positive integral intermediate_size")
            intermediate_size = int(expanded)
        hidden_ratio = (
            float(hidden_ratio_value)
            if hidden_ratio_value is not None
            else intermediate_size / hidden_size
        )
        if not math.isfinite(hidden_ratio) or hidden_ratio <= 0 or hidden_size * hidden_ratio != intermediate_size:
            raise SystemExit("RWKV-7 hidden_ratio disagrees with intermediate_size")
        activation = str(text.get("hidden_act") or "squared_relu")
        if activation in ("sqrelu", "squared_relu"):
            activation = "squared_relu"
        else:
            raise SystemExit("RWKV-7 circuit requires squared_relu activation")
        if text.get("tie_word_embeddings", False):
            raise SystemExit("RWKV-7 importer requires an explicit untied head.weight")
        vocab_size = int(text.get("vocab_size") or hf.get("vocab_size") or 0)
        if vocab_size <= 0:
            raise SystemExit("RWKV-7 config missing vocab_size")
        context_length, context_source, hard_limit = _rwkv7_resolve_context(
            model_dir, text, hf, arch
        )
        layer_kinds = ["layer_0"] + ["layer_gt0"] * max(0, num_layers - 1)
        layer_eps_value = _first_config_value(
            text, hf, ("layer_norm_eps", "layer_norm_epsilon", "norm_eps")
        )
        layer_eps = float(1e-5 if layer_eps_value is None else layer_eps_value)
        if not math.isfinite(layer_eps) or layer_eps <= 0:
            raise SystemExit("RWKV-7 layer norm epsilon must be finite and positive")
        cfg.update({
            "num_layers": num_layers,
            "num_hidden_layers": num_layers,
            "embed_dim": hidden_size,
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_attention_heads": num_heads,
            "num_kv_heads": num_heads,
            "head_dim": head_size,
            "attention_hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "intermediate_dim": intermediate_size,
            "hidden_ratio": hidden_ratio,
            "vocab_size": vocab_size,
            "n_vocab": vocab_size,
            "context_length": context_length,
            "max_seq_len": context_length,
            "context_length_source": context_source,
            "layer_kinds": layer_kinds,
            "layer_types": ["rwkv7_dense"] * num_layers,
            "hybrid_block_pattern": layer_kinds[:],
            "has_qk_norm": False,
            "has_attention_biases": False,
            "rope": "none",
            "activation": activation,
            "tie_word_embeddings": False,
            "layer_norm_eps": layer_eps,
            "rms_eps": layer_eps,
            "rms_norm_eps": layer_eps,
        })
        if hard_limit is not None:
            cfg["hard_context_limit"] = hard_limit
        _resolve_rwkv7_ranks(cfg, text, hf, headers, num_layers)
    cfg = _inject_runtime_config_defaults(cfg, arch)
    if arch == "gemma4" and "layer_kinds" not in cfg:
        raise SystemExit("Gemma4 safetensors conversion currently requires --config-template with explicit layer_kinds/shared KV policy")
    return cfg


def _effective_ref_dtype_policy(
    ref: TensorRef,
    dtype_policy: str,
    linear_weight_dtype: str,
) -> str:
    if ref.role == "linear_weight" and linear_weight_dtype != "preserve":
        return linear_weight_dtype
    return ref.dtype or dtype_policy


def _combined_ref_shape(ref: TensorRef, shapes: list[list[int]]) -> list[int]:
    """Describe contiguous source concatenation, or a declared equal-size reshape."""
    if not shapes:
        return list(ref.shape or ())
    if ref.shape is not None:
        declared = [int(x) for x in ref.shape]
        if math.prod(declared) != sum(math.prod(shape) for shape in shapes):
            raise ValueError(f"{ref.ck_name}: declared shape disagrees with source extent")
        return declared
    result = list(shapes[0])
    for shape in shapes[1:]:
        if not result or not shape or result[1:] != shape[1:]:
            raise ValueError(f"{ref.ck_name}: incompatible concatenated source shapes")
        result[0] += shape[0]
    return result


def _scaled_fp8_matrix_refs(
    ref: TensorRef, headers: dict[str, HeaderTensor],
) -> tuple[tuple[str, str], ...]:
    if ref.shape is None or len(ref.shape) != 3:
        raise ValueError(f"{ref.ck_name}: FP8 expert ref must declare [experts, rows, columns]")
    experts, rows, columns = ref.shape
    if min(experts, rows, columns) < 1 or len(ref.source_names) != 2 * experts:
        raise ValueError(f"{ref.ck_name}: expert weights and scales disagree with the declared shape")
    scales = [(rows + 127) // 128, (columns + 127) // 128]
    pairs = tuple(zip(ref.source_names[::2], ref.source_names[1::2], strict=True))
    for weight, scale in pairs:
        w, s = headers[weight], headers[scale]
        if (w.dtype != "F8_E4M3" or w.shape != [rows, columns] or
                s.dtype != "F32" or s.shape != scales):
            raise ValueError(f"{ref.ck_name}: invalid block FP8 weight or scale geometry for {weight}")
    return pairs


def _entry_size_from_header(
    ref: TensorRef,
    headers: dict[str, HeaderTensor],
    dtype_policy: str,
    linear_weight_dtype: str = "preserve",
) -> tuple[str, int, list[int]]:
    if ref.synth:
        data, dt, shape = _synth_bytes(ref.synth, ref.shape or (), dtype_policy)
        return dt, len(data), shape
    if ref.transform == "block_scaled_e4m3fn_bf16":
        _scaled_fp8_matrix_refs(ref, headers)
        return "bf16", 2 * math.prod(ref.shape), list(ref.shape)
    if ref.transform == "nvfp4_pack":
        if not ref.source_names or len(ref.source_names) % 2 != 0:
            raise SystemExit(f"{ref.ck_name}: NVFP4 refs require weight/scale pairs")
        total = 0
        logical: list[int] | None = None
        matrices = 0
        for index in range(0, len(ref.source_names), 2):
            weight = headers[ref.source_names[index]]
            scale = headers[ref.source_names[index + 1]]
            if weight.dtype != "U8" or len(weight.shape) != 2:
                raise SystemExit(
                    f"{weight.name}: NVFP4 packed weight must be rank-2 U8"
                )
            rows, packed_cols = (int(value) for value in weight.shape)
            cols = packed_cols * 2
            if scale.dtype != "F8_E4M3":
                raise SystemExit(f"{scale.name}: NVFP4 local scale must use E4M3FN storage")
            if rows <= 0 or cols <= 0 or cols % 64 != 0 or scale.shape != [rows, cols // 16]:
                raise SystemExit(
                    f"{ref.ck_name}: incompatible NVFP4 weight/scale shapes "
                    f"{weight.shape} and {scale.shape}"
                )
            total += rows * (cols // 64) * 36
            logical = [rows, cols]
            matrices += 1
        shape = list(ref.shape) if ref.shape is not None else (logical or [])
        if ref.shape is None and matrices > 1:
            shape = [matrices] + shape
        return "nvfp4", total, shape
    if ref.transform == "reciprocal_fp32":
        shape = list(ref.shape) if ref.shape is not None else [len(ref.source_names)]
        return "fp32", 4 * len(ref.source_names), shape
    if ref.transform and ref.shape is not None and ref.source_names:
        h = headers[ref.source_names[0]]
        effective_policy = _effective_ref_dtype_policy(
            ref, dtype_policy, linear_weight_dtype
        )
        if effective_policy != "preserve":
            out_dtype = effective_policy
            elem = {"fp32": 4, "bf16": 2, "fp16": 2, "i64": 8}[out_dtype]
        else:
            out_dtype, elem = _header_dtype_to_ck(h.dtype)
        shape = [int(x) for x in ref.shape]
        size = int(np.prod(shape, dtype=np.int64)) * elem
        return out_dtype, size, shape
    total = 0
    effective_policy = _effective_ref_dtype_policy(
        ref, dtype_policy, linear_weight_dtype
    )
    out_dtype: str | None = None if effective_policy == "preserve" else effective_policy
    source_shapes: list[list[int]] = []
    for src in ref.source_names:
        if src not in headers:
            raise KeyError(src)
        h = headers[src]
        shape = h.shape
        if effective_policy != "preserve":
            dtype = effective_policy
            elem = {"fp32": 4, "bf16": 2, "fp16": 2, "i64": 8}[dtype]
        else:
            dtype, elem = _header_dtype_to_ck(h.dtype)
        total += int(np.prod(shape, dtype=np.int64)) * elem
        if out_dtype is not None and out_dtype != dtype:
            raise ValueError(f"{ref.ck_name}: concatenated sources have different dtypes")
        out_dtype = dtype
        source_shapes.append(list(shape))
    return out_dtype or "fp32", total, _combined_ref_shape(ref, source_shapes)


def _is_qwen35_shifted_norm_ref(ref: TensorRef) -> bool:
    if not ref.source_names:
        return False
    src = ref.source_names[0]
    if not src.endswith("norm.weight"):
        return False
    # llama.cpp shifts Qwen3.5 norm weights by +1, except the recurrent
    # linear_attn.norm.weight used inside the DeltaNet norm-gate.
    if src.endswith("linear_attn.norm.weight"):
        return False
    return ref.ck_name == "final_ln_weight" or ref.ck_name.endswith((
        ".attn_norm",
        ".post_attention_norm",
        ".attn_q_norm",
        ".attn_k_norm",
    ))


def _is_qwen4_exp_shifted_norm_ref(ref: TensorRef) -> bool:
    if not ref.source_names:
        return False
    src = ref.source_names[0]
    shifted_suffixes = (
        "norm.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    )
    return src.endswith(shifted_suffixes) and not src.endswith("linear_attn.norm.weight")


def _ref_transform(arch: str, ref: TensorRef) -> str | None:
    if ref.transform:
        return ref.transform
    if ref.ck_name.endswith(".ssm_a") or ref.ck_name.endswith(".mamba_a"):
        return "neg_exp_a_log"
    if arch == "qwen35" and _is_qwen35_shifted_norm_ref(ref):
        return "qwen35_norm_plus_one"
    if arch == "qwen4_exp" and _is_qwen4_exp_shifted_norm_ref(ref):
        return "qwen4_exp_norm_plus_one"
    return None


def _ignored_source_tensor(arch: str, name: str) -> str | None:
    if name.startswith("mtp.") or name.startswith("model.mtp."):
        return "mtp_decoder_block_not_in_main_pass"
    if arch == "gemma4_assistant" and name.startswith("masked_embedding."):
        return "ordered_embedding_sidecar_not_in_current_runtime"
    if arch == "qwen35" and (name.startswith("model.visual.") or name.startswith("visual.")):
        return "vision_tower_not_in_decoder_pass"
    if arch == "qwen35" and name.startswith("model.vision_model."):
        return "vision_tower_not_in_decoder_pass"
    if arch == "qwen4_exp" and name.startswith("model.visual."):
        return "vision_tower_not_in_text_artifact"
    if arch == "qwen3vl" and (name.startswith("model.visual.") or name.startswith("visual.")):
        return "vision_tower_not_in_decoder_pass"
    if arch == "qwen3_vl_vision" and (name.startswith("model.language_model.") or name.startswith("model.model.") or name == "lm_head.weight"):
        return "language_model_not_in_vision_pass"
    contract_reason = _contract_ignored_source_tensor(
        _safetensors_arch_contract(arch), name
    )
    if contract_reason is not None:
        return contract_reason
    if arch == "kimi_vl" and (
        name.startswith("vision_tower.")
        or name.startswith("multi_modal_projector.")
    ):
        return "vision_tower_not_in_decoder_pass"
    if (
        arch == "kimi_vl"
        and name.startswith("language_model.model.layers.")
        and name.endswith(".self_attn.rotary_emb.inv_freq")
    ):
        return "rope_frequencies_derived_from_runtime_contract"
    return None


def _build_source_audit(
    arch: str, headers: dict[str, HeaderTensor], refs: list[TensorRef], *, source_profile: str = "",
) -> dict[str, Any]:
    profile = _safetensors_arch_contract(source_profile)
    consumed: dict[str, list[str]] = {}
    synthetic: list[str] = []
    transforms: list[dict[str, str]] = []
    for ref in refs:
        transform = _ref_transform(arch, ref)
        if ref.source_names:
            for src in ref.source_names:
                consumed.setdefault(src, []).append(ref.ck_name)
                if transform:
                    transforms.append({"source": src, "target": ref.ck_name, "transform": transform})
        else:
            synthetic.append(ref.ck_name)
    verified_duplicates = {name for ref in refs for name in ref.verified_duplicates}
    ignored: list[dict[str, str]] = []
    unmapped: list[str] = []
    for name in sorted(headers):
        if name in consumed:
            continue
        reason = _contract_ignored_source_tensor(profile, name) or _ignored_source_tensor(arch, name)
        if name in verified_duplicates:
            reason = "verified_duplicate_of_tied_token_embedding"
        if reason:
            ignored.append({"source": name, "reason": reason})
        else:
            unmapped.append(name)
    return {
        "arch": arch,
        "source_tensor_count": len(headers),
        "consumed_source_count": len(consumed),
        "consumed_source_tensors": sorted(consumed),
        "source_to_targets": {name: sorted(targets) for name, targets in sorted(consumed.items())},
        "entry_count": len(refs),
        "synthetic_entries": synthetic,
        "ignored_source_tensors": ignored,
        "unmapped_source_tensors": unmapped,
        "transforms": transforms,
        "verdict": "fail" if unmapped else "pass",
    }


def _write_ref(
    w: HashingWriter,
    model_dir: Path,
    headers: dict[str, HeaderTensor],
    ref: TensorRef,
    dtype_policy: str,
    arch: str,
    linear_weight_dtype: str = "preserve",
) -> tuple[str, int, list[int]]:
    if ref.synth:
        data, dt, shape = _synth_bytes(ref.synth, ref.shape or (), dtype_policy)
        w.write(data)
        return dt, len(data), shape
    if ref.transform == "block_scaled_e4m3fn_bf16":
        import torch
        from safetensors import safe_open

        from fp8_storage_v8 import expand_block_scaled_e4m3fn

        pairs = _scaled_fp8_matrix_refs(ref, headers)
        shards = {headers[name].shard for pair in pairs for name in pair}
        with ExitStack() as stack:
            sources = {shard: stack.enter_context(safe_open(shard, framework="pt")) for shard in shards}
            for weight, scale in pairs:
                codes = sources[headers[weight].shard].get_tensor(weight).view(torch.uint8).numpy()
                multipliers = sources[headers[scale].shard].get_tensor(scale).numpy()
                expanded = expand_block_scaled_e4m3fn(codes, multipliers, row_block=128, column_block=128)
                data, _, _ = _torch_to_bytes(torch.from_numpy(expanded), "bf16")
                w.write(data)
        return "bf16", 2 * math.prod(ref.shape), list(ref.shape)
    if ref.transform == "nvfp4_pack":
        if not ref.source_names or len(ref.source_names) % 2 != 0:
            raise SystemExit(f"{ref.ck_name}: NVFP4 refs require weight/scale pairs")
        total = 0
        logical: list[int] | None = None
        matrices = 0
        for index in range(0, len(ref.source_names), 2):
            weight = _load_tensor(model_dir, headers, ref.source_names[index])
            scale = _load_tensor(model_dir, headers, ref.source_names[index + 1])
            data, logical = _nvfp4_pack_tensors(weight, scale)
            w.write(data)
            total += len(data)
            matrices += 1
        shape = list(ref.shape) if ref.shape is not None else (logical or [])
        if ref.shape is None and matrices > 1:
            shape = [matrices] + shape
        return "nvfp4", total, shape
    if ref.transform == "reciprocal_fp32":
        values: list[float] = []
        for src in ref.source_names:
            tensor = _load_tensor(model_dir, headers, src).float().reshape(-1)
            value = float(tensor[0]) if tensor.numel() == 1 else math.nan
            if not math.isfinite(value) or value <= 0 or 1.0 / value > float(np.finfo(np.float32).max):
                raise SystemExit(f"{src}: NVFP4 global scale requires a finite positive FP32 reciprocal")
            values.append(1.0 / value)
        data = np.asarray(values, dtype=np.float32).tobytes(order="C")
        w.write(data)
        shape = list(ref.shape) if ref.shape is not None else [len(values)]
        return "fp32", len(data), shape
    total = 0
    effective_policy = _effective_ref_dtype_policy(
        ref, dtype_policy, linear_weight_dtype
    )
    out_dtype: str | None = None if effective_policy == "preserve" else effective_policy
    source_shapes: list[list[int]] = []
    for src in ref.source_names:
        t = _load_tensor(model_dir, headers, src)
        transform = _ref_transform(arch, ref)
        if transform == "neg_exp_a_log":
            import torch
            t = -torch.exp(t.to(dtype=torch.float32))
        elif transform in {"qwen35_norm_plus_one", "qwen4_exp_norm_plus_one"}:
            import torch
            t = t.to(dtype=torch.float32) + 1.0
        elif transform in {"qwen3vl_patch_temporal_0", "qwen3vl_patch_temporal_1"}:
            idx = 0 if transform.endswith("_0") else 1
            if len(t.shape) != 5:
                raise SystemExit(f"{src}: expected Qwen3-VL patch tensor [out,in,t,h,w], got {tuple(t.shape)}")
            if int(t.shape[2]) <= idx:
                raise SystemExit(f"{src}: temporal dimension {int(t.shape[2])} too small for {transform}")
            t = t[:, :, idx, :, :].contiguous().reshape(int(t.shape[0]), -1)
        data, dt, shape = _torch_to_bytes(t, effective_policy)
        w.write(data)
        total += len(data)
        if out_dtype is not None and out_dtype != dt:
            raise ValueError(f"{ref.ck_name}: concatenated sources have different dtypes")
        out_dtype = dt
        source_shapes.append(list(shape))
    return out_dtype or "fp32", total, _combined_ref_shape(ref, source_shapes)


_RWKV_WORLD_EOS = "<|endoftext|>"


def _rwkv_world_byte_decoder() -> dict[str, int]:
    """GPT-2 ByteLevel character -> raw byte table."""
    values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    characters = list(values)
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            characters.append(256 + extra)
            extra += 1
    return {chr(codepoint): byte for byte, codepoint in zip(values, characters)}


def _validate_rwkv_world_trie_tokenizer(tok_path: Path, vocab_size: int) -> None:
    """Fail closed unless tokenizer.json supports native longest-match encoding.

    The runtime indexes the stored ByteLevel pieces with greedy longest-match,
    which is equivalent to the reference tokenizer's "highest id along the
    path" rule only under the prefix-rank invariant. Validate every property
    the C backend relies on so a different tokenizer cannot silently reach
    codegen.
    """
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("RWKV World tokenizer.json root must be an object")
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type") != "WordPiece":
        raise SystemExit("RWKV World tokenizer.json must use the WordPiece vocabulary model")
    if (
        model.get("unk_token") != _RWKV_WORLD_EOS
        or model.get("continuing_subword_prefix") != ""
    ):
        raise SystemExit("RWKV World tokenizer.json does not use exact end-of-text semantics")
    if data.get("normalizer") is not None:
        raise SystemExit("RWKV World tokenizer.json must not normalize text")
    pre_tokenizer = data.get("pre_tokenizer")
    if (
        not isinstance(pre_tokenizer, dict)
        or pre_tokenizer.get("type") != "ByteLevel"
        or pre_tokenizer.get("add_prefix_space") is not False
        or pre_tokenizer.get("use_regex") is not False
    ):
        raise SystemExit(
            "RWKV World tokenizer.json must use exact ByteLevel pre-tokenization"
        )
    decoder = data.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise SystemExit("RWKV World tokenizer.json must use a ByteLevel decoder")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise SystemExit("RWKV World tokenizer.json has no vocabulary")
    if model.get("merges"):
        raise SystemExit("RWKV World tokenizer.json must not declare BPE merges")

    indices = list(vocab.values())
    if (
        any(type(index) is not int for index in indices)
        or sorted(indices) != list(range(len(indices)))
        or len(indices) != vocab_size
    ):
        raise SystemExit("RWKV World tokenizer.json vocabulary ids must be contiguous")
    if vocab.get(_RWKV_WORLD_EOS) != 0:
        raise SystemExit(
            f"RWKV World tokenizer.json must reserve id 0 for {_RWKV_WORLD_EOS}"
        )

    byte_decoder = _rwkv_world_byte_decoder()
    reverse: dict[bytes, int] = {}
    for token, index in vocab.items():
        if index == 0:
            continue
        if token == f"\ue000{index}\ue001":
            # Reference tokenizer reserves these ids as undecodable placeholders.
            continue
        try:
            raw = bytes(byte_decoder[character] for character in token)
        except KeyError:
            raise SystemExit(
                "RWKV World tokenizer.json vocabulary is not ByteLevel encoded: "
                f"{token!r}"
            ) from None
        if raw in reverse:
            raise SystemExit(
                f"RWKV World tokenizer.json has duplicate byte token {raw!r}"
            )
        reverse[raw] = index

    if vocab_size >= 256:
        # A full RWKV World vocabulary contains every single-byte token, which
        # guarantees that greedy encoding always makes progress.
        missing = [byte for byte in range(256) if bytes([byte]) not in reverse]
        if missing:
            raise SystemExit(
                "RWKV World tokenizer.json is missing singleton bytes: "
                + ", ".join(f"0x{byte:02X}" for byte in missing[:8])
            )

    for raw, index in reverse.items():
        for endpoint in range(1, len(raw)):
            prefix = reverse.get(raw[:endpoint])
            if prefix is not None and prefix > index:
                raise SystemExit(
                    "RWKV World tokenizer.json token ranks do not support "
                    "longest-match encoding"
                )


def _tokenizer_payloads_from_json(model_dir: Path, vocab_size: int) -> tuple[list[tuple[str, str, bytes, list[int], str]], dict[str, Any] | None, dict[str, Any]]:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists() or vocab_size <= 0:
        tiktoken_path = model_dir / "tiktoken.model"
        if not tiktoken_path.exists() or vocab_size <= 0:
            return [], None, {}
        return (
            [],
            {
                "tokenizer_type": "tiktoken",
                "source": "tiktoken_model_sidecar",
                "path": str(tiktoken_path),
            },
            _special_tokens_from_tokenizer_config(model_dir, "tiktoken", vocab_size),
        )
    info = inspect_tokenizer_json(str(tok_path))
    tok_type = str(info.get("model_type") or "").strip().lower()
    if tok_type not in {"bpe", "wordpiece"}:
        return [], None, {}
    offsets, strings_blob, merges, _scores, types = load_tokenizer_json(str(tok_path), int(vocab_size))
    offsets_bytes = struct.pack(f"<{len(offsets)}i", *offsets)
    merges_bytes = struct.pack(f"<{len(merges)}i", *merges) if merges else b""
    payloads = [
        ("vocab_offsets", "i32", offsets_bytes, [len(offsets)], "tokenizer_json"),
        ("vocab_strings", "u8", strings_blob, [len(strings_blob)], "tokenizer_json"),
        ("vocab_merges", "i32", merges_bytes, [len(merges)], "tokenizer_json"),
    ]
    if tok_type == "bpe":
        payloads.append(("vocab_types", "u8", bytes(types), [len(types)], "tokenizer_json"))
    contract: dict[str, Any] = {
        "tokenizer_type": tok_type,
        "source": "tokenizer_json",
        "path": str(tok_path),
    }
    pretokenizer = info.get("pretokenizer")
    if isinstance(pretokenizer, str) and pretokenizer:
        contract["pretokenizer"] = pretokenizer
    special = _special_tokens_from_tokenizer_config(model_dir, tok_type, vocab_size)
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = (
        json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if tok_cfg_path.exists()
        else {}
    )
    backend = (
        str(tok_cfg.get("backend") or "").strip().lower()
        if isinstance(tok_cfg, dict)
        else ""
    )
    if backend == "rwkv_world_trie":
        # RWKV World tokenizers expose a WordPiece-shaped vocabulary but the
        # runtime contract is a longest-match trie built from the same strings.
        # Keep the vocab payloads; override the declared backend so the
        # importer does not lie about the tokenizer family.
        _validate_rwkv_world_trie_tokenizer(tok_path, int(vocab_size))
        contract["tokenizer_type"] = "rwkv_world_trie"
        contract["backend"] = "rwkv_world_trie"
        contract["vocab_source_type"] = tok_type
        special = _special_tokens_from_tokenizer_config(
            model_dir, "rwkv_world_trie", vocab_size
        )
    return payloads, contract, special


def _special_tokens_from_tokenizer_config(
    model_dir: Path, tokenizer_type: str, vocab_size: int | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"tokenizer_model": tokenizer_type}
    cfg_path = model_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not isinstance(cfg, dict):
        raise ValueError(f"invalid tokenizer configuration: {cfg_path}")

    def _content(value: Any) -> str | None:
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("content"), str):
            return str(value.get("content"))
        return None

    added = cfg.get("added_tokens_decoder") if isinstance(cfg.get("added_tokens_decoder"), dict) else {}
    token_to_id: dict[str, int] = {}
    tokenizer_path = model_dir / "tokenizer.json"
    if tokenizer_path.exists():
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        vocab = tokenizer.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict):
            token_to_id.update((token, int(token_id)) for token, token_id in vocab.items())
        for row in tokenizer.get("added_tokens", []):
            if isinstance(row, dict) and isinstance(row.get("content"), str):
                token = row["content"]
                token_id = int(row["id"])
                if token in token_to_id and token_to_id[token] != token_id:
                    raise ValueError(f"conflicting tokenizer ID for {token!r}")
                token_to_id[token] = token_id
    for key, row in added.items():
        if not isinstance(row, dict):
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        try:
            token_id = int(key)
        except Exception:
            continue
        if content in token_to_id and token_to_id[content] != token_id:
            raise ValueError(f"conflicting tokenizer ID for {content!r}")
        token_to_id[content] = token_id

    model_cfg_path = model_dir / "config.json"
    generation_cfg_path = model_dir / "generation_config.json"
    model_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8")) if model_cfg_path.exists() else {}
    generation_cfg = json.loads(generation_cfg_path.read_text(encoding="utf-8")) if generation_cfg_path.exists() else {}

    def _ids(value: Any, source: str) -> list[int]:
        values = value if isinstance(value, list) else [value]
        if not values or any(
            type(item) is not int or item < 0 or item > 0x7FFFFFFF
            or (vocab_size is not None and item >= vocab_size)
            for item in values
        ):
            raise ValueError(f"invalid {source} token ID")
        return list(dict.fromkeys(values))

    for name, field in (("bos_token", "bos_token"), ("eos_token", "eos_token"), ("unk_token", "unk_token"), ("pad_token", "pad_token")):
        tok = _content(cfg.get(field))
        if tok is not None:
            out[name] = tok
            if tok in token_to_id:
                out[f"{name}_id"] = _ids(token_to_id[tok], f"{name}_id")[0]
        numeric = cfg.get(f"{name}_id")
        # Tokenizer padding is defined by its named vocabulary token. Model
        # defaults can differ from the tokenizer/generation configuration.
        # Explicit numeric tokenizer IDs still must agree with that token.
        if numeric is None and (name not in {"eos_token", "pad_token"} or f"{name}_id" not in out):
            numeric = model_cfg.get(f"{name}_id")
        if numeric is not None:
            numeric_ids = _ids(numeric, f"{name}_id")
            if name != "eos_token" and len(numeric_ids) != 1:
                raise ValueError(f"invalid {name}_id token ID")
            token_id = numeric_ids[0]
            if f"{name}_id" in out and out[f"{name}_id"] != token_id:
                label = "EOS" if name == "eos_token" else name
                raise ValueError(f"{label} ID conflicts with tokenizer vocabulary")
            out[f"{name}_id"] = token_id
    eos_source = generation_cfg.get("eos_token_id")
    if eos_source is None:
        eos_source = model_cfg.get("eos_token_id")
    if eos_source is None:
        eos_source = cfg.get("eos_token_id")
    if eos_source is not None:
        stop_ids = _ids(eos_source, "eos_token_id")
        # The tokenizer's primary EOS controls encode-time EOS insertion.
        # Generation may stop on additional IDs and in a different order.
        out.setdefault("eos_token_id", stop_ids[0])
        out["stop_token_ids"] = stop_ids
    elif "eos_token_id" in out:
        out["stop_token_ids"] = [out["eos_token_id"]]
    for key, out_key in (("add_bos_token", "add_bos_token"), ("add_eos_token", "add_eos_token"), ("add_prefix_space", "add_space_prefix")):
        if key in cfg:
            out[out_key] = bool(cfg.get(key))
    # A fast tokenizer's tokenizer.json post-processor governs encode-time
    # insertion. ByteLevel post-processing never inserts BOS/EOS, even when
    # stale tokenizer_config flags claim otherwise (as in Instella).
    if tokenizer_path.exists() and cfg.get("tokenizer_class") == "PreTrainedTokenizerFast":
        processor = tokenizer.get("post_processor")
        if isinstance(processor, dict) and processor.get("type") == "ByteLevel":
            out["add_bos_token"] = False
            out["add_eos_token"] = False
    return out


def pinned_chat_contract(model_dir: Path, template: dict):
    """Only select a native formatter when the circuit recognizes the publisher file."""
    from chat_contract import build_chat_contract

    variants = template.get("contract", {}).get("chat_contract_by_template_sha256")
    path = model_dir / "chat_template.jinja"
    if not variants or not path.is_file():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() not in variants:
        return None
    return build_chat_contract(template_data=template, chat_template=raw.decode("utf-8"))


def _copy_tokenizer_sidecars(model_dir: Path, out_dir: Path) -> None:
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "processor_config.json",
        "tiktoken.model",
        "tokenizer.model",
    ):
        src = model_dir / name
        if src.exists():
            dst = out_dir / name
            if src.resolve() != dst.resolve():
                dst.write_bytes(src.read_bytes())
    for pattern in ("tokenization_*.py", "configuration_*.py"):
        for src in model_dir.glob(pattern):
            dst = out_dir / src.name
            if src.resolve() != dst.resolve():
                dst.write_bytes(src.read_bytes())

    # Cohere ASR v2 uses a second, deliberately smaller tokenizer for its CTC
    # timestamp head.  It is an inference asset, not weight metadata: without
    # it a converted bundle can transcribe but cannot map the alignment logits
    # back to the generated words.  Copy only the two declarative tokenizer
    # files and fail closed later if either is absent when alignment is used.
    alignment_source = model_dir / "alignment_tokenizer"
    if alignment_source.is_dir():
        alignment_output = out_dir / "alignment_tokenizer"
        alignment_output.mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            src = alignment_source / name
            if src.exists():
                dst = alignment_output / name
                if src.resolve() != dst.resolve():
                    dst.write_bytes(src.read_bytes())

    if (model_dir / "tiktoken.model").exists():
        source_dir = out_dir / "tokenizer_source"
        source_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "tiktoken.model",
            "tokenizer.model",
        ):
            src = model_dir / name
            if src.exists():
                (source_dir / name).write_bytes(src.read_bytes())
        for pattern in ("tokenization_*.py", "configuration_*.py"):
            for src in model_dir.glob(pattern):
                (source_dir / src.name).write_bytes(src.read_bytes())


def _resolve_output_path(output: Path | None, *, ram_output: bool, ram_dir: Path, checkpoint: Path) -> Path:
    if not ram_output:
        if output is None:
            raise SystemExit("--output is required unless --ram-output is used")
        return output

    ram_root = ram_dir.resolve()
    if output is not None and output.is_absolute() and str(output.resolve()).startswith(str(ram_root)):
        return output

    name = checkpoint.resolve().name or "model"
    base = ram_root / "ck-engine-v8" / name
    if output is None:
        return base / "weights.bump"
    return base / output.name




def _is_proc_fd_path(path: Path) -> bool:
    text = str(path)
    return text.startswith("/proc/self/fd/") or (text.startswith("/proc/") and "/fd/" in text)

def _check_output_capacity(path: Path, estimated_bytes: int, *, ram_output: bool) -> None:
    if _is_proc_fd_path(path):
        return
    probe = path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    reserve = max(256 * 1024 * 1024, int(estimated_bytes * 0.02))
    required = int(estimated_bytes) + reserve
    if usage.free < required:
        kind = "RAM/tmpfs" if ram_output else "filesystem"
        raise SystemExit(
            f"Not enough free space in {kind} for BUMP output: need about "
            f"{required / 1024 / 1024 / 1024:.2f} GiB including reserve, "
            f"free {usage.free / 1024 / 1024 / 1024:.2f} GiB at {path.parent}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert HF safetensors language weights to v8 BUMPWGT5")
    ap.add_argument("--checkpoint", required=True, type=Path, help="HF safetensors model directory")
    ap.add_argument("--output", type=Path, help="output weights.bump")
    ap.add_argument("--ram-output", action="store_true", help="write weights.bump under a RAM-backed tmpfs path instead of the checkpoint/output directory")
    ap.add_argument("--ram-dir", type=Path, default=Path("/dev/shm"), help="tmpfs directory for --ram-output; default: /dev/shm")
    ap.add_argument("--config-out", required=True, type=Path)
    ap.add_argument("--manifest-out", required=True, type=Path)
    ap.add_argument("--arch", default="auto", choices=["auto", "cohere_asr_v2", "parakeet_tdt", "muse_glimmer_text", "gemma4", "gemma4_assistant", "gemma3", "llama", "qwen2", "qwen3", "qwen3vl", "qwen3_vl_vision", "cohere_compass_text", "cohere_compass_vision", "cohere_command_a_plus_text", "qwen35", "qwen4_exp", "nemotron_h", "glm4", "kimi_vl", "instella_moe", "whisper_encoder", "whisper_decoder", "rwkv7"])
    ap.add_argument("--config-template", type=Path, help="existing v8 config/manifest to reuse explicit runtime policy")
    ap.add_argument("--dtype", default="preserve", choices=["preserve", "bf16", "fp32"])
    ap.add_argument(
        "--vision-numerics",
        default="pytorch_exact",
        choices=["pytorch_exact", "native"],
        help=(
            "vision reduction profile: PyTorch oneDNN/MKL/AMX exact, or "
            "portable CKE native providers"
        ),
    )
    ap.add_argument(
        "--linear-weight-dtype",
        default="preserve",
        choices=["preserve", "fp16", "bf16", "fp32"],
        help=(
            "override only tensors declared with role=linear_weight in the "
            "safetensors model map"
        ),
    )
    ap.add_argument("--dry-run", action="store_true", help="validate mapping and write JSON reports only; do not write BUMP")
    ap.add_argument("--audit-out", type=Path, help="write safetensors source coverage audit JSON; default is manifest directory/conversion_audit.json")
    ap.add_argument("--allow-unmapped", action="store_true", help="allow non-ignored source tensors to remain unmapped")
    args = ap.parse_args()

    model_dir = args.checkpoint.resolve()
    args.output = _resolve_output_path(args.output, ram_output=bool(args.ram_output), ram_dir=args.ram_dir, checkpoint=model_dir)
    hf = _hf_config(model_dir)
    if "baseten_modeling_overrides" in hf:
        raise SystemExit(
            "The checkpoint declares baseten_modeling_overrides. "
            "Its attention and decision readout require an explicit circuit "
            "before safetensors conversion."
        )
    headers = _load_safetensors_headers(model_dir)
    arch = args.arch
    if arch == "auto":
        arch = _infer_arch(hf)

    config = _build_config(model_dir, arch, args.config_template, headers)
    if config.get("moe_expert_source_format") == "block_scaled_e4m3fn_128" and args.dtype == "fp32":
        raise SystemExit("Block-scaled FP8 MoE expansion requires BF16 weights")
    _apply_linear_weight_runtime_config(
        config, _safetensors_arch_contract(arch), args.linear_weight_dtype
    )
    _apply_vision_numerics_profile(config, arch, args.vision_numerics)
    refs = _refs_for_arch(arch, config, headers)
    if str(config.get("artifact_scope") or "") == "encoder_only":
        tokenizer_payloads, tokenizer_contract, special_tokens = [], None, {}
    else:
        tokenizer_payloads, tokenizer_contract, special_tokens = _tokenizer_payloads_from_json(
            model_dir, int(config.get("vocab_size") or 0)
        )
    missing: list[str] = []
    entries_preview: list[dict[str, Any]] = []
    dtype_table: list[int] = []
    offset = align_up(DATA_START + 4 + len(refs) + len(tokenizer_payloads))
    for ref in refs:
        for src in ref.source_names:
            if src not in headers:
                missing.append(src)
        if missing:
            continue
        offset = align_up(offset)
        dt, size, shape = _entry_size_from_header(
            ref, headers, args.dtype, args.linear_weight_dtype
        )
        dtype_table.append(_dtype_code(dt))
        preview_entry = {
            "name": ref.ck_name,
            "dtype": dt,
            "file_offset": offset,
            "size": size,
            "source_name": "+".join(ref.source_names) if ref.source_names else f"synthetic:{ref.synth}",
            "shape": shape,
        }
        if ref.role:
            preview_entry["role"] = ref.role
        transform = _ref_transform(arch, ref)
        if transform:
            preview_entry["transform"] = transform
        entries_preview.append(preview_entry)
        offset += size
    if missing:
        uniq = sorted(set(missing))
        raise SystemExit("Missing required safetensors tensors:\n  " + "\n  ".join(uniq[:80]))

    source_profile = config.get("source_profile", "")
    audit = _build_source_audit(arch, headers, refs, source_profile=source_profile)
    audit_out = args.audit_out or (args.manifest_out.parent / "conversion_audit.json")
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if audit["unmapped_source_tensors"] and not args.allow_unmapped:
        sample = "\n  ".join(audit["unmapped_source_tensors"][:80])
        raise SystemExit(f"Unmapped safetensors source tensors; see {audit_out}:\n  {sample}")

    decoder_projection_suffixes = (".wq", ".wk", ".wv", ".wo", ".w1", ".w2", ".w3")
    decoder_projection_entries = [
        entry for entry in entries_preview
        if str(entry.get("name") or "").startswith("layer.")
        and str(entry.get("name") or "").endswith(decoder_projection_suffixes)
    ]
    if (
        arch == "qwen3vl"
        and decoder_projection_entries
        and all(entry.get("dtype") == "bf16" for entry in decoder_projection_entries)
    ):
        # The AMX projection provider is validated for batched prefill. Decode
        # remains on the generic BF16 provider because its reduction is a
        # separate numerical contract and can alter long-generation ranking.
        config.setdefault("decoder_prefill_projection_storage_boundary", "bf16")

    template = apply_model_contract_overrides(
        _load_safetensors_template_for_arch(arch),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", True)),
        has_untied_output_weight=any(e["name"] == "output.weight" for e in entries_preview),
    )
    kernel_overrides = _safetensors_arch_contract(source_profile).get("template_kernel_overrides", {})
    if kernel_overrides:
        template["kernels"] = {**template.get("kernels", {}), **kernel_overrides}
    if tokenizer_contract:
        template = _apply_tokenizer_contract_overrides(
            template,
            str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
        )
        config["tokenizer_contract"] = tokenizer_contract
        config["special_tokens"] = special_tokens
        chat = pinned_chat_contract(model_dir, template)
        if chat is not None:
            config["chat_contract"] = chat
    quant_summary: dict[str, Any] = {
        "source": "safetensors",
        "dtype_policy": args.dtype,
        "linear_weight_dtype_policy": args.linear_weight_dtype,
    }
    for name, dt, payload, shape, source in tokenizer_payloads:
        offset = align_up(offset)
        dtype_table.append(CK_DT_FP32)
        entries_preview.append({
            "name": name,
            "dtype": dt,
            "file_offset": offset,
            "size": len(payload),
            "source_name": source,
            "shape": shape,
        })
        offset += len(payload)

    for e in entries_preview:
        if e["name"].startswith("layer."):
            layer_key = ".".join(e["name"].split(".")[:2])
            quant_summary.setdefault(layer_key, {})[e["name"].split(".")[-1]] = e["dtype"]
        else:
            quant_summary[e["name"]] = e["dtype"]

    def _int_or_zero(value: Any) -> int:
        return int(value or 0)

    manifest = {
        "version": 5,
        "model": arch,
        "source_format": "safetensors",
        "bump_layout": {
            "header_size": HEADER_SIZE,
            "ext_metadata_size": EXT_METADATA_SIZE,
            "data_start": DATA_START,
        },
        "config": config,
        "template": template,
        "quant_summary": quant_summary,
        "num_layers": _int_or_zero(config.get("num_layers")),
        "embed_dim": _int_or_zero(config.get("embed_dim")),
        "num_heads": _int_or_zero(config.get("num_heads")),
        "num_kv_heads": _int_or_zero(config.get("num_kv_heads")),
        "head_dim": _int_or_zero(config.get("head_dim")),
        "intermediate_size": _int_or_zero(config.get("intermediate_size")),
        "vocab_size": _int_or_zero(config.get("vocab_size")),
        "context_length": _int_or_zero(config.get("context_length")),
        "has_attention_biases": bool(config.get("has_attention_biases", False)),
        "has_qk_norm": bool(config.get("has_qk_norm", False)),
        "source_audit": audit,
        "special_tokens": special_tokens,
        "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
        "entries": entries_preview,
    }

    print(f"[safetensors->bump] arch={arch} tensors={len(refs)} entries={len(entries_preview)} dry_run={args.dry_run}")
    if config.get("context_length_source"):
        print(
            f"[safetensors->bump] context_length={config.get('context_length')} "
            f"source={config.get('context_length_source')}"
        )
    estimated_bytes = int(offset - DATA_START)
    print(f"[safetensors->bump] output={args.output}")
    if args.ram_output:
        print(f"[safetensors->bump] ram_output=True ram_dir={args.ram_dir}")
    print(f"[safetensors->bump] estimated weights payload={(offset - (DATA_START + 4 + len(refs))) / 1024 / 1024:.1f} MiB")

    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.dry_run:
        return 0

    _check_output_capacity(args.output, estimated_bytes, ram_output=bool(args.ram_output))
    if not _is_proc_fd_path(args.output):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _copy_tokenizer_sidecars(model_dir, args.output.parent)
    with args.output.open("w+b") as f:
        f.write(b"\x00" * HEADER_SIZE)
        f.write(b"\x00" * EXT_METADATA_SIZE)
        w = HashingWriter(f)
        w.write(struct.pack("<I", len(dtype_table)))
        w.write(bytes(dtype_table))
        entries: list[dict[str, Any]] = []
        current_offset = DATA_START + 4 + len(dtype_table)
        for ref in refs:
            aligned_offset = align_up(current_offset)
            if aligned_offset > current_offset:
                w.write(b"\x00" * (aligned_offset - current_offset))
                current_offset = aligned_offset
            start = current_offset
            dt, size, shape = _write_ref(
                w,
                model_dir,
                headers,
                ref,
                args.dtype,
                arch,
                args.linear_weight_dtype,
            )
            current_offset += size
            entry = {
                "name": ref.ck_name,
                "dtype": dt,
                "file_offset": start,
                "size": size,
                "source_name": "+".join(ref.source_names) if ref.source_names else f"synthetic:{ref.synth}",
                "shape": shape,
            }
            if ref.role:
                entry["role"] = ref.role
            transform = _ref_transform(arch, ref)
            if transform:
                entry["transform"] = transform
            entries.append(entry)
        for name, dt, payload, shape, source in tokenizer_payloads:
            aligned_offset = align_up(current_offset)
            if aligned_offset > current_offset:
                w.write(b"\x00" * (aligned_offset - current_offset))
                current_offset = aligned_offset
            start = current_offset
            w.write(payload)
            current_offset += len(payload)
            entries.append({
                "name": name,
                "dtype": dt,
                "file_offset": start,
                "size": len(payload),
                "source_name": source,
                "shape": shape,
            })
        checksum = w.digest()
        manifest["entries"] = entries
        args.manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_hash = calculate_manifest_hash(manifest)
        metadata = build_bumpv5_metadata(template, config, quant_summary, manifest_hash, "convert_safetensors_to_bump_v8.py")
        metadata["template_hash"] = calculate_template_hash(template)
        metadata_bytes = _canonical_json_bytes(metadata)
        meta_hash = calculate_metadata_hash(metadata)

        f.flush()
        f.seek(0)
        f.write(b"BUMPWGT5")
        f.write(struct.pack("<I", BUMP_VERSION_V5))
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<I", _int_or_zero(config.get("num_layers"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("vocab_size"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("embed_dim"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("intermediate_size"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("context_length"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("num_heads"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("num_kv_heads"))))
        f.write(struct.pack("<I", _int_or_zero(config.get("head_dim"))))
        for value in (
            _int_or_zero(config.get("embed_dim")),
            _int_or_zero(config.get("head_dim")),
            _int_or_zero(config.get("intermediate_size")),
            _int_or_zero(config.get("context_length")),
        ):
            f.write(struct.pack("<Q", value))
        f.write(struct.pack("<I", 0))
        f.write(struct.pack("<I", 0))
        f.write(checksum)
        f.seek(0, os.SEEK_END)
        f.write(metadata_bytes)
        write_bumpv5_footer(f, len(metadata_bytes), meta_hash)
    print(f"[safetensors->bump] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
