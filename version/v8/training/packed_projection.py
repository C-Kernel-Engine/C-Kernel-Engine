"""Compile small frozen projections as immutable block streams.

Attach FP32 LoRA adapters first. The block stream replaces the unique frozen
matrix in IR1 and belongs to the generated library's contract identity.
"""
from copy import deepcopy
import hashlib
import math
import struct
import sys

from .lora import attach_lora

# GGML or private CKE type tag, logical elements per block, bytes per block.
FORMATS = {
    "q4_0": (2, 32, 18), "q4_1": (3, 32, 20),
    "q5_0": (6, 32, 22), "q5_1": (7, 32, 24), "q8_0": (8, 32, 34),
    "q4_k": (12, 256, 144), "q5_k": (13, 256, 176), "q6_k": (14, 256, 210),
    "int8": (0x4938, 1, 1), "fp8_e4m3fn": (0x4534, 1, 1),
    "bf16": (30, 1, 2), "nf4": (0x4E4634, 64, 36),
    "mxfp4": (39, 32, 17), "nvfp4": (40, 64, 36),
}


def pack_bnb_nf4(codes, absmax, *, blocksize=64):
    """Convert uint8 NF4 bytes and decoded little-endian FP32 scales offline.

    For nested QuantState, decode state.absmax using state.state2 and add
    state.offset before passing the FP32 scales. No base matrix is materialized.
    """
    if (type(codes) is not bytes or type(absmax) is not bytes or blocksize != 64
            or not codes or len(codes) % 32 or len(absmax) != len(codes) // 8
            or len(codes) + len(absmax) > 2**20):
        raise ValueError("expected 32 NF4 bytes and one FP32 scale per block")
    if any(not math.isfinite(x) or x < 0 for (x,) in struct.iter_unpack("<f", absmax)):
        raise ValueError("invalid NF4 scale")
    return b"".join(absmax[i:i+4] + codes[8*i:8*i+32] for i in range(0, len(absmax), 4))


SCALED_BYTES = {"int8", "fp8_e4m3fn"}
TENSOR_SCALED = SCALED_BYTES | {"nvfp4"}


def _descriptor_key(quant):
    if quant in SCALED_BYTES:
        return "frozen_scaled_bytes"
    return "frozen_nf4" if quant == "nf4" else "frozen_ggml"


def attach_packed_lora(ir, *, target, rank, alpha, name, quant, packed, tensor_scale=None):
    """Replace one unique biasless base projection and return IR and adapter spec."""
    if sys.byteorder != "little" or quant not in FORMATS or type(packed) is not bytes:
        raise ValueError("expected supported little-endian packed bytes")
    result, spec = attach_lora(ir, target=target, rank=rank, alpha=alpha, name=name)
    tag, lanes, size = FORMATS[quant]
    rows, width, channels = spec["rows"], spec["inputs"], spec["outputs"]
    if width % lanes or len(packed) != channels * (width // lanes) * size or len(packed) > 2**20:
        raise ValueError("invalid block geometry or packed projection exceeds 1 MiB")
    if quant == "nf4":
        for offset in range(0, len(packed), size):
            scale, = struct.unpack_from("<f", packed, offset)
            if not math.isfinite(scale) or scale < 0:
                raise ValueError("invalid NF4 scale")
    if quant == "bf16" and any((x & 0x7f80) == 0x7f80 for (x,) in struct.iter_unpack("<H", packed)):
        raise ValueError("nonfinite BF16 base")
    if quant == "fp8_e4m3fn" and (b"\x7f" in packed or b"\xff" in packed):
        raise ValueError("nonfinite E4M3FN base")
    if quant in TENSOR_SCALED:
        # Require the decoded multiplier, even when it is one. Bind its FP32
        # bytes to the same identity as the immutable weight stream.
        if type(tensor_scale) not in (float, int) or not 0 < tensor_scale < 2**128:
            raise ValueError(f"{quant} requires an explicit positive FP32 tensor scale")
        try:
            scale = struct.pack("<f", tensor_scale)
        except OverflowError as exc:
            raise ValueError(f"invalid {quant} tensor scale") from exc
        if not struct.unpack("<f", scale)[0] or len(packed) + 4 > 2**20:
            raise ValueError(f"invalid {quant} scale or payload size")
        packed = scale + packed
    elif tensor_scale is not None:
        raise ValueError("unexpected tensor scale for this format")
    base = next(op for op in result["ops"] if op["op"] == f"lora.{name}.base")
    tid = "aux.lora." + name + ".packed"
    # Preserve the exact bit pattern in the compiler's immutable word pool.
    # No floating-point master, optimizer slot or mutable batch binding.
    words = [tag, *struct.unpack(f"<{(len(packed)+3)//4}i", packed + bytes(-len(packed) % 4))]
    constants = result["config"].setdefault("training_integer_constants", {})
    if tid in constants or tid in result["tensors"]:
        raise ValueError("duplicate packed constant")
    constants[tid] = words
    result["tensors"].pop("weight." + target)
    result["tensors"][tid] = dict(shape=[len(words)], numel=len(words), dtype="i32",
                                  kind="aux", requires_grad=False, persistent=True)
    ref = dict(result["tensors"][tid], tensor=tid)
    x = base["dataflow"]["inputs"]["input"]
    y = next(iter(base["dataflow"]["outputs"].values()))
    base.update(kernel_id="packed_projection_forward", map_call=True,
                grad_rule="packed_projection_backward", weights={},
                dataflow=dict(inputs=dict(input=x, packed=ref), outputs=dict(output=y)),
                save_for_backward=dict(packed=deepcopy(ref)),
                params=dict(call_constants=dict(rows=rows, width=width, channels=channels,
                                                words=len(words), format=tag)))
    spec[_descriptor_key(quant)] = dict(quant=quant, sha256=hashlib.sha256(packed).hexdigest())
    result["adapter_specs"][-1] = deepcopy(spec)
    return result, spec


def validate_packed_base(ir, spec):
    """Bind preparation and resume to the immutable bytes selected by the graph."""
    keys = {"frozen_ggml", "frozen_nf4", "frozen_scaled_bytes"}.intersection(spec)
    if len(keys) != 1:
        raise ValueError("expected exactly one packed descriptor")
    key = keys.pop()
    descriptor = spec[key]
    if descriptor["quant"] not in FORMATS or _descriptor_key(descriptor["quant"]) != key:
        raise ValueError("packed descriptor and format disagree")
    tag, lanes, size = FORMATS[descriptor["quant"]]
    name = spec["name"]
    tid = "aux.lora." + name + ".packed"
    words = ir["config"]["training_integer_constants"][tid]
    length = spec["outputs"] * (spec["inputs"] // lanes) * size
    if descriptor["quant"] in TENSOR_SCALED:
        length += 4
    ops = [op for op in ir["ops"] if op["op"] == f"lora.{name}.base"]
    if (spec["inputs"] % lanes or length > 2**20 or len(words) != 1 + (length+3)//4
            or words[0] != tag or len(ops) != 1
            or ops[0]["kernel_id"] != "packed_projection_forward"
            or ops[0]["dataflow"]["inputs"]["packed"]["tensor"] != tid
            or ops[0]["save_for_backward"]["packed"]["tensor"] != tid
            or ops[0]["params"]["call_constants"] != dict(
                rows=spec["rows"], width=spec["inputs"], channels=spec["outputs"],
                words=len(words), format=tag)):
        raise ValueError("adapter and packed base geometry disagree")
    raw = struct.pack(f"<{len(words)-1}i", *words[1:])
    if any(raw[length:]) or hashlib.sha256(raw[:length]).hexdigest() != descriptor["sha256"]:
        raise ValueError("packed base identity mismatch")
