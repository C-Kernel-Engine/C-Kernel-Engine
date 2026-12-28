"""Compile small frozen GGML projections as immutable block streams.

Attach FP32 LoRA adapters first. The block stream replaces the unique frozen
matrix in IR1 and belongs to the generated library's contract identity.
"""
from copy import deepcopy
import hashlib
import struct
import sys

from .lora import attach_lora

# GGML type tag, logical elements per block, bytes per block.
FORMATS = {
    "q4_0": (2, 32, 18), "q4_1": (3, 32, 20),
    "q5_0": (6, 32, 22), "q5_1": (7, 32, 24), "q8_0": (8, 32, 34),
    "q4_k": (12, 256, 144), "q5_k": (13, 256, 176), "q6_k": (14, 256, 210),
    "mxfp4": (39, 32, 17), "nvfp4": (40, 64, 36),
}


def attach_packed_lora(ir, *, target, rank, alpha, name, quant, packed, tensor_scale=None):
    """Replace one unique biasless base projection and return IR and adapter spec."""
    if sys.byteorder != "little" or quant not in FORMATS or type(packed) is not bytes:
        raise ValueError("expected supported little-endian GGML bytes")
    result, spec = attach_lora(ir, target=target, rank=rank, alpha=alpha, name=name)
    tag, lanes, size = FORMATS[quant]
    rows, width, channels = spec["rows"], spec["inputs"], spec["outputs"]
    if width % lanes or len(packed) != channels * (width // lanes) * size or len(packed) > 2**20:
        raise ValueError("invalid block geometry or packed projection exceeds 1 MiB")
    if quant == "nvfp4":
        # Require the decoded multiplier, even when it is one. Bind its FP32
        # bytes to the same identity as the immutable GGML block stream.
        if type(tensor_scale) not in (float, int) or not 0 < tensor_scale < 2**128:
            raise ValueError("NVFP4 requires an explicit positive FP32 tensor scale")
        try:
            scale = struct.pack("<f", tensor_scale)
        except OverflowError as exc:
            raise ValueError("invalid NVFP4 tensor scale") from exc
        if not struct.unpack("<f", scale)[0] or len(packed) + 4 > 2**20:
            raise ValueError("invalid NVFP4 scale or payload size")
        packed = scale + packed
    elif tensor_scale is not None:
        raise ValueError("only NVFP4 accepts a tensor scale")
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
    spec["frozen_ggml"] = dict(quant=quant, sha256=hashlib.sha256(packed).hexdigest())
    result["adapter_specs"][-1] = deepcopy(spec)
    return result, spec


def validate_packed_base(ir, spec):
    """Bind preparation and resume to the immutable bytes selected by the graph."""
    descriptor = spec["frozen_ggml"]
    tag, lanes, size = FORMATS[descriptor["quant"]]
    name = spec["name"]
    tid = "aux.lora." + name + ".packed"
    words = ir["config"]["training_integer_constants"][tid]
    length = spec["outputs"] * (spec["inputs"] // lanes) * size
    if tag == 40:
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
