"""Explicit weight preparation for AVX-512 BF16 checked projections."""

import numpy as np


PACKED = "linear_rows_bf16_packed_checked"


def is_bf16_weight_array(weight, ndim):
    return isinstance(weight, np.ndarray) and weight.ndim == ndim and weight.dtype == np.uint16


def pack_weight(weight):
    if not is_bf16_weight_array(weight, 2):
        raise ValueError("packed projection expects a logical BF16 weight matrix")
    channels, width = weight.shape
    if not channels or not width or channels % 16 or width % 2:
        raise ValueError("packed projection needs complete output tiles and input pairs")
    tiles = weight.reshape(channels // 16, 16, width // 2, 2)
    return np.ascontiguousarray(tiles.transpose(0, 2, 1, 3)).reshape(channels, width)



def pack_expert_bank(bank):
    packed = np.empty_like(bank, order="C")
    for index, weight in enumerate(bank):
        packed[index] = pack_weight(weight)
    return packed


def declare_projection(node):
    params = node["params"]
    width, channels = params["K"], params["N"]
    if width % 2 or channels % 16:
        raise ValueError("projection shape is incompatible with packed BF16")
    node["kernel"] = PACKED
    params["call_constants"]["pair_chunk"] = min(width // 2, 256 if width == 768 else 512)
