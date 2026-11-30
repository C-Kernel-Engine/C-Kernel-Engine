"""Prepare interleaved64 BF16 weights and bind their checked projection provider."""

import numpy as np


PROVIDER = "linear_rows_bf16_interleaved64_checked"


def pack_weight(weight):
    """Pack logical [output, input] BF16 bits; preserve the shape in the artifact."""
    if not isinstance(weight, np.ndarray) or weight.ndim != 2 or weight.dtype != np.uint16:
        raise ValueError("expected a logical BF16 weight matrix")
    channels, width = weight.shape
    if not channels or channels % 64 or not width or width % 2:
        raise ValueError("interleaved64 requires complete output groups and input pairs")
    return np.ascontiguousarray(
        weight.reshape(channels // 64, 64, width // 2, 2).transpose(0, 2, 1, 3)
    ).reshape(channels, width)


def select_provider(node, *, pair_chunk):
    """Declare the provider for a node receiving a weight prepared by pack_weight."""
    params = node["params"]
    rows, width, channels = (params[name] for name in ("M", "K", "N"))
    if rows not in (1, 2) or width <= 0 or width % 2 or channels <= 0 or channels % 64:
        raise ValueError("unsupported interleaved64 projection geometry")
    if type(pair_chunk) is not int or not 1 <= pair_chunk <= width // 2:
        raise ValueError("invalid BF16 accumulation chunk")
    node["kernel"] = PROVIDER
    params["call_constants"]["pair_chunk"] = pair_chunk
