"""Prepare grouped BF16 Conv1D tiles in the checked provider's blocked tap-major layout."""

import numpy as np


def pack_grouped_conv_weight(weight, groups, input_block):
    if not isinstance(weight, np.ndarray) or weight.dtype != np.uint16 or weight.ndim != 3:
        raise ValueError("expected logical [output, input per group, tap] BF16 bits")
    outputs, inputs, taps = weight.shape
    if (type(groups) is not int or not groups > 0 or not outputs or not inputs or not taps
            or outputs % (groups * 16) or (inputs * taps) % 2):
        raise ValueError("grouped convolution requires complete output tiles and input pairs")
    if type(input_block) is not int or input_block <= 0 or input_block % 2 or inputs % input_block:
        raise ValueError("input block must contain complete pairs and divide the input group")
    ordered = weight.reshape(outputs, inputs // input_block, input_block, taps).swapaxes(2, 3)
    tiles = ordered.reshape(outputs // 16, 16, inputs * taps // 2, 2)
    return np.ascontiguousarray(tiles.transpose(0, 2, 1, 3)).reshape(weight.shape)
