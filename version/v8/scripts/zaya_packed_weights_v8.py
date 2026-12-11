"""Prepare the weight layouts declared by the opt-in ZAYA packed circuit."""

from collections.abc import Mapping
from functools import partial

import numpy as np

from version.v8.scripts.bf16_grouped_conv_layout_v8 import pack_grouped_conv_weight
from version.v8.scripts.reki_projection_layout_v8 import pack_weight


def _pack_experts(bank):
    packed = np.empty_like(bank, order="C")
    for index, weight in enumerate(bank):
        packed[index] = pack_weight(weight)
    return packed


class PackedDecoderWeights(Mapping):
    """Pack one logical tensor on demand while retaining raw checkpoint storage."""

    def __init__(self, graph, weights):
        self.weights = weights
        self.transforms = {}
        for op in graph["block_types"]["block"]["body"]["ops"]:
            kernel, refs = op["kernel"], op.get("weight_refs", {})
            if kernel in ("linear_rows_bf16_packed_checked", "linear_rows_bias_bf16_packed_checked"):
                self._register(refs["weight"], pack_weight)
            elif kernel == "conv1d_token_major_bf16_packed_checked":
                constants = op["params"]["call_constants"]
                self._register(refs["weight"], partial(
                    pack_grouped_conv_weight, groups=constants["groups"], input_block=constants["input_block"],
                ))
            elif kernel == "routed_swiglu_packed_bf16_checked":
                for port in ("gate_up", "down"):
                    self._register(refs[port], _pack_experts)

    def _register(self, name, transform):
        if name in self.transforms:
            raise ValueError(f"multiple packed layout declarations for {name}")
        self.transforms[name] = transform

    def __getitem__(self, name):
        value = self.weights[name]
        transform = self.transforms.get(name)
        return transform(value) if transform is not None else value

    def __len__(self):
        return len(self.weights)

    def __iter__(self):
        return iter(self.weights)
