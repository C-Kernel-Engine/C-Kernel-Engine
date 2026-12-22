"""Isolated reference for the PyTorch 2.8 CPU flash attention provider."""

import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    if torch.__version__.split("+")[0] != "2.8.0":
        raise RuntimeError(f"CPU flash reference requires PyTorch 2.8.0, got {torch.__version__}")
    q, k, v = torch.from_numpy(np.load(sys.argv[1], allow_pickle=False)).bfloat16()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None])
    np.save(sys.argv[2], out[0].float().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
