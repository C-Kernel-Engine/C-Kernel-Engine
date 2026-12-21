"""Exercise full and partial reductions of shared QK scale gradients."""

import pytest


@pytest.mark.parametrize("heads,tokens", [(1, 63), (1, 64), (1, 65), (32, 64)])
def test_qk_backward_block_boundaries(heads, tokens):
    from tests.check_qk_norm_backward_parity_v8 import run

    result = run(seed=123, num_heads=heads, num_kv_heads=min(heads, 8),
                 num_tokens=tokens, head_dim=128, eps=1e-6)
    assert result["passed"], result
