"""Check the shared LayerNorm source through generated calls with a SIMD tail."""

import numpy as np
import pytest
import torch

from tests.test_v8_decision_provider_replay import _provider_call
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay


@pytest.mark.parametrize("provider", [
    "layernorm_bf16_pytorch_welford",
    "layernorm_bf16_storage",
    "layernorm_rows_checked_f32",
    "layernorm_rows_pool_checked_param_epsilon_f32",
    "layernorm_train_backward_f32",
    "layernorm_train_forward_f32",
])
def test_layernorm_replay(tmp_path, provider):
    rows, width, eps = 4, 19, 1e-5
    gen = torch.Generator().manual_seed(672)
    x = torch.randn(rows, width, generator=gen)
    gamma, beta = (torch.randn(width, generator=gen, requires_grad=True) for _ in range(2))
    bf16 = "bf16" in provider
    backward = "backward" in provider
    if bf16:
        x, gamma, beta = (t.detach().bfloat16().float() for t in (x, gamma, beta))
    isa = "avx2_fma" if "welford" in provider else "portable"
    reference = (x.bfloat16().float() if bf16 else x).requires_grad_()
    y = torch.nn.functional.layer_norm(reference, (width,), gamma, beta, eps)
    mean = reference.detach().mean(-1)
    rstd = (reference.detach().var(-1, unbiased=False) + eps).rsqrt()
    output = np.full(x.shape, np.nan, dtype="f4")
    args = {"input": ("const float *", x.detach().numpy()),
            "gamma": ("const float *", gamma.detach().numpy()),
            "beta": ("const float *", beta.detach().numpy()),
            "output": ("float *", output),
            "eps": ("float", eps), "epsilon": ("float", eps),
            "rows": ("int", rows), "tokens": ("int", rows),
            "d_model": ("int", width), "aligned_embed_dim": ("int", width)}
    expected = {"output": y.bfloat16().float() if bf16 else y}
    if backward:
        dy = torch.randn(x.shape, generator=gen)
        y.backward(dy)
        for name, tensor in (("d_output", dy), ("mean", mean), ("rstd", rstd)):
            args[name] = ("const float *", tensor.numpy())
        expected = {"d_input": reference.grad, "d_gamma": gamma.grad, "d_beta": beta.grad}
        for name, tensor in expected.items():
            args[name] = ("float *", np.zeros(tensor.shape, dtype="f4"))
    elif "checked" in provider:
        scratch = np.empty((rows, width + 2), dtype="f4")
        args["scratch"] = ("float *", scratch)
        for name, extent in dict(rows=rows, channels=width, input_stride=width,
                                 output_stride=width, input_elements=x.numel(),
                                 output_elements=x.numel(), scratch_elements=scratch.size,
                                 gamma_elements=width, beta_elements=width).items():
            args[name] = ("size_t", extent)
    else:
        for name, tensor in (("mean_cache", mean), ("rstd_cache", rstd)):
            args[name] = ("float *", None if bf16 else np.full(rows, np.nan, dtype="f4"))
            if not bf16:
                expected[name] = tensor
    mode = "backward" if backward else "training" if "train" in provider else "prefill"
    params = []
    call, values = _provider_call("norm", provider, args, params)
    if isa == "avx2_fma":
        with pytest.raises(ValueError, match="requires target flag"):
            compile_checked_provider_replay(
                tmp_path, {"function": "ck_norm_replay", "params": params}, [call],
                mode=mode, target_isa="portable", provider_warnings="report")
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_norm_replay", "params": params}, [call],
        mode=mode, target_isa=isa, provider_warnings="report")
    assert run(*values) == 0
    for name, tensor in expected.items():
        np.testing.assert_allclose(args[name][1], tensor.detach().numpy(), atol=2e-6, rtol=1e-5)
