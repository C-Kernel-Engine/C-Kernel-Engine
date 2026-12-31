"""Exercise pointer tables and packed buffers through compiled diagnostic calls."""
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_dense_leaf_replay import _bf16, _rounded


def _pack(x):
    nibbles = x.ravel().astype("u1") & 15
    return nibbles[::2] | (nibbles[1::2] << 4)


@pytest.mark.parametrize("provider", [
    "weighted_sum_f32",
    "dequant_row",
    "ck_fp32_to_fp16_inplace",
    "adamw_clip_update_multi_f32",
    "gradient_accumulate_multi_f32",
    "gradient_global_norm_multi_f32",
    "gradient_clip_norm_bf16",
    "rmsnorm_forward_int4",
    "rmsnorm_forward_int8",
])
def test_buffers_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    rng = np.random.default_rng(118)
    arrays, expected = {}, {}
    dims = dict(numel=47, max_norm=.75, n=45, tensor_count=3, k=3, n_elements=64,
                step=4, lr=.025, beta1=.75, beta2=.875, weight_decay=.1, max_grad_norm=2.,
                eps=1e-5, d_model=16, aligned_embed_dim=16, tokens=3, dtype=5)

    def data(key, *shape):
        arrays[key] = rng.normal(size=shape).astype("f4")
        return arrays[key].astype("f8")

    if name.startswith("rmsnorm"):
        bits = 4 if name.endswith("4") else 8
        bound = 2**(bits-1)
        x = rng.integers(-bound, bound, (3, 16)).astype("f4")
        arrays["input"] = _pack(x) if bits == 4 else x.astype("i1")
        gamma = data("gamma", 16)
        gamma[:2] = arrays["gamma"][:2] = 400
        rstd = 1 / np.sqrt(np.mean(x**2, axis=1) + dims["eps"])
        y = np.rint(x * gamma * rstd[:, None]).clip(-bound, bound-1)
        expected.update(output=_pack(y) if bits == 4 else y.astype("i1"), rstd_cache=rstd)
        arrays.update(output=np.zeros_like(arrays["input"]), rstd_cache=np.full(3, np.nan, "f4"),
                      scratch_input=np.empty_like(x), scratch_output=np.empty_like(x))
    elif name == "dequant_row":
        blocks = rng.integers(0, 256, (2, 18), dtype="u1")
        blocks[:, :2] = np.array([.25, .125], "f2").view("u1").reshape(2, 2)
        quants = np.hstack([blocks[:, 2:] & 15, blocks[:, 2:] >> 4])
        expected["dst"] = (quants.astype("f4") - 8) * np.array([[.25], [.125]])
        arrays.update(src=blocks, dst=np.full((2, 32), np.nan, "f4"))
    elif name == "ck_fp32_to_fp16_inplace":
        x = data("data", 45)
        arrays["scratch"] = np.empty(45, "f2")
        packed = arrays["data"].copy().view("u2")
        packed[:45] = x.astype("f2").view("u2")
        expected["data"] = packed
    elif name == "weighted_sum_f32":
        expected["y"] = data("weights", 3) @ data("vectors", 3, 45)
        arrays["y"] = np.full(45, np.nan, "f4")
    elif name == "gradient_clip_norm_bf16":
        x = _rounded(data("grad", 47).astype("f4"))
        arrays["grad"] = _bf16(x)
        norm = np.linalg.norm(x)
        expected.update(grad=_bf16(x*(.75/norm)), result=norm)
    else:
        sizes = [7, 31, 19]
        arrays["numels"] = np.array(sizes, dtype=np.uintp)

        def tensors(key):
            arrays[key] = [rng.uniform(.1, .9, n).astype("f4") for n in sizes]
            return np.concatenate(arrays[key]).astype("f8")

        if "accumulate" in name:
            expected["dsts"] = tensors("dsts") + tensors("srcs")
        else:
            grad = tensors("grads")
            norm = np.linalg.norm(grad)
            if "global_norm" in name:
                expected["result"] = norm
            else:
                assert name == "adamw_clip_update_multi_f32"
                grad *= 2 / norm
                m = .75*tensors("m_states") + .25*grad
                v = .875*tensors("v_states") + .125*grad**2
                update = (m/(1-.75**4)) / (np.sqrt(v/(1-.875**4)) + 1e-5)
                w = tensors("weights") * (1-.025*.1) - .025*update
                expected.update(weights=w, m_states=m, v_states=v, grads=grad)

    bindings = {}
    for param in spec["call_abi"]["params"]:
        key = param["name"]
        if key in dims:
            typ = "size_t" if key in ("numel", "n_elements") else (
                "float" if isinstance(dims[key], float) else "int")
            bindings[key] = typ, dims[key]
            continue
        typ = param["cast"]
        value = arrays[key]
        if typ.count("*") == 2:
            pointer = ct.POINTER(ct.c_float)
            value = (pointer * len(value))(*(a.ctypes.data_as(pointer) for a in value))
        elif "void" in typ:
            value = value.ctypes.data
        elif "int8_t" in typ or "size_t" in typ:
            value = value.ctypes.data_as(ct.POINTER(np.ctypeslib.as_ctypes_type(value.dtype)))
        bindings[key] = typ, value
    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    result = ct.c_float()
    if "result" in expected:
        params.append({"name": "result", "c_type": "float *"})
        args.append(ct.byref(result))
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_buffers_leaf", "params": params}, [call],
        mode=spec["selection"]["phases"][0], provider_warnings="report")
    assert run(*args) == 0
    for key, reference in expected.items():
        actual = result.value if key == "result" else arrays[key]
        if isinstance(actual, list):
            actual = np.concatenate(actual)
        if key == "data":
            actual = actual.view("u2")
        if np.issubdtype(np.asarray(reference).dtype, np.integer):
            np.testing.assert_array_equal(actual, reference)
        else:
            np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("fault", ["unbound", "dtype", "readonly", "duplicate"])
def test_scalar_update_requires_a_writable_alias(fault):
    from version.v8.scripts.scalar_result_v8 import valid_scalar_result

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps/gradient_clip_norm_bf16.json"
    kernel = json.loads(path.read_text())
    assert valid_scalar_result(kernel)
    if fault == "unbound":
        kernel["outputs"][1].pop("alias_of")
    elif fault == "dtype":
        kernel["outputs"][1]["dtype"] = "fp32"
    elif fault == "readonly":
        kernel["call_abi"]["params"][0]["cast"] = "const uint16_t *"
    else:
        kernel["outputs"].append(kernel["outputs"][0])
    assert not valid_scalar_result(kernel)
