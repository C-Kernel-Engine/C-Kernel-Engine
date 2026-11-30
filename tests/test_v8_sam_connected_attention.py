"""Compare the generated SAM attention sublayer, starting after layer norm."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.sam_attention_circuit_v8 import sam_attention_circuit


def bits(values):
    word = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def invoke(folder, geometry, hidden, weights):
    graph = sam_attention_circuit(*geometry)
    h, w, _, _, heads, channels = geometry
    d = heads * channels
    fn, arena, view, _ = compile_checked_weight_graph(
        folder, graph, weights, {k: (list(v.shape), "BF16") for k, v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": channels,
                       "intermediate_size": 4*d, "num_heads": heads, "num_kv_heads": heads,
                       "context_length": h*w, "max_seq_len": h*w,
                       "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"], "bf16")},
    )
    view("normalized", np.uint16)[:] = hidden.reshape(h*w, d)
    return fn, arena, lambda name: view(name, np.uint16)


def checked_range(variable, digest):
    path = os.environ.get(variable)
    if not path:
        raise unittest.SkipTest(f"{variable} is not configured")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected pinned BF16 asset: {variable}")
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16)


class SamConnectedAttentionTest(unittest.TestCase):
    def test_generated_padded_qkv_to_output_projection(self):
        h, w, wh, ww, heads, c = geom = (3, 5, 2, 3, 2, 4)
        d = heads*c
        rng = np.random.default_rng(1329)

        def sample(shape):
            return rng.integers(-6, 7, size=shape).astype(np.float32) / 16

        hidden = sample((h,w,d))
        weights = {
            "qkv.weight": sample((3*d,d)), "qkv.bias": sample((3*d,)),
            "proj.weight": sample((d,d)), "proj.bias": sample((d,)),
            "rel.h": sample((2*wh-1,c)), "rel.w": sample((2*ww-1,c)),
        }
        padded = np.pad(hidden, ((0,1), (0,1), (0,0)))
        windows = padded.reshape(2,wh,2,ww,d).transpose(0,2,1,3,4).reshape(4,wh*ww,d)
        qkv_bits = bits(windows @ weights["qkv.weight"].T + weights["qkv.bias"])
        separated = qkv_bits.reshape(4,wh*ww,3,heads,c).transpose(2,0,3,1,4)
        q, k, v = fp32(separated).reshape(3,4*heads,wh*ww,c)
        q_grid = q.reshape(4*heads,wh,ww,c)
        y, x = np.arange(wh), np.arange(ww)
        rel_h = weights["rel.h"][y[:,None] - y[None,:] + wh-1]
        rel_w = weights["rel.w"][x[:,None] - x[None,:] + ww-1]
        rh = fp32(bits(np.einsum("pyxd,ykd->pyxk", q_grid, rel_h)))
        rw = fp32(bits(np.einsum("pyxd,xkd->pyxk", q_grid, rel_w)))
        bias = fp32(bits(rh[..., None] + rw[..., None, :])).reshape(4*heads,wh*ww,wh*ww)
        score = q @ k.transpose(0,2,1) / 2 + bias
        prob = np.exp(score - score.max(axis=-1, keepdims=True))
        attn = bits((prob / prob.sum(axis=-1, keepdims=True)) @ v)
        ordered = fp32(attn).reshape(4,heads,wh*ww,c).transpose(0,2,1,3).reshape(4,wh*ww,d)
        projected = bits(ordered @ weights["proj.weight"].T + weights["proj.bias"])
        raster = projected.reshape(2,2,wh,ww,d).transpose(0,2,1,3,4).reshape(4,6,d)
        expected = raster[:h,:w].reshape(h*w,d)

        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), geom, bits(hidden), {k: bits(v) for k,v in weights.items()})
            self.assertEqual(fn(arena, len(arena)), 0)
            for name, expected_plane in zip(("query", "key", "value"), separated):
                np.testing.assert_array_equal(view(name), expected_plane.reshape(-1,c))
            np.testing.assert_array_equal(view("output"), expected)
            view("normalized")[-1, -1] = 0x7f80
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("output"), expected)

    def test_pinned_block0_attention_from_normalized_hidden(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch oracle is not installed")
        qkv = checked_range("CK_SAM_QKV", "24e0779dd746cc61b8a0ccb38f7b38480cd6225a5afdce068e98370b88114abb")
        proj = checked_range("CK_SAM_OUTPUT_PROJ", "8a82e33b5f9385e949b6149898a7386527af3263a0426ea92b7b3e3904ff2855")
        rel = checked_range("CK_SAM_RELATIVE_TABLES", "322de358c81cd529cb1d856596f96a083f6d9a85ab3d7dc8b19de2e5bec6bf95")
        weights = {
            "qkv.bias": qkv[:2304], "qkv.weight": qkv[2304:].reshape(2304,768),
            "proj.bias": proj[:768], "proj.weight": proj[768:].reshape(768,768),
            "rel.h": rel[:27*64].reshape(27,64), "rel.w": rel[27*64:].reshape(27,64),
        }
        wt = {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}
        h, w, wh, ww, heads, c = geom = (9, 15, 14, 14, 12, 64)
        g = torch.Generator().manual_seed(1329)
        hidden = torch.randint(-48, 49, (h,w,768), generator=g).bfloat16() / 64
        padded = torch.nn.functional.pad(hidden, (0,0,0,13,0,5))
        windows = padded.reshape(1,14,2,14,768).permute(0,2,1,3,4).reshape(2,196,768)
        proj_qkv = torch.nn.functional.linear(windows, wt["qkv.weight"], wt["qkv.bias"])
        q, k, v = proj_qkv.reshape(2,196,3,heads,c).permute(2,0,3,1,4).reshape(3,24,196,64)
        coords = torch.arange(14)
        i = coords[:, None] - coords[None, :] + 13
        rq = q.reshape(24,14,14,64)
        rh = torch.einsum("pyxd,ykd->pyxk", rq, wt["rel.h"][i])
        rw = torch.einsum("pyxd,xkd->pyxk", rq, wt["rel.w"][i])
        bias = (rh.unsqueeze(-1) + rw.unsqueeze(-2)).reshape(24,196,196)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            attn = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        joined = attn.reshape(2,heads,196,c).transpose(1,2).reshape(2,196,768)
        projected = torch.nn.functional.linear(joined, wt["proj.weight"], wt["proj.bias"])
        expected = projected.reshape(1,2,14,14,768).permute(0,2,1,3,4).reshape(14,28,768)[:h,:w]

        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), geom, hidden.view(torch.uint16).numpy(), weights)
            self.assertEqual(fn(arena, len(arena)), 0)
            actual = fp32(view("output")).reshape(h,w,768)
        delta = actual.astype(np.float64) - expected.float().numpy()
        max_abs = np.max(np.abs(delta))
        rmse = np.sqrt(np.mean(delta**2))
        # Fixed exploratory budget for several connected BF16 storage boundaries.
        self.assertLessEqual(max_abs, 1/32, f"max_abs={max_abs}, rmse={rmse}")
        self.assertLessEqual(rmse, 1/256, f"max_abs={max_abs}, rmse={rmse}")
        print(f"SAM block-0 attention: max_abs={max_abs:.9g}, rmse={rmse:.9g}")


if __name__ == "__main__":
    unittest.main()
