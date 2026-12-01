"""Compare the generated SAM attention sublayer, starting after layer norm."""

import hashlib
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.sam_attention_circuit_v8 import (
    sam_activation_dtypes,
    sam_attention_circuit,
    sam_block_circuit,
    sam_image_block_circuit,
    sam_image_prefix_circuit,
    prepare_sam_base_rgb,
)


def bits(values):
    word = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def invoke(folder, geometry, hidden, weights, *, inner=None, image=None, windows=None):
    if windows is not None:
        graph = sam_image_prefix_circuit(*image, windows, *geometry[4:], inner)
    elif image is not None:
        graph = sam_image_block_circuit(*image, *geometry[2:], inner)
    else:
        graph = sam_attention_circuit(*geometry) if inner is None else sam_block_circuit(*geometry, inner)
    h, w, _, _, heads, channels = geometry
    d = heads * channels
    fn, arena, view, _ = compile_checked_weight_graph(
        folder, graph, weights,
        {k: (list(v.shape), "F32" if v.dtype == np.float32 else "BF16") for k, v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": channels,
                       "intermediate_size": 4*d, "num_heads": heads, "num_kv_heads": heads,
                       "context_length": h*w, "max_seq_len": h*w,
                       "activation_buffer_dtypes": sam_activation_dtypes(graph)},
    )
    if image is not None:
        view("rgb", np.uint8)[:] = hidden
    else:
        view("normalized" if inner is None else "hidden", np.uint16)[:] = hidden.reshape(h*w, d)
    return fn, arena, lambda name: view(name, np.uint16)


def checked_range(variable, digest):
    path = os.environ.get(variable)
    if not path:
        raise unittest.SkipTest(f"{variable} is not configured")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected pinned BF16 asset: {variable}")
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16)


def pinned_attention():
    qkv = checked_range("CK_SAM_QKV", "24e0779dd746cc61b8a0ccb38f7b38480cd6225a5afdce068e98370b88114abb")
    proj = checked_range("CK_SAM_OUTPUT_PROJ", "8a82e33b5f9385e949b6149898a7386527af3263a0426ea92b7b3e3904ff2855")
    rel = checked_range("CK_SAM_RELATIVE_TABLES", "322de358c81cd529cb1d856596f96a083f6d9a85ab3d7dc8b19de2e5bec6bf95")
    return {
        "qkv.bias": qkv[:2304], "qkv.weight": qkv[2304:].reshape(2304,768),
        "proj.bias": proj[:768], "proj.weight": proj[768:].reshape(768,768),
        "rel.h": rel[:27*64].reshape(27,64), "rel.w": rel[27*64:].reshape(27,64),
    }

def pinned_full_block():
    weights = pinned_attention()
    raw = checked_range("CK_SAM_MLP_NORM", "18f7c79bfd2f1832dd5bcae7254b0bc6ad84f62dd012033acd1a8037eb5fdc7c")
    offset = 0
    for name, dims in (
        ("mlp_up.bias", (3072,)), ("mlp_up.weight", (3072,768)),
        ("mlp_down.bias", (768,)), ("mlp_down.weight", (768,3072)),
        ("norm1.bias", (768,)), ("norm1.weight", (768,)),
        ("norm2.bias", (768,)), ("norm2.weight", (768,)),
    ):
        count = math.prod(dims)
        weights[name] = raw[offset:offset+count].reshape(dims)
        offset += count
    if offset != raw.size:
        raise ValueError("unexpected block-0 shard geometry")
    return weights


def pytorch_full_block(torch, hidden, wt, *, window=14):
    nn = torch.nn.functional
    normalized = nn.layer_norm(hidden, (768,), wt["norm1.weight"], wt["norm1.bias"], 1e-6)
    post = hidden + pytorch_attention(torch, normalized, wt, window=window)
    mlp_in = nn.layer_norm(post, (768,), wt["norm2.weight"], wt["norm2.bias"], 1e-6)
    activated = nn.gelu(nn.linear(mlp_in, wt["mlp_up.weight"], wt["mlp_up.bias"]))
    return post + nn.linear(activated, wt["mlp_down.weight"], wt["mlp_down.bias"])


def pytorch_attention(torch, hidden, wt, *, window=14):
    h, w, _ = hidden.shape
    t = window**2
    nh, nw = (h+window-1)//window, (w+window-1)//window
    padded = torch.nn.functional.pad(hidden, (0,0,0,nw*window-w,0,nh*window-h))
    windows = padded.reshape(nh,window,nw,window,768).permute(0,2,1,3,4).reshape(-1,t,768)
    proj_qkv = torch.nn.functional.linear(windows, wt["qkv.weight"], wt["qkv.bias"])
    q, k, v = proj_qkv.reshape(-1,t,3,12,64).permute(2,0,3,1,4).reshape(3,-1,t,64)
    coords = torch.arange(window)
    i = coords[:, None] - coords[None, :] + window-1
    rq = q.reshape(-1,window,window,64)
    rh = torch.einsum("pyxd,ykd->pyxk", rq, wt["rel.h"][i]).reshape(-1,t,window)
    rw = torch.einsum("pyxd,xkd->pyxk", rq, wt["rel.w"][i]).reshape(-1,t,window)
    # Query tiling retains all keys per query and bounds the oracle's dense bias.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        chunks = []
        for start in range(0,t,256):
            end = min(start+256,t)
            bias = (rh[:,start:end,:,None] + rw[:,start:end,None,:]).flatten(-2)
            chunks.append(torch.nn.functional.scaled_dot_product_attention(q[:,start:end],k,v,attn_mask=bias))
    attn = torch.cat(chunks, dim=1)
    joined = attn.reshape(-1,12,t,64).transpose(1,2).reshape(-1,t,768)
    projected = torch.nn.functional.linear(joined, wt["proj.weight"], wt["proj.bias"])
    return projected.reshape(nh,nw,window,window,768).permute(0,2,1,3,4).reshape(nh*window,nw*window,768)[:h,:w]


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
        weights = pinned_attention()
        wt = {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}
        h, w, wh, ww, heads, c = geom = (9, 15, 14, 14, 12, 64)
        g = torch.Generator().manual_seed(1329)
        hidden = torch.randint(-48, 49, (h,w,768), generator=g).bfloat16() / 64
        expected = pytorch_attention(torch, hidden, wt)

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

    def test_generated_complete_block_uses_both_residuals(self):
        d, inner = 4, 1
        hidden = np.array([[[-1, 0, 1, 2], [2, 1, 0, -1]]], dtype=np.float32)
        weights = {
            "qkv.weight": bits(np.zeros((12,d))), "qkv.bias": bits(np.zeros(12)),
            "proj.weight": bits(np.zeros((d,d))), "proj.bias": bits([0.5, 0, 0, 0]),
            "rel.h": bits(np.zeros((1,d))), "rel.w": bits(np.zeros((3,d))),
            "norm1.weight": np.ones(d, np.float32), "norm1.bias": np.zeros(d, np.float32),
            "norm2.weight": np.ones(d, np.float32), "norm2.bias": np.zeros(d, np.float32),
            "mlp_up.weight": bits([[0.5, 0, 0, 0]]), "mlp_up.bias": bits([0.125]),
            "mlp_down.weight": bits([[1], [0], [0], [0.5]]), "mlp_down.bias": bits([0, 0, -0.25, 0]),
        }
        post = fp32(bits(hidden.reshape(2,d) + fp32(weights["proj.bias"])))
        norm = fp32(bits((post-post.mean(axis=1, keepdims=True)) /
                         np.sqrt(post.var(axis=1, keepdims=True)+1e-6)))
        up = fp32(bits(norm[:,0]*0.5+0.125))
        erf = np.array([math.erf(float(x)/math.sqrt(2)) for x in up], dtype=np.float32)
        act = fp32(bits(0.5*up*(1+erf)))
        down = fp32(bits(act[:,None]*fp32(weights["mlp_down.weight"]).reshape(1,d) +
                         fp32(weights["mlp_down.bias"])))
        expected = bits(post+down)
        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), (1,2,1,2,1,d), bits(hidden), weights, inner=inner)
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("block_output"), expected)
            view("hidden")[0,0] = 0x7fc0
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("block_output"), expected)

    def test_pinned_complete_block0(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch oracle is not installed")
        weights = pinned_full_block()
        wt = {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}
        native = {k: fp32(v) if k.startswith("norm") else v for k,v in weights.items()}
        g = torch.Generator().manual_seed(1329)
        hidden = torch.randint(-48, 49, (9,15,768), generator=g).bfloat16() / 64
        expected = pytorch_full_block(torch, hidden, wt)
        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), (9,15,14,14,12,64),
                                     hidden.view(torch.uint16).numpy(), native, inner=3072)
            self.assertEqual(fn(arena, len(arena)), 0)
            actual = fp32(view("block_output")).reshape(9,15,768)
        delta = actual.astype(np.float64) - expected.float().numpy()
        max_abs = np.max(np.abs(delta))
        rmse = np.sqrt(np.mean(delta**2))
        # Exploratory block budget, not a per-op or full-model parity contract.
        self.assertLessEqual(max_abs, 1/8, f"max_abs={max_abs}, rmse={rmse}")
        self.assertLessEqual(rmse, 1/64, f"max_abs={max_abs}, rmse={rmse}")
        print(f"SAM complete block 0: max_abs={max_abs:.9g}, rmse={rmse:.9g}")

    def test_generated_rgb_patch_position_and_block(self):
        d = 4
        rgb = ((np.arange(4*6*3) * 37) % 256).astype(np.uint8).reshape(4,6,3)
        weights = {
            "qkv.weight": bits(np.zeros((12,d))), "qkv.bias": bits(np.zeros(12)),
            "proj.weight": bits(np.zeros((d,d))), "proj.bias": bits(np.zeros(d)),
            "rel.h": bits(np.zeros((3,d))), "rel.w": bits(np.zeros((3,d))),
            "norm1.weight": np.ones(d,np.float32), "norm1.bias": np.zeros(d,np.float32),
            "norm2.weight": np.ones(d,np.float32), "norm2.bias": np.zeros(d,np.float32),
            "mlp_up.weight": bits(np.zeros((1,d))), "mlp_up.bias": bits(np.zeros(1)),
            "mlp_down.weight": bits(np.zeros((d,1))), "mlp_down.bias": bits(np.zeros(d)),
            "patch.weight": bits(np.eye(12,dtype=np.float32)[[0,3,5,11]]),
            "patch.bias": bits([0.125,0.25,-0.125,-0.25]),
            "absolute_position": bits(np.arange(6*d)/64),
        }
        chw = (rgb.transpose(2,0,1).astype(np.float32)/255 - 0.5)/0.5
        patches = bits(chw.reshape(3,2,2,3,2).transpose(1,3,0,2,4).reshape(6,12))
        projected = bits(fp32(patches) @ fp32(weights["patch.weight"]).T + fp32(weights["patch.bias"]))
        positioned = bits(fp32(projected)+fp32(weights["absolute_position"]).reshape(6,d))
        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), (2,3,2,2,1,d), rgb, weights, inner=1, image=(4,6,2))
            self.assertEqual(fn(arena,len(arena)), 0)
            for name, expected in (("patches",patches), ("patch_projection",projected),
                                   ("hidden",positioned), ("block_output",positioned)):
                np.testing.assert_array_equal(view(name),expected)

        # The next block consumes the first output, not the image ingress again.
        second = {k: v for k,v in weights.items() if not k.startswith("patch.") and k != "absolute_position"}
        second["rel.w"] = bits(np.zeros((5,d)))
        second["proj.bias"] = bits([0.5,0,-0.25,0.125])
        staged_weights = {**weights, **{"block_1__"+k: v for k,v in second.items()}}
        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), (2,3,2,2,1,d), rgb, staged_weights, inner=1,
                                     image=(4,6,2), windows=((2,2),(2,3)))
            self.assertEqual(fn(arena,len(arena)), 0)
            np.testing.assert_array_equal(view("block_output"),positioned)
            np.testing.assert_array_equal(view("block_1__block_output"),
                                          bits(fp32(positioned)+fp32(second["proj.bias"])))

    def test_pinned_document_through_first_global_block(self):
        if not os.environ.get("CK_SAM_BLOCK1") or not os.environ.get("CK_SAM_BLOCK2"):
            self.skipTest("optional pinned SAM block-1 and block-2 weights not configured")
        try:
            import torch
            from PIL import Image, ImageOps
        except ImportError:
            self.skipTest("optional PyTorch/Pillow oracle not installed")

        def load_block(asset, digest, window):
            raw = checked_range(asset, digest)
            entries = (
                ("proj.bias",(768,)), ("proj.weight",(768,768)), ("qkv.bias",(2304,)),
                ("qkv.weight",(2304,768)), ("rel.h",(2*window-1,64)), ("rel.w",(2*window-1,64)),
                ("mlp_up.bias",(3072,)), ("mlp_up.weight",(3072,768)),
                ("mlp_down.bias",(768,)), ("mlp_down.weight",(768,3072)),
                ("norm1.bias",(768,)), ("norm1.weight",(768,)), ("norm2.bias",(768,)), ("norm2.weight",(768,)),
            )
            weights, offset = {}, 0
            for name, shape in entries:
                end = offset + math.prod(shape)
                weights[name] = raw[offset:end].reshape(shape)
                offset = end
            self.assertEqual(offset,raw.size)
            return weights

        patch = checked_range("CK_SAM_PATCH_POS", "2eb092f5bd0e34fa86148c3c1406cef2d2539e48ef7f945e05528ba8fadf3c4f")
        stop = 768 + 768*768
        ingress = {"patch.bias": patch[:768], "patch.weight": patch[768:stop].reshape(768,768),
                   "absolute_position": patch[stop:]}
        blocks = (
            pinned_full_block(),
            load_block("CK_SAM_BLOCK1", "1495821094ad845f51f39c20c673164c884eb92f4845d5733d5e5d7d312d541b", 14),
            load_block("CK_SAM_BLOCK2", "2ed9ef641a8f33f20796ecfb4c8781d717532f8997260d898a8f78b6dfd86cef", 64),
        )

        def torch_weights(weights):
            return {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}

        native = dict(ingress)
        for i, weights in enumerate(blocks):
            prefix = "" if i == 0 else f"block_{i}__"
            native.update({prefix+k: fp32(v) if k.startswith("norm") else v for k,v in weights.items()})
        path = Path(__file__).parent / "fixtures" / "nano_vl_ocr" / "receipt.png"
        with Image.open(path) as source:
            image = ImageOps.expand(source, border=(0,128,0,128), fill=(250,250,250))
            cke_rgb = np.array(prepare_sam_base_rgb(image))
            ref_rgb = np.array(ImageOps.pad(image,(1024,1024),color=(127,127,127)))
        np.testing.assert_array_equal(cke_rgb,ref_rgb)
        wt = torch_weights(ingress)
        chw = torch.from_numpy(ref_rgb).permute(2,0,1).float().div(255).sub(0.5).div(0.5).bfloat16()
        hidden = torch.nn.functional.conv2d(chw[None],wt["patch.weight"].reshape(768,3,16,16),
                                            wt["patch.bias"],stride=16)[0].permute(1,2,0)
        hidden = hidden + wt["absolute_position"].reshape(64,64,768)
        expected = []
        schedule = (14,14,64)
        for window, weights in zip(schedule,blocks):
            hidden = pytorch_full_block(torch,hidden,torch_weights(weights),window=window)
            expected.append(hidden.float().numpy())
        with TemporaryDirectory() as temp:
            fn, arena, view = invoke(Path(temp), (64,64,14,14,12,64), cke_rgb, native, inner=3072,
                                     image=(1024,1024,16), windows=tuple((w,w) for w in schedule))
            self.assertEqual(fn(arena,len(arena)), 0)
            for i, reference in enumerate(expected):
                name = "block_output" if i == 0 else f"block_{i}__block_output"
                actual = fp32(view(name)).reshape(64,64,768)
                delta = actual.astype(np.float64)-reference
                max_abs, rmse = np.max(np.abs(delta)), np.sqrt(np.mean(delta**2))
                print(f"receipt block {i} (window {schedule[i]}): max_abs={max_abs:.9g} rmse={rmse:.9g}")
                with self.subTest(block=i):
                    self.assertLessEqual(max_abs,(0.25,0.25,0.5)[i])
                    self.assertLessEqual(rmse,(0.03125,0.03125,0.0625)[i])

    def test_pinned_public_document_pixels_through_block0(self):
        if not os.environ.get("CK_SAM_PATCH_POS"):
            self.skipTest("optional pinned patch weights not configured")
        try:
            import torch
            from PIL import Image, ImageOps
        except ImportError:
            self.skipTest("optional PyTorch/Pillow oracle not installed")
        raw = checked_range("CK_SAM_PATCH_POS", "2eb092f5bd0e34fa86148c3c1406cef2d2539e48ef7f945e05528ba8fadf3c4f")
        weights = {
            **pinned_full_block(), "patch.bias": raw[:768],
            "patch.weight": raw[768:768+768*768].reshape(768,768),
            "absolute_position": raw[768+768*768:],
        }
        wt = {k: torch.from_numpy(v).view(torch.bfloat16) for k,v in weights.items()}
        native = {k: fp32(v) if k.startswith("norm") else v for k,v in weights.items()}
        fixtures = Path(__file__).parent / "fixtures" / "nano_vl_ocr"
        for name, border in (("receipt",(0,128,0,128)), ("cheque",(128,0,128,0))):
            with self.subTest(image=name), TemporaryDirectory() as temp:
                with Image.open(fixtures/(name+".png")) as source:
                    image = ImageOps.expand(source, border=border, fill=(250,250,250))
                    cke_rgb = np.array(prepare_sam_base_rgb(image))
                    ref_rgb = np.array(ImageOps.pad(image, (1024,1024), color=(127,127,127)))
                np.testing.assert_array_equal(cke_rgb, ref_rgb)
                chw = torch.from_numpy(ref_rgb).permute(2,0,1).float().div(255).sub(0.5).div(0.5).bfloat16()
                patches = chw.unfold(1,16,16).unfold(2,16,16).permute(1,2,0,3,4).reshape(4096,768)
                proj = torch.nn.functional.conv2d(chw[None], wt["patch.weight"].reshape(768,3,16,16),
                                                  wt["patch.bias"], stride=16)[0].permute(1,2,0)
                hidden = proj + wt["absolute_position"].reshape(64,64,768)
                output = pytorch_full_block(torch, hidden, wt)
                fn, arena, view = invoke(Path(temp), (64,64,14,14,12,64), cke_rgb, native,
                                         inner=3072, image=(1024,1024,16))
                self.assertEqual(fn(arena,len(arena)), 0)
                np.testing.assert_array_equal(view("patches"),patches.view(torch.uint16).numpy())
                for stage, expected, max_cap, rms_cap in (
                    ("patch_projection",proj,0.03125,0.00390625), ("hidden",hidden,0.03125,0.00390625),
                    ("block_output",output,0.25,0.03125),
                ):
                    delta = fp32(view(stage)).reshape(64,64,768).astype(np.float64) - expected.float().numpy()
                    max_abs = np.max(np.abs(delta))
                    rmse = np.sqrt(np.mean(delta**2))
                    print(f"{name} {stage}: max_abs={max_abs:.9g} rmse={rmse:.9g}")
                    self.assertLessEqual(max_abs,max_cap)
                    self.assertLessEqual(rmse,rms_cap)


if __name__ == "__main__":
    unittest.main()
