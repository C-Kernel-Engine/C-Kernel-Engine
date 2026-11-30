import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def build(folder, shape, ht, wt, *, term_extra=0, attention=False, raster=None):
    planes, h, w, d = shape
    rows = planes * h * w
    name = "relative_position_terms_bf16_checked"
    graph = {
        "version": 3, "name": "relative_terms_probe", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {"query": {"shape": [rows, d]}, "terms": {"shape": [rows, h+w]}},
        "activation_bindings": {"query": "query", "terms": "terms"},
        "native_entry": {
            "function": "ck_relative_terms_probe",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {
            "sequence": ["header", "body", "footer"], "header": [], "footer": [],
            "body": {"type": "dense", "ops": [{
                "id": "relative_terms", "op": name, "kernel": name, "returns_status": True,
                "graph_slots": {"inputs": {"query": "external:query"}, "outputs": {"terms": "terms"}},
                "weight_refs": {"height_table": "rel.h", "width_table": "rel.w"},
                "params": {
                    "R": rows, "D": d, "RH": 2*h-1, "RW": 2*w-1, "A": h+w,
                    "call_constants": {
                        "planes": planes, "height": h, "width": w, "channels": d,
                        "query_elements": rows*d, "height_elements": ht.size,
                        "width_elements": wt.size, "term_elements": rows*(h+w) + term_extra,
                    },
                },
            }]},
        }},
    }
    if attention:
        name = "attention_spatial_terms_bf16_checked"
        for buffer in ("key", "value", "output"):
            graph["activation_buffers"][buffer] = {"shape": [rows, d]}
            graph["activation_bindings"][buffer] = buffer
        graph["block_types"]["block"]["body"]["ops"].append({
            "id": "spatial_attention", "op": name, "kernel": name, "returns_status": True,
            "graph_slots": {
                "inputs": {"query": "external:query", "key": "external:key",
                           "value": "external:value", "terms": "terms"},
                "outputs": {"output": "output"},
            },
            "params": {"R": rows, "D": d, "A": h+w, "T": h*w, "call_constants": {
                "planes": planes, "height": h, "width": w, "channels": d,
                "qkv_elements": rows*d, "term_elements": rows*(h+w), "score_elements": h*w,
            }},
        })
    if raster:
        ih, iw, heads = raster
        ops = graph["block_types"]["block"]["body"]["ops"]
        terms_op, attention_op = ops
        terms_op["graph_slots"]["inputs"]["query"] = "query"
        attention_op["graph_slots"]["inputs"].update({n: n for n in ("query", "key", "value")})
        raster_shape, window_shape = (ih*iw, heads*d), (rows, d)

        def layout(src, dst, unpack):
            name = "spatial_window_layout_bf16_checked"
            ir, ic = window_shape if unpack else raster_shape
            rr, rc = raster_shape if unpack else window_shape
            return {
                "id": dst, "op": name, "kernel": name, "returns_status": True,
                "graph_slots": {"inputs": {"input": src}, "outputs": {"output": dst}},
                "params": {"IR": ir, "IC": ic, "OR": rr, "OC": rc, "call_constants": {
                    "height": ih, "width": iw, "window_h": h, "window_w": w,
                    "heads": heads, "channels": d, "unpack": unpack,
                    "input_elements": ir*ic, "output_elements": rr*rc,
                }},
            }

        for i, name in enumerate(("query", "key", "value")):
            source = "raster_" + name
            graph["activation_buffers"][source] = {"shape": list(raster_shape)}
            graph["activation_bindings"][source] = source
            ops.insert(i, layout("external:" + source, name, 0))
        graph["activation_buffers"]["raster_output"] = {"shape": list(raster_shape)}
        graph["activation_bindings"]["raster_output"] = "raster_output"
        ops.append(layout("output", "raster_output", 1))
    weights = {"rel.h": bf16(ht), "rel.w": bf16(wt)}
    return compile_checked_weight_graph(
        folder, graph, weights, {k: (list(v.shape), "BF16") for k, v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": d, "intermediate_size": d,
                       "num_heads": 1, "num_kv_heads": 1, "context_length": rows,
                       "max_seq_len": rows,
                       "activation_buffer_dtypes": dict.fromkeys(graph["activation_buffers"], "bf16")},
    )

def as_float(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def pinned_tables():
    tables = os.environ.get("CK_SAM_RELATIVE_TABLES")
    if not tables:
        return None
    raw = Path(tables).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "322de358c81cd529cb1d856596f96a083f6d9a85ab3d7dc8b19de2e5bec6bf95":
        raise ValueError("unexpected pinned relative position tables")
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16).reshape(2, 27, 64)


class RelativePositionTermsTest(unittest.TestCase):
    def test_generated_asymmetric_axes_and_prewrite_rejection(self):
        shape = (2, 3, 5, 8)
        p, h, w, d = shape
        rng = np.random.default_rng(32)
        q = rng.integers(-23, 23, size=shape).astype(np.float32)/32
        ht = rng.integers(-25, 27, size=(2*h-1, d)).astype(np.float32)/32
        wt = rng.integers(-19, 13, size=(2*w-1, d)).astype(np.float32)/16
        yh = np.arange(h)
        xw = np.arange(w)
        rh = ht[yh[:, None] - yh[None, :] + h-1]
        rw = wt[xw[:, None] - xw[None, :] + w-1]
        expected = bf16(np.concatenate((np.einsum("pyxd,ykd->pyxk", q, rh),
                                        np.einsum("pyxd,xkd->pyxk", q, rw)), axis=-1)).reshape(-1, h+w)
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build(Path(temp), shape, ht, wt)
            src = view("query", np.uint16)
            out = view("terms", np.uint16)
            src[:] = bf16(q.reshape(-1, d))
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(out, expected)
            src[-1, -1] = 0x7f80
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(out, expected)

    def test_generated_rejects_storage_overclaim(self):
        shape = (1, 2, 3, 8)
        ht = np.ones((3, 8), dtype=np.float32)
        wt = np.ones((5, 8), dtype=np.float32)
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "capacity exceeds planned storage"):
                build(Path(temp), shape, ht, wt, term_extra=64)

    def test_generated_attention_rectangular_planes_and_rejection(self):
        p, h, w, d = shape = (2, 2, 3, 4)
        rng = np.random.default_rng(1324)
        q, k, v = [rng.integers(-8, 9, size=(p,h*w,d)).astype(np.float32)/8 for _ in range(3)]
        ht = rng.integers(-12, 13, size=(2*h-1,d)).astype(np.float32)/8
        wt = rng.integers(-5, 6, size=(2*w-1,d)).astype(np.float32)/8

        logits = q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(d))
        for i in range(h*w):
            y, x = divmod(i, w)
            for j in range(h*w):
                ky, kx = divmod(j, w)
                rh = as_float(bf16(q[:,i] @ ht[y+h-1-ky]))
                rw = as_float(bf16(q[:,i] @ wt[x+w-1-kx]))
                logits[:,i,j] += as_float(bf16(rh+rw))
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        expected = bf16((probs / probs.sum(axis=-1, keepdims=True)) @ v).reshape(-1, d)
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build(Path(temp), shape, ht, wt, attention=True)
            for name, data in zip(("query", "key", "value"), (q, k, v)):
                view(name, np.uint16)[:] = bf16(data.reshape(-1, d))
            out = view("output", np.uint16)
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(out, expected)
            key = view("key", np.uint16)
            key[-1,-1] = 0x7fc0
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(out, expected)

    def test_generated_raster_attention_restores_partial_windows(self):
        ih, iw, heads = raster = (3, 5, 2)
        h, w, d = 2, 3, 4
        ny, nx = 2, 2
        p = ny*nx*heads
        rng = np.random.default_rng(8)
        q, k, v = [rng.integers(-7, 8, size=(ih,iw,heads,d)).astype(np.float32)/8 for _ in range(3)]
        ht = rng.integers(-5, 6, size=(2*h-1,d)).astype(np.float32)/8
        wt = rng.integers(-6, 7, size=(2*w-1,d)).astype(np.float32)/8

        def pack(a):
            padded = np.pad(a, ((0,ny*h-ih), (0,nx*w-iw), (0,0), (0,0)))
            return padded.reshape(ny,h,nx,w,heads,d).transpose(0,2,4,1,3,5).reshape(p,h*w,d)

        qp, kp, vp = map(pack, (q, k, v))
        grid = qp.reshape(p,h,w,d)
        y, x = np.arange(h), np.arange(w)
        rh = as_float(bf16(np.einsum("pyxd,ykd->pyxk", grid, ht[y[:,None]-y[None,:]+h-1])))
        rw = as_float(bf16(np.einsum("pyxd,xkd->pyxk", grid, wt[x[:,None]-x[None,:]+w-1])))
        bias = as_float(bf16(rh[..., None] + rw[..., None, :])).reshape(p,h*w,h*w)
        logits = qp @ kp.transpose(0,2,1) / 2 + bias
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        out = bf16((probs / probs.sum(axis=-1,keepdims=True)) @ vp)
        masked = probs * pack(np.ones_like(q))[:, None, :, 0]
        self.assertFalse(np.array_equal(out, bf16((masked / masked.sum(axis=-1,keepdims=True)) @ vp)))
        expected = out.reshape(ny,nx,heads,h,w,d).transpose(0,3,1,4,2,5)
        expected = expected.reshape(ny*h,nx*w,heads,d)[:ih,:iw].reshape(ih*iw,heads*d)
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build(Path(temp), (p,h,w,d), ht, wt, attention=True, raster=raster)
            for name, data in zip(("query", "key", "value"), (q,k,v)):
                view("raster_" + name, np.uint16)[:] = bf16(data.reshape(ih*iw,heads*d))
            view("query", np.uint16).fill(0xffff)
            self.assertEqual(fn(arena,len(arena)), 0)
            np.testing.assert_array_equal(view("query", np.uint16), bf16(qp.reshape(-1,d)))
            np.testing.assert_array_equal(view("raster_output", np.uint16), expected)

    def test_pytorch_sam_window_terms(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch oracle is not installed")
        # 64x64 patch grid, padded to 5x5 windows, with 12 heads per window.
        shape = (300, 14, 14, 64)
        h, w, d = shape[1:]
        rng = torch.Generator().manual_seed(1319)
        q, ht, wt = [torch.randint(-24, 25, size=s, generator=rng).to(torch.bfloat16)/32
                     for s in (shape, (2*h-1, d), (2*w-1, d))]
        tables = pinned_tables()
        if tables is not None:
            ht, wt = torch.from_numpy(tables).view(torch.bfloat16)
        y, x = torch.arange(h), torch.arange(w)
        dy = y[:, None] - y[None, :] + h-1
        dx = x[:, None] - x[None, :] + w-1
        rh = torch.einsum("pyxd,ykd->pyxk", q, ht[dy])
        rw = torch.einsum("pyxd,xkd->pyxk", q, wt[dx])
        expected = torch.cat((rh, rw), dim=-1).reshape(-1, h+w).view(torch.uint16).numpy()
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build(Path(temp), shape, ht.float().numpy(), wt.float().numpy())
            view("query", np.uint16)[:] = q.reshape(-1, d).view(torch.uint16).numpy()
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("terms", np.uint16), expected)

    def test_pytorch_generated_window_attention(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch oracle is not installed")
        p, h, w, d = shape = (2, 14, 14, 64)
        rng = torch.Generator().manual_seed(1324)
        q, k, v = [torch.randint(-31, 32, size=(p,h*w,d), generator=rng).to(torch.bfloat16)/32
                   for _ in range(3)]
        ht, wt = [torch.randint(-20, 21, size=(27,d), generator=rng).to(torch.bfloat16)/16
                  for _ in range(2)]
        tables = pinned_tables()
        if tables is not None:
            ht, wt = torch.from_numpy(tables).view(torch.bfloat16)
        coords = torch.arange(h)
        rel = coords[:,None] - coords[None,:] + h-1
        grid = q.reshape(p,h,w,d)
        rh = torch.einsum("pyxd,ykd->pyxk", grid, ht[rel])
        rw = torch.einsum("pyxd,xkd->pyxk", grid, wt[rel])
        bias = (rh.unsqueeze(-1) + rw.unsqueeze(-2)).reshape(p,h*w,h*w)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            expected = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            unbiased = torch.nn.functional.scaled_dot_product_attention(q,k,v)
        self.assertGreater((expected.float()-unbiased.float()).abs().max().item(), 0.01)
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build(Path(temp), shape, ht.float().numpy(), wt.float().numpy(),
                                       attention=True)
            for name, data in zip(("query", "key", "value"), (q, k, v)):
                view(name, np.uint16)[:] = data.reshape(-1,d).view(torch.uint16).numpy()
            self.assertEqual(fn(arena, len(arena)), 0)
            actual = as_float(view("output", np.uint16)).reshape(p,h*w,d)
            np.testing.assert_allclose(actual, expected.float().numpy(), rtol=0.008, atol=3e-5)


if __name__ == "__main__":
    unittest.main()
