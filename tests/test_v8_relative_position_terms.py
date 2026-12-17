import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def build(folder, shape, ht, wt, *, term_extra=0, attention=False, raster=None, score_lanes=1):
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
        scores = score_lanes*h*w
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
            "params": {"R": rows, "D": d, "A": h+w, "T": scores, "call_constants": {
                "planes": planes, "height": h, "width": w, "channels": d,
                "qkv_elements": rows*d, "term_elements": rows*(h+w), "score_elements": scores,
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


def build_padded_projection(folder, h, w, wh, ww, weight, bias):
    n, d = weight.shape
    rows = ((h+wh-1)//wh) * ((w+ww-1)//ww) * wh * ww
    layout = "spatial_window_layout_bf16_checked"
    project = "linear_rows_bias_bf16_checked"
    shapes = {"hidden": [h*w, d], "padded": [rows, d], "qkv": [rows, n]}
    graph = {
        "version": 3, "name": "window_projection_probe", "family": "bounded_graph",
        "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {k: {"shape": s} for k, s in shapes.items()},
        "activation_bindings": {k: k for k in shapes},
        "native_entry": {
            "function": "ck_window_projection_probe",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {
            "sequence": ["header", "body", "footer"], "header": [], "footer": [],
            "body": {"type": "dense", "ops": [
                {
                    "id": "pad", "op": layout, "kernel": layout, "returns_status": True,
                    "graph_slots": {"inputs": {"input": "external:hidden"},
                                    "outputs": {"output": "padded"}},
                    "params": {"IR": h*w, "IC": d, "OR": rows, "OC": d, "call_constants": {
                        "height": h, "width": w, "window_h": wh, "window_w": ww,
                        "heads": 1, "channels": d, "unpack": 0,
                        "input_elements": h*w*d, "output_elements": rows*d,
                    }},
                },
                {
                    "id": "project", "op": project, "kernel": project, "returns_status": True,
                    "weight_refs": {"weight": "qkv.weight", "bias": "qkv.bias"},
                    "graph_slots": {"inputs": {"input": "padded"}, "outputs": {"output": "qkv"}},
                    "params": {"M": rows, "K": d, "N": n, "call_constants": {
                        "input_elements": rows*d, "weight_elements": n*d, "bias_elements": n,
                        "output_elements": rows*n, "staged_elements": rows*n,
                        "rows": rows, "input_width": d, "output_width": n,
                    }},
                },
            ]},
        }},
    }
    weights = {"qkv.weight": weight, "qkv.bias": bias}
    return compile_checked_weight_graph(
        folder, graph, weights, {k: (list(v.shape), "BF16") for k, v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": d, "intermediate_size": n,
                       "num_heads": 1, "num_kv_heads": 1, "context_length": rows,
                       "max_seq_len": rows, "activation_buffer_dtypes": dict.fromkeys(shapes, "bf16")},
    )


class RelativePositionTermsTest(unittest.TestCase):
    def test_generated_bf16_projection_full_tile_and_tail_preserve_order(self):
        # Five input channels use the scalar path even on AVX2 machines.
        for input_width in (5, 9):
            with self.subTest(input_width=input_width):
                self.check_generated_bf16_projection_order(15, input_width)

    def test_generated_bf16_projection_single_row_pair_and_tail_preserve_order(self):
        self.check_generated_bf16_projection_order(1)

    def test_generated_bf16_projection_widens_large_single_row_without_reordering(self):
        k, n = 513, 1025
        x = np.ones((1,k),np.float32)
        x[0,:3] = [2.0**55,1,-(2.0**55)]
        weights = np.zeros((n,k),np.float32)
        weights[:,:3] = 1
        weights[:,-1] = np.arange(n) % 11
        bias = (np.arange(n) % 7 / 8).astype(np.float32)
        expected = bf16((weights[:,-1] + bias)[None,:])
        with TemporaryDirectory() as temp:
            fn,arena,view,_ = build_padded_projection(Path(temp),1,1,1,1,bf16(weights),bf16(bias))
            view("hidden",np.uint16)[:] = bf16(x)
            self.assertEqual(fn(arena,len(arena)),0)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)
            view("hidden",np.uint16)[0,-1] = 0x7f80
            self.assertNotEqual(fn(arena,len(arena)),0)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)

    def test_generated_bf16_projection_panel_preserves_order_across_all_tails(self):
        # Cross row, input-width, output-width and threaded-dispatch boundaries.
        rows, k, n = 75, 131, 4099
        rng = np.random.default_rng(1375)
        x = rng.integers(-12,13,size=(rows,k)).astype(np.float32)/8
        w = rng.integers(-12,13,size=(n,k)).astype(np.float32)/8
        b = rng.integers(-12,13,size=n).astype(np.float32)/8
        x[:,126:129] = [2.0**55,1,-(2.0**55)]
        w[:,126:129] = 1
        x, w, b = bf16(x), bf16(w), bf16(b)
        xf, wf = as_float(x).astype(np.float64), as_float(w).astype(np.float64)
        expected = np.zeros((rows,n),np.float64)
        for i in range(k):
            expected += xf[:,i,None]*wf[None,:,i]
        expected = bf16((expected+as_float(b)).astype(np.float32))
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            fn, arena, view, _ = build_padded_projection(folder,3,25,3,25,w,b)
            view("hidden",np.uint16)[:] = x
            self.assertEqual(fn(arena,len(arena)),0)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)
            layout = json.loads((folder/"layout.json").read_text())
            entry = next(e for e in layout["memory"]["weights"]["entries"] if e["name"] == "qkv.weight")
            live = np.ndarray(w.shape,np.uint16,buffer=arena,offset=entry["abs_offset"])
            for index in ((-4,-1), (-1,-1)):
                with self.subTest(invalid_weight=index):
                    live[index] = 0xff80
                    self.assertNotEqual(fn(arena,len(arena)),0)
                    np.testing.assert_array_equal(view("qkv",np.uint16),expected)
                    live[index] = w[index]
            self.assertEqual(fn(arena,len(arena)),0)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)

    def check_generated_bf16_projection_order(self, rows, input_width=9):
        x = np.array([[2.0**55, 1, -(2.0**55), 1/256, 3, 1, -2, 4, 1/8],
                      [-(2.0**55), 1, 2.0**55, 1/256, -3, 2, -1, 3, -1/8],
                      [1, 2, 3, 4, 5, 6, 7, 8, 9]],dtype=np.float32)
        # Exercise the eight-row tile and 4/2/1-row cleanup with distinct inputs.
        x = np.concatenate([x + i for i in range(5)])[:rows]
        w = np.array([[1,1,1,i+1,0.5,i/16,-0.25,0.125,i/8] for i in range(11)],dtype=np.float32)
        x, w = x[:, :input_width], w[:, :input_width]
        b = np.arange(len(w),dtype=np.float32)/8
        values = np.empty((len(x),len(w)),dtype=np.float32)
        for i, row in enumerate(as_float(bf16(x))):
            for j, coeff in enumerate(as_float(bf16(w))):
                acc = 0.0
                for a, c in zip(row,coeff):
                    acc += float(a)*float(c)
                values[i,j] = acc+float(b[j])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            fn, arena, view, _ = build_padded_projection(folder,1,len(x),1,len(x),bf16(w),bf16(b))
            view("hidden",np.uint16)[:] = bf16(x)
            self.assertEqual(fn(arena,len(arena)),0)
            expected = bf16(values)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)
            if rows == 1:
                layout = json.loads((folder/"layout.json").read_text())
                entry = next(e for e in layout["memory"]["weights"]["entries"] if e["name"] == "qkv.weight")
                live = np.ndarray(w.shape,np.uint16,buffer=arena,offset=entry["abs_offset"])
                # Reject a nonfinite lane in each paired group and the odd K tail.
                for index in ((0,0),(7,7),(7,8)):
                    previous = live[index]
                    live[index] = 0x7f81
                    self.assertNotEqual(fn(arena,len(arena)),0)
                    np.testing.assert_array_equal(view("qkv",np.uint16),expected)
                    live[index] = previous
                self.assertEqual(fn(arena,len(arena)),0)
                np.testing.assert_array_equal(view("qkv",np.uint16),expected)
            view("hidden",np.uint16)[-1,-1] = 0x7f80
            self.assertNotEqual(fn(arena,len(arena)),0)
            np.testing.assert_array_equal(view("qkv",np.uint16),expected)

            # Trigger overflow in the second row when the tile has multiple rows.
            hidden = view("hidden", np.uint16)
            hidden[:] = bf16(x)
            hidden[min(1, rows - 1), 3] = 0x7f7f
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)
            hidden[:] = bf16(x)
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)

    def test_generated_parallel_projection_and_weight_rejection(self):
        self.check_generated_parallel_projection(3)

    def test_generated_single_row_parallel_projection_and_weight_rejection(self):
        self.check_generated_parallel_projection(1)

    def check_generated_parallel_projection(self, rows):
        from unittest.mock import patch

        inner, outputs = 1024, 513
        rng = np.random.default_rng(167)
        x = bf16(rng.integers(-12, 13, (rows, inner)).astype(np.float32) / 32)
        w = bf16(rng.integers(-10, 11, (outputs, inner)).astype(np.float32) / 32)
        bias = bf16(rng.integers(-5, 6, outputs).astype(np.float32) / 32)
        exact = as_float(x).astype(np.float64) @ as_float(w).astype(np.float64).T + as_float(bias)
        expected = bf16(exact.astype(np.float32))
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"CK_NUM_THREADS": "4"}):
            folder = Path(temp)
            fn, arena, view, _ = build_padded_projection(folder, 1, rows, 1, rows, w, bias)
            view("hidden", np.uint16)[:] = x
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)

            layout = json.loads((folder / "layout.json").read_text())
            entry = next(e for e in layout["memory"]["weights"]["entries"] if e["name"] == "qkv.weight")
            live = np.ndarray(w.shape, np.uint16, buffer=arena, offset=entry["abs_offset"])
            live[-1, -1] = 0x7fc1
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)
            live[-1, -1] = w[-1, -1]
            self.assertEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)

    def test_generated_padding_precedes_single_round_biased_projection(self):
        weight = bf16([[1, 1], [-1, 0]])
        bias = bf16([1/256, 0.5])
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build_padded_projection(Path(temp), 1, 2, 1, 3, weight, bias)
            hidden = view("hidden", np.uint16)
            hidden[:] = bf16([[1, 1/256], [0, 0]])
            self.assertEqual(fn(arena, len(arena)), 0)
            expected = bf16([[1+1/128, -0.5], [1/256, 0.5], [1/256, 0.5]])
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)
            hidden[-1, -1] = 0x7fc0
            self.assertNotEqual(fn(arena, len(arena)), 0)
            np.testing.assert_array_equal(view("qkv", np.uint16), expected)

    def test_pinned_sam_biased_qkv_projection(self):
        asset = os.environ.get("CK_SAM_QKV")
        if not asset:
            self.skipTest("optional pinned SAM QKV is not configured")
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch oracle is not installed")
        raw = Path(asset).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "24e0779dd746cc61b8a0ccb38f7b38480cd6225a5afdce068e98370b88114abb")
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint16)
        bias, weight = bits[:2304], bits[2304:].reshape(2304,768)
        rng = torch.Generator().manual_seed(1319)
        hidden = torch.randn(15,768,generator=rng).bfloat16()
        # One partial 3x6 window: each source row ends with one padded token.
        padded = torch.nn.functional.pad(hidden.reshape(3,5,768), (0,0,0,1)).reshape(18,768)
        expected = torch.nn.functional.linear(padded, torch.from_numpy(weight).view(torch.bfloat16),
                                              torch.from_numpy(bias).view(torch.bfloat16))
        with TemporaryDirectory() as temp:
            fn, arena, view, _ = build_padded_projection(Path(temp), 3, 5, 3, 6, weight, bias)
            view("hidden", np.uint16)[:] = hidden.view(torch.uint16).numpy()
            self.assertEqual(fn(arena, len(arena)), 0)
            actual = view("qkv", np.uint16)
            np.testing.assert_array_equal(actual[5::6], np.broadcast_to(bias, (3,2304)))
            np.testing.assert_allclose(as_float(actual), expected.float().numpy(), rtol=0.008, atol=3e-5)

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
        for channels in (4, 16, 19, 64):
            with self.subTest(channels=channels):
                self.check_rectangular_attention(channels)

    def check_rectangular_attention(self, d):
        p, h, w, d = shape = (2, 2, 3, d)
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

    def test_generated_parallel_attention_matches_serial_and_withholds_failed_rows(self):
        shape = (2, 3, 5, 7)
        p, h, w, d = shape
        rng = np.random.default_rng(1346)
        q, k, v = [bf16(rng.standard_normal((p*h*w,d))) for _ in range(3)]
        ht = rng.standard_normal((2*h-1,d))
        wt = rng.standard_normal((2*w-1,d))
        previous = {name: os.environ.get(name) for name in ("CK_NUM_THREADS", "CK_THREADPOOL_CAPACITY")}
        try:
            for name in previous:
                os.environ[name] = "4"
            with TemporaryDirectory() as temp:
                outputs = []
                for lanes in (1, 7):
                    folder = Path(temp)/str(lanes)
                    folder.mkdir()
                    fn, arena, view, _ = build(folder, shape, ht, wt,
                                                attention=True, score_lanes=lanes)
                    for name, data in zip(("query","key","value"), (q,k,v)):
                        view(name, np.uint16)[:] = data
                    self.assertEqual(fn(arena,len(arena)), 0)
                    out = view("output", np.uint16)
                    outputs.append(out.copy())
                    # Finite operands with an overflowing score fail inside the final range.
                    view("query", np.uint16)[-1] = bf16(2.0**80)
                    view("key", np.uint16)[-1] = bf16(2.0**80)
                    self.assertEqual(fn(arena,len(arena)), -3)
                    np.testing.assert_array_equal(out, outputs[-1])
                np.testing.assert_array_equal(*outputs)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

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
