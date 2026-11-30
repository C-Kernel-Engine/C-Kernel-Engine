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


def build(folder, shape, ht, wt, *, term_extra=0):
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
    weights = {"rel.h": bf16(ht), "rel.w": bf16(wt)}
    return compile_checked_weight_graph(
        folder, graph, weights, {k: (list(v.shape), "BF16") for k, v in weights.items()},
        source_config={"num_layers": 1, "embed_dim": d, "head_dim": d, "intermediate_size": d,
                       "num_heads": 1, "num_kv_heads": 1, "context_length": rows,
                       "max_seq_len": rows, "activation_buffer_dtypes": {"query": "bf16", "terms": "bf16"}},
    )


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
        tables = os.environ.get("CK_SAM_RELATIVE_TABLES")
        if tables:
            raw = Path(tables).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),
                             "322de358c81cd529cb1d856596f96a083f6d9a85ab3d7dc8b19de2e5bec6bf95")
            stored = torch.from_numpy(np.frombuffer(raw, dtype="<u2").astype(np.uint16))
            ht, wt = stored.view(torch.bfloat16).reshape(2, 2*h-1, d)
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


if __name__ == "__main__":
    unittest.main()
