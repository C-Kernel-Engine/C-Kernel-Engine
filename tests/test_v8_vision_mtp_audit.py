"""Keep publisher declarations, tensor checks and executed vision support distinct."""

import ctypes
import json
import struct
import tempfile
import unittest
from pathlib import Path

import pytest

from scripts import audit_vision_mtp as audit
from version.v8.scripts.inspect_model_contract_v8 import inspect_config
from version.v8.scripts.multimodal_contract_v8 import declarations
from version.v8.scripts.vision_bridge_runtime_v8 import (
    copy_vision_rows,
    resolve_vision_bridge_contract,
)


def test_inventory():
    rows = json.loads((audit.REGISTRY / "vision_sources.json").read_text())["releases"]
    pins = json.loads((audit.REGISTRY / "mtp_sources.json").read_text())
    results = list(audit.inspect(rows, pins))
    assert audit.page(results) == audit.PAGE.read_text()
    assert audit.summary(results)["vision_native_mtp"] >= 39
    assert all(r["joint_execution"] == "unverified" for r in results if r["vision"])
    assert all(
        r["pinned_tensors"] for r in results if r["draft"] in {"declared", "assistant"}
    )
    stale = [list(row) for row in rows]
    next(row for row in stale if row[5] == "declared")[-1] += 1
    with pytest.raises(ValueError, match="stale draft depth"):
        list(audit.inspect(stale, pins))
    with pytest.raises(ValueError, match="duplicate"):
        list(audit.inspect(rows + rows[:1], pins))
    with pytest.raises(ValueError, match="missing MTP"):
        list(audit.inspect(rows, []))
    with pytest.raises(ValueError, match="invalid publisher"):
        list(audit.inspect([rows[0][:4] + ["yes", "unknown", None]], []))


def test_inspector_does_not_inherit_decoder_coverage():
    config = {
        "vision_config": {},
        "llm_config": {
            "model_type": "llama",
            "num_hidden_layers": 2,
            "num_mtp_layers": 1,
            "torch_dtype": "bfloat16",
        },
    }
    report = inspect_config(config)
    assert report["status"] == "bringup_required"
    caps = report["capabilities"]
    assert caps["declared_precision"] == "bfloat16"
    assert caps["vision_mtp_execution"] == "unverified"
    assert caps["mtp_steps"] == 1
    assert declarations(dict(config, num_nextn_predict_layers=0))["draft"] == "conflict"
    assert declarations({"mtp_num_hidden_layers": True})["draft"] == "conflict"
    assert declarations({"num_mtp_layers": 0})["draft"] == "disabled"
    assert (
        declarations({"model_type": "gemma4_unified_assistant"})["draft"] == "assistant"
    )
    assert declarations({"thinker_config": {"vision_config": {}}})["vision"]
    assert declarations({"mm_vision_tower": "tower"})["vision"]
    assert inspect_config({"model_type": "kimi_linear"})["arch"] != "kimi_vl"


@pytest.mark.parametrize(
    "dtype,raw",
    [
        ("float32", struct.pack("=4f", 1, -2, 3, 4)),
        ("F16", struct.pack("=4e", 1, -2, 3, 4)),
        ("bfloat16", struct.pack("=4H", 0x3F80, 0xC000, 0x4040, 0x4080)),
    ],
)
def test_typed_rows(dtype, raw):
    layout = {
        "config": {
            "projection_dim": 2,
            "vision_merged_tokens": 2,
            "quantization_config": {"quant_method": "gptq"},
        }
    }
    buf = ctypes.create_string_buffer(raw + b"\xff" * 16)
    ptr = ctypes.addressof(buf)
    contract = resolve_vision_bridge_contract(
        layout,
        {"vision_output": {"dtype": dtype, "size_bytes": len(buf)}},
        prefer_total_output=True,
    )
    assert contract["used_nbytes"] == len(raw)
    assert list(copy_vision_rows(ptr, len(buf), contract)) == [1, -2, 3, 4]
    for addr, length, used in [
        (ptr, len(raw) - 1, len(raw)),
        (ptr + 1, len(buf), len(raw)),
        (ptr, len(buf), 0),
        (ptr, len(buf), len(raw) - 2),
    ]:
        with pytest.raises(RuntimeError, match="span"):
            copy_vision_rows(addr, length, dict(contract, used_nbytes=used))
    ctypes.memset(ptr, 255, len(raw))
    with pytest.raises(RuntimeError, match="nonfinite"):
        copy_vision_rows(ptr, len(buf), contract)


def test_packed_or_truncated_output():
    cfg = {"config": {"vision_merged_tokens": 2, "projection_dim": 4}}
    with pytest.raises(RuntimeError, match="conversion provider"):
        resolve_vision_bridge_contract(cfg, {"vision_output": {"dtype": "q8_0"}})
    with pytest.raises(RuntimeError, match="overruns"):
        resolve_vision_bridge_contract(
            cfg,
            {
                "embedded_input": {"size_bytes": 1024},
                "vision_bridge_output": {"size_bytes": 8, "dtype": "BF16"},
            },
        )


def test_narrow_outputs_never_export_float_pointer(monkeypatch):
    monkeypatch.syspath_prepend(str(audit.ROOT / "version/v8/scripts"))
    from version.v8.scripts.codegen_v8 import _emit_runtime_capability_api

    for dtype in ("fp32", "bf16", "fp16"):
        layout = {
            "config": {
                "artifact_scope": "encoder_only",
                "projection_dim": 2,
                "vision_merged_tokens": 2,
            },
            "memory": {
                "activations": {
                    "buffers": [
                        {"name": "vision_output", "dtype": dtype, "size_bytes": 16}
                    ]
                }
            },
        }
        source = _emit_runtime_capability_api({}, layout, None)
        assert ("CK_MODEL_CAP_ENCODER_OUTPUT" in source) == (dtype == "fp32")
        assert ("ck_model_get_encoder_output(" in source) == (dtype == "fp32")


def test_draft_and_moe_models_do_not_inherit_dense_decoder_support():
    config = {"model_type": "qwen3", "architectures": ["LiLiCorrDraftModel"]}
    report = inspect_config(config)
    assert report["arch"] == "lilicorr_draft"
    assert report["capabilities"]["mtp"] == "lilicorr"
    assert report["decoder_contract_status"] == "bringup_required"
    for kind in ("qwen3_next", "qwen3_5_moe_text"):
        report = inspect_config({"model_type": kind})
        assert report["arch"] == kind
        assert report["decoder_contract_status"] == "bringup_required"
    nested = {"text_config": {"mtp": {"num_hidden_layers": 1}}}
    assert declarations(nested)["steps"] == 1
    assert declarations(dict(nested, num_nextn_predict_layers=2))["draft"] == "conflict"


class PublisherParamsTests(unittest.TestCase):
    def test_unknown_schedule_cannot_promote_or_override_primary_config(self):
        from version.v8.scripts.inspect_model_contract_v8 import _load_config

        spec = json.loads((Path(__file__).resolve().parents[1] / "version/v8/circuits/components/nemochonk_nano.json").read_bytes())
        cfg = dict(hybrid_layer_pattern=spec["pattern"], n_layers=72, dim=3072, n_heads=16,
                   n_kv_heads=1, head_dim=256, vocab_size=262144, hidden_dim=12288,
                   moe=dict(num_experts=512, num_experts_per_tok=10),
                   vision_encoder={}, mtp=dict(n_layers=1, depth=3))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "params.json").write_text(json.dumps(cfg))
            report = inspect_config(_load_config(root))
            (root / "config.json").write_text('{"model_type":"llama"}')
            self.assertEqual(_load_config(root), dict(model_type="llama"))
        self.assertEqual(report["component_candidates"], ["nemochonk_nano"])
        self.assertEqual(report["status"], "bringup_required")
        self.assertEqual(report["capabilities"]["vision"], "unverified")
        self.assertEqual(report["capabilities"]["mtp_steps"], 1)
        self.assertEqual(report["num_layers"], 72)
        self.assertEqual(report["layer_kind_counts"]["E"], 28)
        self.assertEqual(report["hidden_size"], 3072)
        self.assertIsNone(report["template_suggestion"]["block_sketch"])
        self.assertEqual(inspect_config(dict(cfg, dim=128))["component_candidates"], [])
        conflict = inspect_config(dict(cfg, num_nextn_predict_layers=3))
        self.assertIn("conflicting_mtp_configuration", conflict["missing_ops"])
        for extra in (dict(n_layers=71), dict(hidden_size=128), dict(n_layers=True)):
            with self.assertRaises(ValueError):
                inspect_config(dict(cfg, **extra))

    def test_vision_and_mtp_layers_do_not_inflate_decoder_inventory(self):
        from version.v8.scripts.audit_safetensors_index_v8 import audit_index

        keys = ["layers.0.norm.weight", "vision_encoder.layers.1.weight", "vision.layers.2.weight",
                "model.vision_tower.layers.3.weight", "mtp_layers.0.layers.4.weight",
                "mtp.0.layers.5.weight", "mtp_norm_e.weight", "vision_language_adapter.weight"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "consolidated.safetensors.index.json"
            path.write_text(json.dumps({"weight_map": dict.fromkeys(keys, "shard.safetensors")}))
            audit = audit_index(path)
        self.assertEqual(audit["layer_count"], 1)
        self.assertEqual(audit["families"]["mtp"], 3)
        self.assertEqual(audit["families"]["vision_tower"], 3)
        self.assertEqual(audit["families"]["multimodal_projector"], 1)

    def test_appended_nextn_requires_config_and_matching_index_evidence(self):
        cfg = dict(model_type="test", num_hidden_layers=1, num_nextn_predict_layers=1)
        names = ["model.layers.0.norm.weight", "model.layers.1.eh_proj.weight"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for complete in (False, True):
                if complete:
                    names.append("model.layers.1.shared_head.norm.weight")
                (root / "model.safetensors.index.json").write_text(
                    json.dumps(dict(weight_map=dict.fromkeys(names, "shard.safetensors"))))
                result = inspect_config(cfg, model_root=root, include_weights=True)["weights_audit"]
                self.assertEqual(result["layer_count"], 2)
                self.assertEqual(result.get("appended_nextn_layer_ids"), [1] if complete else None)
            mismatch = inspect_config(dict(cfg, num_nextn_predict_layers=2), model_root=root, include_weights=True)
            self.assertNotIn("appended_nextn_layer_ids", mismatch["weights_audit"])
