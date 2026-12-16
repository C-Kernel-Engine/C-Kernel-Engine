"""Keep publisher declarations, tensor checks and executed vision support distinct."""

import ctypes
import json
import struct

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
