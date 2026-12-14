"""End-to-end gradients from grouped option loss through two tiny decoders."""

import ctypes as C
import json
import subprocess

import numpy as np
import pytest
from tests.test_v8_clef_flash_complete_head import synthetic_weights
from version.v8.decision.build_clef_training_ir import (
    build_training_ir,
    compile_clef_training,
    attach_clef_head,
)
from tests import test_v8_selective_training as b
import build_ir_train_v8 as build
import init_tiny_train_model_v8 as init
import run_training_workflow_v8 as wf


def tiny(name, path, layers=2):
    init.build_tiny_model(
        path,
        seed=42,
        init="xavier_uniform",
        template_name=name,
        template_doc=b.load("version/v8/templates/" + name + ".json"),
        n_layers=layers,
        vocab_size=128,
        embed_dim=8,
        hidden_dim=16,
        num_heads=2,
        num_kv_heads=1,
        context_len=6,
        rope_theta=10000.0,
        kernel_policy="fp32",
        adamw_beta1=0.9,
        adamw_beta2=0.999,
        adamw_eps=1e-8,
        adamw_weight_decay=0.01,
    )
    m = json.loads((path / "weights_manifest.json").read_text())
    m["config"]["train_tokens"] = 6
    ir = build.build_ir1_train(
        m, b.REGISTRY, b.BINDINGS, b.RULES, max_layers=layers, strict=True
    )

    return ir, m


def execute(path, m, w, s, t, decoder_count=34):
    engine = b.ROOT / "build/libckernel_engine.so"
    (path / "train.c").write_text(s)
    subprocess.run(
        [
            "cc",
            "-O0",
            "-DCK_NUM_TOKENS=6",
            "-shared",
            "-fPIC",
            "-I" + str(b.ROOT / "include"),
            str(path / "train.c"),
            str(b.ROOT / "src/kernels/linear_rows_checked.c"),
            str(engine),
            "-Wl,-rpath," + str(engine.parent),
            "-lm",
            "-o",
            str(path / "train.so"),
        ],
        check=True,
    )
    lib = C.CDLL(str(path / "train.so"))
    wf._configure(lib)
    fp = C.POINTER(C.c_float)
    ip = C.POINTER(C.c_int32)
    ptr = lambda a: a.ctypes.data_as(fp)
    ints = lambda a: a.ctypes.data_as(ip)
    lib.ck_train_init.argtypes = [fp, ip, C.c_int]
    bind = [ip, ip, C.c_int, ip, C.c_size_t]
    lib.ck_train_set_batch_with_i32_ex.argtypes = bind
    lib.ck_train_step_with_i32_ex.argtypes = bind + [fp, C.c_float]
    weights = dict(w)
    for entry in m["entries"]:
        weights[entry["name"]] = np.fromfile(
            path / "weights.bump",
            dtype="f",
            count=entry["size"] // 4,
            offset=entry["offset"],
        )
    sizes = np.array(t["init_weight_numel"], "i4")
    packed = np.concatenate([weights[n].ravel() for n in t["init_weight_order"]])
    assert lib.ck_train_init(ptr(packed), ints(sizes), len(sizes)) == len(sizes)
    lib.ck_set_strict_parity(1)
    md = dict(
        input_ids=[1, 2, 3, 4, 5, 6],
        question_spans=[0, 2, 2, 4],
        option_spans=[1, 3, 2, 5, 4, 6],
        global_span=[5, 6],
        option_counts=[2, 1],
        question_type_ids=[0, 2],
        labels=[1, 0],
    )
    metadata = np.array(
        [v for item in t["integer_inputs"] for v in md[item["tensor"][6:]]], dtype="i4"
    )
    ids = np.arange(21, 27, dtype="i4")
    args = (ints(ids), ints(ids), 6, ints(metadata), metadata.size)
    loss = C.c_float()
    try:
        initial = wf._weight_export(lib)
        assert np.array_equal(initial, packed)
        rc = lib.ck_train_step_with_i32_ex(*args, C.byref(loss), 0.001)
        assert np.isfinite(loss.value)
        assert rc > 0
        updated = wf._weight_export(lib)
        grads = wf._grad_export(lib)

        def split(data, order, sizes):
            return dict(zip(order, np.split(data, np.cumsum(sizes)[:-1])))

        g = split(grads, t["parameter_gradient_order"], t["parameter_gradient_numel"])
        assert np.all(np.isfinite(grads))
        frozen = "output_embedding.weight"
        assert set(g) == set(t["init_weight_order"]) - {frozen}
        assert len(g) == 162 + decoder_count
        before = split(initial, t["init_weight_order"], sizes)
        after = split(updated, t["init_weight_order"], sizes)
        np.testing.assert_array_equal(before[frozen], after[frozen])

        def evaluate(params):
            assert (
                lib.ck_train_import_weight_snapshot(ptr(params), params.size)
                == params.size
            )
            assert lib.ck_train_set_batch_with_i32_ex(*args) > 0
            value = C.c_float()
            assert lib.ck_train_eval_step(C.byref(value)) > 0
            return value.value

        decoder = {
            n
            for n in g
            if n.startswith("layer.") or n in {"token_emb", "final_ln_weight"}
        }
        assert len(decoder) == decoder_count
        for name in sorted(decoder | {"residual_scorer.3.weight"}):
            assert not np.array_equal(before[name], after[name]), name
            direction = np.zeros_like(initial)
            norm = np.linalg.norm(g[name])
            assert norm > 0, name
            split(direction, t["init_weight_order"], sizes)[name][:] = g[name] / norm
            eps = 0.001
            fd = (
                evaluate(initial + eps * direction)
                - evaluate(initial - eps * direction)
            ) / (2 * eps)
            np.testing.assert_allclose(fd, norm, atol=2e-4, rtol=5e-4, err_msg=name)
    finally:
        lib.ck_train_free()


@pytest.fixture
def head():
    pytest.importorskip("torch")
    return build_training_ir(
        synthetic_weights(),
        np.ones((6, 8), "f"),
        questions=2,
        options=3,
        heads=2,
        feedforward=16,
        differentiate_hidden=True,
    )


@pytest.mark.parametrize("family", ["qwen3", "gemma3"])
def test_native_joint_step(tmp_path, family, head):
    decoder, m = tiny(family, tmp_path)
    graph, weights, _ = head
    src, summary = compile_clef_training(decoder, graph)
    assert decoder["ops"][-1]["op"] == "logits"
    assert summary["float_input_count"] == 0
    assert not summary["skipped_ops"]
    assert "output.weight" not in summary["init_weight_order"]
    if not (b.ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("native engine unavailable")
    execute(tmp_path, m, weights, src, summary)


def test_partial_hybrid_decoder_rejected(tmp_path, head):
    decoder, _ = tiny("qwen35", tmp_path)
    with pytest.raises(RuntimeError, match="Unresolved backward coverage"):
        compile_clef_training(decoder, head[0])


def test_incompatible_head_rejected(tmp_path, head):
    decoder, _ = tiny("qwen3", tmp_path)
    graph = head[0]
    with pytest.raises(ValueError, match="skipped unsupported"):
        attach_clef_head(
            dict(decoder, warnings=["Unsupported body op ignored for train IR"]), graph
        )
    graph["tensors"]["input.hidden"]["shape"] = [6, 16]
    with pytest.raises(ValueError, match="matching differentiable"):
        attach_clef_head(decoder, graph)


def test_gated_attention_joint_gradients(tmp_path, head):
    hybrid, manifest = tiny("qwen35", tmp_path, layers=4)
    assert not hybrid["warnings"]
    assert hybrid["config"]["q_dim"] != hybrid["config"]["attn_out_dim"]
    for op in hybrid["ops"]:
        if op["layer"] == 3 and op["op"] in {"qk_norm", "rope_qk"}:
            assert op["dataflow"]["outputs"]["q"]["shape"] == [6, 8]
    bad = dict(manifest, config=dict(manifest["config"], attn_gate_dim=1))
    with pytest.raises(ValueError, match="equal query and gate"):
        build.build_ir1_train(
            bad, b.REGISTRY, b.BINDINGS, b.RULES, max_layers=4, strict=True
        )
    projections = {
        op["op"]: op["dataflow"]["inputs"]["input"]["tensor"]
        for op in hybrid["ops"]
        if op["layer"] == 3 and op["op"] in {"q_gate_proj", "k_proj", "v_proj"}
    }
    assert len(projections) == 3 and len(set(projections.values())) == 1
    partial = b.backward.synthesize_ir2_backward(
        hybrid,
        b.REGISTRY,
        b.BINDINGS,
        b.RULES,
        strict=False,
        allow_partial=True,
        checkpoint_policy="none",
    )
    unresolved = partial["unresolved"]
    assert [(item["op"], item["reason"]) for item in unresolved] == [
        ("recurrent_core", "missing_backward_input")
    ] * 3
    assert all("state_out" in message for message in partial["warnings"])
    with pytest.raises(RuntimeError, match="Unresolved backward coverage"):
        compile_clef_training(hybrid, head[0])

    # Exercise the fourth layer alone. Preserve the actual offsets in weights.bump.
    manifest["config"].update(
        num_layers=1,
        layer_kinds=["full_attention"],
        hybrid_block_pattern=["full_attention"],
    )
    manifest["entries"] = [
        dict(entry, name=entry["name"].replace("layer.3.", "layer.0."))
        for entry in manifest["entries"]
        if not entry["name"].startswith("layer.")
        or entry["name"].startswith("layer.3.")
    ]
    decoder = build.build_ir1_train(
        manifest, b.REGISTRY, b.BINDINGS, b.RULES, max_layers=1, strict=True
    )
    src, summary = compile_clef_training(decoder, head[0])
    if not (b.ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("native engine unavailable")
    execute(tmp_path, manifest, head[1], src, summary, decoder_count=12)
