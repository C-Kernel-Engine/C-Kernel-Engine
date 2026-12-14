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
from tests import init_tiny_train_model_v8 as init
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


def check_recurrence(lib, layer):
    """Compare every saved state and all five input gradients with independent autograd."""
    import torch

    def load(name, *shape):
        getter = getattr(lib, f"probe_{layer}_{name}")
        getter.restype = C.POINTER(C.c_float)
        return torch.from_numpy(np.ctypeslib.as_array(getter(), shape=shape).copy())

    x = {name: load(name, 6, 2, 8).requires_grad_() for name in ("q", "k", "v")}
    x.update({name: load(name, 6, 2).requires_grad_() for name in ("g", "beta")})
    state = torch.zeros(2, 8, 8)
    outputs = []
    tape = []
    for step in range(6):
        q, k, v, g, beta = (x[n][step] for n in ("q", "k", "v", "g", "beta"))
        state = state * g.exp()[:, None, None]
        delta = (v - (state * k[:, :, None]).sum(1)) * beta.sigmoid()[:, None]
        state = state + k[:, :, None] * delta[:, None, :]
        tape.append(state)
        outputs.append((state * q[:, :, None]).sum(1) / 8**0.5)
    out = torch.stack(outputs)
    out.backward(load("d_out", 6, 2, 8))
    for name, ref in [("out", out), ("tape", torch.stack(tape))] + [
        ("d_" + n, v.grad) for n, v in x.items()
    ]:
        np.testing.assert_allclose(
            load(name, *ref.shape).numpy(),
            ref.detach().numpy(),
            atol=3e-6,
            rtol=3e-4,
            err_msg=f"layer {layer} DeltaNet {name}",
        )


def probes(layer):
    names = dict(
        q="qk_l2_norm_0_q",
        k="qk_l2_norm_0_k",
        v="split_conv_qkv_0_v",
        g="dt_gate_0_gate",
        beta="beta_proj_0_y",
        out="core_0_out",
        tape="core_0_state_out",
    )
    return "".join(
        f"\nfloat *probe_{layer}_{prefix}{n}(void) {{return {grad}act_L{layer}_recurrent_{var};}}\n"
        for n, var in names.items()
        for prefix, grad in [("", ""), ("d_", "grad_act_")]
        if not prefix or n != "tape"
    )


def execute(path, m, w, s, t, properties, decoder_count=34, recurrent=0, single=False):
    for layer in range(recurrent):
        s += probes(layer)
    if single:
        # Examine the actual compiled slot table for this disjoint FP32 plan.
        s += """
int replay_plan(size_t *stats) {
    size_t end = 0;
    for (int i = 0; i < CK_TENSOR_SLOT_COUNT; ++i) {
        const CKTensorSlot *slot = &g_tensor_slots[i];
        if (!slot->numel || slot->offset_floats < end ||
            slot->offset_floats > CK_TRAIN_TOTAL_FLOATS ||
            slot->numel > CK_TRAIN_TOTAL_FLOATS - slot->offset_floats)
            return i + 1;
        end = slot->offset_floats + slot->numel;
    }
    stats[0] = CK_TRAIN_TOTAL_FLOATS * sizeof(float);
    stats[1] = CK_TENSOR_SLOT_COUNT;
    stats[2] = CK_ACTIVATION_SLOT_COUNT;
    stats[3] = CK_CANARY_RANGE_COUNT;
    return 0;
}
"""
    engine = b.ROOT / "build/libckernel_engine.so"
    (path / "train.c").write_text(s)
    subprocess.run(
        [
            "cc",
            "-O0",
            "-DCK_NUM_TOKENS=6",
            "-DCK_RUNTIME_CANARY_CHECKS=1",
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
    if single:
        md.update(question_spans=[0, 2], option_counts=[3], question_type_ids=[0], labels=[1])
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
        for layer in range(recurrent):
            check_recurrence(lib, layer)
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
        if single:
            stats = (C.c_size_t * 4)()
            assert lib.replay_plan(stats) == 0
            assert all(stats)
            keys = ("arena_bytes", "slots", "activations", "guard_ranges")
            properties.append(("memory_plan", json.dumps(dict(zip(keys, stats)))))
            first = C.c_int()
            assert lib.ck_train_check_canaries(b"after_step", C.byref(first)) == 0, first.value
            assert {n.split(".")[1] for n in decoder if n.startswith("layer.")} == {
                str(i) for i in range(10)
            }
            # Isolate the contribution from the decoder by restoring the initial head.
            isolated = initial.copy()
            tensors = split(isolated, t["init_weight_order"], sizes)
            head_only = updated.copy()
            head_tensors = split(head_only, t["init_weight_order"], sizes)
            for name in decoder:
                head_tensors[name][:] = before[name]
                tensors[name][:] = after[name]
            losses = dict(initial=evaluate(initial), joint=evaluate(updated),
                          decoder_only=evaluate(isolated), head_only=evaluate(head_only))
            properties.append(("decision_loss", json.dumps(losses)))
            assert all(np.isfinite(v) for v in losses.values())
            assert losses["head_only"] < losses["initial"]
            assert losses["joint"] < losses["initial"]
            assert losses["decoder_only"] < losses["initial"]
        for name in sorted(decoder | {"residual_scorer.3.weight"}):
            assert not np.array_equal(before[name], after[name]), name
            direction = np.zeros_like(initial)
            norm = np.linalg.norm(g[name])
            assert norm > 0, name
            split(direction, t["init_weight_order"], sizes)[name][:] = g[name] / norm
            # Bound the first-order loss change on steep recurrent paths.
            eps = 0.001 / max(1.0, float(norm))

            def central(h):
                return (
                    evaluate(initial + h * direction)
                    - evaluate(initial - h * direction)
                ) / (2 * h)

            fd = (
                (4 * central(eps / 2) - central(eps)) / 3 if recurrent else central(eps)
            )
            # Persist only scalar diagnostics in the JUnit case, even on mismatch.
            properties.append(("gradient." + name, json.dumps({
                "analytic": float(norm), "numerical": float(fd),
                "absolute_error": abs(float(norm) - float(fd)),
                "tolerance": 2e-4 + 5e-4 * float(norm),
            })))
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
def test_native_joint_step(tmp_path, family, head, request):
    decoder, m = tiny(family, tmp_path)
    graph, weights, _ = head
    src, summary = compile_clef_training(decoder, graph)
    assert decoder["ops"][-1]["op"] == "logits"
    assert summary["float_input_count"] == 0
    assert not summary["skipped_ops"]
    assert "output.weight" not in summary["init_weight_order"]
    if not (b.ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("native engine unavailable")
    execute(tmp_path, m, weights, src, summary, request.node.user_properties)


@pytest.mark.parametrize("layers,count", [(1, 15), (2, 28), (4, 51)])
def test_recurrent_joint_step(tmp_path, head, layers, count, request):
    decoder, manifest = tiny("qwen35", tmp_path, layers)
    source, summary = compile_clef_training(decoder, head[0])
    assert not summary["skipped_ops"]
    execute(tmp_path, manifest, head[1], source, summary,
            request.node.user_properties, count, min(3, layers))


def test_bad_recurrent_extent(tmp_path, head):
    decoder, _ = tiny("qwen35", tmp_path)
    decoder["config"]["num_seqs"] = 2
    with pytest.raises(ValueError, match="recurrent training state"):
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


def test_gated_attention_joint_gradients(tmp_path, head, request):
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
    lowered = b.lower(hybrid)
    assert not lowered["unresolved"]
    assert lowered["stats"]["grad_weight_tensors"] == 52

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
    execute(tmp_path, manifest, head[1], src, summary,
            request.node.user_properties, decoder_count=12)


def test_backward_port_contracts():
    """Catch swapped or missing operands before invoking a native kernel."""
    import re

    kernels = {m["id"]: m for m in b.REGISTRY["kernels"]}
    for name, rule in b.RULES["rules"].items():
        if not (
            name.startswith("recurrent_")
            or name
            in (
                "geglu_backward",
                "split_q_gate_backward",
                "attn_gate_sigmoid_mul_backward",
            )
        ):
            continue
        op = rule["backward_ops"][0]
        kid = op["kernel_id"]
        decl = kernels[kid]["impl"]["c_declaration"]
        names = re.findall(r"(\w+)\s*[,)]", decl)
        params = b.BINDINGS["bindings"][kid]["params"]
        assert names == [param["name"] for param in params], kid
        assert len(op["input_names"]) == len(op["reads"]), kid
        assert len(set(op["input_names"])) == len(op["reads"]), kid
        if name == "geglu_backward":
            assert dict(zip(op["input_names"], op["reads"])) == {
                "input": "saved:input",
                "d_output": "grad:out",
            }


def test_cannot_drop_a_state_consumer(tmp_path):
    decoder, _ = tiny("qwen35", tmp_path)
    cores = [o for o in decoder["ops"] if o["op"] == "recurrent_core"]
    cores[1]["dataflow"]["inputs"]["state_in"] = cores[0]["dataflow"]["outputs"][
        "state_out"
    ]
    with pytest.raises(ValueError, match="state must be terminal"):
        b.lower(decoder)


@pytest.mark.parametrize("family", ["qwen3", "gemma3"])
def test_ten_layer_decision(tmp_path, family, request):
    pytest.importorskip("torch")
    if not (b.ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("native engine unavailable")
    decoder, manifest = tiny(family, tmp_path, layers=10)
    graph, weights, _ = build_training_ir(
        synthetic_weights(), np.ones((6, 8), "f"), questions=1, options=3,
        heads=2, feedforward=16, differentiate_hidden=True,
    )
    src, summary = compile_clef_training(decoder, graph)
    assert not summary["skipped_ops"]
    execute(tmp_path, manifest, weights, src, summary, request.node.user_properties,
            decoder_count=162, single=True)
