"""Generated-C-only synthetic email task. Run from a built checkout."""

import argparse
from pathlib import Path
import sys
import ctypes as C
import json
import subprocess
import itertools
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_v8_selective_training as b
import init_tiny_train_model_v8 as init
import build_ir_train_v8 as build
import run_training_workflow_v8 as wf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--swiglu", action="store_true")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--objective", choices=["answer", "all"], default="answer")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Export 16 steps for the numerical regression",
    )
    args = parser.parse_args()
    n, ff, seed, steps = args.layers, args.swiglu, args.seed, args.steps
    p = args.output.resolve()
    if args.probe and (n != 2 or ff):
        parser.error("The projection probe uses two recurrent layers without SwiGLU")
    if steps < 0:
        parser.error("steps must be nonnegative")
    p.mkdir(parents=True, exist_ok=False)
    T = 32
    doc = b.load("version/v8/templates/qwen35.json")
    ops = doc["block_types"]["decoder"]["body"]["ops_by_kind"]["recurrent"]
    if not ff:
        del ops[ops.index("residual_add") + 1 :]
    init.build_tiny_model(
        p,
        seed=seed,
        init="xavier_uniform",
        template_name="qwen35",
        template_doc=doc,
        n_layers=n,
        vocab_size=64,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        num_kv_heads=1,
        context_len=T,
        rope_theta=10000.0,
        kernel_policy="fp32",
        adamw_beta1=0.9,
        adamw_beta2=0.999,
        adamw_eps=1e-8,
        adamw_weight_decay=0.01,
    )
    m = json.loads((p / "weights_manifest.json").read_text())
    m["config"]["train_tokens"] = T
    ir = build.build_ir1_train(
        m, b.REGISTRY, b.BINDINGS, b.RULES, max_layers=n, strict=True
    )
    assert sum(o["op"] == "recurrent_core" for o in ir["ops"]) == n
    assert sum(o["op"] == "silu_mul" for o in ir["ops"]) == ff * n
    ir2 = b.lower(ir)
    layout = b.planner.build_layout(ir2, m, 64, strict=True)
    s, t = b.codegen.generate_c(ir2, b.REGISTRY, manifest=m, layout=layout)
    assert {int(x.split()[0][6:]) for x in t["skipped_ops"]} == {
        i
        for i, o in enumerate(ir["ops"])
        if o["op"] in ("weight_tying", "bpe_tokenizer")
    }
    s += "\nfloat *mail_logits(void){return act_Sfooter_logits_0_y;}\n"
    (p / "train.c").write_text(s)
    (p / "summary.json").write_text(json.dumps(t, default=str))
    engine = b.ROOT / "build/libckernel_engine.so"
    subprocess.run(
        [
            "cc",
            "-O2",
            *(["-DCK_TRAIN_XRAY=1", "-DCK_RUNTIME_CANARY_CHECKS=1",
               "-DCK_RUNTIME_BOUNDS_ASSERT=1", "-Werror=incompatible-pointer-types"] if args.probe else []),
            f"-DCK_NUM_TOKENS={T}",
            "-shared",
            "-fPIC",
            "-Iinclude",
            str(p / "train.c"),
            "src/kernels/linear_rows_checked.c",
            str(engine),
            "-Wl,-rpath," + str(engine.parent),
            "-lm",
            "-o",
            str(p / "train.so"),
        ],
        check=True,
    )
    lib = C.CDLL(str(p / "train.so"))
    wf._configure(lib)
    fp = C.POINTER(C.c_float)
    ip = C.POINTER(C.c_int32)
    lib.mail_logits.restype = fp
    lib.ck_train_init.argtypes = [fp, ip, C.c_int]
    lib.ck_train_set_batch_ex.argtypes = [ip, ip, C.c_int]
    weights = {
        a["name"]: np.fromfile(
            p / "weights.bump", dtype="f", count=a["size"] // 4, offset=a["offset"]
        )
        for a in m["entries"]
    }
    sizes = np.array(t["init_weight_numel"], "i4")
    packed = np.concatenate([weights[k] for k in t["init_weight_order"]])
    ints = lambda a: a.ctypes.data_as(ip)
    assert lib.ck_train_init(packed.ctypes.data_as(fp), ints(sizes), len(sizes)) == len(
        sizes
    )

    days = "Monday Tuesday Wednesday Thursday Friday".split()
    vocab = []

    def token(word):
        if word not in vocab:
            vocab.append(word)
        return vocab.index(word)

    train, test = [], []
    for i, j, name, project, ask in itertools.product(
        range(5),
        range(5),
        ["Mira", "Jo", "Ari"],
        ["Atlas", "Iris", "Orion"],
        ["original", "latest"],
    ):
        if i == j:
            continue
        words = f"Summarize this email chain . {name} : The {project} review was scheduled for {days[i]} . Lee : Please move the review to {days[j]} . Reply with one day . Question : {ask}".split()
        (test if j == (i + 1) % 5 else train).append(
            [*[token(w) for w in words], token(days[j if ask == "latest" else i])]
        )
    train, test = [np.array(a, dtype="i4") for a in (train, test)]
    assert train.shape == (270, 33) and test.shape == (90, 33)

    def probe(key, shape):
        f = getattr(lib, "mail_" + key)
        f.restype = fp
        return np.ctypeslib.as_array(f(), shape=shape).copy()

    def run(a, update=False, lr=0.003):
        loss = C.c_float()
        targets = a[1:].copy()
        if args.objective == "answer":
            # Ignore prompt labels only. Every input is still visible to the recurrence.
            targets[:-1] = -100
        batch = (ints(a[:-1]), ints(targets), T)
        if update:
            rc = lib.ck_train_step_ex(*batch, C.byref(loss), lr)
        else:
            assert lib.ck_train_set_batch_ex(*batch) >= 0
            rc = lib.ck_train_eval_step(C.byref(loss))
        assert rc > 0 and np.isfinite(loss.value), (rc, loss.value)
        return loss.value

    def evaluate(data):
        losses = []
        scores = []
        for a in data:
            losses.append(run(a))
            scores.append(probe("logits", (32, 64))[-1])
        z = np.array(scores, dtype="d")
        labels = data[:, -1]
        return [
            float(np.mean(losses)),
            float(np.mean(z.argmax(1) == labels)),
            float(
                np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(z)), labels])
            ),
        ]

    assert "torch" not in sys.modules
    rng = np.random.default_rng(seed)
    if args.probe:
        assert t["init_weight_order"] == t["parameter_gradient_order"]
        assert [
            row["id"] for row in layout["tensors"] if row["id"].startswith("optimizer.")
        ] == [
            f"optimizer.{state}.{name}"
            for state in ("m", "v")
            for name in t["init_weight_order"]
        ]
        assert np.array_equal(test[0, :-2], test[1, :-2]) and np.all(
            test[0, -2:] != test[1, -2:]
        )
        run(test[0])
        prefix = probe("logits", (T, 64))[:-1]
        run(test[1])
        np.testing.assert_array_equal(prefix, probe("logits", (T, 64))[:-1])
        state = dict(initial=wf._weight_export(lib), ids=train[1])
        from xray_train_activations_v8 import ActivationTrace, Observer

        trace = ActivationTrace(ir2, layout)
        lib.ck_train_set_observer.argtypes = [Observer]
        lib.ck_train_set_observer.restype = None
        events = []

        @Observer
        def observe(phase, op_id, addr, floats):
            events.append((phase, op_id))
            trace.observe(phase, op_id, addr, floats)

        lib.ck_train_set_observer(observe)
        gradients, updated, moments = [], [], []
        for i in range(16):
            loss = run(train[1] if not i else train[rng.integers(len(train))], True)
            assert lib.ck_train_get_opt_step() == i + 1
            gradients.append(wf._grad_export(lib))
            updated.append(wf._weight_export(lib))
            moments.append(wf._array_export(lib, "optimizer_state"))
            if i == 0:
                lib.ck_train_set_observer(Observer())
                assert not trace.errors, trace.errors
                reads = [item for group in trace.reads.values() for _, item in group]
                assert reads and all(item["intact"] for item in reads), [
                    r for r in reads if not r["intact"]
                ]

                def value(name, width, grad=False):
                    return np.asarray(
                        (trace.gradients if grad else trace.forward)["act." + name]
                    ).reshape(T, width)

                state.update(
                    loss=loss,
                    logits=value("Sfooter.logits.0.y", 64),
                    dlogits=value("Sfooter.logits.0.y", 64, True),
                    hidden=value("L1.recurrent_norm_gate.0.out", 32),
                    dy=value("L1.recurrent_out_proj.0.y", 16, True),
                    x=value("L0.rmsnorm.0.output", 16),
                    db=value("L0.recurrent_beta_proj.0.y", 2, True),
                    reads=len(reads),
                )
        from version.v8.scripts.lowered_consumers_v8 import training_observation
        evidence = training_observation(ir2, events, p / "train.so", t["emitted_training_maps"],
                                        registry=b.REGISTRY, rules=b.RULES)
        (p / "observed.json").write_text(json.dumps(evidence))
        np.savez(
            p / "native.npz", **state, grad=gradients, updated=updated, moments=moments
        )
    else:
        curve = []
        for step in range(steps + 1):
            if step % 1000 == 0 or step == steps:
                assert lib.ck_train_get_opt_step() == step
                row = [step, *evaluate(train), *evaluate(test)]
                curve.append(row)
                print(step, *[round(z, 6) for z in row[1:]], flush=True)
            if step < steps:
                run(train[rng.integers(len(train))], True)
        result = dict(
            layers=n,
            swiglu=ff,
            seed=seed,
            objective=args.objective,
            columns=[
                "step",
                "train_loss",
                "train_day_accuracy",
                "train_day_ce",
                "held_out_loss",
                "held_out_day_accuracy",
                "held_out_day_ce",
            ],
            curve=curve,
        )
        (p / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
