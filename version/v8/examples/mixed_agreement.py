"""Train the checked mixed prefix on the CPU. Only the audited geometry is supported."""

import argparse
import ctypes as ct
import json
import subprocess
from pathlib import Path
import numpy as np
from version.v8.scripts.mixed_prefix_v8 import declare, initialize, compile_prefix

ROOT = Path(__file__).resolve().parents[3]
VOCAB = "the near now run runs dog dogs cat cats fox foxes horse horses rabbit rabbits bird birds small big old young happy quiet".split()
BLOCKS = ["gqa", "delta", "window", "full"]
ORDER = [0, 1, 2, 3, 3]


def dataset():
    # Hold out BOTH number variants of an ordered pair of noun stems.
    for subject in range(6):
        for distractor in range(6):
            if subject == distractor:
                continue
            for plural in (0, 1):
                for other in (0, 1):
                    for adjective in VOCAB[17:]:
                        text = f"the {VOCAB[5 + 2 * subject + plural]} near the {adjective} {VOCAB[5 + 2 * distractor + other]} now"
                        yield dict(
                            text=text,
                            target=3 if plural else 4,
                            conflict=plural != other,
                            held_out=(distractor - subject) % 6 == 1,
                        )


def emit_backward(g, folder):
    """Reverse the declared operations. Gradients mirror the forward arena offsets."""
    if g != declare(BLOCKS, ORDER):
        raise ValueError("this adjoint recipe requires the audited mixed graph")
    mem = json.loads((folder / "layout.json").read_text())["memory"]
    offsets = {
        i["name"]: i["abs_offset"]
        for entries in [mem["activations"]["buffers"], mem["weights"]["entries"]]
        for i in entries
    }

    def ptr(b, key):
        offset = offsets[key.removeprefix("external:")]
        if offset % 4:
            raise ValueError("unaligned float")
        return f"({b}+{offset // 4})"

    ops = g["block_types"]["block"]["body"]["ops"]
    code = [
        '#include "mixed_prefix_grad.h"',
        "float backward(float *a,float *d,int32_t label){",
        "float loss;",
        f"memset(d,0,{mem['arena']['total_size']});",
        f"softmax_cross_entropy_loss({ptr('a', 'logits')}+(T-1)*V,&label,1,V,{ptr('d', 'logits')}+(T-1)*V,&loss);",
    ]
    for op in reversed(ops):
        k = op["kernel"]
        p = op["params"]
        ins = op["graph_slots"]["inputs"]
        outs = op["graph_slots"]["outputs"]
        weights = op.get("weight_refs", {})

        def x(key):
            return ptr("a", ins[key])

        def dx(key):
            return ptr("d", ins[key])

        def dy(key="output"):
            return ptr("d", outs[key])

        def w(key):
            return ptr("a", weights[key])

        def dw(key):
            return ptr("d", weights[key])

        if k == "rmsnorm_rows_checked_f32":
            fn, args = "norm_grad", [dy(), x("input"), w("gamma"), dx("input"), dw("gamma")]
        elif k in ("linear_rows_checked_f32", "linear_rows_checked_no_bias_f32"):
            fn, args = (
                "project_grad",
                [
                    dy(),
                    x("input"),
                    w("weight"),
                    dx("input"),
                    dw("weight"),
                    dw("bias") if "bias" in weights else "NULL",
                    p["K"],
                    p["N"],
                ],
            )
        elif k == "audio_scaled_sum_strided_f32_checked":
            fn, args = "add_grad", [dy(), dx("left"), dx("right")]
        elif k == "silu_mul_rows_checked_f32":
            fn, args = "swiglu_grad", [dy(), x("gate"), x("up"), dx("gate"), dx("up")]
        elif k in ("layout_token_to_head_checked_f32", "layout_head_to_token_checked_f32"):
            fn, args = "reorder_grad", [dy(), dx("input"), p["H"], int(k.startswith("layout_head"))]
        elif k == "rope_qk_split_bounded_f32":
            code.append(f"rotate_grad({dx('q')},{p['H']});")
            fn, args = "rotate_grad", [dx("k"), p["KV"]]
        elif k == "attention_sliding_head_major_bounded_f32":
            fn, args = (
                "attention_grad",
                [dy("out"), x("q"), x("k"), x("v"), dx("q"), dx("k"), dx("v"), p["KV"], p["W"]],
            )
        elif k == "deltanet_rows_checked_f32":
            names = ("q", "k", "v", "g", "beta")
            fn, args = "delta_grad", [dy(), *(x(s) for s in names), *(dx(s) for s in names)]
        else:
            raise ValueError(k)
        code.append(f"{fn}({', '.join(map(str, args))}); // {op['id']}")
    code += ["return loss;}", "void update(float *a,float *d,float *m,float *v,int step){"]
    for entry in mem["weights"]["entries"]:
        name = entry["name"]
        pointers = ",".join(ptr(b, name) for b in "damv")
        code.append(
            f"adamw_update_f32({pointers},{entry['size'] // 4},0.001f,0.9f,0.999f,1e-8f,0.01f,step);"
        )
    code += ["}"]
    (folder / "backward.c").write_text("\n".join(code) + "\n")
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=gnu11",
            "-fPIC",
            "-shared",
            "-Werror",
            "-I",
            str(ROOT / "include"),
            "-I",
            str(Path(__file__).parent),
            str(folder / "backward.c"),
            "-L",
            str(ROOT / "build"),
            "-Wl,-rpath," + str(ROOT / "build"),
            "-Wl,-z,defs",
            "-lckernel_engine",
            "-lm",
            "-o",
            str(folder / "grad.so"),
        ],
        check=True,
    )
    lib = ct.CDLL(str(folder / "grad.so"))
    lib.backward.argtypes = [ct.c_void_p] * 2 + [ct.c_int32]
    lib.backward.restype = ct.c_float
    lib.update.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
    lib.update.restype = None
    return lib


def front(text):
    words = text.split()
    return " ".join(words[2:6] + words[:2] + words[6:])


class Model:
    def __init__(self, folder, checkpoint=None, *, graph=None):
        self.graph = declare(BLOCKS, ORDER) if graph is None else graph
        if self.graph != declare(BLOCKS, ORDER):
            raise ValueError("Unsupported tutorial graph")
        self.emb = np.random.default_rng(2026).normal(size=(23, 16)).astype("f4")
        params = initialize(self.graph)
        if checkpoint:
            with np.load(checkpoint, allow_pickle=False) as f:
                if (
                    set(f.files) != set(params) | {"embedding", "vocabulary"}
                    or f["vocabulary"].tolist() != VOCAB
                ):
                    raise ValueError("checkpoint schema mismatch")
                self.emb = f["embedding"]
                if (
                    self.emb.dtype != np.float32
                    or self.emb.shape != (23, 16)
                    or not np.isfinite(self.emb).all()
                ):
                    raise ValueError("invalid embeddings")
                params = {k: f[k] for k in params}
        self.folder = folder.resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fn, self.a, self.view, self.library = compile_prefix(self.folder, self.graph, params)
        mem = json.loads((self.folder / "layout.json").read_text())["memory"]
        self.weights = {
            e["name"]: np.ndarray(
                params[e["name"]].shape, "f4", buffer=self.a, offset=e["abs_offset"]
            )
            for e in mem["weights"]["entries"]
        }
        self.entries = mem["weights"]["entries"]

    def forward(self, text):
        words = text.split()
        if len(words) != 7:
            raise ValueError("expected seven words")
        self.view("embeddings")[:] = self.emb[[VOCAB.index(x) for x in words]]
        status = self.fn(self.a, len(self.a))
        if status:
            raise RuntimeError(status)
        return self.view("logits")[-1].copy()

    def evaluate(self, rows):
        return [dict(r, prediction=int(self.forward(r["text"]).argmax())) for r in rows]

    def train(self, epochs, *, varied=False):
        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be positive")
        lib = emit_backward(self.graph, self.folder)
        d, m, v = [np.zeros(len(self.a) // 4, "f4") for _ in range(3)]
        rows = list(dataset())
        train = [r for r in rows if not r["held_out"]]
        test = [r for r in rows if r["held_out"]]
        front_test = [dict(r, text=front(r["text"])) for r in test]
        rng = np.random.default_rng(10)
        history = []
        step = 0
        original = {k: w.copy() for k, w in self.weights.items()}
        for epoch in range(epochs + 1):
            losses = []
            if epoch:
                for index in rng.permutation(len(train)):
                    row = train[index]
                    text = row["text"]
                    if varied and (index + epoch) % 2 == 0:
                        text = front(text)
                    scores = self.forward(text)
                    loss = lib.backward(self.a, d.ctypes.data, row["target"])
                    if not np.isfinite(loss) or not np.isfinite(d).all():
                        raise ArithmeticError("nonfinite gradient")
                    losses.append(loss)
                    if step == 0:
                        grads = {
                            e["name"]: np.ndarray(
                                original[e["name"]].shape, "f4", buffer=d, offset=e["abs_offset"]
                            )
                            for e in self.entries
                        }
                        np.savez(
                            self.folder / "first.npz",
                            **original,
                            embedding=self.view("embeddings"),
                            label=row["target"],
                            scores=scores,
                            loss=loss,
                        )
                        np.savez(self.folder / "gradient.npz", **grads)
                    step += 1
                    lib.update(self.a, d.ctypes.data, m.ctypes.data, v.ctypes.data, step)
            result = self.evaluate(test)
            second = self.evaluate(front_test)
            metrics = dict(
                front=sum(r["target"] == r["prediction"] for r in second),
                epoch=epoch,
                step=step,
                online_loss=float(np.mean(losses)) if losses else None,
                train=sum(r["target"] == r["prediction"] for r in self.evaluate(train)),
                test=sum(r["target"] == r["prediction"] for r in result),
                conflict=sum(r["conflict"] and r["target"] == r["prediction"] for r in result),
            )
            print(metrics, flush=True)
            history.append(metrics)
            (self.folder / f"front-{epoch}.json").write_text(json.dumps(second, indent=2))
            (self.folder / f"test-{epoch}.json").write_text(json.dumps(result, indent=2))
        np.savez(self.folder / "trained.npz", **self.weights, embedding=self.emb, vocabulary=VOCAB)
        np.save(self.folder / "expected.npy", np.stack([self.forward(r["text"]) for r in test]))
        (self.folder / "metrics.json").write_text(
            json.dumps(
                dict(
                    history=history,
                    changes={
                        k: float(np.linalg.norm(w - original[k])) for k, w in self.weights.items()
                    },
                ),
                indent=2,
            )
        )
        return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--serve", type=int)
    ap.add_argument("--varied", action="store_true")
    args = ap.parse_args()
    if args.serve is not None:
        if args.varied:
            ap.error("Choose the exported folder instead of --varied when serving")
        from server.mixed_agreement import serve

        serve(args.folder, args.serve)
    else:
        subprocess.run(["make", "-j4", "build/libckernel_engine.so"], cwd=ROOT, check=True)
        Model(args.folder).train(5, varied=args.varied)
