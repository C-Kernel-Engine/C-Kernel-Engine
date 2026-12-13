"""Train a Karpo readout from fresh labeled text using generated native steps."""

import argparse
import ctypes as C
import json
import math
from pathlib import Path

import numpy as np

from version.v8.decision.build_karpo_readout_training import build_training_ir
from version.v8.decision.run_karpo_text_harness import FP, IP, Session
from version.v8.scripts.lower_circuit_training_v8 import training_registry


ROOT = Path(__file__).resolve().parents[3]


def training_record(session, request, answers):
    if not isinstance(answers, dict) or set(answers) != set(request["questions"]):
        raise ValueError("answers must name each request question exactly once")
    _, _, options, hidden = session.capture(request)
    counts = np.array([len(group) for group in options], dtype=np.int32)
    labels = []
    for name, group in zip(request["questions"], options, strict=True):
        if answers[name] not in group:
            raise ValueError(f"answer for {name} must name an allowed option")
        labels.append(group.index(answers[name]))
    return hidden, counts, np.array(labels, dtype=np.int32)


class ReadoutTrainer:
    """Bind marker rows and labels to the shared generated training runtime."""

    def __init__(self, directory, initial, questions, *, engine=None):
        from version.v8.scripts import run_training_workflow_v8 as workflow

        engine = (engine or ROOT / "build/libckernel_engine.so").resolve()
        if not engine.is_file():
            raise ValueError("native engine is unavailable for training")
        graph = build_training_ir(initial, questions)
        backend = ROOT / "version/v8/scripts"
        backward = workflow._load_module("karpo_shared_backward", ROOT / "version/v8/scripts/lower_ir2_backward_v8.py")
        planner = workflow._load_module("karpo_shared_train_layout", ROOT / "version/v8/scripts/generate_train_layout_v8.py")
        codegen = workflow._load_module("karpo_shared_train_codegen", ROOT / "version/v8/scripts/codegen_train_runtime_v8.py")
        compiler = workflow._load_module("karpo_shared_train_build", backend / "train_runtime_v8.py")
        registry = training_registry()
        ir = backward.synthesize_ir2_backward(
            graph, registry, json.loads((ROOT / "version/v8/training/kernel_bindings.json").read_text()),
            json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text()),
            strict=True, allow_partial=False, checkpoint_policy="none",
        )
        manifest = {"config": ir["config"]}
        source, summary = codegen.generate_c(
            ir, registry, manifest=manifest, layout=planner.build_layout(ir, manifest, 64, strict=True),
        )
        if (summary["skipped_ops"] or summary["parameter_gradient_order"] != ["readout.weight"]
                or summary["init_weight_order"] != ["readout.weight"] or summary["evaluation_loss_ops"] != 1):
            raise RuntimeError("generated training runtime violates the Karpo readout contract")
        directory.mkdir(parents=True)
        generated, library = directory / "train.c", directory / "train.so"
        generated.write_text(source)
        compiler._compile_train_runtime_with_identity(
            generated, library, lib_ck=engine, cflags=(), defines={"CK_NUM_TOKENS": questions},
            extra_sources=compiler._resolve_training_provider_sources(summary, registry, engine),
            relocatable=True, optimization="-O2", compiler="cc", identity_out=directory / "build-identity.json",
        )
        self.native = C.CDLL(str(library.resolve()))
        signatures = {
            "init": ([FP, IP, C.c_int], C.c_int),
            "set_float_inputs_ex": ([FP, C.c_size_t], C.c_int),
            "set_batch_with_i32_ex": ([IP, IP, C.c_int, IP, C.c_size_t], C.c_int),
            "step_with_i32_ex": ([IP, IP, C.c_int, IP, C.c_size_t, FP, C.c_float], C.c_int),
            "eval_step": ([FP], C.c_int),
            "export_weight_snapshot": ([FP, C.c_int], C.c_int),
            "export_parameter_gradient_snapshot": ([FP, C.c_int], C.c_int),
            "get_opt_step": ([], C.c_int),
            "free": ([], None),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.native, "ck_train_" + name)
            function.argtypes, function.restype = args, result
        self.shape = initial.shape
        self.ids = np.zeros(questions, dtype=np.int32)
        sizes = np.array([initial.size], dtype=np.int32)
        if self.native.ck_train_init(np.ascontiguousarray(initial).ctypes.data_as(FP), sizes.ctypes.data_as(IP), 1) != 1:
            self.close()
            raise RuntimeError("generated readout initialization failed")

    def close(self):
        self.native.ck_train_free()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def run(self, record, *, learning_rate=None):
        hidden, counts, labels = record
        questions = len(self.ids)
        if (hidden.shape != (questions, self.shape[1]) or hidden.dtype != np.float32
                or counts.shape != (questions,) or counts.dtype != np.int32
                or labels.shape != (questions,) or labels.dtype != np.int32
                or not np.isfinite(hidden).all()):
            raise ValueError("record does not match compiled FP32 marker geometry")
        if learning_rate is not None and (not math.isfinite(learning_rate) or not 0 < learning_rate <= 1):
            raise ValueError("learning rate must be finite and in (0, 1]")
        metadata = np.concatenate((counts, labels))
        features = np.ascontiguousarray(hidden)
        if self.native.ck_train_set_float_inputs_ex(features.ctypes.data_as(FP), features.size) != features.size:
            raise RuntimeError("generated readout rejected marker rows")
        ids = self.ids.ctypes.data_as(IP)
        args = ids, ids, questions, metadata.ctypes.data_as(IP), metadata.size
        loss = C.c_float()
        if learning_rate is None:
            status = self.native.ck_train_set_batch_with_i32_ex(*args)
            if status > 0:
                status = self.native.ck_train_eval_step(C.byref(loss))
        else:
            status = self.native.ck_train_step_with_i32_ex(*args, C.byref(loss), learning_rate)
        if status <= 0:
            raise ValueError(f"generated Karpo step rejected the record ({status})")
        return loss.value

    def snapshot(self, *, gradient=False):
        result = np.empty(self.shape, dtype=np.float32)
        export = (self.native.ck_train_export_parameter_gradient_snapshot if gradient
                  else self.native.ck_train_export_weight_snapshot)
        if export(result.ctypes.data_as(FP), result.size) != result.size:
            raise RuntimeError("generated readout snapshot failed")
        return result


def main():
    from safetensors.numpy import load_file, save

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "publisher", "bundle", "weights", "build-dir", "record", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be in [1, 1000]")
    if not math.isfinite(args.learning_rate) or not 0 < args.learning_rate <= 1:
        parser.error("--learning-rate must be finite and in (0, 1]")
    if args.output.exists():
        parser.error("--output already exists")
    document = json.loads(args.record.read_text())
    request, answers = document["request"], document["answers"]
    questions = len(request["questions"])
    if not 1 <= questions <= 8:
        parser.error("the training diagnostic accepts one to eight questions")
    args.build_dir.mkdir(parents=True)
    with Session(args.checkpoint, args.publisher, args.bundle, args.weights, args.build_dir / "head", questions) as session:
        record = training_record(session, request, answers)
    initial = load_file(args.checkpoint / "readout.safetensors")["weight"]
    # Reuse the bundle engine already loaded by the backbone. The shared
    # builder links provider sources for any symbols absent from that engine.
    engine = args.bundle / "libckernel_engine.so"
    with ReadoutTrainer(args.build_dir / "training", initial, questions, engine=engine) as trainer:
        before = trainer.run(record)
        for _ in range(args.steps):
            trainer.run(record, learning_rate=args.learning_rate)
        after = trainer.run(record)
        payload = save({"weight": trainer.snapshot()})
        with args.output.open("xb") as output:
            output.write(payload)
    print(json.dumps({"scope": "readout_only", "steps": args.steps, "before": before, "after": after}))


if __name__ == "__main__":
    main()
