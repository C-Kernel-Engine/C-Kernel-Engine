"""Run fresh text decisions through the generated Karpo backbone and readout."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from version.v8.decision.build_karpo_readout import build_circuit
from version.v8.decision.capture_karpo_readout_reference import ARTIFACT_SHA256, PUBLISHER_REVISION, digest
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


WIDTH, LABELS = 1024, 255
FP = C.POINTER(C.c_float)
IP = C.POINTER(C.c_int32)


def publisher_protocol(publisher):
    command = ["git", "-C", str(publisher)]
    revision = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if revision != PUBLISHER_REVISION or subprocess.check_output([*command, "status", "--porcelain", "-uno"]):
        raise ValueError("publisher checkout does not match the pinned clean source")
    sys.path.insert(0, str(publisher.resolve() / "src"))
    from karpo_decision import protocol
    from karpo_decision.assets import places_images
    from karpo_decision.templates import template

    return protocol, places_images, template


class Frontend:
    def __init__(self, checkpoint, publisher):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        for name in ("decision_config.json", "chat_template.jinja", "tokenizer.json", "readout.safetensors"):
            if digest(checkpoint / name) != ARTIFACT_SHA256[name]:
                raise ValueError(f"checkpoint hash mismatch: {name}")
        self.protocol, self.places_images, template = publisher_protocol(publisher)
        config = json.loads((checkpoint / "decision_config.json").read_text())
        self.codes, self.marker = config["codes"], config["marker"]
        self.template = template(config["template"])
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.marker_id = self.tokenizer.token_to_id(self.marker)
        if self.marker_id is None or len(self.codes) != LABELS:
            raise ValueError("checkpoint marker or code vocabulary is incompatible")
        tokens = [value.content for value in self.tokenizer.get_added_tokens_decoder().values()]
        self.specials = sorted({*tokens, self.marker}, key=lambda token: (-len(token), token))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        def reject_template(message):
            raise ValueError(message)

        env.globals["raise_exception"] = reject_template
        self.chat = env.from_string((checkpoint / "chat_template.jinja").read_text())

    def escape(self, text):
        for token in self.specials:
            text = text.replace(token, token.replace("<", "＜").replace(">", "＞"))
        return text

    def prepare(self, request, *, context, max_questions):
        self.protocol.validate(request, len(self.codes))
        state, images = self.protocol.images_of(request)
        if images or self.places_images(request):
            raise ValueError("this Karpo harness accepts text requests only")
        questions = request["questions"]
        if len(questions) > max_questions:
            raise ValueError(f"request exceeds the {max_questions}-question head capacity")
        messages = self.template.messages(
            self.protocol.describe(state), list(questions.values()), self.codes, self.marker, 0, self.escape,
        )
        text = self.chat.render(messages=messages, add_generation_prompt=True, enable_thinking=False, tools=None)
        ids = np.asarray(self.tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.int32)
        if ids.size > context:
            raise ValueError(f"request has {ids.size} tokens and the bundle capacity is {context}")
        markers = np.flatnonzero(ids == self.marker_id)
        if len(markers) != len(questions):
            raise ValueError("readout marker count differs from the number of questions")
        options = [self.protocol.options(question)[0] for question in questions.values()]
        return ids, markers, options


class Session:
    def __init__(self, checkpoint, publisher, bundle, weights, build_dir, max_questions, *, trained_readout=None):
        from safetensors.numpy import load_file
        from server.serving_bundle import verify_runtime_dependencies

        self.frontend = Frontend(checkpoint, publisher)
        self.max_questions = max_questions
        manifest = json.loads((bundle / "weights_manifest.json").read_text())
        if manifest.get("template", {}).get("name") != "qwen35_bidirectional_triangular":
            raise ValueError("expected a generated Karpo bidirectional text bundle")
        library = bundle / "libmodel.so"
        verify_runtime_dependencies({"runtime_dependencies": [
            "mkl_sgemm", "mkl_strsm", "mkl_vsexp", "sleef_expf16_u10", "sleef_log1pf16_u10",
        ]}, native_library=library)
        graph, config, declarations = build_circuit(max_questions)
        readout = load_file(trained_readout or checkpoint / "readout.safetensors")["weight"]
        if readout.shape != (LABELS, WIDTH) or readout.dtype != np.float32 or not np.isfinite(readout).all():
            raise ValueError("Karpo readout must be a finite FP32 [255, 1024] matrix")
        build_dir.mkdir(parents=True, exist_ok=True)
        self.run_head, self.arena, self.view, _ = compile_checked_weight_graph(
            build_dir, graph, {"readout.weight": readout}, declarations, source_config=config,
        )
        self.model = C.CDLL(str(library))
        signatures = {
            "init_with_manifest": ([C.c_char_p, C.c_char_p], C.c_int),
            "embed_tokens": ([IP, C.c_int], C.c_int),
            "get_context_window": ([], C.c_int),
            "get_active_tokens": ([], C.c_int),
            "get_named_activation_ptr": ([C.c_char_p], C.c_size_t),
            "get_named_activation_nbytes": ([C.c_char_p], C.c_ssize_t),
            "kv_cache_reset": ([], None),
            "free": ([], None),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.model, "ck_model_" + name)
            function.argtypes, function.restype = arguments, result
        status = self.model.ck_model_init_with_manifest(
            os.fsencode(weights / "weights.bump"), os.fsencode(bundle / "weights_manifest.map"),
        )
        if status:
            self.close()
            raise RuntimeError(f"native backbone initialization failed ({status})")
        self.context = self.model.ck_model_get_context_window()

    def close(self):
        if self.model is not None:
            self.model.ck_model_free()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def capture(self, request):
        """Collect generated native rows at the publisher's marker positions."""
        if self.model is None:
            raise RuntimeError("Karpo session is closed")
        ids, markers, options = self.frontend.prepare(
            request, context=self.context, max_questions=self.max_questions,
        )
        self.model.ck_model_kv_cache_reset()
        status = self.model.ck_model_embed_tokens(ids.ctypes.data_as(IP), len(ids))
        if status or self.model.ck_model_get_active_tokens() != len(ids):
            raise RuntimeError(f"native backbone prefill failed ({status})")
        output = b"embedded_input"
        pointer = self.model.ck_model_get_named_activation_ptr(output)
        count = len(ids) * WIDTH
        if not pointer or self.model.ck_model_get_named_activation_nbytes(output) < count * 4:
            raise RuntimeError("native backbone hidden output is too small")
        features = np.ctypeslib.as_array(C.cast(pointer, FP), shape=(count,)).reshape(-1, WIDTH)
        return ids, markers, options, features[markers]

    def decide(self, request):
        ids, markers, options, marker_rows = self.capture(request)
        hidden = self.view("hidden")
        counts = self.view("choice_counts", np.int32)
        hidden.fill(0)
        counts.fill(1)
        hidden[:len(markers)] = marker_rows
        counts[:len(markers)] = [len(group) for group in options]
        status = self.run_head(self.arena, len(self.arena))
        if status:
            raise RuntimeError(f"generated choice readout failed ({status})")
        scores, probabilities = self.view("scores"), self.view("probabilities")
        results = {}
        for index, (name, keys) in enumerate(zip(request["questions"], options, strict=True)):
            end = len(keys)
            results[name] = {
                "options": [{"id": key, "score": float(score), "probability": float(probability)}
                            for key, score, probability in zip(
                                keys, scores[index, :end], probabilities[index, :end], strict=True)],
                "selected": keys[int(probabilities[index, :end].argmax())],
            }
        return {"token_ids": ids.tolist(), "marker_positions": markers.tolist(), "questions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "publisher", "bundle", "weights", "build-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--trained-readout", type=Path)
    parser.add_argument("--max-questions", type=int, default=8)
    parser.add_argument("--request", action="append", required=True, type=Path)
    args = parser.parse_args()
    with Session(args.checkpoint, args.publisher, args.bundle, args.weights,
                 args.build_dir, args.max_questions, trained_readout=args.trained_readout) as session:
        for filename in args.request:
            print(json.dumps(session.decide(json.loads(filename.read_text()))), flush=True)


if __name__ == "__main__":
    main()
