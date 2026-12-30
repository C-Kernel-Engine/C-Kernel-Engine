"""Sequence-level residual interventions for generated text decoders.

At block zero the residual input is a token embedding. Verify that invariant
on unmodified replays before substituting frozen U8 round trips at every step.
"""
import ctypes as ct
import os
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.native_feedback import greedy_replay
from version.v8.scripts.performance_ledger_v8 import canonical, digest

CALIBRATION = ("After the rain the path was wet and the sun broke through the clouds.",
               "An engineer measured the length of the bridge twice before starting work.",
               "Why do leaves change color when summer ends?",
               "We found three blue pencils and a small notebook on the desk.")
PASSAGES = (
    "Every morning the baker walks to the market before the first train arrives.",
    "When water freezes it expands, which is why ice can float in a glass of water.",
    "The library closes at six on weekdays and stays open until noon on Saturday.",
    "After crossing the river we followed the narrow trail into a grove of old trees.",
    "A small computer can store a surprising number of books on a single drive.",
    "She opened the envelope carefully and read the letter aloud to her family.",
    "In a dark room the smallest light can reveal details that were hidden before.",
    "The two musicians tuned their instruments while the audience took their seats.")
TASKS = (("A whale is a mammal.", True), ("A square has five sides.", False),
         ("Paris is in Japan.", False), ("Ice is solid water.", True),
         ("A week has seven days.", True), ("The Moon is a star.", False),
         ("Ten is smaller than four.", False), ("A triangle has three sides.", True),
         ("An hour has sixty minutes.", True), ("All birds can fly.", False),
         ("The Pacific is an ocean.", True), ("A kilogram is lighter than a gram.", False))
SEEDS = ("The scientist opened the door and saw", "To make a cup of tea, first")


def nll(logits, token):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or not 0 <= token < values.size or not np.isfinite(values).all():
        raise ValueError("invalid next-token observation")
    return float(np.logaddexp.reduce(values) - values[token])


def evaluate(lib, config, tmp, calibrate, qdq, steps):
    if not 1 <= steps <= 64:
        raise ValueError("expected 1 to 64 greedy tokens")
    vocab = lib.ck_model_get_vocab_size()
    width = config.get("hidden_size") or config["embed_dim"]
    lib.ck_model_get_token_buffer.restype = ct.POINTER(ct.c_int32)
    lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
    lib.ck_model_decode.argtypes = [ct.c_int32, ct.c_void_p]
    lib.ck_model_encode_text.argtypes = [ct.c_char_p, ct.c_int]
    cache = {}

    def encode(text):
        raw = text.encode()
        count = lib.ck_model_encode_text(raw, len(raw))
        if not 0 < count <= 128:
            raise ValueError("tokenizer or context error")
        return lib.ck_model_get_token_buffer()[:count]

    def step(token, replacement=None):
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            env = dict(CK_DEBUG_EXPORT_HIDDEN=folder, CK_DEBUG_EXPORT_HIDDEN_NAME="layer_input",
                       CK_DEBUG_EXPORT_HIDDEN_LAYER="0")
            if replacement is not None:
                path = Path(folder)/"in.bin"
                replacement.tofile(path)
                env.update(CK_DEBUG_IMPORT_LAYER="0", CK_DEBUG_IMPORT_CHECKPOINT="layer_input",
                           CK_DEBUG_IMPORT_HIDDEN=str(path))
            os.environ.update(env)
            try:
                if lib.ck_model_decode(token, None):
                    raise RuntimeError("decode failed")
                logits = np.ctypeslib.as_array(lib.ck_model_get_logits(), shape=(vocab,)).copy()
                path, = Path(folder).glob("tok_*_layer_000_layer_input.f32")
                x = np.fromfile(path, dtype=np.float32)
                if x.size != width or not np.isfinite(x).all() or not np.isfinite(logits).all():
                    raise ValueError("invalid decoder output")
                expected = cache.setdefault(token, x) if replacement is None else replacement
                if not np.array_equal(x, expected):
                    raise ValueError("context-dependent input or failed checkpoint import")
                return logits
            finally:
                for key in env:
                    os.environ.pop(key, None)

    calibration = [encode(t) for t in CALIBRATION]
    for ids in calibration:
        lib.ck_model_kv_cache_reset()
        for token in ids:
            step(token)
    scale = calibrate([{"x": x} for x in cache.values()])["x"]
    passages = [encode(t) for t in PASSAGES]
    seeds = [encode(t) for t in SEEDS]
    tasks = []
    for statement, answer in TASKS:
        prefix = statement + " True or false? Answer:"
        ids = encode(prefix)
        options = [encode(prefix + word) for word in (" false", " true")]
        if any(o[:len(ids)] != ids or len(o) <= len(ids) for o in options):
            raise ValueError("unstable choice tokenization")
        first = [o[len(ids)] for o in options]
        if first[0] == first[1]:
            raise ValueError("indistinguishable answer tokens")
        tasks.append((ids, first, answer))

    runtime = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build/libck_session_v8.so"))

    def stream(ids, quantized, generate=0):
        lib.ck_model_kv_cache_reset()
        history = []

        def observe(token):
            if quantized and token not in cache:
                # A divergent continuation introduced a token absent from the
                # baseline. Recover its embedding and rebuild the perturbed prefix.
                step(token)
                lib.ck_model_kv_cache_reset()
                for old in history:
                    step(old, qdq(cache[old], *scale))
            logits = step(token, qdq(cache[token], *scale) if quantized else None)
            history.append(token)
            return logits

        for token in ids:
            logits = observe(token)
            if not generate:
                yield logits
        if generate:
            yield from greedy_replay(runtime, logits, generate, observe)

    def run(quantized):
        losses, predictions, answers, generations = [], [], [], []
        for ids in passages:
            for logits, label in zip(stream(ids[:-1], quantized), ids[1:], strict=True):
                losses.append(nll(logits, label))
                predictions.append(int(logits.argmax()))
        for ids, choices, answer in tasks:
            final = list(stream(ids, quantized))[-1]
            answers.append(int(final[choices].argmax()) == answer)
        for ids in seeds:
            generations.append(list(stream(ids, quantized, steps)))
        return dict(perplexity=float(np.exp(np.mean(losses))), losses=losses, predictions=predictions,
                    correct=sum(answers), answers=answers, generations=generations)

    baseline = run(False)
    trial = run(True)
    delta = np.asarray(trial["losses"]) - baseline["losses"]
    return dict(schema="cke.precision.decoder.v1", site="layer_000_layer_input", scale=scale,
                corpus_sha256=digest(canonical([calibration, passages, tasks, seeds])),
                passage_lengths=[len(ids)-1 for ids in passages], tokens=len(delta),
                cumulative_delta_nll=np.cumsum(delta).tolist(), steps=steps,
                first_divergence=[next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None)
                                  for x, y in zip(baseline["generations"], trial["generations"])],
                baseline=baseline, trial=trial)
