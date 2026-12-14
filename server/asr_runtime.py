"""Resident ASR adapters for local v8 artifacts. Only the queue owner calls run."""

from __future__ import annotations

from contextlib import ExitStack
import io
import wave
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1] / "version/v8/scripts"


def _parakeet(root, spec, stack):
    import run_parakeet_native_v8 as native
    from run_parakeet_long_audio_v8 import load_tokenizer, timestamp_tokens_to_words

    session = native.ParakeetSession(root, native.Kernels(*_libraries(root, spec)))
    stack.callback(session.close)
    tokenizer = load_tokenizer(root)

    def transcribe(path):
        features, frames, _ = session.frontend(path)
        encoded = session.encode(features, frames)
        ids, durations, _ = session.decode(encoded)
        tokens = native.decode_token_timestamps(
            tokenizer,
            ids,
            durations,
            blank_token_id=int(session.config["blank_token_id"]),
            pad_token_id=int(session.config["pad_token_id"]),
        )
        return "".join(
            str(w["text"]) for w in timestamp_tokens_to_words(tokens)
        ).strip()

    return transcribe


def _libraries(root, spec):
    libs = Path(spec.get("libraries", root))
    return libs / "libckernel_engine.so", libs / "libckernel_audio.so"


def _cohere(root, spec, stack):
    from run_cohere_transcribe_native_v8 import CohereKernels, CohereSession

    model = root / "cohere-transcribe.gguf"
    session = CohereSession(
        model if model.is_file() else root, CohereKernels(*_libraries(root, spec))
    )

    return lambda path: session.transcribe(path, "en", 256)


def _cohere_v2(root, spec, stack):
    if "avx512_bf16" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("Cohere 2 requires AVX-512 BF16")
    from server.serving_bundle import RUNTIME_DEPENDENCIES, verify_runtime_dependencies

    dependency = "sleef_expf16_u10"
    variable, _ = RUNTIME_DEPENDENCIES[dependency]
    os.environ[variable] = spec.get("sleef", os.environ.get(variable, "libsleef.so.3"))
    verify_runtime_dependencies({"runtime_dependencies": [dependency]})
    import run_cohere_asr_v2_generated_long_v8 as runner

    weights = Path(spec.get("weights", root / "weights.bump"))
    config = json.loads((root / "manifest.json").read_text())["config"]
    if config["audio_sample_rate"] != 16000 or not (root / "tokenizer.json").is_file():
        raise ValueError("expected a 16 kHz ASR bundle and tokenizer")
    runner.build_prompt_ids(root, "en", "verbatim")
    resident = stack.enter_context(runner.open_runtime(root, weights))
    options = dict(
        runtime_dir=root,
        weights=weights,
        language="en",
        transcript_mode="verbatim",
        kv_cache=True,
        word_timestamps=False,
        last_logits=False,
        check_cache_isolation=False,
    )

    def transcribe(path):
        report = {"chunks": [], "timing": {}}
        runner.transcribe(
            SimpleNamespace(audio=path, **options), report, resident=resident
        )
        if (
            not report["chunks"]
            or report["covered_samples"] != report["audio_samples"]
            or not all(c["eos_reached"] for c in report["chunks"])
        ):
            raise RuntimeError("incomplete transcription")
        return report["transcript"]

    # Exercise the actual generated kernel path before declaring readiness.
    # The BF16 provider enforces the oneDNN revision and OpenMP runtime.
    probe = io.BytesIO()
    with wave.open(probe, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(32000))
    probe.seek(0)
    transcribe(probe)
    return transcribe


ADAPTERS = {
    "parakeet_tdt": _parakeet,
    "cohere_transcribe": _cohere,
    "cohere_asr_v2": _cohere_v2,
}


def _serve(connection, spec):
    # Separate address spaces prevent symbol collisions and shared generated globals.
    sys.path.insert(0, str(SCRIPTS))
    os.environ.setdefault("CK_NUM_THREADS", str(min(os.cpu_count() or 1, 8)))
    os.environ.setdefault("OMP_NUM_THREADS", os.environ["CK_NUM_THREADS"])
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with connection, ExitStack() as stack:
        transcribe = ADAPTERS[spec["family"]](Path(spec["directory"]), spec, stack)
        connection.send("ready")
        while True:
            try:
                path = connection.recv()
            except EOFError:
                break
            connection.send(transcribe(path))


class ResidentBackend:
    """Kill and replace the entire session on cancellation or native failure."""

    def __init__(self, spec, timeout):
        self.identity = {
            "schema": "cke.asr.loaded.v1",
            "model_family": spec["family"],
            "runtime": "resident",
        }
        self.timeout = timeout
        ctx = multiprocessing.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, spec), daemon=True)
        self.process.start()
        child.close()
        try:
            if self._receive() != "ready":
                raise RuntimeError("invalid ASR worker handshake")
        except BaseException:
            self.close()
            raise

    def _receive(self):
        if not self.connection.poll(self.timeout):
            raise TimeoutError("ASR worker deadline exceeded")
        return self.connection.recv()

    def run(self, wav):
        start = time.monotonic()
        # The parent owns cleanup even when the worker dies inside native code.
        with tempfile.TemporaryDirectory(prefix="cke-asr-") as directory:
            path = Path(directory) / "recording.wav"
            path.write_bytes(wav)
            self.connection.send(path)
            text = self._receive()
        if not isinstance(text, str):
            raise RuntimeError("invalid ASR result")
        return dict(
            text=text,
            complete=True,
            stop="eos",
            inference_seconds=time.monotonic() - start,
        )

    def alive(self):
        return self.process.is_alive()

    def abort(self):
        if self.process.is_alive():
            self.process.kill()

    def close(self):
        self.connection.close()
        self.process.join(1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
