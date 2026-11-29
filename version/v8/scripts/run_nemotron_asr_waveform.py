"""Run a bounded mono WAV through generated Nemotron ASR on CPU."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np

from version.v8.scripts.build_nemotron_asr_conformer_block import build_stack
from version.v8.scripts.build_nemotron_asr_streaming_stem import build_subsampling
from version.v8.scripts.build_nemotron_asr_waveform_frontend import RATE, extract_features
from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.run_nemotron_rnnt_acoustic import Decoder


WIDTH, LAYERS, TAPS, LEFT_CONTEXT = 1024, 24, 9, 70
LOOKAHEADS = (0, 1, 6, 13)


def build_acoustic(frames, past, *, first):
    stem, _, stem_weights = build_subsampling(frames, first=first)
    rows = stem["activation_buffers"]["output"]["shape"][0]
    graph, config, weights = build_stack(rows, past)
    graph["name"] = "nemotron_asr_acoustic"
    graph["native_entry"]["function"] = "ck_nemotron_asr_acoustic"
    buffers = stem["activation_buffers"]
    buffers["subsampled"] = buffers.pop("output")
    graph["activation_buffers"].pop("input")
    graph["activation_buffers"].update(buffers)
    position_rows = 2 * (past + rows) - 1
    graph["activation_buffers"]["positions"] = {"shape": [position_rows]}
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    stem_ops = stem["block_types"]["block"]["body"]["ops"]
    stem_ops[-1]["graph_slots"]["outputs"]["output"] = "subsampled"
    stack_ops = graph["block_types"]["block"]["body"]["ops"]
    for node in stack_ops:
        for port, value in node["graph_slots"]["inputs"].items():
            if value == "external:input":
                node["graph_slots"]["inputs"][port] = "subsampled"
            elif value == "external:relative_input":
                node["graph_slots"]["inputs"][port] = "relative_input"
    position = {
        "id": "relative_table", "op": "sinusoidal_features_checked",
        "kernel": "sinusoidal_interleaved_features_f32_checked", "returns_status": True,
        "graph_slots": {"inputs": {"positions": "external:positions"},
                        "outputs": {"output": "relative_input"}},
        "weight_refs": {"frequencies": "constant.relative_frequencies"},
        "params": {"R": position_rows, "C": WIDTH // 2, "scale": 1.0, "call_constants": {
            "sinusoid_position_elements": position_rows, "sinusoid_frequency_elements": WIDTH // 2,
            "sinusoid_output_elements": position_rows * WIDTH, "sinusoid_rows": position_rows,
            "sinusoid_columns": WIDTH // 2,
        }},
    }
    graph["block_types"]["block"]["body"]["ops"] = stem_ops + [position] + stack_ops
    weights["constant.relative_frequencies"] = ([WIDTH // 2], "F32")
    return graph, config, stem_weights | weights


def read_pcm16(audio):
    with wave.open(str(audio), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, RATE):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        if not RATE // 100 <= stream.getnframes() <= 30 * RATE:
            raise ValueError("expected 10 ms to 30 s of audio")
        payload = stream.readframes(stream.getnframes())
        if len(payload) != 2 * stream.getnframes():
            raise ValueError("truncated PCM16 WAV")
        return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768


def attention_ranges(emitted, past, rows, lookahead):
    chunk = lookahead + 1
    first = emitted - past
    if first < 0 or min(emitted, past) < 0 or rows < 1:
        raise ValueError("invalid streaming cache geometry")
    # A query sees whole chunks, up to the model's configured left context.
    oldest = ((emitted + np.arange(rows)) // chunk - LEFT_CONTEXT // chunk) * chunk
    newest = ((emitted + np.arange(rows)) // chunk + 1) * chunk
    begin = np.clip(oldest - first, 0, past + rows)
    end = np.clip(newest - first, 0, past + rows)
    return np.column_stack((begin, end, end, end)).astype(np.int32)


class Acoustic:
    def __init__(self, checkpoint, folder):
        from safetensors import safe_open

        artifact = checkpoint / "model.safetensors"
        if digest(artifact) != MODEL_SHA256:
            raise ValueError("expected the pinned Nemotron streaming checkpoint")
        self.folder, self.serial = folder, 0
        _, _, schema = build_acoustic(9, 0, first=True)
        self.weights, self.bias, predictor, joint = {}, {}, {}, {}
        with safe_open(artifact, framework="numpy") as store:
            for name, (shape, _) in schema.items():
                if name == "constant.macaron_half":
                    value = np.full(shape, 0.5, dtype=np.float32)
                elif name == "constant.relative_frequencies":
                    value = np.float32(1) / np.power(
                        np.float32(10000), np.arange(0, WIDTH, 2, dtype=np.float32) / np.float32(WIDTH),
                    )
                elif name.endswith(".conv.depthwise_conv.bias"):
                    value = np.zeros(shape, dtype=np.float32)
                elif name.startswith("l") and name.split(".", 1)[0][1:].isdigit():
                    layer, key = name.split(".", 1)
                    value = store.get_tensor(f"encoder.layers.{layer[1:]}.{key}").reshape(shape)
                else:
                    value = store.get_tensor(f"encoder.subsampling.{name}").reshape(shape)
                self.weights[name] = value
            for layer in range(LAYERS):
                for name, param in (("content_bias", "bias_u"), ("position_bias", "bias_v")):
                    self.bias[f"l{layer}.{name}"] = store.get_tensor(
                        f"encoder.layers.{layer}.self_attn.{param}").reshape(-1)
            for name in store.keys():
                if name.startswith("decoder."):
                    predictor[name.removeprefix("decoder.")] = store.get_tensor(name)
                elif name.startswith(("encoder_projector.", "joint.")):
                    joint[name] = store.get_tensor(name)
        self.decoder = Decoder(folder, predictor, joint)

    def encode(self, features, lookahead):
        if type(lookahead) is not int or lookahead not in LOOKAHEADS:
            raise ValueError("unsupported Nemotron lookahead")
        if features.ndim != 2 or features.shape[1] != 128 or not len(features) or features.dtype != np.float32:
            raise ValueError("expected nonempty FP32 mel features with 128 channels")
        emitted, previous_geometry, entry = 0, None, None
        conv = [np.zeros((WIDTH, TAPS - 1), dtype=np.float32) for _ in range(LAYERS)]
        keys, values, stem_state, outputs = None, None, None, []
        offset, count = 0, 8 * (lookahead + 1) - 7
        while offset < len(features):
            first = offset == 0
            history = min(LEFT_CONTEXT, emitted)
            geometry = count, history, first
            if geometry != previous_geometry:
                graph, config, schema = build_acoustic(count, history, first=first)
                destination = self.folder / f"chunk_{self.serial}"
                self.serial += 1
                destination.mkdir()
                entry = compile_checked_weight_graph(destination, graph, self.weights, schema, source_config=config)
                previous_geometry = geometry
            run, arena, view, _ = entry
            chunk = features[offset:offset + count]
            view("mel").fill(0)
            view("mel")[0, :len(chunk)] = chunk
            for stage in range(3):
                view(f"history{stage}")[:] = 0 if first else stem_state[stage]
            rows = lookahead + 1
            memory = history + rows
            view("positions")[:] = np.arange(memory - 1, -memory, -1, dtype=np.float32)
            view("ranges", np.int32)[:] = attention_ranges(emitted, history, rows, lookahead)
            for layer in range(LAYERS):
                prefix = f"l{layer}."
                view(prefix + "conv_history")[:] = conv[layer]
                for name in ("content_bias", "position_bias"):
                    view(prefix + name)[:] = self.bias[prefix + name]
                if not first:
                    view(prefix + "key_history")[:] = keys[layer]
                    view(prefix + "value_history")[:] = values[layer]
            status = run(arena, len(arena))
            if status:
                raise RuntimeError(f"generated acoustic chunk rejected ({status})")
            outputs.append(view("output").copy())
            stem_state = [view(site)[:, -1:].copy() for site in ("mel", "stage0", "stage1")]
            keys, values = [], []
            for layer in range(LAYERS):
                prefix = f"l{layer}."
                keys.append(view(prefix + ("k" if first else "key"))[-LEFT_CONTEXT:].copy())
                values.append(view(prefix + ("v" if first else "value"))[-LEFT_CONTEXT:].copy())
                conv[layer] = np.concatenate((conv[layer], view(prefix + "glu")), axis=1)[:, 1 - TAPS:].copy()
            emitted += rows
            offset += count
            count = 8 * (lookahead + 1)
        return np.concatenate(outputs)

    def transcribe(self, audio, lookahead):
        pcm = read_pcm16(audio)
        frontend = self.folder / f"frontend_{self.serial}"
        self.serial += 1
        frontend.mkdir()
        encoded = self.encode(extract_features(frontend, pcm), lookahead)
        return encoded, self.decoder.decode(encoded)


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "build-dir", "audio"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--lookahead", default=6, type=int, choices=LOOKAHEADS)
    args = parser.parse_args()
    args.build_dir.mkdir(parents=True, exist_ok=False)
    session = Acoustic(args.checkpoint, args.build_dir)
    encoded, events = session.transcribe(args.audio, args.lookahead)
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokens = events[events != session.decoder.blank].tolist()
    print(json.dumps({"frames": len(encoded), "events": events.tolist(), "tokens": tokens,
                      "text": tokenizer.decode(tokens)}))


if __name__ == "__main__":
    main()
