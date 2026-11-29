"""Run the generated Phonon backbone on prepared voice and text rows."""

import argparse
from pathlib import Path

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_text_backbone import build_circuit
from version.v8.tts.run_phonon31m_lsd_flow import released_bf16_reader


def load_backbone_weights(checkpoint, schema):
    weights, packed = {}, {}
    with released_bf16_reader(checkpoint) as read:
        for name, (shape, _) in schema.items():
            prefix, _, tail = name.rpartition("self_attn.")
            part = tail.removesuffix(".weight")
            if part in ("q", "k", "v"):
                source = prefix + "self_attn.in_proj.weight"
                if source not in packed:
                    packed[source] = np.split(read(source), 3)
                value = packed[source][("q", "k", "v").index(part)]
            else:
                value = read(name)
            if list(value.shape) != shape:
                raise ValueError(f"unexpected released backbone shape for {name}")
            weights[name] = np.ascontiguousarray(value)
    return weights


def compile_backbone(checkpoint, directory, rows):
    if rows < 1 or rows > 512:
        raise ValueError("backbone replay accepts 1–512 prepared rows")
    graph, config, schema = build_circuit(rows)
    weights = load_backbone_weights(checkpoint, schema)
    return compile_checked_weight_graph(directory, graph, weights, schema, source_config=config)


def position_tables(rows, dim=64):
    phase = np.arange(rows, dtype=np.float32)[:, None] * (
        10000.0 ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
    )
    return np.cos(phase), np.sin(phase)


def prepare_positions(view, rows):
    ends = np.arange(1, rows + 1, dtype=np.int32)
    view("cosine")[:], view("sine")[:] = position_tables(rows)
    view("ranges", np.int32)[:] = np.column_stack((np.zeros(rows, np.int32), ends, ends, ends))


def score_backbone(checkpoint, directory, prepared):
    if prepared.ndim != 2 or prepared.shape[1] != 512 or prepared.dtype != np.float32:
        raise ValueError("expected prepared FP32 [rows, 512] hidden states")
    run, arena, view, _ = compile_backbone(checkpoint, directory, len(prepared))
    prepare_positions(view, len(prepared))
    view("input")[:] = prepared
    status = run(arena, len(arena))
    if status != 0:
        raise ValueError(f"generated Phonon backbone rejected prompt ({status})")
    return view("condition").copy(), view("eos").copy()


def first_frame(checkpoint, directory, prepared, noise):
    from version.v8.tts.build_phonon31m_text_backbone import build_first_frame
    from version.v8.tts.run_phonon31m_codec import load_codec_weights, prepare_codec_inputs
    from version.v8.tts.run_phonon31m_lsd_flow import load_flow_weights

    if (prepared.ndim != 2 or not 1 <= len(prepared) <= 512 or prepared.shape[1] != 512
            or prepared.dtype != np.float32 or noise.shape != (1, 32) or noise.dtype != np.float32):
        raise ValueError("expected a prepared FP32 prompt and one noise row")
    graph, config, backbone_schema, flow_schema, codec_schema = build_first_frame(len(prepared))
    backbone = load_backbone_weights(checkpoint, backbone_schema)
    flow = load_flow_weights(checkpoint, flow_schema)
    codec, mean = load_codec_weights(checkpoint, codec_schema)
    run, arena, view, _ = compile_checked_weight_graph(
        directory, graph, backbone | flow | codec, backbone_schema | flow_schema | codec_schema,
        source_config=config,
    )
    prepare_codec_inputs(view, config, mean)
    prepare_positions(lambda name, dtype=np.float32: view("prompt_" + name, dtype), len(prepared))
    view("prompt_input")[:] = prepared
    view("bos_span", np.int32)[:] = [len(prepared) - 1, len(prepared)]
    view("noise")[:] = noise
    view("start").fill(0)
    view("end").fill(1)
    status = run(arena, len(arena))
    if status != 0:
        raise ValueError(f"generated Phonon first frame rejected prompt ({status})")
    return view("pcm").reshape(-1).copy(), view("bos_condition").copy(), float(view("prompt_eos")[-1, 0])


def main():
    from version.v8.tts.run_phonon31m_codec import write_pcm16

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "build-dir", "prompt-rows", "noise", "wav"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepared = np.load(args.prompt_rows, allow_pickle=False)
    noise = np.load(args.noise, allow_pickle=False)
    args.build_dir.mkdir(parents=True, exist_ok=False)
    pcm, _, eos = first_frame(args.checkpoint, args.build_dir, prepared, noise)
    write_pcm16(args.wav, pcm)
    print(f"{pcm.size} samples at 24000 Hz, first EOS logit {eos:.8g}")


class CachedBackbone:
    """Hold a checked causal prefix and one resident decode arena."""

    def __init__(self, checkpoint, directory, capacity, prepared):
        from version.v8.tts.build_phonon31m_text_backbone import build_decode

        if (prepared.ndim != 2 or prepared.shape[1] != 512 or prepared.dtype != np.float32
                or not 1 <= len(prepared) < capacity <= 512):
            raise ValueError("expected prepared FP32 prefix and a larger cache capacity")
        graph, config, schema = build_decode(capacity)
        weights = load_backbone_weights(checkpoint, schema)
        self.capacity = capacity
        decode = directory / "decode"
        decode.mkdir(parents=True)
        self.run, self.arena, self.view, _ = compile_checked_weight_graph(
            decode, graph, weights, schema, source_config=config,
        )
        prefill = directory / "prefill"
        prefill.mkdir()
        graph, config, schema = build_circuit(len(prepared))
        run, arena, view, _ = compile_checked_weight_graph(
            prefill, graph, weights, schema, source_config=config,
        )
        view("input")[:] = prepared
        prepare_positions(view, len(prepared))
        if run(arena, len(arena)):
            raise RuntimeError("generated Phonon prefill rejected prefix")
        for layer in range(6):
            for source, target in (("rotated_k", "cache_k"), ("v", "cache_v")):
                cache = self.view(f"l{layer}_{target}")
                cache[:, :len(prepared), :] = view(f"l{layer}_{source}").reshape(-1, 8, 64).transpose(1, 0, 2)
        self.position = len(prepared)
        self.cosine, self.sine = position_tables(capacity)

    def step(self, row):
        if row.shape != (1, 512) or row.dtype != np.float32 or self.position >= self.capacity:
            raise ValueError("expected one FP32 row and an available cache slot")
        position = self.position
        self.view("input")[:] = row
        self.view("slot", np.int32)[:] = position
        self.view("cosine")[:] = self.cosine[position]
        self.view("sine")[:] = self.sine[position]
        if self.run(self.arena, len(self.arena)):
            raise RuntimeError("generated Phonon decode rejected row")
        self.position += 1
        return self.view("condition").copy(), float(self.view("eos")[0, 0])


if __name__ == "__main__":
    main()
