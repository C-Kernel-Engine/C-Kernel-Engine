"""Compare the generated Phonon text backbone and EOS readout."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_phonon31m_lsd_flow import torch_flow
from tests.test_v8_phonon31m_mimi_transformer import torch_transformer
from tests.test_v8_phonon31m_seanet_waveform import reference as torch_codec
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_text_backbone import build_circuit, build_first_frame
from version.v8.tts.run_phonon31m_codec import load_codec_weights
from version.v8.tts.run_phonon31m_text_backbone import compile_backbone, first_frame, prepare_positions


def compare(torch, run, arena, view, rows, weights, *, heads):
    import torch.nn.functional as F

    width = rows.shape[1]
    dim = width // heads
    phase = torch.arange(len(rows), dtype=torch.float32)[:, None] * (
        10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    mask = torch.ones(len(rows), len(rows), dtype=torch.bool).tril()
    layers = torch_transformer(torch, rows, weights, heads, phase.cos(), phase.sin(), mask,
                               weight_prefix="flow_lm.transformer.layers.", layer_scale=False)
    normalized = F.layer_norm(torch.from_numpy(layers[-1]), (width,),
                              torch.from_numpy(weights["flow_lm.out_norm.weight"]),
                              torch.from_numpy(weights["flow_lm.out_norm.bias"]), 1e-5)
    eos = F.linear(normalized, torch.from_numpy(weights["flow_lm.out_eos.weight"]),
                   torch.from_numpy(weights["flow_lm.out_eos.bias"]))
    assert run(arena, len(arena)) == 0
    measurements = []
    for name, expected in (("condition", normalized.numpy()), ("eos", eos.numpy())):
        actual = view(name)
        measurements.append(float(np.max(np.abs(actual - expected))))
        np.testing.assert_allclose(actual, expected, atol=4e-5, rtol=1e-5)
    initial = view("condition").copy()
    view("input")[-1, 0] += 1
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("condition")[:-1], initial[:-1])
    assert np.any(view("condition")[-1] != initial[-1])
    view("input")[:] = rows.numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("condition"), initial)
    return measurements, normalized[-1:], eos[-1].item()


def test_nonzero_synthetic_backbone(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(310)
    rows, width, heads = 4, 12, 3
    graph, config, schema = build_circuit(rows, width=width, heads=heads, inner=17, layers=2)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(0.2)
               for name, (shape, _) in schema.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    source = rng.standard_normal((rows, width), dtype=np.float32)
    view("input")[:] = source
    phase = np.arange(rows, dtype=np.float32)[:, None] * 10000 ** (
        -np.arange(0, width // heads, 2, dtype=np.float32) / (width // heads)
    )
    view("cosine")[:] = np.cos(phase)
    view("sine")[:] = np.sin(phase)
    for row in range(rows):
        view("ranges", np.int32)[row] = [0, row + 1, row + 1, row + 1]
    compare(torch, run, arena, view, torch.from_numpy(source), weights, heads=heads)


def test_released_prepared_prompt(tmp_path):
    location = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not location:
        pytest.skip("released Phonon checkpoint unavailable")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from tokenizers import Tokenizer

    checkpoint = Path(location)
    with safe_open(checkpoint / "model.safetensors", framework="pt") as asset:
        def tensor(name):
            return asset.get_tensor(name).float()

        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        ids = tokenizer.encode("Hello from CKE.", add_special_tokens=False).ids
        prefix = "flow_lm.condition_provider.conditioners."
        text = tensor(prefix + "transcript_in_segment.embed.weight")[ids]
        with safe_open(checkpoint / "default-voice.safetensors", framework="pt") as voice:
            voice_rows = voice.get_tensor("speaker_wavs")[0].T.contiguous()
        spoken = voice_rows @ tensor(prefix + "speaker_wavs.output_proj.weight").T
        bos = tensor("flow_lm.bos_emb") @ tensor("flow_lm.input_linear.weight").T
        speakers = tensor(prefix + "num_speakers.embed.weight")[1]
        speakers = speakers @ tensor(prefix + "num_speakers.output_proj.weight").T
        duration = tensor(prefix + "duration_delta.output_proj.weight")[:, :64].sum(dim=1)
        bos = bos + (speakers + duration)
        assert ids == [3248, 744, 840, 2567, 1459, 663]
        prepared = torch.cat((spoken, text, bos[None]), dim=0)
        _, config, schema, _, codec_schema = build_first_frame(len(prepared))
        flow_prefix = "flow_lm.flow_net."
        flow = {name.removeprefix(flow_prefix): tensor(name)
                for name in asset.keys() if name.startswith(flow_prefix)}
        weights = {}
        for name in schema:
            prefix, _, role = name.rpartition("self_attn.")
            if role in ("q.weight", "k.weight", "v.weight"):
                value = tensor(prefix + "self_attn.in_proj.weight").chunk(3)[("q", "k", "v").index(role[0])]
            else:
                value = tensor(name)
            weights[name] = value.numpy()
    run, arena, view, _ = compile_backbone(checkpoint, tmp_path, len(prepared))
    prepare_positions(view, len(prepared))
    view("input")[:] = prepared.numpy()
    (output_error, eos_error), expected_condition, expected_eos = compare(
        torch, run, arena, view, prepared, weights, heads=8,
    )
    print(f"{len(prepared)} voice/text/BOS rows: condition error {output_error:.9g}, EOS error {eos_error:.9g}",
          flush=True)
    directory = tmp_path / "first_frame"
    directory.mkdir()
    noise = np.random.default_rng(104).standard_normal((1, 32), dtype=np.float32)
    pcm, condition, eos = first_frame(checkpoint, directory, prepared.numpy(), noise)
    np.testing.assert_allclose(condition, expected_condition.numpy(), atol=4e-5, rtol=1e-5)
    assert abs(eos - expected_eos) <= 4e-5
    wanted_latent = torch_flow(torch, flow, expected_condition, torch.from_numpy(noise), 6)
    codec, mean = load_codec_weights(checkpoint, codec_schema)
    denormalized = wanted_latent * torch.from_numpy(codec["latent_std"]) + torch.from_numpy(mean)
    projected = denormalized @ torch.from_numpy(codec["mimi_output_projection.weight"]).T
    dim = config["head_dim"]
    phase = torch.arange(16, dtype=torch.float32)[:, None] * 10000.0 ** (
        -torch.arange(0, dim, 2, dtype=torch.float32) / dim
    )
    reference = torch_codec(torch, torch.nn.functional.pad(projected.T, (1, 0)).contiguous(), codec,
                            stride=16, heads=8, rates=(6, 5, 4), cos=phase.cos(), sin=phase.sin()).reshape(-1)
    assert pcm.shape == reference.shape == (1920,)
    print(f"first generated prompt frame maximum PCM error {np.abs(pcm - reference).max():.9g}", flush=True)
    np.testing.assert_allclose(pcm, reference, atol=3e-5, rtol=3e-6)
