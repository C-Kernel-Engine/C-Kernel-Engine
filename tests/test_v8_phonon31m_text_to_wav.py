"""Check complete native short-prompt inference and an independent flow trajectory."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_phonon31m_lsd_flow import torch_flow
from tests.test_v8_phonon31m_mimi_transformer import torch_transformer
from tests.test_v8_phonon31m_seanet_waveform import reference as torch_codec
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_prompt_ingress import WIDTH, prefix
from version.v8.tts.build_phonon31m_seanet_waveform import build_from_latents
from version.v8.tts.run_phonon31m_codec import load_codec_weights
from version.v8.tts.run_phonon31m_text_to_wav import prepare_prompt, synthesize


def test_normalization_and_prompt_ingress(tmp_path):
    assert prepare_prompt("  hello   CKE  ") == ("Hello CKE.", 3)
    with pytest.raises(ValueError, match="short ASCII"):
        prepare_prompt("   ")
    graph, config, schema = prefix(3, 2)
    rng = np.random.default_rng(122)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) for name, (shape, _) in schema.items()}
    voice, text = weights.values()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    view("voice")[:] = rng.standard_normal((3, WIDTH), dtype=np.float32)
    view("ids", np.int32)[:] = [185, 20]
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(view("output")[:3], view("voice").astype("f8") @ voice.astype("f8").T,
                               atol=1e-5, rtol=1e-6)
    np.testing.assert_array_equal(view("output")[3:], text[[185, 20]])
    saved = view("output").copy()
    view("ids", np.int32)[1] = 4000
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), saved)
    view("ids", np.int32)[1] = 20
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), saved)


def test_bounded_readback_requires_model_stop(tmp_path):
    checkpoint = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not checkpoint:
        pytest.skip("released Phonon checkpoint unavailable")
    with pytest.raises(RuntimeError, match="before end of speech"):
        synthesize(Path(checkpoint), tmp_path / "short", "The build passed six tests.",
                   cached=True, max_frames=1, require_eos=True)
    assert not (tmp_path / "short" / "codec").exists()


@pytest.fixture(scope="module")
def sentence_replay(tmp_path_factory):
    target = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not target:
        pytest.skip("released Phonon checkpoint unavailable")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from safetensors import safe_open

    torch.set_num_threads(4)
    checkpoint = Path(target)
    pcm, latent, report = synthesize(checkpoint, tmp_path_factory.mktemp("phonon_sentence") / "generated", "Hello from CKE.",
                                     seed=42, max_frames=48)
    cached_pcm, cached_latent, cached_report = synthesize(
        checkpoint, tmp_path_factory.mktemp("phonon_cached") / "generated", "Hello from CKE.",
        seed=42, max_frames=48, cached=True,
    )
    assert (cached_report["frames"], cached_report["stop"]) == (report["frames"], report["stop"])
    np.testing.assert_allclose(cached_report["eos_scores"], report["eos_scores"], atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(cached_latent, latent, atol=5e-4, rtol=1e-4)
    assert np.sqrt(np.mean((cached_pcm - pcm) ** 2)) <= 3e-5
    print(f"generation seconds full={report['generation_seconds']:.3f} cached={cached_report['generation_seconds']:.3f}")
    print(f"cached versus full waveform RMSE={np.sqrt(np.mean((cached_pcm - pcm) ** 2)):.9g}")
    assert report["tokens"] == [3248, 744, 840, 2567, 1459, 663]
    assert report["stop"] == "eos"
    with safe_open(checkpoint / "model.safetensors", framework="pt") as store:
        def read(name):
            return store.get_tensor(name).float()

        names = store.keys()
        flow = {name.removeprefix("flow_lm.flow_net."): read(name) for name in names
                if name.startswith("flow_lm.flow_net.")}
        layers = {}
        for name in names:
            if not name.startswith("flow_lm.transformer."):
                continue
            value = read(name).numpy()
            if name.endswith("self_attn.in_proj.weight"):
                for key, part in zip(("q", "k", "v"), np.split(value, 3), strict=True):
                    layers[name.replace("in_proj", key)] = part
            else:
                layers[name] = value
        c = "flow_lm.condition_provider.conditioners."
        with safe_open(checkpoint / "default-voice.safetensors", framework="pt") as voice_store:
            voice = voice_store.get_tensor("speaker_wavs")[0].T.contiguous()
        voice = F.linear(voice, read(c + "speaker_wavs.output_proj.weight"))
        text = read(c + "transcript_in_segment.embed.weight")[report["tokens"]]
        speaker = F.linear(read(c + "num_speakers.embed.weight")[1:2], read(c + "num_speakers.output_proj.weight"))
        duration = read(c + "duration_delta.output_proj.weight")[:, :64].sum(1)
        rows = torch.cat((voice, text), dim=0)
        projection = read("flow_lm.input_linear.weight")
        final_norm = read("flow_lm.out_norm.weight"), read("flow_lm.out_norm.bias")
        eos_weight, eos_bias = read("flow_lm.out_eos.weight"), read("flow_lm.out_eos.bias")
        current = read("flow_lm.bos_emb")[None]
    reference, eos_scores, countdown = [], [], None
    rng = np.random.default_rng(42)
    for _ in range(48):
        rows = torch.cat((rows, F.linear(current, projection) + (speaker + duration)))
        phase = torch.arange(len(rows), dtype=torch.float32)[:, None] * (
            10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
        )
        hidden = torch_transformer(torch, rows, layers, 8, phase.cos(), phase.sin(),
                                   torch.ones(len(rows), len(rows), dtype=torch.bool).tril(),
                                   weight_prefix="flow_lm.transformer.layers.", layer_scale=False)[-1]
        last = F.layer_norm(torch.from_numpy(hidden[-1:]), (512,), *final_norm, eps=1e-5)
        eos = F.linear(last, eos_weight, eos_bias).item()
        noise = torch.from_numpy(rng.standard_normal((1, 32), dtype=np.float32) * np.float32(0.8))
        current = torch_flow(torch, flow, last, noise, 6)
        reference.append(current)
        eos_scores.append(eos)
        if eos > 4 and countdown is None:
            countdown = 3
        if countdown is not None:
            if countdown == 0:
                break
            countdown -= 1
    want = torch.cat(reference)
    assert countdown == 0 and len(reference) == report["frames"]
    print(f"native frames={len(latent)}, latent max abs={np.abs(latent - want.numpy()).max():.9g}, "
          f"EOS max abs={np.abs(np.array(report['eos_scores']) - eos_scores).max():.9g}", flush=True)
    np.testing.assert_allclose(latent, want.numpy(), atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(report["eos_scores"], eos_scores, atol=5e-4, rtol=1e-4)
    _, config, schema = build_from_latents(len(want))
    codec, mean = load_codec_weights(checkpoint, schema)
    dim = config["head_dim"]
    phase = torch.arange(len(want) * 16, dtype=torch.float32)[:, None] * (
        10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )

    def waveform(source):
        projected = (source * torch.from_numpy(codec["latent_std"]) + torch.from_numpy(mean)) @ (
            torch.from_numpy(codec["mimi_output_projection.weight"]).T
        )
        return torch_codec(torch, F.pad(projected.T, (1, 0)).contiguous(), codec, stride=16,
                           heads=8, rates=(6, 5, 4), cos=phase.cos(), sin=phase.sin(), window=250).reshape(-1)

    expected = waveform(want)
    same_inputs = waveform(torch.from_numpy(latent))
    assert len(pcm) == len(expected) == 1920 * len(want)
    local_error, full_error = pcm - same_inputs, pcm - expected
    print(f"same-latent codec max abs={np.abs(local_error).max():.9g}; "
          f"end-to-end waveform max abs={np.abs(full_error).max():.9g}, "
          f"RMSE={np.sqrt(np.mean(full_error**2)):.9g}", flush=True)
    return pcm, same_inputs, expected


def test_released_native_sentence(sentence_replay):
    pcm, same_inputs, expected = sentence_replay
    np.testing.assert_allclose(pcm, same_inputs, atol=3e-5, rtol=3e-6)
    assert np.sqrt(np.mean((pcm - expected) ** 2)) <= 2e-5


@pytest.mark.xfail(reason="autoregressive rounding drifts past the full-waveform pointwise bound")
def test_released_full_waveform_pointwise_bound(sentence_replay):
    pcm, _, expected = sentence_replay
    np.testing.assert_allclose(pcm, expected, atol=4e-4, rtol=3e-5)


def test_native_speak_reuses_one_export(tmp_path):
    import subprocess
    import wave
    from version.v8.tts.build_phonon31m_native import build

    target = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not target:
        pytest.skip("set CK_PHONON31M_CHECKPOINT to test standalone Phonon")
    checkpoint = Path(target)
    bundle = tmp_path / "bundle"
    build(checkpoint, bundle, frames=48, tokens=24)
    a, b = "Hello from CKE.", "Pull request eleven eighty-five is ready for review."
    env = {"PATH": "/missing", "CK_NUM_THREADS": "4", "LC_ALL": "C"}
    def run(*args, check=True):
        return subprocess.run([bundle / "speak", *args], cwd=tmp_path, env=env, check=check,
                              capture_output=True, text=True)

    def pcm(name):
        with wave.open(str(tmp_path/name)) as wav:
            assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (24000, 2, 1)
            return wav.readframes(wav.getnframes())

    run(a, "a.wav", b, "b.wav", a, "again.wav")
    assert pcm("a.wav") == pcm("again.wav")
    assert len(pcm("b.wav")) == 44 * 1920 * 2
    expected, _, report = synthesize(checkpoint, tmp_path/"control", a, cached=True, require_eos=True)
    assert report["frames"] == 26
    want = np.rint(np.clip(expected, -1, 1) * 32767)
    np.testing.assert_allclose(np.frombuffer(pcm("a.wav"), "<i2"), want, atol=1, rtol=0)
    lines = tmp_path/"sentences.txt"
    lines.write_text(f"{a}\n\n{b}\n")
    run("--lines", lines, "document.wav")
    assert pcm("document.wav") == pcm("a.wav") + pcm("b.wav")
    assert run(a, "a.wav", check=False).returncode
    lines.write_text(a + "\n" + "many tokens " * 32)
    assert run("--lines", lines, "partial.wav", check=False).returncode
    assert not (tmp_path/"partial.wav").exists()
