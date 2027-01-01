"""Generated tensor blocks vs independent NumPy formulas, without model downloads."""

import copy
import hashlib
import subprocess
import wave
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from version.v8.dsl_compiler.tensor_blocks import expand, select_variant
from version.v8.scripts.run_tensor_blocks_v8 import compile_audio
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.strict_json_v8 import load_unique_json

V8 = Path(__file__).resolve().parents[1] / "version/v8"
CIRCUIT = V8 / "circuits/zipformer_1s.json"
WAV = V8 / "test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav"


def close(actual, expected):
    np.testing.assert_allclose(
        actual, np.asarray(expected).reshape(-1), rtol=2e-5, atol=2e-5
    )


def compile_blocks(folder, doc, weights, *, observe=()):
    """In-memory replay for synthetic provider tests."""
    graph, names, declarations = expand(doc)
    bound = {ident: weights[key] for key, ident in names.items()}
    keep = list(doc["inputs"]) + list(doc["outputs"]) + list(observe)
    return compile_checked_weight_graph(
        folder, graph, bound, declarations, preserve_activations=keep
    )


def synthetic(doc):
    rng = np.random.default_rng(42)
    w = {}
    for key, (storage, n) in doc["tensor_storage"].items():
        if key in doc["zero_weights"]:
            w[key] = np.zeros(n, "f")
        elif storage == "i8":
            w[key] = rng.integers(-128, 128, n, dtype=np.int8)
        else:
            w[key] = rng.uniform(-0.02, 0.02, n).astype("f")
            if key.endswith(":scale"):
                w[key] = np.abs(w[key]) * 0.1
    # Force repeated non-blank outputs to exercise all symbol slots.
    w["joiner.output_linear.bias"][7] = 100
    return w


def test_generated_sequence(tmp_path):
    doc = load_unique_json(CIRCUIT)
    w = synthetic(doc)
    observe = "conv0 s0 point hidden pre_norm norm pos0 z00q z00p z00probs z00a1in z00a1hidden z00c1in z00c1gate z00c1depth z00f2 z00mid skip1 pooled1 joint0 joiner0".split()
    fn, arena, v, _ = compile_blocks(tmp_path, doc, w, observe=observe)
    with wave.open(str(WAV)) as ref:
        ref.setpos(16000)
        v("pcm")[:] = np.frombuffer(ref.readframes(16000), "<i2") / 32768
    assert fn(arena, len(arena)) == 0
    assert np.all(v("tokens") == 7)
    close(v("joiner0"), np.tanh(v("joint0")))
    for src, dst, shift, offset in [
        ("conv0", "s0", 1, 0.3132617),
        ("point", "hidden", 4, 0.035),
    ]:
        x = v(src)
        close(v(dst), np.logaddexp(x - shift, 0) - 0.08 * x - offset)
    x = v("pre_norm").reshape(-1, 192)
    bias = w["encoder_embed.out_norm.bias"]
    close(
        v("norm"),
        x
        * np.exp(w["encoder_embed.out_norm.log_scale"])
        / np.sqrt(((x - bias) ** 2).mean(1, keepdims=True)),
    )
    rows = np.arange(-45, 46)[:, None]
    theta = np.arctan(
        np.sign(rows) * np.sqrt(48) * np.log1p(abs(rows) / np.sqrt(48)) * 2 * np.pi / 48
    )
    z = np.exp(1j * theta * np.arange(1, 25))
    pos = np.stack([z.real, z.imag], axis=-1).reshape(91, 48)
    pos[:, -1] = 1
    close(v("pos0"), pos)
    key = "encoder.encoders.0.layers.0."
    # Padded 48-column position projection and a full three-group projection.
    for source, dst, stem, width in [
        ("pos0", "z00p", "linear_pos", 48),
        ("embedding", "z00q", "in_proj", 192),
    ]:
        base = key + "self_attn_weights." + stem
        codes = w[base + ".weight:codes"].view(np.uint8)
        q = (
            np.stack([codes % 16, codes // 16], axis=-1).reshape(-1, 64).astype(float)
            - 8
        )
        dense = (q * w[base + ".weight:scale"][:, None]).reshape(
            -1, 64 * ((width + 63) // 64)
        )
        close(
            v(dst),
            v(source).reshape(-1, width) @ dense[:, :width].T
            + w.get(base + ".bias", 0),
        )
    q, k, p = np.split(v("z00q").reshape(46, 272), [128, 256], axis=1)
    scores = np.einsum("ihd,jhd->hij", q.reshape(46, 4, 32), k.reshape(46, 4, 32))
    idx = 45 + np.arange(46)[None, :] - np.arange(46)[:, None]
    scores += np.einsum(
        "ihd,ijhd->hij", p.reshape(46, 4, 4), v("z00p").reshape(91, 4, 4)[idx]
    )
    probs = np.exp(scores - scores.max(2, keepdims=True))
    probs /= probs.sum(2, keepdims=True)
    close(v("z00probs"), probs)
    close(
        v("z00a1hidden"),
        np.einsum("hij,jhd->ihd", probs, v("z00a1in").reshape(46, 4, 12)),
    )
    x, g = np.split(v("z00c1in").reshape(46, -1), 2, axis=1)
    y = x / (1 + np.exp(-g))
    close(v("z00c1gate"), y)
    base = key + "conv_module1.depthwise_conv."

    def conv(prefix, size, pad):
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(y, (pad, (0, 0))), size, axis=0
        )
        return (windows * w[base + prefix + ".weight"].reshape(192, size)).sum(-1) + w[
            base + prefix + ".bias"
        ]

    gain = w[base + "chunkwise_conv_scale"].reshape(2, 192, 31)
    factor = np.ones_like(y)
    factor[:31] += gain[0].T
    factor[-31:] += gain[1].T
    close(
        v("z00c1depth"),
        conv("causal_conv", 16, (15, 0))
        + factor * conv("chunkwise_conv", 31, (15, 15)),
    )
    a = v("embedding").reshape(46, 192)
    close(
        v("z00mid"),
        a + (v("z00f2").reshape(46, 192) - a) * w[key + "bypass_mid.bypass_scale"],
    )
    x = np.pad(v("stack0").reshape(46, 192), ((0, 0), (0, 64)))
    close(v("skip1"), x)
    q = np.exp(w["encoder.encoders.1.downsample.bias"])
    close(v("pooled1"), np.einsum("ijk,j->ik", x.reshape(23, 2, 256), q / q.sum()))
    assert fn(arena, len(arena) - 1) != 0
    v("pcm")[-1] = np.nan
    assert fn(arena, len(arena)) != 0


def test_window_parser_requires_registered_reader(tmp_path):
    doc = load_unique_json(CIRCUIT)
    doc["frontend"]["wav_parser"] = doc["frontend"]["audio_kernel"]
    with pytest.raises(ValueError, match="registered WAV memory parser"):
        compile_audio(tmp_path, doc)


def test_invalid_blocks():
    doc = load_unique_json(CIRCUIT)
    for field, value in [
        ("entry", "absent"),
        ("tensor_blocks_version", 2),
        ("outputs", ["missing"]),
    ]:
        with pytest.raises((KeyError, ValueError)):
            expand(dict(doc, **{field: value}))
    invalid = copy.deepcopy(doc)
    invalid["block_types"]["encoder"]["instructions"] = [dict(use="encoder", bind={})]
    with pytest.raises(ValueError, match="recursive"):
        expand(invalid)
    doc["tensor_storage"]["encoder_embed.conv.0.weight"] = ["i8", 72]
    with pytest.raises(ValueError, match="invalid storage"):
        expand(doc)


def test_published_sequence(tmp_path):
    archive = os.getenv("CK_TZF3_ARCHIVE")
    if not archive:
        pytest.skip("CK_TZF3_ARCHIVE not configured")
    doc = load_unique_json(CIRCUIT)
    exe = compile_audio(tmp_path, doc)
    # Upstream encode_full + greedy search on independent one-second windows.
    expected = [
        [],
        [122, 481, 63, 255, 89, 321, 1008, 195, 5],
        [164, 632, 53, 88, 251, 1000, 995, 993, 1012, 5],
        [99, 193, 488, 828, 5],
        [],
        [197, 93, 61, 976, 127, 353],
    ]
    for i, ids in enumerate(expected):
        dump = tmp_path / "window.f32"
        output = subprocess.check_output(
            [exe, archive, WAV, str(i * 16000), dump], env={}, text=True
        )
        actual = np.fromfile(dump, np.float32)[-69:]
        assert actual[actual != 0].tolist() == ids
        if i == 1:
            assert output.strip() == "Wish to see it anymore."
        if not ids:
            assert not output.strip()


def write_fixture(path, doc, weights):
    """Independent TZF3 writer. Include padded INT8 rows and FP16 group scales."""

    def string(value):
        return struct.pack("<H", len(value)) + value

    with path.open("wb") as f:

        def align():
            f.write(bytes(-f.tell() % 4))

        keys = [
            k
            for k in weights
            if k not in doc["zero_weights"] and not k.endswith(":scale")
        ]
        f.write(b"TZF3" + struct.pack("<III", 0, 0, len(keys)))
        for key in keys:
            values = weights[key]
            f.write(string(key.removesuffix(":codes").encode()))
            if key.endswith(":codes"):
                n = values.size * 2
                f.write(struct.pack("<BBIIBIB", 1, 2, 1, n, 4, 64, 1))
                align()
                f.write(values.tobytes())
                scale = weights[key.removesuffix(":codes") + ":scale"]
                scale[:] = scale.astype("<f2")
                align()
                f.write(scale.astype("<f2").tobytes())
            elif key == "joiner.output_linear.bias":
                n = values.size
                group = 127
                f.write(struct.pack("<BBIIBIB", 1, 2, 1, n, 8, group, 0))
                align()
                values[:] = values.astype("i1")
                f.write(values.astype("i1").tobytes() + bytes(-n % group))
                align()
                f.write(struct.pack("<f", 1) * ((n + group - 1) // group))
            else:
                f.write(struct.pack("<BBI", 0, 1, values.size))
                align()
                f.write(values.astype("<f4").tobytes())
        vocab = doc["frontend"]["vocabulary_size"]
        f.write(struct.pack("<I", vocab))
        for i in range(vocab):
            f.write(string("▁ok".encode() if i == 7 else b""))
    doc["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def test_native_audio_frontend(tmp_path):
    doc = load_unique_json(CIRCUIT)
    weights = synthetic(doc)
    archive = tmp_path / "fixture.tzf"
    write_fixture(archive, doc, weights)
    exe = compile_audio(tmp_path, doc)
    dump = tmp_path / "out.f32"
    with wave.open(str(WAV)) as ref:
        ref.setpos(16000)
        pcm = np.frombuffer(ref.readframes(16000), "<i2") / 32768
    text = subprocess.check_output(
        [exe, archive, WAV, "16000", dump], env={}, text=True
    )
    assert text.split() == ["ok"] * 69
    replay = tmp_path / "reference"
    replay.mkdir()
    fn, arena, view, _ = compile_blocks(replay, doc, weights)
    view("pcm")[:] = pcm
    assert fn(arena, len(arena)) == 0
    assert dump.read_bytes() == b"".join(view(k).tobytes() for k in doc["outputs"])

    bad = tmp_path / "bad.wav"
    for rate, channels, width in [(8000, 1, 2), (16000, 2, 2), (16000, 1, 1)]:
        with wave.open(str(bad), "wb") as f:
            f.setparams((channels, width, rate, 0, "NONE", ""))
            f.writeframes(bytes(16000 * channels * width))
        assert subprocess.run([exe, archive, bad], env={}).returncode != 0
    bad.write_bytes(WAV.read_bytes()[:-1])
    for wav, offset in [(bad, "0"), (WAV, "-1"), (WAV, "110000"), (WAV, "0x")]:
        assert subprocess.run([exe, archive, wav, offset], env={}).returncode != 0
    archive.write_bytes(b"TZF3")
    assert subprocess.run([exe, archive, WAV], env={}).returncode != 0


def test_frontend_provider_must_resolve(tmp_path):
    doc = load_unique_json(CIRCUIT)
    doc["frontend"]["audio_kernel"] = "unknown"
    with pytest.raises(ValueError, match="registered"):
        compile_audio(tmp_path, doc)


def test_native_archive_bounds(tmp_path):
    exe = tmp_path / "reader-test"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            V8.parents[1] / "include",
            "-I",
            V8 / "src",
            V8 / "src/ck_tzf3.c",
            Path(__file__).with_name("tzf3_bounds.c"),
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


def stream_doc(integer):
    doc = select_variant(load_unique_json(CIRCUIT), "stream")
    return select_variant(doc, "int8") if integer else doc


def test_streaming_sequence(tmp_path):
    # Exercise both sets of providers without an archive. A partially filled
    # history must exclude the empty prefix, even if it contains stale values.
    for integer in (False, True):
        doc = stream_doc(integer)
        slots = {}
        graph, names, declarations = expand(doc, state_slots=slots)
        assert len(slots) == 92
        weights = synthetic(doc)
        folder = tmp_path / str(integer)
        folder.mkdir()
        observe = "patches spatial_proj embedding z00qwindow z00p z00probs z00a1window z00a1hidden z00c1window z00c1depth joint0 joiner0".split()
        fn, arena, v, _ = compile_checked_weight_graph(
            folder,
            graph,
            {ident: weights[k] for k, ident in names.items()},
            declarations,
            preserve_activations=[
                *doc["inputs"],
                *doc["outputs"],
                *slots,
                *slots.values(),
                *[k for k in observe if k in graph["activation_buffers"]],
            ],
        )
        rng = np.random.default_rng(456)
        for k in slots:
            if k != "start":
                v(k)[:] = rng.uniform(-0.1, 0.1, v(k).shape)
        v("pcm")[:] = rng.uniform(-0.5, 0.5, 7480)
        v("language_id")[:] = 2
        v("piece_ids")[:] = np.r_[0:1056, 2080:3104]
        v("step_count")[:] = 1
        assert fn(arena, len(arena)) == 0
        assert np.all(v("tokens") == 7)
        q, k, p = np.split(v("z00qwindow").reshape(144, 272), [128, 256], axis=1)
        scores = np.einsum(
            "ihd,jhd->hij", q[-16:].reshape(16, 4, 32), k.reshape(144, 4, 32)
        )
        idx = 15 + np.arange(144)[None, :] - np.arange(16)[:, None]
        scores += np.einsum(
            "ihd,ijhd->hij",
            p[-16:].reshape(16, 4, 4),
            v("z00p").reshape(159, 4, 4)[idx],
        )
        scores[:, :, :112] = -1000
        probs = np.exp(scores - scores.max(2, keepdims=True))
        probs /= probs.sum(2, keepdims=True)
        np.testing.assert_allclose(
            v("z00probs").reshape(probs.shape), probs, atol=2e-5, rtol=2e-4
        )
        values = v("z00a1window").reshape(144, 4, 12)
        close(v("z00a1hidden"), np.einsum("hij,jhd->ihd", probs, values))
        # Only the causal taps cross the chunk boundary.
        base = "encoder.encoders.0.layers.0.conv_module1.depthwise_conv."
        x = v("z00c1window").reshape(31, 192)

        def conv(data, prefix, width):
            windows = np.lib.stride_tricks.sliding_window_view(data, width, axis=0)
            return (
                windows * weights[base + prefix + ".weight"].reshape(192, width)
            ).sum(-1) + weights[base + prefix + ".bias"]

        gains = weights[base + "chunkwise_conv_scale"].reshape(2, 192, 31)
        close(
            v("z00c1depth"),
            conv(x, "causal_conv", 16)
            + conv(np.pad(x[15:], ((15, 15), (0, 0))), "chunkwise_conv", 31)
            * (1 + gains[0, :, :16].T + gains[1, :, 15:].T),
        )
        if integer:

            def projection(data, group, stem, packed):
                codes = weights[stem + ".weight:codes"].astype(np.int32)
                if packed:
                    codes = (
                        np.stack([codes & 15, (codes >> 4) & 15], axis=1) - 8
                    ).ravel()
                x = data.reshape(len(data), -1, group)
                peak = np.max(np.abs(x), axis=-1, keepdims=True)
                scaled = x * np.divide(
                    127, peak, out=np.zeros_like(peak), where=peak > 0
                )
                quant = (scaled + np.copysign(0.5, scaled)).astype(np.int32)
                dot = np.einsum(
                    "mgk,ngk->mng", quant, codes.reshape(-1, x.shape[1], group)
                )
                scales = weights[stem + ".weight:scale"].reshape(-1, x.shape[1])
                return (
                    dot.astype("f") * (scales * (peak / 127).transpose(0, 2, 1))
                ).sum(2) + weights[stem + ".bias"]

            close(
                v("spatial_proj"),
                projection(
                    v("patches").reshape(361, 288), 288, "encoder_embed.conv.7", False
                ),
            )
            close(
                q[-16:].ravel(),
                projection(
                    v("embedding").reshape(16, 192),
                    64,
                    "encoder.encoders.0.layers.0.self_attn_weights.in_proj",
                    True,
                )[:, :128],
            )
            np.testing.assert_allclose(v("joiner0"), np.tanh(v("joint0")), atol=1.5e-4)
        v("step_count")[:] = -0.5
        assert fn(arena, len(arena)) != 0


def test_stream_controls(tmp_path):
    doc = stream_doc(False)
    with pytest.raises(ValueError, match="explicit session"):
        expand(doc)
    bad = copy.deepcopy(doc)
    state = next(
        x
        for x in bad["block_types"]["encoder"]["instructions"]
        if isinstance(x, dict) and x.get("state") == "start"
    )
    state["next"] = "language_id"
    with pytest.raises(ValueError, match="produced suffix"):
        expand(bad, state_slots={})
    bad = copy.deepcopy(doc)
    del bad["inputs"]["pcm"]
    with pytest.raises(ValueError, match="undeclared prefix input"):
        expand(bad, state_slots={})
    bad = stream_doc(True)
    bad["providers"]["tensor_swoosh_f32_checked"] = "tensor_biasnorm_f32_checked"
    with pytest.raises(ValueError, match="incompatible"):
        expand(bad, state_slots={})


def test_streaming_frontend(tmp_path):
    # Without a publisher archive, use forced nonblank emissions so an
    # integration that waits until EOF cannot pass the streaming gate.
    import select

    doc = stream_doc(False)
    archive = tmp_path / "fixture.tzf"
    write_fixture(archive, doc, synthetic(doc))
    exe = compile_audio(tmp_path, doc)
    dump = tmp_path / "stream.f32"
    with wave.open(str(WAV)) as f:
        raw = f.readframes(f.getnframes())
    with subprocess.Popen(
        [exe, archive, "-", "es", dump],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={},
    ) as proc:
        try:
            for lo, hi in [(0, 1), (1, 4097), (4097, 14640)]:
                proc.stdin.write(raw[lo:hi])
                proc.stdin.flush()
            assert select.select([proc.stdout], [], [], 15)[
                0
            ], "no live output before EOF"
            result = proc.communicate(raw[14640:], timeout=60)[0]
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    wav_dump = tmp_path / "wav.f32"
    text = subprocess.check_output([exe, archive, WAV, "es", wav_dump], env={})
    assert text == result and len(text.split()) == 25 * 24
    assert dump.read_bytes() == wav_dump.read_bytes()
    for code, data in [("fr", raw), ("it", b"x")]:
        assert (
            subprocess.run([exe, archive, "-", code], input=data, env={}).returncode
            != 0
        )
    # One sample on either side of a final reflected-frame boundary.
    for n in [1359, 1360]:
        subprocess.run(
            [exe, archive, "-", "en", dump], input=bytes(n * 2), env={}, check=True
        )
        assert dump.stat().st_size == ((n + 16000 + 200 - 7320) // 5120 + 1) * 4120 * 4


def test_published_streams(tmp_path):
    archive = os.getenv("CK_TZF3_ARCHIVE")
    if not archive:
        pytest.skip("CK_TZF3_ARCHIVE not configured")
    fixtures = V8 / "test_assets/tzf3_stream"
    reference = load_unique_json(fixtures / "reference.json")
    for integer in (True, False):
        mode = "int8" if integer else "fp32"
        doc = stream_doc(integer)
        assert doc["archive_sha256"] == reference["checkpoint_sha256"]
        exe = compile_audio(tmp_path / mode, doc)
        for code, case in reference["cases"].items():
            wav = WAV if code == "en" else fixtures / (code + ".wav")
            with wave.open(str(wav)) as f:
                data = f.readframes(f.getnframes())
            assert hashlib.sha256(data).hexdigest() == case["pcm_sha256"]
            dest = tmp_path / (mode + code)
            subprocess.run(
                [exe, archive, "-", code, dest], input=data, env={}, check=True
            )
            chunks = np.fromfile(dest, "<f4").reshape(case["chunks"], 4120)
            enc = chunks[:, :4096]
            assert np.isfinite(enc).all()
            if integer:
                assert (
                    hashlib.sha256(enc.tobytes()).hexdigest() == case["encoder_sha256"]
                ), code
            trace = chunks[:, 4096:].reshape(-1, 3)
            assert trace[trace != 0].tolist() == case[mode]["ids"], (code, mode)
            assert np.nonzero(trace)[0].tolist() == case[mode]["frames"], (code, mode)


def test_diagnostic_round_trip(tmp_path):
    from version.v8.scripts.run_tensor_blocks_v8 import export_outputs
    raw, target = tmp_path / "output.f32", tmp_path / "outputs.npz"
    values = np.arange(8, dtype=np.float32)
    raw.write_bytes(values.tobytes())
    shapes = {"encoder": {"shape": [2, 3]}, "ids": {"shape": [2]}}
    export_outputs(raw, target, shapes, shapes)
    with np.load(target, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["encoder"], values[:6].reshape(2, 3))
        np.testing.assert_array_equal(arrays["ids"], values[6:])
    raw.write_bytes(values[:-1].tobytes())
    with pytest.raises(ValueError, match="short generated"):
        export_outputs(raw, target, shapes, shapes)


def composed_prefix(monkeypatch):
    """Two static components, deliberately stored in reverse declaration order."""
    from version.v8.dsl_compiler import tensor_blocks

    def node(name, source):
        return dict(id=name, op="tensor_tanh", kernel="tensor_tanh_f32_checked",
                    returns_status=True, graph_slots=dict(inputs=dict(a=source), outputs=dict(output=name)),
                    params=dict(a_n=4, output_n=4, A_N=4, OUTPUT_N=4))

    doc = load_unique_json(CIRCUIT)
    rules = {"tensor_tanh": doc["required_numerical_contracts"]["tensor_tanh"]}
    prefix = dict(
        checked_native_entry=True,
        sequence=["first", "second"],
        block_types=dict(
            second=dict(sequence=["header", "body", "footer"], header=[],
                        body=dict(type="dense", ops=[node("d", "c")]), footer=[]),
            first=dict(sequence=["header", "body", "footer"], header=[node("a", "external:x")],
                       body=dict(type="dense", ops=[node("b", "a")]), footer=[node("c", "b")]),
        ),
        activation_buffers={k: dict(shape=[4]) for k in "xabcd"},
        activation_bindings={k: k for k in "xabcd"},
        required_numerical_contracts=rules,
    )
    monkeypatch.setattr(tensor_blocks, "load_unique_json", lambda path: copy.deepcopy(prefix))
    tail = dict(name="composed", prefix="fixture", tensor_blocks_version=1, entry="last",
                inputs={"x": 4}, outputs=["final"], tensor_storage={},
                block_types=dict(last=dict(instructions=[
                    ["final", "tensor_tanh_f32_checked", [4], ["d"], []]])),
                required_numerical_contracts=copy.deepcopy(rules))
    return prefix, tail


def test_generated_multi_stage_prefix(tmp_path, monkeypatch):
    _, doc = composed_prefix(monkeypatch)
    graph, _, _ = expand(doc)
    assert graph["sequence"] == ["prefix_first", "prefix_second", "block"]
    fn, arena, view, _ = compile_blocks(tmp_path, doc, {}, observe=list("abcd"))
    values = np.array([-1.5, -.125, .5, 2.], dtype="f")
    view("x")[:] = values
    assert fn(arena, len(arena)) == 0
    for name in ("a", "b", "c", "d", "final"):
        values = np.tanh(values)
        close(view(name), values)


@pytest.mark.parametrize("fault", ["order", "missing", "stages", "provider", "writer",
                                   "contract", "port", "shadow", "bindings", "hybrid",
                                   "conditional", "disabled", "extent"])
def test_invalid_multi_stage_prefix(monkeypatch, fault):
    prefix, doc = composed_prefix(monkeypatch)
    first = prefix["block_types"]["first"]
    if fault == "order":
        prefix["sequence"].reverse()
    elif fault == "missing":
        prefix["sequence"].pop()
    elif fault == "stages":
        first["sequence"].reverse()
    elif fault == "provider":
        first["footer"][0]["kernel"] = "not_registered"
    elif fault == "writer":
        first["footer"][0]["graph_slots"]["outputs"]["output"] = "b"
    elif fault == "contract":
        doc["required_numerical_contracts"]["tensor_tanh"]["phases"]["prefill"]["contract_id"] = "other"
    elif fault == "port":
        first["header"][0]["graph_slots"]["inputs"] = {"wrong": "external:x"}
    elif fault == "shadow":
        first["header"][0]["id"] = "final"
    elif fault == "conditional":
        first["header"][0]["when"] = {"config_key": "test", "equals": True}
    elif fault == "disabled":
        first["footer"][0]["lowering"] = {"enabled": False}
    elif fault == "extent":
        prefix["activation_buffers"]["a"]["shape"] = [0]
    elif fault == "bindings":
        prefix["activation_bindings"]["d"] = "a"
    else:
        first["body"]["type"] = "hybrid"
    with pytest.raises(ValueError):
        expand(doc)


def test_window_resampler_contract():
    from version.v8.scripts.run_tensor_blocks_v8 import resolve_window_resampler
    front = load_unique_json(CIRCUIT)["frontend"]
    reg = load_unique_json(V8 / "kernel_maps/KERNEL_REGISTRY.json")
    implementation = resolve_window_resampler(front, reg)
    assert implementation["function"] == "audio_resample_windowed_sinc_f32"
    with pytest.raises(ValueError, match="compatible window resampler"):
        resolve_window_resampler(dict(front, resample_contract="wrong"), reg)
    with pytest.raises(ValueError, match="compatible window resampler"):
        resolve_window_resampler(front, {"kernels": reg["kernels"] * 2})


def test_checked_stage_containers_preserve_execution(tmp_path, monkeypatch):
    """Every ordered partition is legal, including empty headers, bodies and footers."""
    prefix, doc = composed_prefix(monkeypatch)
    first = prefix["block_types"]["first"]
    ops = first["header"] + first["body"]["ops"] + first["footer"]
    golden = None
    for left in range(len(ops) + 1):
        for right in range(left, len(ops) + 1):
            first.update(header=ops[:left], body=dict(type="dense", ops=ops[left:right]),
                         footer=ops[right:])
            graph, _, _ = expand(doc)
            block = graph["block_types"]["prefix_first"]
            assert block["header"] + block["body"]["ops"] + block["footer"] == ops
            assert graph["required_numerical_contracts"] == doc["required_numerical_contracts"]
            # Run the same kernels entirely in each of the three containers.
            if (left, right) not in {(0, 0), (0, 3), (3, 3)}:
                continue
            (tmp_path / f"case{left}{right}").mkdir()
            fn, arena, view, _ = compile_blocks(tmp_path / f"case{left}{right}", doc, {},
                                                observe=list("abcd"))
            view("x")[:] = [-1.5, -.125, .5, 2.]
            assert fn(arena, len(arena)) == 0
            observed = [view(k).tobytes() for k in ("a", "b", "c", "d", "final")]
            if golden is None:
                golden = observed
            assert observed == golden

    first.update(header=[ops[1]], body=dict(type="dense", ops=[ops[0]]), footer=[ops[2]])
    with pytest.raises(ValueError, match="read before production"):
        expand(doc)


def test_position_angle_rounding(tmp_path):
    """An ARM atanf rounding difference moved an INT8 emission by one frame."""
    import ctypes
    import math

    lib = tmp_path / "position.so"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-Iinclude",
                    "src/kernels/sequence_tensor_kernels.c", "-o", str(lib), "-lm"],
                   check=True, cwd=V8.parents[1])
    position = ctypes.CDLL(str(lib)).tensor_log_position_f32_checked
    position.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    rows = np.empty((255, 48), dtype=np.float32)
    assert position(rows.ctypes.data, rows.size, rows.shape[1]) == 0
    f = np.float32
    root = f(math.sqrt(48))
    for offset in (-124, -51, 51, 124):
        x = root * (f(math.log(f(abs(offset) + root))) - f(math.log(root)))
        ratio = f(math.copysign(x, offset)) / (f(48) / f(math.tau))
        angle = f(math.atan(ratio))
        expected = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        np.testing.assert_array_equal(rows[offset + 127, :2], expected)
