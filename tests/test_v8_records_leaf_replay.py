"""Structured ABI replays for audio headers, shape plans and diagnostic counters."""
import ctypes as ct
import io
import json
from pathlib import Path
import wave

import numpy as np
import pytest


class WavInfo(ct.Structure):
    _fields_ = [(key, ct.c_int) for key in
                ("format_tag", "channels", "sample_rate", "bits_per_sample", "frames")] + [
                    ("data_offset", ct.c_size_t), ("data_bytes", ct.c_size_t)]


@pytest.mark.parametrize("provider", [
    "audio_wav_decode_memory_pcm16_mono_f32",
    "audio_wav_decode_pcm16_mono_f32",
    "audio_wav_parse_memory",
    "ck_moe_q4k_reuse_stats",
    "ck_kokoro_plan_shape_v8",
])
def test_records_leaf(tmp_path, provider):
    from tests.test_v8_decision_provider_replay import _provider_call
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps" / (provider + ".json")
    spec = json.loads(path.read_text())
    name = spec["impl"]["function"]
    bindings = {}
    if name.startswith("audio_wav"):
        pcm = np.array([[-32768, 32767], [4096, -100], [-17, -5], [0, 0]], dtype="<i2")
        stream = io.BytesIO()
        with wave.open(stream, "wb") as output:
            output.setparams((2, 2, 16000, 0, "NONE", ""))
            output.writeframes(pcm.tobytes())
        raw = stream.getvalue()
        data = (ct.c_uint8 * (len(raw) + 32))()
        data[:len(raw)] = raw
        expected = (1, 2, 16000, 16, 4, 44, pcm.nbytes)
        supplied = name == "audio_wav_decode_pcm16_mono_f32"
        info = WavInfo(*expected) if supplied else WavInfo()
        mono = np.full(4, np.nan, dtype="f4")
        bindings.update(bytes=("const uint8_t *", data), byte_count=("size_t", len(raw)),
                        mono=("float *", mono), mono_capacity=("int", 4),
                        info=(("const " if supplied else "") + "CKAudioWavInfo *", ct.byref(info)))
    elif name.startswith("ck_kokoro"):
        durations = (ct.c_int32 * 3)(2, 4, 1)
        limits = (ct.c_size_t * 12)(10, 8, 80, 1000, 1500, 512, 16, 2, 5, 3, 5, 20)
        shape = (ct.c_size_t * 8)()
        bindings.update(durations=("const int32_t *", durations), phoneme_count=("size_t", 3),
                        limits=("const CKKokoroShapeLimitsV8 *", limits), shape=("CKKokoroShapeV8 *", shape))
    else:
        assert name == "ck_moe_q4k_reuse_stats"
        counters = {p["name"]: ct.c_uint64(123) for p in spec["call_abi"]["params"]}
        bindings = {key: ("uint64_t *", ct.byref(counter)) for key, counter in counters.items()}

    params = []
    call, args = _provider_call("leaf", provider, bindings, params)
    *_, run = compile_checked_provider_replay(
        tmp_path, {"function": "ck_records_leaf", "params": params}, [call],
        provider_warnings="report")
    status = run(*args)
    if name.startswith("audio_wav"):
        assert status == (4 if "decode" in name else 0)
        assert tuple(getattr(info, key) for key, _ in info._fields_) == expected
        if "decode" in name:
            np.testing.assert_array_equal(mono, pcm.mean(axis=1) / 32768)
        mono.fill(37)
        args[1] = len(raw) - 1
        assert run(*args) < 0
        if supplied:
            # The backing allocation is large enough. The declared span is not.
            args[1] = len(raw)
            for extent in (0, pcm.nbytes - 1, pcm.nbytes - 4):
                info.data_bytes = extent
                assert run(*args) < 0
                assert np.all(mono == 37)
            info.data_bytes = pcm.nbytes
        else:
            # Include the damaged tail in RIFF's declared size. A valid first
            # data chunk must not hide another chunk or a truncated header.
            for tail in [b"LIST" + bytes(3), raw[12:36], raw[36:], b"JUNK" + bytes([3, 0, 0, 0, 1])]:
                damaged = raw + tail
                args[1] = len(damaged)
                data[:len(damaged)] = damaged
                data[4:8] = (len(damaged) - 8).to_bytes(4, "little")
                info.frames = 77
                before = bytes(info)
                assert run(*args) < 0
                assert bytes(info) == before
                assert np.all(mono == 37)
            data[:len(raw)] = raw
            args[1] = len(raw)
        assert run(*args) == status
        assert tuple(getattr(info, key) for key, _ in info._fields_) == expected
        if "decode" in name:
            np.testing.assert_array_equal(mono, pcm.mean(axis=1) / 32768)
    elif name.startswith("ck_kokoro"):
        assert status == 0
        assert list(shape) == [3, 7, 112, 14, 210, 43, 230, 230]
        limits[2] = 6
        assert run(*args) == -2
        durations[0] = 0
        assert run(*args) == -1
    else:
        # Each diagnostic library starts with fresh, zero-initialized counters.
        assert status == 0
        assert all(c.value == 0 for c in counters.values())
