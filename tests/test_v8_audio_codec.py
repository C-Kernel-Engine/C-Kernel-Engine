"""Execute a checked waveform and spectral graph against independent references."""
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.v8_checked_graph_test_support import compile_native_graph
from version.v8.scripts.compile_worker_v8 import audio_bindings

V8 = Path(__file__).resolve().parents[1] / "version/v8"


def test_codec_graph(tmp_path):
    operations = []
    buffers = {}
    contracts = {}
    kernels = {}
    for adapter in ("g711_pcm16", "mp3_pcm16"):
        document = json.loads((V8 / "contracts" / (adapter + ".json")).read_text())
        for binding in audio_bindings(adapter):
            op = binding["operation"]
            kernels[op] = binding["function"]
            contracts[op] = document["required_numerical_contracts"][op]

    def node(name, inputs, outputs, **dims):
        op = "audio_" + name
        kernel = kernels[op]
        spec = json.loads((V8 / "kernel_maps" / (kernel + ".json")).read_text())
        slots = {}
        for role, keys in (("inputs", inputs), ("outputs", outputs)):
            slots[role] = {}
            for port, key in zip(spec[role], keys, strict=True):
                buf = dict(shape=[dims[port["shape"][0]]], dtype=port["dtype"])
                slot = "external:" + key if role == "inputs" and key not in buffers else key
                assert buffers.setdefault(key, buf) == buf
                slots[role][port["name"]] = slot
        constants = {op + "_" + k: v for k, v in dims.items()}
        operations.append(dict(id=name, op=op, kernel=kernel, returns_status=True,
                               params=dict(**dims, call_constants=constants), graph_slots=slots))

    node("alaw_decode", ["a"], ["al"], count=256)
    node("mulaw_decode", ["u"], ["ul"], count=256)
    node("stereo_mean", ["al", "ul"], ["mono"], count=256)
    node("pcm16le_encode", ["mono"], ["pcm"], count=256, bytes=512)
    node("power_four_thirds", ["coeff", "shifts"], ["spectrum"], count=576)
    node("alias_butterfly", ["spectrum"], ["filtered"], count=576)
    node("mid_side", ["filtered", "side"], ["left", "right"], count=576)
    node("polyphase_window", ["history", "window"], ["result"],
         history_count=1024, window_count=512, channels=32)
    node("hybrid_basis", ["types"], ["basis", "synth"], blocks=4, coefficients=2592, weights=2048)
    node("frequency_invert", ["left"], ["inverted"], count=576)
    circuit = dict(version=3, name="codec_replay", family="bounded_graph", checked_native_entry=True,
                   contract={"runtime_invariants": {"inference_only": True}},
                   required_numerical_contracts={o["op"]: contracts[o["op"]] for o in operations},
                   activation_buffers={k: {"shape": b["shape"]} for k, b in buffers.items()}, activation_bindings={k: k for k in buffers},
                   native_entry={"function": "ck_codec_replay",
                                 "params": [{"c_type": "uint8_t *", "name": "arena"},
                                            {"c_type": "size_t", "name": "arena_bytes"}],
                                 "arena": {"pointer": "arena", "bytes": "arena_bytes"}},
                   sequence=["component"], block_types={"component": {
                       "sequence": ["header", "body", "footer"], "header": [],
                       "body": {"type": "dense", "ops": operations}, "footer": []}})
    path = tmp_path / "circuit.json"
    path.write_text(json.dumps(circuit))
    source = {"config": {"model": circuit["name"], "arch": circuit["name"],
                         "num_layers": 1, "embed_dim": 3, "num_heads": 1,
                         "num_kv_heads": 1, "head_dim": 3, "intermediate_size": 3,
                         "context_length": 1, "max_seq_len": 1, "vocab_size": 1},
              "entries": [], "quant_summary": {}, "template": circuit}
    source["config"]["activation_buffer_dtypes"] = {k: b["dtype"] for k, b in buffers.items()}
    layout, calls, library, loaded, function = compile_native_graph(tmp_path, source, path)
    assert not calls["errors"]
    assert [o["function"] for o in calls["operations"]] == [o["kernel"] for o in operations]
    size = layout["memory"]["arena"]["total_size"]
    raw = (ctypes.c_uint8 * (size + 63))()
    arena = (ctypes.c_uint8 * size).from_buffer(raw, (-ctypes.addressof(raw)) & 63)
    function.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    types = {"fp32": np.float32, "u8": np.uint8, "i32": np.int32}
    x = {b["name"]: np.ndarray(buffers[b["name"]]["shape"], types[buffers[b["name"]]["dtype"]],
                               buffer=arena, offset=b["abs_offset"])
         for b in layout["memory"]["activations"]["buffers"] if b["name"] in buffers}
    x["a"][:] = x["u"][:] = np.arange(256)
    x["types"][:] = np.arange(4)
    rng = np.random.default_rng(72)
    for key in ("coeff", "shifts", "window"):
        x[key][:] = rng.integers(-12, 13, len(x[key]))
    for key in ("history", "side"):
        x[key][:] = rng.standard_normal(len(x[key]))
    assert function(arena, size) == 0
    # FFmpeg reference for all 256 codewords of each law.
    for k, digest in (("al", "e04788d110e58ff8c70c93b8480190d973e3b67876b6119abbaec766cc75c174"),
                      ("ul", "3dab54339e520bb2c924826e3b72a917a2b612e9fd12fc867500f1d983a75827")):
        assert hashlib.sha256((x[k]*32768).astype("<i2").tobytes()).hexdigest() == digest
    mono = (x["al"] + x["ul"]) / 2
    np.testing.assert_array_equal(x["mono"], mono)
    expected = np.sign(mono) * np.floor(np.abs(mono)*32768 + .5)
    np.testing.assert_array_equal(x["pcm"].view("<i2"), expected)
    coeff = x["coeff"].astype(float)
    freq = (np.sign(coeff)*np.abs(coeff)**(4/3)*2**(x["shifts"]/4)).astype("f")
    np.testing.assert_allclose(x["spectrum"], freq, rtol=2e-6)
    filtered = freq.reshape(32, 18).copy()
    angles = np.arctan([-.6, -.535, -.33, -.185, -.095, -.041, -.0142, -.0037])
    a, b = filtered[:-1, -1:-9:-1], filtered[1:, :8]
    a[:], b[:] = a*np.cos(angles)-b*np.sin(angles), b*np.cos(angles)+a*np.sin(angles)
    np.testing.assert_allclose(x["filtered"], filtered.ravel(), atol=1e-5)
    for key, sign in (("left", 1), ("right", -1)):
        np.testing.assert_allclose(x[key], (filtered.ravel()+sign*x["side"])/np.sqrt(2), atol=1e-5)
    window = x["window"].reshape(16, 32)
    h = x["history"].reshape(8, 4, 32)[:, [0, 3], :].reshape(16, 32)
    np.testing.assert_allclose(x["result"], (h*window).sum(axis=0)/65536, atol=1e-9)
    expected = x["left"].reshape(32, 18).T.copy()
    expected[1::2, 1::2] *= -1
    np.testing.assert_array_equal(x["inverted"], expected.ravel())
    rows, cols = np.indices((64, 32))
    np.testing.assert_allclose(x["synth"].reshape(64, 32),
                               np.cos(np.pi*(rows+16)*(2*cols+1)/64), atol=1e-7)
    long = np.sin(np.pi*(np.arange(36)+.5)/36)
    short = np.sin(np.pi*(np.arange(12)+.5)/12)
    start = np.r_[long[:18], np.ones(6), short[6:], np.zeros(6)]
    for block, win in enumerate((long, start, short, start[::-1])):
        n = len(win)//2
        row, col = np.indices((2*n, n))
        ref = win[:, None]*np.cos(np.pi*(row+.5+n/2)*(col+.5)/n)
        np.testing.assert_allclose(x["basis"].reshape(4, 648)[block, :ref.size], ref.ravel(), atol=1e-7)
