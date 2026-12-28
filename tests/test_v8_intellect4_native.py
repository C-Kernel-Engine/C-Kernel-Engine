"""Weight-free tests for the production token graph and its native host."""

import subprocess
import tempfile
from math import prod

import numpy as np

from version.v8.scripts.intellect4_checkpoint import build
from version.v8.scripts.intellect4_native import decoder, gguf, V
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_stream_readout(tmp_path):
    graph, config, _ = decoder(1)
    ops = graph["block_types"]["block"]["body"]["ops"]
    scale, head = [next(node for node in ops if node["id"] == name) for name in ("l0_attn_mix", "head")]
    graph["block_types"]["block"]["body"]["ops"] = [scale, head]
    sizes = dict(streams=16384, projection=24, readout=4, l0_attn_mix=24, head=4096)
    graph["activation_buffers"] = {k: dict(shape=[1, n]) for k, n in sizes.items()}
    graph["activation_bindings"] = {k: k for k in sizes}
    config["activation_buffer_dtypes"] = dict.fromkeys(sizes, "fp32")
    for op, k in zip((scale, head), ("projection", "readout")):
        op["graph_slots"]["inputs"] = dict(streams="external:streams", mix="external:" + k)
    weights = {
        "output_hc_scale.weight": np.array([1.25], "f"),
        "output_hc_base.weight": np.arange(4, dtype="f"),
    }
    schema = {k: (list(v.shape), "F32") for k, v in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, schema, source_config=config
    )
    rng = np.random.default_rng(43)
    for k in ("streams", "projection", "readout"):
        view(k)[:] = rng.normal(size=sizes[k])
    assert run(arena, len(arena)) == 0
    x = view("streams").astype(float).reshape(4, -1)
    rms = np.sqrt((x * x).mean() + 1e-6)
    np.testing.assert_array_equal(
        view("l0_attn_mix"), (view("projection").astype(float) / rms).astype("f")
    )
    z = view("readout").astype(float) * 1.25 / rms + np.arange(4)
    np.testing.assert_allclose(view("head"), (1 / (1 + np.exp(-z)) + 1e-6) @ x, atol=1e-6)
    for k, out in [("readout", "head"), ("projection", "l0_attn_mix")]:
        view(out).fill(73)
        view(k)[0, -1] = np.nan
        assert run(arena, len(arena)) != 0
        assert np.all(view(out) == 73)
        view(k).fill(0)


def test_production_layout(tmp_path):
    graph, config, schema = decoder(9)
    offset = 4096
    entries = []
    for k, (shape, dt) in schema.items():
        size = prod(shape) * {"I8": 1, "F32": 4, "I32": 4}.get(dt, 0)
        if not size:
            size = prod(shape[:-1]) * gguf.ggml_row_bytes(getattr(gguf, "GGML_TYPE_" + dt), shape[-1])
        entries.append(dict(name=k, shape=shape, dtype=dt, size=size, file_offset=offset))
        offset += (size + 63) // 64 * 64
    assert len(entries) == 1462 and offset > 2**36
    # The invalid ID fails before any table access. No model-sized allocation or file.
    with tempfile.TemporaryFile() as f:
        f.truncate(4096)
        build(tmp_path, graph, config, entries, [(f.fileno(), 0, 4096)], [V], 9)
        result = subprocess.run([tmp_path / "run"], pass_fds=[f.fileno()], capture_output=True)
        assert result.returncode == 3 and b"step 0 failed" in result.stderr
        assert not result.stdout


def test_history(tmp_path):
    from version.v8.scripts.intellect4_history import record, history

    db = tmp_path / "runs.sqlite3"
    sample = dict(seconds=2, cpu=12, read_blocks=0, rss_kib=200)
    for status in ("failed", "mismatch", "unchecked", "matched"):
        record(db, {"profile": "IQ2_XS"}, [sample], status)
    rows = history(db)
    assert [r["steps_per_second"] for r in rows] == [None, None, None, 0.5]
    assert rows[-1]["average_busy_cores"] == 6


def test_late_nan_in_staged_row(tmp_path):
    from tests.test_v8_q3_k_projection import graph_for
    from tests.test_v8_intellect4_precision import sample

    for fmt in ("iq2_xs", "q8_0"):
        graph, cfg, schema = graph_for(1, 256, 4096)
        (op,) = graph["block_types"]["block"]["body"]["ops"]
        op["op"] = f"linear_rows_{fmt}_checked"
        op["kernel"] = op["op"] + "_f32"
        packed = np.tile(sample(fmt)[0], 4096)
        op["params"]["call_constants"]["weight_bytes"] = packed.size
        schema["projection.weight"] = ([4096, 256], fmt.upper())
        # Corrupt the final FP16 block scale, after earlier workers can have completed.
        packed[-(74 if fmt == "iq2_xs" else 34) :][:2] = [0, 126]
        folder = tmp_path / fmt
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            folder, graph, {"projection.weight": packed}, schema, source_config=cfg
        )
        view("input").fill(1)
        view("output").fill(43)
        assert run(arena, len(arena)) != 0
        assert np.all(view("output") == 43)
