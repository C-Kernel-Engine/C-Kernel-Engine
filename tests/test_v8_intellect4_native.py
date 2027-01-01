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
        # The native request must run from the checked object without a library lookup.
        (tmp_path / "generated.so").unlink()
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


def test_generated_request_owns_feedback_and_cache():
    graph, config, _ = decoder(129)
    ops = graph["block_types"]["block"]["body"]["ops"]
    assert graph["state_transitions"] == {f"l{i}_cache": f"l{i}_candidate" for i in range(43)}
    assert ops[-1]["kernel"] == "audio_argmax_last_row_checked_f32"
    assert ops[-1]["graph_slots"]["inputs"] == {"values": "logits"}
    assert graph["request"]["prediction"] == ops[-1]["graph_slots"]["outputs"]["index"]
    assert config["activation_buffer_dtypes"][graph["request"]["prediction"]] == "i32"


def test_generated_request_transaction(tmp_path):
    """A failed second step must leave the previous cache and output intact."""
    from version.v8.scripts.codegen_mapped_request_v8 import resident_source
    import pytest

    bindings = dict(token="tok", position="pos", logits="rows", prediction="selected", iota=["ids"])
    graph = dict(
        native_entry=dict(function="fixture_step"),
        request=bindings,
        state_transitions={"prior": "candidate"},
    )
    names = ["tok", "pos", "selected", "ids", "rows", "prior", "candidate"]
    specs = [(1, "i32"), (1, "i32"), (1, "i32"), (2, "i32"), (3, "fp32"), (1, "fp32"), (1, "fp32")]
    slots = {
        k: dict(abs_offset=16 * i, size=4 * n, dtype=d)
        for i, (k, (n, d)) in enumerate(zip(names, specs))
    }
    graph["activation_buffers"] = {k: dict(shape=[n]) for k, (n, _) in zip(names, specs)}
    graph["block_types"] = {
        "block": {
            "body": {
                "ops": [
                    dict(
                        graph_slots=dict(
                            inputs={k: "external:" + k for k in ("tok", "pos", "ids", "prior")},
                            outputs={k: k for k in ("rows", "candidate")},
                        )
                    ),
                    dict(
                        graph_slots=dict(inputs={"values": "rows"}, outputs={"index": "selected"})
                    ),
                ]
            }
        }
    }

    def source():
        return resident_source(graph, slots, 112, 0, [1], 3, 3)

    generated = source()
    (tmp_path / "probe.c").write_text(
        generated
        + r"""
#include <assert.h>
static int fault;
int fixture_step(uint8_t *a, size_t size) {
    int32_t t, token, id;
    memcpy(&t,a+16,4);memcpy(&token,a,4);memcpy(&id,a+52,4);
    assert(size==112 && id==1 && token==(t?2:1));
    float prior; memcpy(&prior,a+80,4); assert(prior==t);
    float next=prior+1;memcpy(a+96,&next,4);
    int32_t selected=(fault==2 && t==1)?3:2;
    memcpy(a+32,&selected,4);
    return fault==1 && t==1;
}
int main(void){
    for(fault=0;fault<=2;fault++){
        uint8_t arena[112]={0};
        int rc=ck_generated_request(arena,sizeof arena);
        float state;memcpy(&state,arena+80,4);
        assert(fault?(rc!=0 && state==1):(rc==0 && state==3));
    }
}
"""
    )
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "probe.c", "-o", "probe"],
        cwd=tmp_path,
        check=True,
    )
    run = subprocess.run([tmp_path / "probe"], capture_output=True, check=True)
    assert len(run.stdout) == (3 + 1 + 1) * 3 * 4
    for key, attr, value in [
        ("rows", "size", 11),
        ("selected", "dtype", "fp32"),
        ("prior", "abs_offset", 96),
    ]:
        old = slots[key][attr]
        slots[key][attr] = value
        with pytest.raises(ValueError):
            source()
        slots[key][attr] = old
    selector = graph["block_types"]["block"]["body"]["ops"][-1]
    selector["graph_slots"]["inputs"]["values"] = "candidate"
    with pytest.raises(ValueError, match="declared logits"):
        source()
    selector["graph_slots"]["inputs"]["values"] = "rows"
    graph["state_transitions"].clear()
    with pytest.raises(ValueError):
        source()
