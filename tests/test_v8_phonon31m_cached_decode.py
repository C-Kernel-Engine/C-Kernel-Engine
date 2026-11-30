"""Check bounded generated Phonon cache continuation against full prefill."""

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_text_backbone import build_circuit, build_decode


def test_cached_positions_match_full_and_recover(tmp_path):
    width, heads, inner, layers, capacity = 12, 3, 17, 2, 7
    shape = {"width": width, "heads": heads, "inner": inner, "layers": layers}
    full, full_config, schema = build_circuit(capacity, **shape)
    decode, decode_config, decode_schema = build_decode(capacity, **shape)
    assert schema == decode_schema
    rng = np.random.default_rng(661)
    weights = {name: rng.standard_normal(sizes, dtype=np.float32) * np.float32(0.2)
               for name, (sizes, _) in schema.items()}
    inputs = rng.standard_normal((capacity, width), dtype=np.float32)
    phase = np.arange(capacity, dtype=np.float32)[:, None] * np.array([1.0, .01], dtype=np.float32)
    cosine, sine = np.cos(phase), np.sin(phase)

    def compile_entry(name, graph, config):
        work = tmp_path / name
        work.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(work, graph, weights, schema, source_config=config)
        return run, arena, view

    frun, fa, fv = compile_entry("full", full, full_config)
    fv("input")[:] = inputs
    fv("cosine")[:], fv("sine")[:] = cosine, sine
    for pos in range(capacity):
        fv("ranges", np.int32)[pos] = [0, pos + 1, pos + 1, pos + 1]
    assert frun(fa, len(fa)) == 0
    drun, da, dv = compile_entry("decode", decode, decode_config)

    for layer in range(layers):
        for source, target in (("rotated_k", "cache_k"), ("v", "cache_v")):
            dv(f"l{layer}_{target}")[:, :3, :] = fv(f"l{layer}_{source}").reshape(capacity, heads, -1)[:3].transpose(1, 0, 2)
    for pos in range(3, capacity):
        dv("input")[:] = inputs[pos]
        dv("cosine")[:], dv("sine")[:] = cosine[pos], sine[pos]
        dv("slot", np.int32)[:] = capacity
        cache = dv("l0_cache_k").copy()
        assert drun(da, len(da)) != 0
        np.testing.assert_array_equal(dv("l0_cache_k"), cache)
        dv("slot", np.int32)[:] = pos
        assert drun(da, len(da)) == 0
        for output in ("condition", "eos"):
            np.testing.assert_allclose(dv(output)[0], fv(output)[pos], atol=2e-6, rtol=1e-6)
