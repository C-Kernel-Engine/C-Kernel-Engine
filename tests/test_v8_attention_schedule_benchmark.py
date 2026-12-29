"""The paired measurement must reject stale output and bit-level divergence."""
import ctypes

import pytest

from benchmarks.bench_qwen38_long_attention import run_context


def paired(calls, value):
    def route(name, scalar):
        def execute(q, k, v, out, heads, kv_heads, rows, past, capacity, dim, *args):
            calls.append(name)
            if scalar is not None:
                for i in range(heads * rows * dim):
                    out[i] = ctypes.c_float(scalar)
            return 0
        return execute

    return run_context(
        None, None, lambda *args: 0, route("candidate", value),
        81, 64, 1, 1, 8, 2, ["kv4"], [(64, 1)], False,
        reference_auto=route("reference", 0.0),
    )


def test_production_pair_warms_then_alternates():
    calls = []
    result = paired(calls, 0.0)
    assert calls == ["reference", "candidate", "reference", "candidate",
                     "candidate", "reference"]
    assert result["past_tokens"] == 17
    for name in ("reference", "auto"):
        assert len(result["schedules"][name]["samples_seconds"]) == 2


@pytest.mark.parametrize("value, error", [(-0.0, "differs"), (None, "incomplete")])
def test_production_pair_fails_on_invalid_output(value, error):
    with pytest.raises(RuntimeError, match=error):
        paired([], value)
