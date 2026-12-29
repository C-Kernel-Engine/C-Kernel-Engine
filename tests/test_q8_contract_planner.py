import math
import subprocess

import pytest

from version.v8.scripts.performance_planner_v8 import (
    q8_decision, q8_estimate, q8_fit, q8_header, q8_work,
)


def test_geometry_and_fit_are_order_independent():
    work = q8_work(128, 10240, 5120, 8, 4)
    assert work['weight_bytes'] == 10240 * 160 * 34
    assert work['panels'] == 32
    assert work['panel_weight_bytes'] == 32 * work['weight_bytes']
    rows = [(q8_work(m, 1024, 5120, 8, 4), m * 0.0001) for m in [32, 64, 128]]
    rates = q8_fit(rows)
    assert rates == q8_fit(rows[::-1])
    assert q8_estimate(rows[0][0], rates)['seconds'] == pytest.approx(rows[0][1])
    with pytest.raises(ValueError):
        q8_fit(rows + rows[:1])
    with pytest.raises(ValueError):
        q8_fit(rows + [(q8_work(256, 1024, 5120, 4, 4), .1)])


def test_ranking_error_and_numerical_contract_veto():
    times = dict(pair=[2.]*12, wide=[1.]*12)
    prediction = dict(pair=2., wide=1.)
    assert q8_decision(prediction, times, True)['selected'] == 'wide'
    assert q8_decision(prediction, times, False)['selected'] == 'pair'
    assert q8_decision(dict(pair=2., wide=.5), times, True)['selected'] == 'pair'
    times['wide'][1::2] = [1.99]*6
    assert q8_decision(prediction, times, True)['selected'] == 'pair'
    for bad in [math.nan, 0., True]:
        with pytest.raises(ValueError):
            q8_decision(dict(pair=bad, wide=1.), times, True)


def test_compiled_lookup_requires_the_exact_shape_and_thread_count(tmp_path):
    route = (128, 10240, 5120, 8)
    with pytest.raises(ValueError):
        q8_header([route, route])
    source = q8_header([route]) + """
int main(void) {
    return !ck_q8_wide_v1(128,10240,5120,8) || ck_q8_wide_v1(128,10240,5120,4)
           || ck_q8_wide_v1(127,10240,5120,8) || ck_q8_wide_v1(128,1024,5120,8);
}
"""
    exe = tmp_path / 'check'
    subprocess.run(['cc', '-x', 'c', '-', '-o', str(exe)], input=source, text=True, check=True)
    subprocess.run([str(exe)], check=True)


def test_fit_never_borrows_rates_across_cache_domains():
    from version.v8.scripts.performance_planner_v8 import q8_cache_band, q8_cache_fit
    cache = 32 * 1024**2
    rows = [(q8_work(128, n, 5120, 8, 4), n*1e-6) for n in (512, 1024, 2048, 6144, 10240)]
    assert [q8_cache_band(w, cache) for w, _ in rows] == [
        'resident', 'resident', 'resident', 'boundary', 'streaming']
    assert set(q8_cache_fit(rows, cache)) == {'resident'}
    with pytest.raises(ValueError):
        q8_cache_band(rows[0][0], 0)


def test_columns_interpolate_only_inside_a_single_cache_band():
    from version.v8.scripts.performance_planner_v8 import q8_column_forecast
    points = {96: dict(four=10., eight=7.), 160: dict(four=14., eight=9.)}
    shape = (128, 128, 5120)
    assert q8_column_forecast(shape, 8, 2**20, points) == dict(four=12., eight=8.)
    for invalid in [(128, 96, 5120), (127, 128, 5120), (128, 127, 5120)]:
        with pytest.raises(ValueError):
            q8_column_forecast(invalid, 8, 2**20, points)
    with pytest.raises(ValueError):
        q8_column_forecast(shape, 8, 700000, points)
    for value in [False, -1., math.inf, math.nan]:
        with pytest.raises(ValueError):
            q8_column_forecast(shape, 8, 2**20, {**points, 96: dict(four=value, eight=7.)})


def test_columns_header_is_closed_and_deterministic(tmp_path):
    from version.v8.scripts.performance_planner_v8 import q8_column_header
    routes = [(128, 10240, 5120, 8), (512, 48, 5120, 8)]
    header = q8_column_header(routes)
    assert header == q8_column_header(reversed(routes))
    for bad in [routes*2, [(128, 12, 5120, 8)], [(120, 48, 5120, 8)]]:
        with pytest.raises(ValueError):
            q8_column_header(bad)
    source = header + """
int main(void) {
    return !ck_q8_octets_v1(128,10240,5120,8) || ck_q8_octets_v1(128,10240,5120,4)
           || ck_q8_octets_v1(127,10240,5120,8) || ck_q8_octets_v1(128,48,5120,8);
}
"""
    exe = tmp_path / 'check'
    subprocess.run(['cc', '-x', 'c', '-', '-o', str(exe)], input=source, text=True, check=True)
    subprocess.run([str(exe)], check=True)


def test_m4n8_signed_correction_and_bounds():
    import ctypes as ct
    import numpy as np
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'build/libckernel_engine.so'
    if not path.exists() or not hasattr(lib := ct.CDLL(str(path)), 'ck_q8_try_m4n8'):
        pytest.skip('requires native VNNI provider')
    op = lib.ck_q8_try_m4n8
    op.argtypes = [ct.c_void_p]*4 + [ct.c_int]*2
    op.restype = ct.c_int
    rng = np.random.default_rng(1536)
    for n, k in [(8, 32), (16, 256), (48, 5120)]:
        blocks = rng.integers(-128, 128, (4+n, k//32, 34), dtype=np.int8)
        blocks[:, :, :2].view(np.float16)[:] = 1/16
        blocks[:, :, 2:4] = [-128, 127]
        a, w = blocks[:4], blocks[4:]
        x = blocks[:, :, 2:].astype(np.float64).reshape(4+n, k)/16
        bias = np.arange(n, dtype=np.float32)
        result = np.full(4*n+2, np.nan, np.float32)
        args = (a.ctypes.data, w.ctypes.data, bias.ctypes.data, result[1:].ctypes.data)
        assert op(*args, n-1, k) == op(*args, n, k-1) == 0
        assert np.isnan(result).all()
        assert op(*args, n, k) == 1
        assert np.isnan(result[[0, -1]]).all()
        np.testing.assert_array_equal(result[1:-1].reshape(4,n), x[:4] @ x[4:].T + bias)
