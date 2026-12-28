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
