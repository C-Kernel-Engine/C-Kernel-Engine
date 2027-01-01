from version.v8.scripts.cachegrind_artifacts_v8 import (
    derive_metrics, parse_annotate_totals, parse_top_functions,
)


def test_cachegrind_full_event_order():
    counts = '1,000 (100.0%) 5 2 100 20 10 50 10 5 700 1 30 2'
    text = f"""Events shown: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw Bc Bcm Bi Bim
{counts} PROGRAM TOTALS
-- File:function summary
{counts} kernel (clone)
-- Function:file summary
{counts} extra"""
    totals = parse_annotate_totals(text)
    assert totals == dict(Ir=1000, Dr=100, Dw=50, D1mr=20, LLmr=10, D1mw=10, LLmw=5)
    assert derive_metrics(totals)['d1_miss_rate'] == 0.2
    assert parse_top_functions(text) == [{'function': 'kernel (clone)', **totals}]


def test_filtered_and_legacy_columns():
    line = '7 6 5 4 3 2 1 PROGRAM TOTALS'
    assert parse_annotate_totals(line)['Ir'] == 7
    assert parse_annotate_totals('Events shown: Dr Dw Ir D1mr D1mw LLmr LLmw\n' + line)['Ir'] == 5
    assert not parse_annotate_totals('Events shown: Ir I1mr ILmr Dr D1mr DLmr Dw\n' + line)
    assert not parse_annotate_totals('8 ' + line)
