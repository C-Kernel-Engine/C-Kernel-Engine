import pytest

from version.v8.scripts.check_gradient_gate_v8 import check


def test_reject_incomplete_green_report(tmp_path):
    inventory = tmp_path / "required"
    report = tmp_path / "results.xml"
    inventory.write_text('{"suite::backward": []}')
    case = '<testcase classname="suite" name="backward">{}</testcase>'
    for content in ("", case.format("<skipped/>"), case.format("") * 2,
                    case.format("<error/>"), case.format("<failure/>")):
        report.write_text(f"<testsuite>{content}</testsuite>")
        with pytest.raises(ValueError):
            check(report, inventory)
    report.write_text(f"<testsuite>{case.format('')}</testsuite>")
    assert check(report, inventory) == 1
    inventory.write_text('{"suite::backward": ["layer.0.wq"]}')
    with pytest.raises(ValueError, match="missing gradient probes"):
        check(report, inventory)
    invalid = """<properties><property name="gradient.layer.0.wq"
        value='{"analytic":1,"numerical":2,"absolute_error":1,"tolerance":2}'/>
        </properties>"""
    report.write_text(f"<testsuite>{case.format(invalid)}</testsuite>")
    with pytest.raises(ValueError, match="invalid directional gradient"):
        check(report, inventory)
