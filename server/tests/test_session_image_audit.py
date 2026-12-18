"""The machine trace must prove dispatch, early exit and a complete recovery."""

import pytest

from server.session_image_audit import reconcile, sites

CALLS = [
    {"function": "project", "provider": "linear"},
    {"function": "project", "provider": "linear_no_bias"},
]
ASM = """
0000000000001000 <encode>:
    1000:   call   1340 <project>
    1005:   test   %eax,%eax
    1007:   call   1340 <project>
    100c:   ret
"""
OFFSETS = [(5, 0x340), (12, 0x340)]
TRACE = OFFSETS + OFFSETS[:1] + OFFSETS


def test_return_addresses_distinguish_providers_with_a_shared_symbol():
    assert sites(ASM, "encode", CALLS) == OFFSETS
    counts = reconcile(CALLS, OFFSETS, TRACE)
    assert counts["observed"] == counts["planned"] == {"linear": 1, "linear_no_bias": 1}


@pytest.mark.parametrize("source", [
    ASM.replace("1340 <project>", "*%rax", 1),
    ASM.replace("project", "other", 1),
    ASM.replace("1007:   call", "1006:   call 1340 <project>\n    1007:   call"),
    ASM.replace("encode", "unexpected"),
])
def test_unrecognized_native_code_is_not_evidence(source):
    with pytest.raises(ValueError):
        sites(source, "encode", CALLS)


@pytest.mark.parametrize("trace", [
    [],
    TRACE[:-1],
    OFFSETS * 3,
    OFFSETS[::-1] + TRACE[2:],
    [(5, 0x350)] + TRACE[1:],
    TRACE[:3] + OFFSETS[::-1],
])
def test_missing_extra_reordered_or_wrong_target_rejected(trace):
    with pytest.raises(ValueError):
        reconcile(CALLS, OFFSETS, trace)
