"""Negative controls for the native projection sweep."""
import numpy as np
import pytest

from benchmarks.sweep_projection_contracts import measure, verify


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_output_and_guards_are_checked(index):
    expected = np.array([[1., 2.]])
    output = np.array([-1234567., 1., 2., -1234567.], dtype=np.float32)
    verify(output, expected)
    output[index] = np.nan
    with pytest.raises(AssertionError):
        verify(output, expected)


def test_missing_symbol_fails():
    with pytest.raises(AttributeError, match="gemm_nt_q6_k_q8_k"):
        measure(object(), "q6_k", 1, 17, 256, 1)
