import shutil

import pytest

from tests.v8_coding_probe import grade


def test_unfinished_answer_is_not_compiled():
    assert grade("reverse", "```c\nvoid reverse(char *s){") == "missing_complete_block"


@pytest.mark.skipif(not shutil.which("bwrap"), reason="requires Bubblewrap")
def test_isolated_behavior():
    answer = """```c
size_t lower_bound(const int *a, size_t n, int x) {
    size_t i = 0;
    while (i < n) {
        size_t m = i + (n-i)/2;
        if (a[m] < x) i = m+1;
        else n = m;
    }
    return i;
}
```"""
    assert grade("lower_bound", answer) == "passed"
    assert grade("lower_bound", answer.replace("< x", "<= x")) == "runtime_or_wrong_result"
    assert grade("reverse", "```c\ninvalid C\n```") == "compile_failed"
