"""Bounded FP32 generated-C coverage for the mixed-prefix notebook vocabulary."""

from itertools import pairwise, product

import numpy as np
import pytest

from tests.test_mixed_prefix_v8 import audit
from version.v8.examples.mixed_agreement import BLOCKS, Model
from version.v8.scripts.mixed_prefix_v8 import declare, initialize


pytestmark = pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP:RuntimeWarning")


# The four successive differences modulo 4 are 0, 1, 2 and 3.
# Rotating the labels covers every directed pair once, including self-pairs.
SCHEDULES = [
    tuple(BLOCKS[(start + offset) % 4] for offset in (0, 0, 1, 3, 2))
    for start in range(4)
]


def test_complete_ordered_pairs():
    assert sorted(BLOCKS) == ["delta", "full", "gqa", "window"]
    assert sorted(pair for row in SCHEDULES for pair in pairwise(row)) == sorted(
        product(BLOCKS, repeat=2)
    )


@pytest.mark.parametrize("blocks", SCHEDULES, ids=["-".join(row) for row in SCHEDULES])
@pytest.mark.parametrize("tied", [False, True], ids=["independent", "tied"])
def test_generated_block_pairs(tmp_path, blocks, tied):
    # Revisit the same weight slot or give the repeated block its own.
    # Both visits must have independent activations and recurrent state.
    if tied:
        graph = declare(blocks[1:], [0, 0, 1, 2, 3])
    else:
        graph = declare(blocks, list(range(len(blocks))))
    audit(tmp_path, graph, initialize(graph))


def test_tied_full_block_training(tmp_path):
    from tests.mixed_agreement_reference import verify

    model = Model(tmp_path)
    before = {name: value.copy() for name, value in model.weights.items()}
    history = model.train(1)
    assert history[-1]["step"] > 0
    assert verify(tmp_path)["tensors"] == len(before)
    for name, value in model.weights.items():
        assert np.isfinite(value).all(), name
        assert (value != before[name]).any(), name
