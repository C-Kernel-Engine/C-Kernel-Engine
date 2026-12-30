import json

import numpy as np
import pytest

from version.v8.scripts.compare_routed_decode_v8 import compare


def request(folder, prompt, rows, ids, predictions):
    folder.mkdir(exist_ok=True)
    tokens = prompt.copy()
    records = []
    for t, (x, prediction) in enumerate(zip(rows, predictions, strict=True)):
        x = np.array(x, dtype="<f4")
        x.tofile(folder / f"{t}.f32")
        records.extend(
            [
                dict(step=t, layer=0, ids=[]),
                dict(step=t, layer=1, ids=ids),
                dict(step=t, token=tokens[t], next_id=prediction),
            ]
        )
        if t >= len(prompt) - 1:
            tokens.append(prediction)
    records.append(dict(prompt=prompt, tokens=tokens))
    log = folder / "run.log"
    log.write_text("\n".join(map(json.dumps, records)))
    return log, folder


def test_teacher_forcing_and_divergence(tmp_path):
    a = request(tmp_path / "ref", [0, 2], [[0, 1, 0], [0, 2, 0]], [4, 7], [1, 1])
    b = request(tmp_path / "test", [0], [[0, 1, 2], [0, 2, 0]], [7, 8], [2, 1])
    first, second = compare(*a, *b, top_k=2)["steps"]
    assert (
        first["retained_experts"] == 1 and first["kl_reference_to_candidate_nats"] > 0
    )
    assert second["candidate_id"] == second["reference_id"] == 1
    assert second["kl_reference_to_candidate_nats"] == 0
    bad = request(tmp_path / "test", [0], [[0, 1, 0], [0, 2, 0]], [7, 8], [1, 1])
    with pytest.raises(ValueError, match="history at step 1"):
        compare(*a, *bad, top_k=2)


def test_corrupt_routed_evidence(tmp_path):
    a = request(tmp_path / "ref", [0], [[0, 1, 0]], [0, 1], [1])
    bad = request(tmp_path / "test", [0], [[0, 1, 0]], [0, 0], [1])
    with pytest.raises(ValueError, match="expert group"):
        compare(*a, *bad, top_k=2)
    bad = request(tmp_path / "test", [0], [[0, 1, 0]], [2, 3], [1])
    path = bad[1] / "0.f32"
    np.array([0, 0, 1], dtype="<f4").tofile(path)
    with pytest.raises(ValueError, match="prediction"):
        compare(*a, *bad, top_k=2)
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="vocabulary"):
        compare(*a, *bad, top_k=2)


def test_kl_is_stable_and_directional():
    from version.v8.scripts.compare_routed_decode_v8 import kl_divergence
    import math

    x = [10000.0, 10000.0]
    y = [0.0, math.log(3.0)]
    assert kl_divergence(x, y) == pytest.approx(0.5 * math.log(4.0 / 3.0))
    assert kl_divergence(y, x) == pytest.approx(
        0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    )
    assert kl_divergence(x, [0.0, 0.0]) == 0.0
