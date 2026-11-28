"""Exercise generated relative attention with cache-sized K/V and explicit visibility."""
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_attention_ranges_checked import build_runtime, put_request


def oracle(arrays, heads, kv_heads, width, scale):
    torch = pytest.importorskip("torch")
    q = torch.from_numpy(arrays["query"]).reshape(-1, heads, width).transpose(0, 1)
    k, v = (
        torch.from_numpy(arrays[name]).reshape(-1, kv_heads, width).transpose(0, 1)
        .repeat_interleave(heads // kv_heads, dim=0)
        for name in ("key", "value")
    )
    relative = torch.from_numpy(arrays["relative_key"]).reshape(-1, heads, width).permute(1, 2, 0)
    u, p = (torch.from_numpy(arrays[name]).reshape(heads, 1, width)
            for name in ("content_bias", "position_bias"))
    position = (q + p) @ relative
    # Pad and reshape like the reference. The provider indexes those rows directly.
    shifted = torch.nn.functional.pad(position, (1, 0)).reshape(heads, -1, q.shape[1])
    shifted = shifted[:, 1:].reshape(position.shape)[..., :k.shape[1]]
    mask = torch.zeros(q.shape[1], k.shape[1], dtype=torch.bool)
    for row, (first, last, other, end) in enumerate(arrays["ranges"]):
        mask[row, first:last] = True
        mask[row, other:end] = True
    scores = (((q + u) @ k.transpose(-1, -2)) * scale + shifted * scale).masked_fill(~mask, -torch.inf)
    return (scores.softmax(-1) @ v).transpose(0, 1).reshape(arrays["output"].shape).numpy()


def test_generated_rectangular_grouped_relative_attention_and_recovery(tmp_path):
    runtime = build_runtime(tmp_path, 3, 5, heads=4, kv_heads=2, head_dim=7, relative_rows=9)
    arena, arrays, invoke = put_request(runtime)
    rng = np.random.default_rng(257)
    for name in ("relative_key", "content_bias", "position_bias"):
        arrays[name][:] = rng.normal(size=arrays[name].shape)
    arrays["ranges"][:] = [[0, 2, 3, 5], [1, 4, 5, 5], [0, 0, 4, 5]]
    assert invoke(arena, len(arena)) == 0
    expected = oracle(arrays, 4, 2, 7, 0.5)
    np.testing.assert_allclose(arrays["output"], expected, atol=1e-6, rtol=1e-6)
    before = arrays["output"].copy()
    # This key is masked in rows 0 and 2 and visible in row 1.
    arrays["value"][2] += 8
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"][[0, 2]], before[[0, 2]])
    assert np.max(np.abs(arrays["output"][1] - before[1])) > 0.1
    before = arrays["output"].copy()
    saved = arrays["relative_key"][-1, -1].item()
    arrays["relative_key"][-1, -1] = np.nan
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(arrays["output"], before)
    arrays["relative_key"][-1, -1] = saved
    assert invoke(arena, len(arena)) == 0
    np.testing.assert_array_equal(arrays["output"], before)


def test_rejects_insufficient_relative_rows(tmp_path):
    runtime = build_runtime(tmp_path, 3, 5, relative_rows=6)
    arena, arrays, invoke = put_request(runtime)
    arrays["ranges"][:] = [0, 5, 5, 5]
    arrays["output"].fill(-19)
    assert invoke(arena, len(arena)) != 0
    np.testing.assert_array_equal(arrays["output"], -19)


@pytest.mark.parametrize("lookahead", [1, 6])
def test_released_cached_attention(tmp_path, lookahead):
    filename = os.environ.get("CK_NEMOTRON_ASR_RELATIVE_REFERENCE")
    if not filename or not Path(filename).is_file():
        pytest.skip("pinned released Nemotron cached-attention capture unavailable")
    with np.load(filename, allow_pickle=False) as packet:
        history = {"k": [], "v": []}
        for chunk in (0, 1):
            stem = f"lk{lookahead}_{chunk}_"
            q, relative, mask = (packet[stem + name] for name in ("q", "relative", "mask"))
            for name in history:
                history[name].append(packet[stem + name])
            folder = tmp_path / str(chunk)
            folder.mkdir()
            runtime = build_runtime(folder, len(q), mask.shape[1], heads=8, kv_heads=8,
                                    head_dim=128, scale=128 ** -0.5, relative_rows=len(relative))
            arena, arrays, invoke = put_request(runtime)
            arrays["query"][:] = q
            arrays["key"][:] = np.concatenate(history["k"])
            arrays["value"][:] = np.concatenate(history["v"])
            arrays["relative_key"][:] = relative
            arrays["content_bias"][:] = packet["bias_u"].reshape(-1)
            arrays["position_bias"][:] = packet["bias_v"].reshape(-1)
            for row, enabled in enumerate(mask):
                keys = np.flatnonzero(enabled)
                assert len(keys) and np.all(np.diff(keys) == 1)
                first, end = keys[0], keys[-1] + 1
                arrays["ranges"][row] = [first, end, end, end]
            assert invoke(arena, len(arena)) == 0
            delta = np.abs(arrays["output"] - packet[stem + "context"])
            print(f"{stem} max_abs={delta.max():.9g}")
            np.testing.assert_allclose(arrays["output"], packet[stem + "context"], atol=3e-6, rtol=1e-5)
