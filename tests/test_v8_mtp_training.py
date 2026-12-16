from pathlib import Path

import numpy as np
import pytest

from tests.mtp_training_fixture import DraftHead, Trainer, initialize

ENGINE = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"


def test_generated_training(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(23)
    table = rng.normal(size=(19, 16)).astype(np.float32)
    before = table.copy()
    x = rng.normal(size=(5, 16)).astype(np.float32)
    ids = np.arange(5, dtype=np.int32)
    y = ids + 3
    weights = initialize(16, 8, 42)
    head = DraftHead(tmp_path / "train", 5, table, weights, ENGINE)
    trainer = Trainer(tmp_path / "generated", 5, table, weights, ENGINE)
    w = {
        k: torch.tensor(v, dtype=torch.double, requires_grad=True)
        for k, v in weights.items()
    }

    def linear(z, k):
        return torch.nn.functional.linear(z, w[k + ".weight"], w[k + ".bias"])

    inp = torch.tensor(np.hstack([x, table[ids]]), dtype=torch.double)
    z = linear(torch.nn.functional.gelu(linear(inp, "down")), "up") + torch.tensor(x)
    logits = z @ torch.tensor(table, dtype=torch.double).T
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y, dtype=torch.long))
    loss.backward()
    value = trainer.train_step(x, ids, y, 0.01)
    grad = trainer.snapshot(gradient=True)
    np.testing.assert_allclose(head.predict(x, ids), logits.detach().numpy(), atol=5e-6)
    assert abs(value - loss.item()) < 3e-6
    for k, v in w.items():
        np.testing.assert_allclose(grad[k], v.grad.numpy(), atol=5e-6)
    updated = trainer.snapshot()
    torch.optim.AdamW(w.values(), lr=0.01, weight_decay=0).step()
    for k, v in w.items():
        np.testing.assert_allclose(updated[k], v.detach().numpy(), atol=5e-6)
    for _ in range(80):
        trainer.train_step(x, ids, y, 0.02)
    trained = trainer.snapshot()
    np.testing.assert_array_equal(table, before)
    np.savez(tmp_path / "draft.npz", **trained)
    with np.load(tmp_path / "draft.npz") as saved:
        replay = DraftHead(tmp_path / "replay", 1, table, dict(saved), ENGINE)
    for i in range(len(y)):
        assert replay.predict(x[i : i + 1], ids[i : i + 1]).argmax() == y[i]
    with pytest.raises(ValueError):
        trainer.train_step(x, ids, y + 19, 0.1)


def test_shift_and_boundaries():
    from tests.train_qwen_mtp_pilot import rows

    ids = np.array([1, 2, 3, 4, 5], np.int32)
    hidden = np.arange(12, dtype=np.float32).reshape(3, 4)
    x, anchors, labels = rows(ids, hidden, ids[2:], 2, 5, 6, 4)
    np.testing.assert_array_equal(x, hidden[:2])
    np.testing.assert_array_equal(anchors, [3, 4])
    np.testing.assert_array_equal(labels, [4, 5])
    for eos, replay in [(4, ids[2:]), (5, ids[1:4])]:
        with pytest.raises(ValueError):
            rows(ids, hidden, replay, 2, eos, 6, 4)
    with pytest.raises(ValueError):
        rows(ids, hidden[:-1], ids[2:], 2, 5, 6, 4)


def test_greedy_rejection_eos_and_budget():
    import ctypes

    from tests.compare_qwen_mtp_pilot import lookup
    from tests.replay_trained_qwen_mtp import generate
    from tests.train_qwen_mtp_pilot import verify

    lib = ctypes.CDLL(str(ENGINE))
    scores = np.eye(10, dtype=np.float32)

    def target(history):
        assert history[:-1] == list(range(len(history) - 1))
        return scores[history], scores[np.arange(1, len(history) + 1)]

    def commit(s, t):
        return verify(lib, s, t)

    def draft(h, anchor):
        assert h.argmax() == anchor - 1
        return 9 if anchor == 1 else anchor + 1

    assert generate([0], 6, 4, target, draft, commit) == ([1, 2, 3, 4], 1, 2)
    assert generate([0], 6, 1, target, draft, commit) == ([1], 0, 0)
    assert generate([0], 3, 9, target, draft, commit) == ([1, 2, 3], 0, 1)
    assert lookup([1, 2, 3, 1, 2]) == 3
    assert lookup([1, 2, 3]) is None


def test_split_and_artifact_identity(tmp_path):
    import json

    from tests.capture_qwen_mtp_teacher import PINNED_HASHES, PROMPTS, REVISION
    from tests.train_qwen_mtp_pilot import load

    manifest = {
        "hashes": PINNED_HASHES,
        "eos": 248044,
        "reference_revision": REVISION,
        "tap": "last_hidden_state",
        "precision": "BF16",
        "template": "raw",
        "requests": [{"group": g, "split": s, "prompt": p} for s, g, p in PROMPTS],
        "table_sha256": "0" * 64,
    }
    path = tmp_path / "manifest.json"
    manifest["requests"][-1]["split"] = "train"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source split"):
        load(tmp_path)
    manifest["requests"][-1]["split"] = "test"
    path.write_text(json.dumps(manifest))
    (tmp_path / "table.npy").write_bytes(b"wrong table")
    with pytest.raises(ValueError, match="vocabulary"):
        load(tmp_path)


def test_accepted_pair_reuses_bonus():
    from tests.replay_trained_qwen_mtp import generate

    calls = []
    scores = np.eye(8, dtype=np.float32)

    def target(history):
        calls.append(list(history))
        return scores[history], scores[np.array(history) + 1]

    tokens, accepted, attempts = generate(
        [0],
        5,
        7,
        target,
        lambda h, t: t + 1,
        lambda row, token: (int(row.argmax() == token), int(row.argmax())),
    )
    assert tokens == [1, 2, 3, 4, 5] and accepted == attempts == 2
    assert calls == [[0], [0, 1, 2], [0, 1, 2, 3, 4]]


def test_training_requires_generated_step(tmp_path, monkeypatch):
    """Independent of Torch. Reject skipped work and any fallback on native failure."""
    table = np.eye(16, dtype=np.float32)
    trainer = Trainer(tmp_path / "training", 2, table, initialize(16, 8, 3), ENGINE)
    trace = [row["kernel_id"] for row in trainer.report["backward_op_trace"]]
    assert trace.count("linear_rows_backward_train_f32") == 2
    assert trace.count("gelu_erf_backward_checked_f32") == 1
    assert trace.count("softmax_cross_entropy_loss") == 1
    assert trace.count("add_rows_backward_train_f32") == 1
    assert trainer.report["forward_ops"] == 5
    ids = np.arange(2, dtype=np.int32)
    batch = table[:2], ids, ids + 1, 0.001
    native = trainer.lib.ck_train_step_ex
    calls = []

    def invoke(*args):
        calls.append(1)
        return native(*args)

    monkeypatch.setattr(trainer.lib, "ck_train_step_ex", invoke)
    trainer.train_step(*batch)
    assert len(calls) == trainer.lib.ck_train_get_opt_step() == 1
    before = trainer.snapshot()
    monkeypatch.setattr(trainer.lib, "ck_train_step_ex", lambda *args: -1)
    with pytest.raises(RuntimeError, match="generated training failed"):
        trainer.train_step(*batch)
    assert trainer.lib.ck_train_get_opt_step() == 1
    for k, value in trainer.snapshot().items():
        np.testing.assert_array_equal(value, before[k])
