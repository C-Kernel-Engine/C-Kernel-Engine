"""Released text render, native decision, and repeat/rejection acceptance."""

import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from version.v8.decision.run_karpo_text_harness import Frontend, Session


@pytest.fixture
def assets():
    path = os.environ.get("CK_KARPO_HARNESS_ASSETS")
    if not path:
        pytest.skip("set CK_KARPO_HARNESS_ASSETS to the asset specification for the real release")
    return {key: Path(value) for key, value in json.loads(Path(path).read_text()).items()}


def cases(assets):
    directory = assets["reference"]
    for i in range(2):
        capture = directory / f"request-{i}"
        yield (json.loads((capture / "report.json").read_text())["request"], capture / "markers.npz")


def test_publisher_token_ids_and_marker_escape(assets):
    frontend = Frontend(assets["checkpoint"], assets["publisher"])
    for request, packet in cases(assets):
        tokens, markers, options = frontend.prepare(request, context=512, max_questions=8)
        with np.load(packet, allow_pickle=False) as reference:
            np.testing.assert_array_equal(tokens, reference["ids"])
            np.testing.assert_array_equal(markers, reference["markers"])
            np.testing.assert_array_equal([len(group) for group in options], reference["counts"])
        literal = copy.deepcopy(request)
        literal["state"] += " This is literal text: <|fim_suffix|>."
        _, escaped, _ = frontend.prepare(literal, context=512, max_questions=8)
        assert len(escaped) == len(markers)


def test_generated_native_text_against_publisher(assets, tmp_path):
    before = set(sys.modules)
    inputs = list(cases(assets))
    with Session(assets["checkpoint"], assets["publisher"], assets["bundle"],
                 assets["weights"], tmp_path / "head", max_questions=8) as session:
        outputs = []
        for request, packet in inputs:
            result = session.decide(request)
            outputs.append(result)
            assert list(result["questions"]) == list(request["questions"])
            with np.load(packet, allow_pickle=False) as reference:
                np.testing.assert_array_equal(result["token_ids"], reference["ids"])
                np.testing.assert_array_equal(result["marker_positions"], reference["markers"])
                for i, (key, observed) in enumerate(result["questions"].items()):
                    count = int(reference["counts"][i])
                    scores = reference["scores"][i, :count]
                    probs = reference["probabilities"][i, :count]
                    actual_scores = np.array([option["score"] for option in observed["options"]])
                    actual_probs = np.array([option["probability"] for option in observed["options"]])
                    ids = [option["id"] for option in observed["options"]]
                    assert ids == session.frontend.protocol.options(request["questions"][key])[0]
                    print(key, "max raw/prob error",
                          np.max(np.abs(actual_scores - scores)), np.max(np.abs(actual_probs - probs)))
                    np.testing.assert_allclose(actual_scores, scores, rtol=0, atol=0.06)
                    np.testing.assert_allclose(actual_probs, probs, rtol=0, atol=0.001)
                    assert observed["selected"] == ids[int(probs.argmax())]
        first = inputs[0][0]
        oversized = {**first, "state": "bounded " * (session.context + 1)}
        with pytest.raises(ValueError, match="bundle capacity"):
            session.decide(oversized)
        with pytest.raises(ValueError, match="text requests only"):
            session.decide({**first, "images": ["example.jpg"]})
        assert session.decide(first) == outputs[0]
    assert {"transformers", "torch"}.isdisjoint(set(sys.modules) - before)


def test_train_fresh_text_and_reload_generated_readout(assets, tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.numpy import load_file, save_file

    from version.v8.decision.train_karpo_readout import ReadoutTrainer, training_record

    training, held_out = [request for request, _ in cases(assets)]
    answer = {"eligible": "false", "action": "decline"}
    with Session(assets["checkpoint"], assets["publisher"], assets["bundle"],
                 assets["weights"], tmp_path / "head", max_questions=2) as session:
        with pytest.raises(ValueError, match="allowed option"):
            training_record(session, training, {**answer, "action": "unknown"})
        record = training_record(session, training, answer)
        _, _, _, held_out_rows = session.capture(held_out)
        original = session.decide(held_out)

    initial = load_file(assets["checkpoint"] / "readout.safetensors")["weight"]
    hidden, counts, labels = record
    np.testing.assert_array_equal(counts, [2, 3])
    assert hidden.shape == (2, 1024)
    reference = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.AdamW([reference], lr=.001, weight_decay=.01, foreach=False)

    def expected_loss():
        scores = torch.from_numpy(hidden) @ reference.T
        return torch.stack([
            torch.nn.functional.cross_entropy(row[:count][None], torch.tensor([int(label)]))
            for row, count, label in zip(scores, counts, labels, strict=True)
        ]).mean()

    exported_path = tmp_path / "head.safetensors"
    engine = assets["bundle"] / "libckernel_engine.so"
    with ReadoutTrainer(tmp_path / "training", initial, len(counts), engine=engine) as trainer:
        before = trainer.run(record)
        assert trainer.native.ck_train_get_opt_step() == 0
        np.testing.assert_array_equal(trainer.snapshot(), initial)
        expected = expected_loss()
        expected.backward()
        observed = trainer.run(record, learning_rate=.001)
        assert observed == before
        assert observed == pytest.approx(expected.item(), abs=3e-6)
        gradient = trainer.snapshot(gradient=True)
        np.testing.assert_allclose(gradient, reference.grad.numpy(), rtol=3e-5, atol=2e-6)
        assert np.count_nonzero(gradient[:2]) > 0
        np.testing.assert_array_equal(gradient[3:], 0)
        optimizer.step()
        trained = trainer.snapshot()
        np.testing.assert_allclose(trained, reference.detach().numpy(), rtol=3e-5, atol=3e-6)
        after = trainer.run(record)
        assert after < before
        assert after == pytest.approx(expected_loss().item(), abs=3e-6)
        invalid = hidden, counts, np.array([2, 0], dtype=np.int32)
        with pytest.raises(ValueError, match="rejected the record"):
            trainer.run(invalid, learning_rate=.001)
        assert trainer.native.ck_train_get_opt_step() == 1
        np.testing.assert_array_equal(trainer.snapshot(), trained)
        assert trainer.run(record) == after
        save_file({"weight": trained}, exported_path)
        print(f"native held-in loss {before:.8g} -> {after:.8g}, gradient max error "
              f"{np.max(np.abs(gradient - reference.grad.numpy())):.8g}")

    expected_scores = (torch.from_numpy(held_out_rows) @ reference.T).detach().numpy()
    with Session(assets["checkpoint"], assets["publisher"], assets["bundle"], assets["weights"],
                 tmp_path / "reloaded", max_questions=2, trained_readout=exported_path) as session:
        np.testing.assert_array_equal(session.capture(held_out)[3], held_out_rows)
        reloaded = session.decide(held_out)
        assert reloaded["questions"] != original["questions"]
        assert reloaded == session.decide(held_out)
        for index, group in enumerate(reloaded["questions"].values()):
            scores = [item["score"] for item in group["options"]]
            np.testing.assert_allclose(scores, expected_scores[index, :len(scores)], rtol=1e-5, atol=1e-5)
