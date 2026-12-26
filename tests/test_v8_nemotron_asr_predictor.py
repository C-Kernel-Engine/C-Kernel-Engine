"""Generated two-layer RNNT predictor and its explicit recurrent state."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_predictor import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def check_predictor(tmp_path, weights, tokens, projected, hidden, cell):
    vocab, width = weights["embedding.weight"].shape
    graph, config, declarations = build_circuit(width=width, vocab=vocab)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, declarations, source_config=config,
    )
    calls = json.loads((tmp_path / "call.json").read_text())["operations"]
    assert [(row["template_op_id"], row["function"]) for row in calls[1:]] == [
        ("lstm_0", "audio_lstm_step_out_of_place_f32"),
        ("lstm_1", "audio_lstm_step_out_of_place_f32"),
        ("project", "linear_rows_checked_f32"),
    ]
    input_rows = [view(f"{kind}_in_{layer}") for kind in ("hidden", "cell") for layer in range(2)]
    output_rows = [view(f"{kind}_out_{layer}") for kind in ("hidden", "cell") for layer in range(2)]
    token = view("token", np.int32)
    errors = np.zeros(3)

    def replay():
        for state in input_rows:
            state.fill(0)
        outputs = []
        for index, value in enumerate(tokens):
            token[:] = value
            previous = [state.copy() for state in input_rows]
            assert run(arena, len(arena)) == 0
            for before, after in zip(previous, input_rows, strict=True):
                np.testing.assert_array_equal(before, after)
            observed = [view("prediction").reshape(-1).copy(),
                        np.stack(output_rows[:2]), np.stack(output_rows[2:])]
            targets = [projected[index], hidden[index], cell[index]]
            for kind, (actual, expected) in enumerate(zip(observed, targets, strict=True)):
                errors[kind] = max(errors[kind], np.max(np.abs(actual - expected)))
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=2e-6)
            for source, destination in zip(output_rows, input_rows, strict=True):
                destination[:] = source
            outputs.append(np.concatenate([row.reshape(-1) for row in observed]))
        return np.stack(outputs)

    reference_run = replay()
    token[:] = vocab
    before = [row.copy() for row in (*input_rows, *output_rows, view("prediction"))]
    assert run(arena, len(arena)) != 0
    for source, observed in zip(before, [*input_rows, *output_rows, view("prediction")], strict=True):
        np.testing.assert_array_equal(source, observed)
    token[:] = tokens[0]
    input_rows[0][0] = np.nan
    assert run(arena, len(arena)) != 0
    for source, target in zip(before[4:], [*output_rows, view("prediction")], strict=True):
        np.testing.assert_array_equal(source, target)
    np.testing.assert_array_equal(replay(), reference_run)
    print("prediction/hidden/cell max absolute errors", errors.tolist())


def test_synthetic_predictor_and_state(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    _, _, shapes = build_circuit(width=11, vocab=13)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(0.1)
               for name, (shape, _) in shapes.items()}
    lstm = torch.nn.LSTM(11, 11, num_layers=2, batch_first=True).eval()
    lstm.load_state_dict({name.removeprefix("lstm."): torch.from_numpy(value)
                          for name, value in weights.items() if name.startswith("lstm.")})
    tokens = [12, 8, 6, 8, 5, 1] + rng.integers(0, 13, size=250).tolist()
    predictions, hidden, cell = [], [], []
    state = None
    with torch.inference_mode():
        for token in tokens:
            row = torch.from_numpy(weights["embedding.weight"][token]).reshape(1, 1, -1)
            vector, state = lstm(row, state)
            projected = torch.nn.functional.linear(
                vector, torch.from_numpy(weights["decoder_projector.weight"]),
                torch.from_numpy(weights["decoder_projector.bias"]),
            )
            predictions.append(projected.reshape(-1).numpy())
            hidden.append(state[0].squeeze(1).numpy())
            cell.append(state[1].squeeze(1).numpy())
    check_predictor(tmp_path, weights, tokens, predictions, hidden, cell)


def test_released_predictor_and_state(tmp_path):
    fixture = os.environ.get("CK_NEMOTRON_PREDICTOR_REFERENCE")
    if not fixture:
        pytest.skip("set CK_NEMOTRON_PREDICTOR_REFERENCE to the pinned PyTorch capture")
    with Path(fixture).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "6dd3df55b7e92ec24022ad5e69bc1d21abdb22970fd6c6d97c9d22862d0cef78"
        )
    _, _, declarations = build_circuit()
    with np.load(fixture, allow_pickle=False) as capture:
        check_predictor(tmp_path, {name: capture[name] for name in declarations},
                        capture["tokens"], capture["projected"], capture["hidden"], capture["cell"])
