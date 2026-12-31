"""Greedy readout for a single row of checked FP32 logits."""
from version.v8.scripts.checked_sequence_v8 import V8
from version.v8.scripts.strict_json_v8 import load_unique_json


def greedy_readout(graph, vocab):
    """Declare a checked integer output for the next step in a token stream."""
    if graph.buffers["logits"]["shape"] != [1, vocab] or "next_token" in graph.buffers:
        raise ValueError("expected one logits row and an unused next_token port")
    graph.op("next_token", "argmax_last_row_checked", "audio_argmax_last_row_checked_f32",
             {"values": "logits"}, 1,
             dict(values_elements=vocab, rows=1, channels=vocab, row_stride=vocab,
                  selected_elements=1), R=1, C=vocab)
    graph.ops[-1]["graph_slots"]["outputs"] = {"index": "next_token"}
    graph.buffers["next_token"]["shape"] = [1]
    rule = "argmax_last_row_checked"
    rules = graph.circuit.setdefault("required_numerical_contracts", {})
    rules[rule] = load_unique_json(V8 / "circuits/shared/lightning.json")[rule]
