"""Model-independent checked policy for verified (proposal, target) ID pairs."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port


def acceptance_graph(window, minimum_hits):
    if type(window) is not int or not 1 <= window <= 65536:
        raise ValueError("invalid acceptance window")
    if type(minimum_hits) is not int or not 0 <= minimum_hits <= window:
        raise ValueError("invalid minimum hits")
    g = Graph("speculative_acceptance_policy", 1, 2 * window, 1, 1)
    g.buffers["input"]["shape"] = [window, 2]
    g.op(
        "stop_drafting",
        "speculative_acceptance_window",
        "speculative_acceptance_window_i32_checked",
        {"pairs": "external:input"},
        1,
        {
            "window": window,
            "minimum_hits": minimum_hits,
            "pair_elements": 2 * window,
            "output_elements": 1,
        },
        W=window,
    )
    g.config = {
        "num_layers": 1,
        "embed_dim": 1,
        "intermediate_size": 1,
        "num_heads": 1,
        "num_kv_heads": 1,
        "head_dim": 1,
        "context_length": 1,
        "max_seq_len": 1,
        "vocab_size": 1,
        "activation_buffer_dtypes": {key: "i32" for key in g.buffers},
    }
    g.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "entries": {"policy": g.circuit["native_entry"]["function"]},
        "ports": {name: execution_port(g.circuit, name) for name in g.buffers},
    }
    return g.finish()


class AcceptancePolicy:
    """Single-session binding. The host supplies an existing verified history."""

    def __init__(self, folder, window, minimum_hits):
        from version.v8.scripts.compile_checked_bundle_v8 import (
            compile_checked_weight_graph,
        )

        graph = acceptance_graph(window, minimum_hits)
        self.run, self.arena, view, self.library = compile_checked_weight_graph(
            folder, graph.circuit, {}, {}, source_config=graph.config
        )
        self.pairs = view("input", "int32")
        self.output = view("stop_drafting", "int32")

    def __call__(self, decisions):
        rows = decisions[-len(self.pairs) :]
        # Prevent array broadcasting, implicit narrowing and caller-supplied padding.
        for pair in rows:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or any(
                    type(token) is not int or not 0 <= token <= 2147483647
                    for token in pair
                )
            ):
                raise ValueError("expected two nonnegative int32 token IDs")
        self.pairs.fill(-1)
        if rows:
            self.pairs[-len(rows) :] = rows
        status = self.run(self.arena, len(self.arena))
        if status:
            raise ValueError(f"generated acceptance policy failed with status {status}")
        return bool(self.output[0, 0])
