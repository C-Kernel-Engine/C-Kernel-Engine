"""Checked forward circuit for the residual one-token MTP training pilot.

The caller supplies [teacher hidden, anchor embedding] and a hidden skip row.
The output remains in target hidden space so the caller can share the frozen
vocabulary projection. See tests/mtp_training_fixture.py for the offline VJP.
"""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def circuit(rows, width, rank):
    if any(type(x) is not int or not 1 <= x <= 8192 for x in (rows, width, rank)):
        raise ValueError("invalid MTP head geometry")
    g = Graph("trained_mtp_head", rows, 2 * width, 1, rank)
    g.buffers["skip_row"] = {"shape": [rows, width]}
    g.project("down", "external:input", 2 * width, rank, "down")
    count = rows * rank
    g.op(
        "active",
        "gelu",
        "gelu_rows_erf_checked_f32",
        {"input": "down"},
        rank,
        {
            "gelu_input_elements": count,
            "gelu_input_stride": rank,
            "gelu_output_elements": count,
            "gelu_output_stride": rank,
            "gelu_scratch_elements": count,
            "gelu_rows": rows,
            "gelu_channels": rank,
        },
        M=rows,
        C=rank,
        Q=count,
    )
    g.project("up", "active", rank, width, "up")
    g.add("result", "external:skip_row", "up", width)
    return g.finish()
