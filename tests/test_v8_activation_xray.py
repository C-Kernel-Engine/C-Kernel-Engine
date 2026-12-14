"""Inject faults at actual observer boundaries without changing the compiler's numerical tolerances."""

from types import SimpleNamespace

import numpy as np
import pytest

from version.v8.scripts.run_training_certification_v8 import _compare_tensor
from version.v8.scripts.xray_train_activations_v8 import ActivationTrace


@pytest.mark.parametrize(
    "fault", ["clean", "forward", "retention", "gradients", "missing", "truncated"]
)
def test_activation_xray(fault):
    ir = dict(
        forward=[
            dict(
                op_id=0,
                kernel_id="scale",
                dataflow=dict(outputs={"y": {"tensor": "act.x"}}),
            )
        ],
        backward=[
            dict(
                op_id=7,
                kernel_id="seed",
                dataflow=dict(outputs={"d": {"tensor": "grad.act.act.x"}}),
            ),
            dict(op_id=9, kernel_id="reverse", dataflow=dict(outputs={})),
        ],
    )
    layout = dict(
        total_bytes=8,
        tensors=[
            dict(id=name, dtype="fp32", bytes=4, offset=offset)
            for name, offset in [("act.x", 0), ("grad.act.act.x", 4)]
        ],
        activation_lifetimes=dict(
            tensors=[
                dict(
                    tensor="act.x",
                    producer=0,
                    consumers=[dict(op_id=9, kernel="reverse", port="x")],
                )
            ]
        ),
    )
    trace = ActivationTrace(ir, layout)
    arena = np.array([2, 3], dtype=np.float32)
    args = SimpleNamespace(
        logits_abs_tol=1e-5, logits_rel_tol=0, gradient_abs_tol=1e-5, gradient_rel_tol=0
    )
    ref = {
        "forward": {"act.x": arena[:1].copy()},
        "gradients": {"act.x": arena[1:].copy()},
    }
    if fault == "forward":
        arena[0] += 1
    trace.callback(0, 0, arena.ctypes.data, 2)
    if fault == "retention":
        arena[0] += 1
    if fault != "missing":
        trace.callback(1, 9, arena.ctypes.data, 2)
    if fault == "gradients":
        arena[1] += 1
    trace.callback(2, 0, arena.ctypes.data, 1 if fault == "truncated" else 2)
    report = trace.report(ref, _compare_tensor, args)
    assert report["passed"] == (fault == "clean")
    if fault == "clean":
        assert report["first_divergence"] is None
        assert report["tensors"][0]["gradient"]["norm"] == 3
    else:
        first = report["first_divergence"]
        assert first["tensor"] == "act.x"
        assert (
            first["op_id"]
            == {
                "forward": 0,
                "retention": 9,
                "missing": 9,
                "gradients": 7,
                "truncated": 7,
            }[fault]
        )
