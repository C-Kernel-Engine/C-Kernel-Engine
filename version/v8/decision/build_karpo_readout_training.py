"""Author head-only Karpo training on externally supplied FP32 marker rows."""

import numpy as np

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.lower_circuit_training_v8 import lower_circuit_training


def build_training_ir(readout, questions):
    if (not isinstance(readout, np.ndarray) or readout.ndim != 2
            or readout.dtype != np.float32 or not np.isfinite(readout).all()):
        raise ValueError("readout must be a finite [options, channels] FP32 matrix")
    options, channels = readout.shape
    if (type(questions) is not int or not 1 <= questions <= 4096
            or not 1 <= options <= 4096 or not 1 <= channels <= 16384):
        raise ValueError("unsupported readout training geometry")
    project = linear("readout", "external:hidden", "scores", channels, options, questions, "readout")
    project.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                   weight_refs={"weight": "readout.weight"})
    del project["params"]["call_constants"]["linear_bias_elements"]
    graph = {
        "sequence": ["head"],
        "block_types": {"head": {"body": {"ops": [project]}}},
        "activation_buffers": {"scores": {"shape": [questions, options]}},
    }
    size = questions * options
    loss = {
        "kernel_id": "prefix_cross_entropy_checked_f32",
        "inputs": {"logits": "act.scores", "counts": "input.counts", "targets": "input.labels"},
        "params": {"call_constants": {
            "logits_elements": size, "count_elements": questions, "target_elements": questions,
            "gradient_elements": size, "loss_elements": 1, "scratch_elements": size + 1,
            "groups": questions, "columns": options,
        }},
        "scratch": {"scratch": size + 1},
    }
    inputs = {
        "hidden": {"shape": [questions, channels], "dtype": "fp32"},
        "counts": {"shape": [questions], "dtype": "i32"},
        "labels": {"shape": [questions], "dtype": "i32"},
    }
    config = {
        "hidden_size": channels, "intermediate_size": channels,
        "num_heads": 1, "num_kv_heads": 1, "head_dim": channels,
        "vocab_size": options, "train_tokens": questions, "train_batch_policy": "fixed",
    }
    return lower_circuit_training(
        graph, {"readout.weight": readout}, inputs=inputs,
        bindings={name: f"input.{name}" for name in inputs}, frozen=(), config=config, loss=loss,
    )
