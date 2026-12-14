"""Generated expansion, low-rank mixing, injection and residual gradient accumulation."""

import math
import unittest

import numpy as np

from tests import test_v8_selective_training as backend
from tests.v8_training_test_helpers import certify_training


def graph():
    ir = backend.fixture()
    embed, up, _, score = ir["ops"]
    ir["ops"] = [embed, up]
    tensors = ir["tensors"]
    del tensors["weight.bridge"], tensors["act.bridge"]
    ir["config"]["train_batch_policy"] = "fixed"

    def tensor(name, shape, weight=False):
        tid = ("weight." if weight else "act.") + name
        tensors[tid] = dict(
            kind="weight" if weight else "activation",
            shape=shape,
            persistent=weight,
            requires_grad=True,
            dtype="fp32",
            numel=math.prod(shape),
        )
        return dict(tensors[tid], tensor=tid, **({"name": name} if weight else {}))

    def append(op, kid, inputs, outputs, weights=None):
        weights = weights or {}
        ir["ops"].append(
            dict(
                op_id=len(ir["ops"]),
                op=op,
                kernel_id=kid,
                phase="forward",
                layer=0,
                section="body",
                grad_rule=op + "_backward",
                requires_grad=True,
                map_call=True,
                params=dict(
                    call_constants=dict(
                        rows=4, streams=3, hidden_dim=4, rank=5, eps=1e-6
                    )
                ),
                weights=weights,
                dataflow=dict(inputs=inputs, outputs=outputs),
                save_for_backward={**inputs, **outputs, **weights},
            )
        )

    streams = tensor("streams", [4, 12])
    append(
        "hyper_stream_expand",
        "hyper_stream_expand_train_f32",
        dict(input=up["dataflow"]["outputs"]["y"]),
        dict(output=streams),
    )
    mix = tensor("mixed", [4, 4])
    routing = tensor("routing", [4, 3])
    append(
        "hyper_connection_mix",
        "hyper_connection_mix_f32",
        dict(x=streams),
        dict(
            mixed=mix,
            routing=routing,
            normalized=tensor("normalized", [4, 12]),
            pre=tensor("pre", [4, 5]),
            gates=tensor("gates", [4, 12]),
        ),
        {
            k: tensor("hyper_" + k, shape, True)
            for k, shape in dict(
                gamma=[12], down=[5, 12], up=[12, 5], inject=[3, 12]
            ).items()
        },
    )
    result = tensor("result", [4, 12])
    append(
        "hyper_stream_inject",
        "hyper_stream_inject_train_f32",
        dict(hyper_input=streams, block_output=mix, injection_weight=routing),
        dict(output=result),
    )
    score["op_id"] = len(ir["ops"])
    score["dataflow"]["inputs"]["input"] = score["save_for_backward"]["input"] = result
    score["weights"]["W"] = score["save_for_backward"]["W"] = tensor(
        "score", [4, 12], True
    )
    ir["ops"].append(score)
    return ir


def reference(p):
    import torch

    x = (p["features"] @ p["up"].T)[:, None, :].expand(-1, 3, -1)
    n = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).flatten(1) * p[
        "hyper_gamma"
    ]
    z = torch.nn.functional.silu(n @ p["hyper_down"].T / 3)
    mixed = (n * torch.sigmoid(z @ p["hyper_up"].T)).reshape(4, 3, 4).mean(1)
    routing = 2 * torch.sigmoid(n @ p["hyper_inject"].T / 3)
    return (x + routing[:, :, None] * mixed[:, None, :]).flatten(1) @ p["score"].T


class HyperTraining(unittest.TestCase):
    def test_connected_training(self):
        ir = graph()
        rng = np.random.default_rng(837)
        values = {
            k[7:]: rng.normal(0, 0.25, v["shape"]).astype("f")
            for k, v in ir["tensors"].items()
            if v["kind"] == "weight"
        }
        values["features"] = np.eye(4, dtype="f")
        values["hyper_gamma"] += 1
        certify_training(
            self,
            backend.lower(ir),
            backend.REGISTRY,
            values,
            set(values) - {"features"},
            reference,
            checked_runtime=True,
            check_evaluation=True,
        )

    def test_invalid_saved_extent(self):
        ir = graph()
        ir["tensors"]["act.pre"].update(shape=[4, 4], numel=16)
        lowered = backend.lower(ir)
        manifest = {"config": ir["config"]}
        layout = backend.planner.build_layout(lowered, manifest, 64, strict=True)
        with self.assertRaisesRegex(ValueError, "capacity|shape"):
            backend.codegen.generate_c(
                lowered, backend.REGISTRY, manifest=manifest, layout=layout
            )
