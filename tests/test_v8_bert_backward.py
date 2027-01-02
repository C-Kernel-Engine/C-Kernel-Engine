"""Generated unpadded BERT training, including repeated embedding indices."""
import json
import unittest

import numpy as np

from tests.v8_training_test_helpers import ROOT, certify_training
from version.v8.scripts.bert_backward_v8 import token_selection
from version.v8.scripts.lower_circuit_training_v8 import lower_circuit_training, training_registry
from version.v8.scripts.lower_ir2_backward_v8 import synthesize_ir2_backward


def fixture():
    config = dict(model_type="bert", hidden_act="gelu", hidden_size=8, num_attention_heads=2,
                  intermediate_size=12, num_hidden_layers=2, vocab_size=7,
                  max_position_embeddings=6, type_vocab_size=2, layer_norm_eps=1e-5)
    circuit, specs, args = json.loads(json.dumps(token_selection(config, 4)))
    rng = np.random.default_rng(114)
    values = {key: rng.normal(1 if key.endswith("LayerNorm.weight") else 0, .2, shape).astype("f")
              for key, (shape, _) in specs.items()}
    ir = lower_circuit_training(circuit, values, **args)
    registry = training_registry()
    lowered = synthesize_ir2_backward(
        ir, registry, json.loads((ROOT / "version/v8/training/kernel_bindings.json").read_text()),
        json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text()),
        strict=True, allow_partial=False, checkpoint_policy="none")
    return lowered, registry, values, set(values).difference(args["frozen"])


class BertBackward(unittest.TestCase):
    def test_checked_backward(self):
        ir, _, values, trainable = fixture()
        self.assertEqual(set(values) - trainable, {
            "encoder.layer.0.attention.self.key.bias", "encoder.layer.1.attention.self.key.bias",
            "encoder.layer.1.output.LayerNorm.bias", "selection.bias",
        })
        kids = [op["kernel_id"] for op in ir["backward"]]
        self.assertEqual(kids.count("attention_cross_backward_checked_f32"), 2)
        self.assertEqual(kids.count("layernorm_train_backward_f32"), 5)
        self.assertEqual(kids.count("linear_rows_backward_train_f32"), 13)
        self.assertEqual(kids.count("indexed_rows_backward_train_f32"), 3)
        self.assertEqual(kids.count("gelu_erf_backward_checked_f32"), 2)

    def test_adamw(self):
        try:
            import torch
            import torch.nn.functional as F
        except ImportError as exc:
            self.skipTest(str(exc))
        ir, registry, values, trainable = fixture()
        words, positions, segments = [0, 4, 2, 0], [0, 1, 2, 3], [0, 0, 1, 1]

        def oracle(p):
            def affine(x, key):
                return F.linear(x, p[key+".weight"], p[key+".bias"])

            def norm(x, key):
                return F.layer_norm(x, (8,), p[key+".weight"], p[key+".bias"], eps=1e-5)

            x = norm(p["embeddings.word_embeddings.weight"][words] +
                     p["embeddings.token_type_embeddings.weight"][segments] +
                     p["embeddings.position_embeddings.weight"][positions], "embeddings.LayerNorm")
            for layer in range(2):
                prefix = f"encoder.layer.{layer}."
                q, k, v = [affine(x, prefix+"attention.self."+name).reshape(4, 2, 4).transpose(0, 1)
                           for name in ("query", "key", "value")]
                a = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(4, 8)
                x = norm(x + affine(a, prefix+"attention.output.dense"), prefix+"attention.output.LayerNorm")
                h = F.gelu(affine(x, prefix+"intermediate.dense"))
                x = norm(x + affine(h, prefix+"output.dense"), prefix+"output.LayerNorm")
            return affine(x, "selection")

        def check_upstream(step, params):
            if step == 0:
                for key in trainable:
                    self.assertGreater(params[key].grad.abs().max().item(), 1e-8, key)
                # The repeated word is active, vocabulary rows without an ID stay untouched.
                grad = params["embeddings.word_embeddings.weight"].grad
                self.assertGreater(grad[0].abs().max().item(), 1e-5)
                self.assertEqual(grad[[1, 3, 5, 6]].count_nonzero().item(), 0)

        certify_training(self, ir, registry, values, trainable, oracle,
                         gradient_check=check_upstream,
                         integer_inputs=[4, 2, *positions, *segments, *words],
                         loss_function=lambda x: F.cross_entropy(x.reshape(1, 4), torch.tensor([2])),
                         probe_parameter="embeddings.word_embeddings.weight",
                         initialization_evidence=dict(seed=114, layers=2),
                         updates=20, learning_rate=.01, verify_build=True, checked_runtime=True,
                         check_evaluation=True, replay_adamw=True, fresh_process=True)
