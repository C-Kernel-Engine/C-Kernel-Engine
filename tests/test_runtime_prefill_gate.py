"""No model required for runtime verdict and completion protocol tests."""
import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_runtime_prefill_v8 as gate


def response():
    return {"model": "fixture", "usage": {"prompt_tokens": 2},
            "choices": [{"logprobs": {"token_logprobs": [-0.25], "tokens": ["token_id:7"]}}]}


class RuntimePrefillTests(unittest.TestCase):
    def test_local_protocol(self):
        for name in ("vllm", "sglang", "ktransformers", "local"):
            with self.subTest(name=name), patch.object(gate.http.client, "HTTPConnection") as http:
                args = argparse.Namespace(runtime=name, port=1234, timeout=5, model="fixture")
                client = http.return_value
                reply = client.getresponse.return_value
                reply.status = 200
                data = response()
                if name != "vllm":
                    data["choices"][0]["token_ids"] = [7]
                reply.read.return_value = json.dumps(data).encode()
                self.assertEqual(gate.local_completion(args, [5, 9]), (7, -0.25))
                self.assertEqual(json.loads(client.request.call_args.args[2])["prompt"], [5, 9])
                client.close.assert_called_once()

    def test_reject_ambiguous_or_nonfinite_results(self):
        for key, value in (("tokens", ["hello"]), ("token_logprobs", [float("nan")]),
                           ("token_logprobs", [0.5]), ("tokens", ["token_id:-3"])):
            data = response()
            data["choices"][0]["logprobs"][key] = value
            with self.assertRaises(ValueError):
                gate.completion_result(data, "fixture", 2)
        for model, length in (("wrong", 2), ("fixture", 3)):
            with self.assertRaises(ValueError):
                gate.completion_result(response(), model, length)

    def test_reject_drift(self):
        args = argparse.Namespace(max_abs=0.001, max_logprob_delta=0.01)
        logits = np.arange(12, dtype=np.float32)
        self.assertTrue(gate.compare(logits, logits.copy(), args)["passed"])
        self.assertFalse(gate.compare(logits, logits + 1, args)["passed"])
        self.assertFalse(gate.compare(logits, (11, -2.0), args)["passed"])
        self.assertFalse(gate.compare(logits, (10, gate.winner(logits)[1]), args)["passed"])
        with self.assertRaises(ValueError):
            gate.compare(logits, logits[1:], args)
        with self.assertRaises(ValueError):
            gate.winner(np.array([np.nan]))

    def test_reject_nondeterminism(self):
        values = iter([(2, -0.3), (2, -0.3), (3, -0.3)])
        with self.assertRaisesRegex(ValueError, "nondeterministic"):
            gate.measure(lambda ids: next(values), [1, 2], 2)
