"""Release acceptance. Only the independent reference runs in Python."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tests import native_speech_trace
from version.v8.scripts.compile_worker_v8 import check_native_payload


class EmbeddingRelease(unittest.TestCase):
    def test_reject_foreign_tokenizer(self):
        from version.v8.scripts.build_embedding_worker_v8 import vocabulary
        with self.assertRaisesRegex(ValueError, "unsupported WordPiece"):
            vocabulary(dict(model=dict(type="Unigram", vocab=[]), normalizer={}, post_processor={}))

    def test_reject_changed_object(self):
        from version.v8.scripts.bind_embedding_worker_v8 import emit_binding
        from version.v8.scripts.compile_worker_v8 import sha
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            obj = directory / "generated.o"
            obj.write_bytes(b"original")
            profile = {"binding": {"entry": "ck_entry"}, "object_digest": sha(obj)}
            obj.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "object differs"):
                emit_binding(directory, profile, directory, sha)

    def test_native_http(self):
        release = os.environ.get("CK_EMBEDDING_RELEASE")
        if not release:
            self.skipTest("set CK_EMBEDDING_RELEASE and CK_BERT_CHECKPOINT")
        import numpy as np
        import torch
        from tokenizers import Tokenizer
        from transformers import BertModel
        from version.v8.scripts.embedding_profiles_v8 import PROFILES, verify_checkpoint

        root = Path(release).resolve()
        check_native_payload(root)
        self.worker = root / "worker"
        self.assertEqual({p.name for p in (root / "runtime").iterdir()},
                         {"arena.bin", "vocab.txt", "profile.json"})
        subprocess.run([self.worker, "--verify"], check=True, env={"PATH": "/nonexistent"}, timeout=60)
        checkpoint = Path(os.environ["CK_BERT_CHECKPOINT"])
        meta = json.loads((root / "runtime/profile.json").read_text())
        profile = PROFILES[meta["profile"]]
        verify_checkpoint(profile, checkpoint)
        self.assertEqual(profile["pooling"], meta["pooling"])
        tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        model = BertModel.from_pretrained(checkpoint, local_files_only=True).float().eval()
        texts = ["Restore a café database after a failed migration.", "How can I verify a backup?"]
        texts = texts[:meta["batch"]]
        encoded = [tok.encode(t).ids for t in texts]
        with torch.no_grad():
            states = [model(torch.tensor([ids])).last_hidden_state[0] for ids in encoded]
            ref = torch.stack([h[0] if profile["pooling"] == "cls" else h.mean(0) for h in states])
            ref = torch.nn.functional.normalize(ref).numpy().astype(float)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        cmd = native_speech_trace.command(self, "--server", "--port", str(port))
        env = {"PATH": "/nonexistent", "CK_NUM_THREADS": "4", "OMP_NUM_THREADS": "1"}
        process = subprocess.Popen(cmd, cwd=self.root, env=env)

        def post(**body):
            request = Request(url + "/v1/embeddings", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=90) as response:
                return json.load(response)

        try:
            for _ in range(600):
                self.assertIsNone(process.poll())
                try:
                    with urlopen(url + "/health", timeout=1) as response:
                        self.assertTrue(json.load(response)["ready"])
                    break
                except URLError:
                    time.sleep(.05)
            else:
                self.fail("worker readiness timed out")
            result = post(input=texts, model="local", encoding_format="float")
            self.assertEqual(result["usage"]["total_tokens"], sum(map(len, encoded)))
            self.assertEqual([r["index"] for r in result["data"]], list(range(len(texts))))
            actual = np.array([r["embedding"] for r in result["data"]])
            self.assertEqual(actual.shape, ref.shape)
            np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=2e-6)
            cosine = (actual * ref).sum(1)
            self.assertGreater(cosine.min(), .999)
            for request in (dict(input=[]), dict(input=[1]), dict(input="a\0b"),
                            dict(input=["x"] * (meta["batch"] + 1)),
                            dict(input="word " * meta["capacity"]), dict(input="x", model="wrong"),
                            dict(input="x", encoding_format="base64")):
                with self.assertRaises(HTTPError) as error:
                    post(**request)
                self.assertEqual(error.exception.code, 400)
            self.assertEqual(post(input=texts[-1])["data"][0]["embedding"], result["data"][-1]["embedding"])
            from tests.test_v8_bert_retrieval import DOCUMENTS, QUERIES, PREFIXES, ranks
            if meta["profile"] in PREFIXES:
                query, passage = PREFIXES[meta["profile"]]
                corpus = [query + q for q, _ in QUERIES] + [passage + doc for doc in DOCUMENTS]
                vectors = []
                for i in range(0, len(corpus), meta["batch"]):
                    rows = post(input=corpus[i:i + meta["batch"]])["data"]
                    vectors.extend(row["embedding"] for row in rows)
                matrix = np.asarray(vectors)
                order = ranks(matrix[:len(QUERIES)] @ matrix[len(QUERIES):].T).tolist()
                report = Path(__file__).resolve().parents[1] / "version/v8/reports/bert_retrieval.json"
                expected = next(r["retrieval"]["hf_ranks"] for r in json.loads(report.read_text())["runs"]
                                if r["profile"] == meta["profile"] and r["projection_dtype"] == meta["projection_dtype"])
                self.assertEqual(order, expected)
                print("HTTP labelled ranks", order)
            print(json.dumps(dict(profile=meta["profile"], dtype=meta["projection_dtype"],
                                  dimensions=ref.shape[1], min_cosine=float(cosine.min()))))
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)
