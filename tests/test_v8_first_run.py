import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import ck_first_run as starter


class FirstRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model-1.safetensors",
                     "generation_config.json", "chat_template.jinja", "draft-heads.safetensors"):
            (self.root / name).write_text("fixture")
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"layer": "model-1.safetensors"}}))

    def test_help_from_outside_checkout(self):
        for name in starter.MODELS:
            result = subprocess.run([starter.ROOT / "version/v8/scripts/cks-v8-run", name, "--help"],
                                    cwd=self.root, text=True, capture_output=True, check=True)
            self.assertIn("--offline", result.stdout)

    def invoke(self, *args):
        with patch.object(starter, "cpu_flags", return_value={"avx2", "fma", "avx512f", "avx512_bf16"}), \
             patch("importlib.util.find_spec", return_value=True), patch.object(starter, "prepare_bison"), \
             patch.object(starter.os, "execv") as execute, patch.dict(starter.os.environ):
            starter.main(args)
            return execute.call_args.args[1]

    def test_completion_reuses_sigma_profile(self):
        cmd = self.invoke("sigma", "--checkpoint", str(self.root), "--prompt", "The capital of France is")
        self.assertEqual(cmd[:3], [sys.executable, "-m", "version.v8.scripts.run_sigma_text_v8"])
        for key, value in {"sampler": "ddpm", "seed": "41", "steps": "16", "budget": "8",
                           "guidance": "1", "frequency-mode": "portable", "projection-backend": "native", "block": "8"}.items():
            self.assertEqual(cmd[cmd.index("--" + key) + 1], value)

    def test_resident_routes(self):
        for name in ("zaya", "sigma"):
            cmd = self.invoke(name, "--checkpoint", str(self.root), "--chat", "--generate-visualizer")
            self.assertEqual(cmd[2:6], ["run", str(self.root), "--runtime", name])
            self.assertIn("--generate-visualizer", cmd)

    def test_serve_requires_native_bundle(self):
        with self.assertRaises(SystemExit):
            self.invoke("sigma", "--checkpoint", str(self.root), "--serve")
        (self.root / "libmodel.so").touch()
        cmd = self.invoke("sigma", "--checkpoint", str(self.root), "--serve")
        self.assertTrue(cmd[0].endswith("cks-v8-run"))
        self.assertEqual(cmd[1:], ["serve", str(self.root), "--port", "8080"])

    def test_draft_weights_required_and_offline_never_fetches(self):
        (self.root / "draft-heads.safetensors").unlink()
        with patch("huggingface_hub.snapshot_download", return_value=str(self.root)) as download:
            with self.assertRaises(SystemExit):
                self.invoke("zaya", "--offline")
            self.assertEqual(download.call_count, 1)
            self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_cold_download_and_warm_reuse(self):
        with patch("huggingface_hub.snapshot_download", side_effect=[OSError(), str(self.root), str(self.root)]) as download, \
             patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.root)), \
             patch("huggingface_hub.constants.HF_HUB_OFFLINE", False), \
             patch("shutil.disk_usage") as usage:
            usage.return_value.free = 21 * 2**30
            self.invoke("zaya")
            self.invoke("zaya")
            self.assertEqual(download.call_count, 3)
            cold = download.call_args_list[1]
            self.assertEqual(cold.kwargs["revision"], starter.MODELS["zaya"][1])
            self.assertIn("draft-heads.safetensors", cold.kwargs["allow_patterns"])
            self.assertTrue(download.call_args.kwargs["local_files_only"])
            self.assertEqual(download.call_args.kwargs["allow_patterns"], cold.kwargs["allow_patterns"])

    def test_wrong_cpu_precedes_network(self):
        with patch.object(starter, "cpu_flags", return_value={"avx2"}), patch.object(starter, "resolve") as resolve:
            with self.assertRaises(SystemExit):
                starter.main(["zaya"])
            resolve.assert_not_called()

    def test_ticket_example_has_real_input_and_no_scores(self):
        cmd = self.invoke("bison", "--checkpoint", str(self.root))
        self.assertIn("--run", cmd)
        self.assertEqual(cmd[2], "version.v8.decision.render_bison_choices")
        ticket = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text())
        self.assertEqual(set(ticket), {"state", "questions"})
        self.assertEqual(set(ticket["questions"]), {"refund", "team"})

    def test_insufficient_space_never_downloads(self):
        with patch("huggingface_hub.snapshot_download", side_effect=OSError()) as download, \
             patch("huggingface_hub.constants.HF_HUB_OFFLINE", False), patch("shutil.disk_usage") as usage:
            usage.return_value.free = 1
            with self.assertRaises(SystemExit):
                self.invoke("sigma")
            self.assertEqual(download.call_count, 1)
            self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_daisyrose_only_checks_cpu(self):
        with patch.object(starter, "resolve") as resolve:
            with patch.object(starter, "cpu_flags", return_value={"avx2"}), self.assertRaises(SystemExit):
                starter.main(["daisyrose", "--check"])
            with patch.object(starter, "cpu_flags", return_value={"avx512_bf16"}):
                starter.main(["daisyrose", "--check"])
            with self.assertRaises(SystemExit):
                starter.main(["daisyrose"])
            resolve.assert_not_called()

    def test_check_never_downloads(self):
        with patch("huggingface_hub.snapshot_download", side_effect=OSError()) as download, \
             patch("huggingface_hub.constants.HF_HUB_OFFLINE", False), patch("shutil.disk_usage") as usage, \
             patch.object(starter, "cpu_flags", return_value={"avx2", "fma"}), patch.object(starter.os, "execv") as execute:
            usage.return_value.free = 20 * 2**30
            starter.main(["sigma", "--check"])
            self.assertEqual(download.call_count, 1)
            self.assertTrue(download.call_args.kwargs["local_files_only"])
            execute.assert_not_called()

    @unittest.skipUnless(os.getenv("CK_SIGMA_BF16_CHECKPOINT"), "requires the pinned Sigma checkpoint")
    def test_pinned_sigma_first_answer(self):
        launcher = starter.ROOT / "version/v8/scripts/cks-v8-run"
        result = subprocess.run(
            [launcher, "sigma", "--checkpoint", os.environ["CK_SIGMA_BF16_CHECKPOINT"],
             "--prompt", "The capital of France is"],
            cwd=self.root, text=True, capture_output=True, timeout=480,
            env={**os.environ, "CK_V8_PYTHON": sys.executable, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        answer = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(answer["frequency_mode"], "portable")
        self.assertTrue(answer["text"].strip().startswith("Paris"))
        self.assertEqual(answer["generated_ids"], [6993, 1046, 5484, 21169, 1799, 10674, 1395, 126418])
