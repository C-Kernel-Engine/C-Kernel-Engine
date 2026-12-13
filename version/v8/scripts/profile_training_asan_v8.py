"""Build an isolated ASan training runtime and exercise it via ck-cli-v8."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from train_runtime_v8 import _ensure_train_runtime_artifacts


def main(command: list[str]) -> int:
    if command[:1] != ["--"] or command[2:3] != ["train"]:
        raise SystemExit("Expected -- <ck-cli-v8> train --run DIR ...")
    command = command[1:]
    index = command.index("--run") + 1
    source = Path(command[index]).resolve(strict=True)
    seq_len = int(command[command.index("--train-seq-len") + 1])
    accum = int(command[command.index("--train-grad-accum") + 1])
    report = source / "asan_summary.json"
    report.unlink(missing_ok=True)
    compiler = os.environ.get("CC") or "gcc"
    asan = subprocess.check_output([compiler, "-print-file-name=libasan.so"], text=True).strip()
    if not Path(asan).is_file():
        raise SystemExit(f"{compiler} could not locate libasan.so")
    with tempfile.TemporaryDirectory(prefix="ck-v8-asan-") as directory:
        run = Path(directory)
        for filename in ("weights.bump", "weights_manifest.json", "config.json",
                         "train_init_config.json", "template_train.json"):
            if (source / filename).is_file():
                shutil.copyfile(source / filename, run / filename)
        _ensure_train_runtime_artifacts(
            run, sys.executable, strict=True, train_tokens=seq_len,
            runtime_defines={"CK_GRAD_ACCUM_STEPS": accum, "CK_NUM_TOKENS": seq_len},
            extra_cflags=["-fsanitize=address", "-fno-omit-frame-pointer", "-g"],
        )
        command[index] = str(run)
        env = dict(os.environ, CK_V8_ASAN_TRAIN_CHILD="1", LD_PRELOAD=asan, ASAN_OPTIONS="halt_on_error=1")
        result = subprocess.run(command, env=env)
        diagnostic = run / "memory_diagnostic_latest.json"
        data = json.loads(diagnostic.read_text()) if diagnostic.exists() else {}
        passed = result.returncode == 0 and data.get("diagnostic", {}).get("ok") is True
        report.write_text(json.dumps({
            "overall_ok": passed, "scope": "generated training runtime",
            "returncode": result.returncode, "checks": data,
        }, indent=2) + "\n")
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
