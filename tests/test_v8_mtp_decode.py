"""Native transaction tests with forced mismatches at every prefix."""
from pathlib import Path
import subprocess


def test_native_decode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path / "decode"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                    "src/runtime/checked_mtp_decode.c", "tests/test_mtp_decode.c", "-o", exe],
                   cwd=root, check=True)
    subprocess.run([exe], check=True)
