"""Full-weight nightly coverage on workers provisioned with local GGUF projectors."""

import os
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "name, variable, seed",
    [
        ("pixtral", "CK_PIXTRAL_VISION_GGUF", 1701),
        ("pixtral", "CK_PIXTRAL_VISION_GGUF", 8724),
        ("clip_hd", "CK_PHI35_VISION_GGUF", 1701),
    ],
)
def test_full_vision_xray(tmp_path, name, variable, seed):
    if variable not in os.environ:
        pytest.skip(f"{variable} is not configured")
    from tests.full_vision_xray import run

    path = Path(os.environ[variable])
    assert path.is_file(), f"missing configured {variable}"
    run(name, path, tmp_path / name, os.environ.get("CK_VISION_XRAY_ISA", "portable"), seed)
