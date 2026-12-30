"""Compute independent native worker pins from a trusted release on the builder."""
import argparse
import hashlib
import json
from pathlib import Path

from server.serving_bundle import sha256_file


def expected_identity(bundle: Path, executable: Path) -> dict:
    """Order is part of native_ordered_assets_v1. Keep in sync with the C host."""
    names = ("libmodel.so", "libckernel_engine.so", "libckernel_tokenizer.so",
             "weights.bump", "weights_manifest.map", "tokenizer.json")
    assets = {name: sha256_file(bundle / name) for name in names}
    encoded = json.dumps(assets, separators=(",", ":")).encode()
    return {
        "identity_method": "native_ordered_assets_v1",
        "assets_sha256": assets,
        "serving_identity": hashlib.sha256(encoded).hexdigest(),
        "session_artifact": "ck-host-v8",
        "session_library_sha256": sha256_file(executable),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    print(json.dumps(expected_identity(args.bundle, args.executable), indent=2))
