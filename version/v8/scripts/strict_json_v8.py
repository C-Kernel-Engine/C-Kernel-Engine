"""Read artifact declarations without losing duplicate object keys."""
import json
from pathlib import Path


def load_unique_json(path: Path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
