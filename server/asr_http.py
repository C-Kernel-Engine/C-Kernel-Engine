"""Serve local ASR bundles on loopback through the existing speech queue."""

if __name__ == "__main__":
    import sys
    print("DEPRECATED Python speech server. For generated speech packages use "
          "./worker --server --port PORT. See docs/site/serving.html#speech-retirement.",
          file=sys.stderr)

import argparse
from functools import partial
import json
import math
from pathlib import Path

from server.asr_runtime import ADAPTERS, ResidentBackend
from server.whisper_http import SpeechModel, create_app, whisper_model


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate catalog key {key}")
        result[key] = value
    return result


def catalog_app(path: Path, *, timeout=100.0, max_waiters=2, preload=True):
    """Bundle paths come from trusted local configuration, never request data."""
    data = json.loads(path.read_text(), object_pairs_hook=_unique)
    return create_asr_app(
        data,
        root=path.parent,
        timeout=timeout,
        max_waiters=max_waiters,
        preload=preload,
    )


def create_asr_app(
    data, *, root: Path = Path("."), timeout=100.0, max_waiters=2, preload=True
):
    """Embed the same catalog service in a local launcher without a config file."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("worker timeout must be finite and positive")
    if (
        not isinstance(data, dict)
        or set(data) != {"default", "models"}
        or not isinstance(data["models"], dict)
    ):
        raise ValueError("catalog requires default and models")
    models = {}
    for key, spec in data["models"].items():
        if not isinstance(spec, dict) or not isinstance(spec.get("family"), str):
            raise ValueError("each ASR model needs a family")
        family = spec["family"]
        if family == "whisper":
            fields = {"encoder", "decoder"}
        elif family in ADAPTERS:
            fields = {"directory"}
            fields.update(
                {"weights", "sleef"}
                if family == "cohere_asr_v2"
                else {"libraries"}
            )
        else:
            raise ValueError(f"unsupported ASR family {family}")
        if set(spec) - fields - {"family"}:
            raise ValueError(f"unknown ASR settings for {key}")
        paths = {
            name: str((root / Path(spec[name]).expanduser()).resolve())
            for name in fields
            if name in spec
        }
        if family == "whisper":
            models[key] = whisper_model(
                Path(paths["encoder"]), Path(paths["decoder"]), 28, timeout
            )
        else:
            if "directory" not in paths:
                raise ValueError(f"missing directory for {key}")
            factory = partial(ResidentBackend, dict(family=family, **paths), timeout)
            models[key] = SpeechModel(family, factory)
    return create_app(
        models=models,
        default_model=data["default"],
        max_seconds=28,
        max_waiters=max_waiters,
        preload=preload,
        worker_timeout_seconds=timeout,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8110)
    parser.add_argument("--max-waiters", type=int, default=2)
    parser.add_argument("--worker-timeout-seconds", type=float, default=100.0)
    args = parser.parse_args()
    try:
        app = catalog_app(
            args.catalog,
            timeout=args.worker_timeout_seconds,
            max_waiters=args.max_waiters,
        )
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
