"""Bind pinned embedding checkpoints to the shared BERT circuit generator."""
import hashlib
import json
from pathlib import Path

from version.v8.scripts.bert_encoder_v8 import compile_checkpoint, publisher_pooling


SOURCES = Path(__file__).resolve().parents[1] / "regression" / "embedding_sources.json"
PROFILES = json.loads(SOURCES.read_text())


def verify_checkpoint(profile, checkpoint):
    """Verify the publisher inputs before generating any code or reading tensors."""
    files = profile["sha256"]
    required = {"model.safetensors", "tokenizer.json", "config.json"}
    policy = "1_Pooling/config.json"
    if set(files) not in (required, required | {policy}):
        raise ValueError("incomplete or unexpected profile inputs")
    for name, expected in files.items():
        digest = hashlib.sha256()
        with (checkpoint / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{profile['repo']}: checkpoint mismatch for {name}")
    if policy in files:
        config = json.loads((checkpoint / "config.json").read_text())
        pooling = publisher_pooling(json.loads((checkpoint / policy).read_text()), config["hidden_size"])
        if pooling != profile["pooling"]:
            raise ValueError("profile and publisher pooling disagree")


def compile_profile(name, folder, checkpoint, tokens, *, batch=1, projection_dtype="BF16", serving=None):
    """One build directory per profile, storage type and shape."""
    profile = PROFILES[name]
    verify_checkpoint(profile, checkpoint)
    folder.mkdir(parents=True, exist_ok=False)
    result = compile_checkpoint(folder, checkpoint, tokens, batch=batch,
                                projection_dtype=projection_dtype, pooling=profile["pooling"], serving=serving,
                                emit_object=serving is not None)
    identity = dict(profile=name, **profile, batch=batch, capacity=tokens,
                    projection_dtype=projection_dtype,
                    circuit_sha256=hashlib.sha256((folder / "circuit.json").read_bytes()).hexdigest())
    (folder / "profile.json").write_text(json.dumps(identity, indent=2) + "\n")
    return result
