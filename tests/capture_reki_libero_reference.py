"""Capture CPU VLM reference inputs for recorded LIBERO episode zero, frame zero.

Use the HuggingFaceVLA/libero dataset at revision
86958911c0f959db2bbbdb107eb3e17c5f9c798e. The observation folder contains the
dataset viewer's one-row JSON response as row.json, the two image bytes as
camera-0.image and camera-1.image, and meta/tasks.parquet as tasks.parquet.
The reference image is processed by pinned Kyutai code. Run this with the
reference checkout on PYTHONPATH and its CPU preprocessing dependencies.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image


REFERENCE_REVISION = "62c9aa5b66ce2353d017148cb53a98cd63298296"
OBSERVATION_HASHES = {
    "camera-0.image": "2a5d41bda2076d66727f2a0caac1c70c4c073f018733b0563e2a7f8798a003f3",
    "camera-1.image": "de67132ebe027edbcde3f99cf55c2d1062f2bd56f7df1f3e825a364c7d13cd49",
    "tasks.parquet": "c01ec32de3ba5f5cd7eb251ce1e6279a60fbe1c80d12df1eeca746927f78df6c",
}
STATE = [-0.05338004603981972, 0.007029631175100803, 0.6783280968666077, 3.1407692432403564,
         0.0017593271331861615, -0.08994418382644653, 0.03878866136074066, -0.03878721222281456]
CHECKPOINT_HASH = "255eae607b3e6d79ac16b03f73a5cb0c642547e08a32011afb417c5349915179"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def folded_patch_helper(source, torch):
    # Load the pinned publisher's patch folding without importing GPU-only FLA.
    root = ast.parse(source.read_bytes())
    root.body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + [
        node for node in root.body if getattr(node, "name", "") in ("LinearPatchEmbed", "linearize_vision_patch_embed")
    ]
    scope = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.fix_missing_locations(root), str(source), "exec"), scope)
    return scope["linearize_vision_patch_embed"]


def capture(args):
    import pyarrow.parquet as pq
    from safetensors import safe_open
    import torch
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Model, Qwen3_5TextRotaryEmbedding, Qwen3_5VisionRotaryEmbedding,
    )

    from reki.inference import features
    from reki.inference.spec import load_inference_spec
    from reki.policy.constants import OBS_LANGUAGE_TOKENS, OBS_STATE
    from reki.policy.train_config import TrainConfig
    from reki.vlm.qwen3_5.preprocessor import Qwen3_5Preprocessor

    reference = args.reference.resolve()
    if not Path(features.__file__).resolve().is_relative_to(reference):
        raise ValueError("PYTHONPATH must select the supplied reference checkout")
    revision = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    if revision != REFERENCE_REVISION or digest(args.checkpoint / "model.safetensors") != CHECKPOINT_HASH:
        raise ValueError("unexpected reference revision or checkpoint")
    for name, expected in OBSERVATION_HASHES.items():
        if digest(args.observation / name) != expected:
            raise ValueError(f"unexpected recorded input: {name}")

    torch.set_num_threads(4)
    rows = json.loads((args.observation / "row.json").read_text())["rows"]
    row = rows[0]["row"]
    if (rows[0]["row_idx"], row["episode_index"], row["frame_index"], row["index"], row["task_index"]) != (0, 0, 0, 0, 0):
        raise ValueError("expected LIBERO episode zero, frame zero")
    if row["observation.state"] != STATE:
        raise ValueError("recorded state mismatch")
    tasks = pq.read_table(args.observation / "tasks.parquet").to_pylist()
    task = next(t["__index_level_0__"] for t in tasks if t["task_index"] == row["task_index"])
    images = []
    for i in range(2):
        with Image.open(args.observation / f"camera-{i}.image") as image:
            images.append(image.convert("RGB"))
    spec, stats = load_inference_spec(args.checkpoint)
    state_stats, _ = stats["shared"]
    state = features.model_state(spec, np.asarray(STATE, dtype=np.float32))
    training = SimpleNamespace(**TrainConfig.load_yaml_kwargs(args.checkpoint / "train_config.yaml"))
    processor = AutoProcessor.from_pretrained(args.backbone, local_files_only=True, max_pixels=training.image_size ** 2)
    processor.chat_template = args.chat_template.read_text()
    batch = features.build_inference_sample(
        features.EnvObs(images, state, task), preprocessor=Qwen3_5Preprocessor(processor), train_cfg=training,
        state_stats=state_stats, embodiment=spec.embodiment, control_mode=spec.control_mode,
        device="cpu", action_dim=spec.action_dim, dataset=spec.dataset, robot_type=spec.robot_type, fps=spec.prompt_fps,
    )
    inputs = batch["vision_inputs"][0]
    tokens = batch[OBS_LANGUAGE_TOKENS][None]

    config = AutoConfig.from_pretrained(args.backbone, local_files_only=True)
    fold = folded_patch_helper(reference / "reki/vlm/qwen3_5/hf_patches.py", torch)
    with torch.device("meta"):
        model = Qwen3_5Model(config).eval()
        fold(SimpleNamespace(model=model))
    prefix = "model.vlm_with_expert.vlm.model."
    with safe_open(args.checkpoint / "model.safetensors", framework="pt") as source:
        weights = {key.removeprefix(prefix): source.get_tensor(key)
                   for key in source.keys() if key.startswith(prefix)}
        if not config.tie_word_embeddings:
            raise ValueError("expected tied token embeddings")
        weights["language_model.embed_tokens.weight"] = source.get_tensor("model.vlm_with_expert.vlm.lm_head.weight")
    model.load_state_dict(weights, assign=True)
    del weights
    model.language_model.rotary_emb = Qwen3_5TextRotaryEmbedding(config.text_config)
    model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(model.visual.rotary_pos_emb.inv_freq.numel() * 2)
    pixels = inputs["pixel_values"].bfloat16()
    grid = inputs["image_grid_thw"]
    modality_ids = inputs["mm_token_type_ids"]
    with torch.inference_mode():
        positions, deltas = model.get_rope_index(tokens, modality_ids, image_grid_thw=grid)
        extracted = model.get_image_features(pixels, grid, return_dict=True)
        embeddings = torch.cat(extracted.pooler_output, dim=0)
        hidden = model(input_ids=tokens, pixel_values=pixels, image_grid_thw=grid,
                       mm_token_type_ids=modality_ids, position_ids=positions, use_cache=False).last_hidden_state
        sequence = torch.arange(42, dtype=torch.long)
        self_pos = torch.stack((torch.zeros_like(sequence), sequence, sequence))[:, None, :]
        cross_pos = (sequence + int(positions.max()) + 1)[None, None, :].expand(3, -1, -1)
        tables = {}
        for tag, position in (("self", self_pos), ("cross", cross_pos), ("source", positions)):
            for role, table in zip(("cos", "sin"), model.language_model.rotary_emb(hidden, position), strict=True):
                tables[f"{tag}_{role}"] = table[0, :, :table.shape[-1] // 2].float().numpy()
        with args.output.open("xb") as output:
            np.savez(output, hidden=hidden.contiguous().view(torch.uint16).numpy(), tokens=tokens.numpy(),
                     positions=positions.numpy(), deltas=deltas.numpy(), grid=grid.numpy(),
                     vision=embeddings.float().numpy(), state=batch[OBS_STATE][0].numpy(),
                     task=np.asarray(task), pixels=pixels.float().numpy(), **tables)
    print(digest(args.output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observation", "reference", "checkpoint", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    capture(parser.parse_args())
