"""Prepare a public nuScenes mini example and measure NVIDIA's CPU PyTorch oracle."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def recording(root, scene, seconds, navigation):
    import torch
    from PIL import Image
    from scipy.spatial.transform import Rotation, Slerp

    def table(name):
        rows = json.loads((root / "v1.0-mini" / (name + ".json")).read_text())
        return {r["token"]: r for r in rows}

    scenes, samples, poses = map(table, ("scene", "sample", "ego_pose"))
    selected = next(s for s in scenes.values() if s["name"] == scene)
    t0 = samples[selected["first_sample_token"]]["timestamp"] + round(seconds * 1e6)
    tracks = {}
    for row in table("sample_data").values():
        if samples[row["sample_token"]]["scene_token"] != selected["token"]:
            continue
        camera = Path(row["filename"]).parent.name
        tracks.setdefault(camera, []).append(row)
    for track in tracks.values():
        track.sort(key=lambda r: r["timestamp"])
    history = [poses[row["ego_pose_token"]] for row in tracks["LIDAR_TOP"]]
    stamps = np.array([row["timestamp"] for row in history])
    xyz = np.array([row["translation"] for row in history])
    rotations = Rotation.from_quat([row["rotation"] for row in history], scalar_first=True)
    grid = t0 + np.arange(-19, 1) * 100000
    rot = Slerp(stamps, rotations)(grid)
    xyz = np.stack([np.interp(grid, stamps, axis) for axis in xyz.T], axis=1)
    xyz = rot[-1].inv().apply(xyz - xyz[-1])
    rot = (rot[-1].inv() * rot).as_matrix()

    # nuScenes lacks a telephoto camera. Use a central crop from the front camera.
    cameras = {
        0: "FRONT_LEFT",
        1: "FRONT",
        2: "FRONT_RIGHT",
        3: "BACK_LEFT",
        5: "BACK_RIGHT",
        6: "FRONT",
    }
    frames, indices, times = [], [], []
    for idx, camera in cameras.items():
        track = tracks["CAM_" + camera]
        offsets = [-20, -10, -5, -1, 0] if idx in (1, 6) else [-10, -1, 0]
        for offset in offsets:
            target = t0 + offset * 100000
            row = max((r for r in track if r["timestamp"] <= target), key=lambda r: r["timestamp"])
            if target - row["timestamp"] > 150000:
                raise ValueError("missing camera frame")
            with Image.open(root / row["filename"]) as image:
                if idx == 6:
                    w, h = image.size
                    image = image.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)).resize((w, h))
                frames.append(torch.from_numpy(np.array(image.convert("RGB"))))
            indices.append(idx)
            times.append(row["timestamp"])
    return {
        "image_frames": torch.stack(frames).permute(0, 3, 1, 2)[:, None].contiguous(),
        "camera_indices": torch.tensor(indices),
        "absolute_timestamps": torch.tensor(times),
        "ego_history_xyz": torch.tensor(xyz).float()[None],
        "ego_history_rot": torch.tensor(rot).float()[None],
        "nav_text": [navigation],
    }


def main():
    import torch
    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import prepare_model_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("nuscenes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--navigation", default="Continue straight")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(
        str(args.model.resolve()), device="cpu", dtype="float32", attn_implementation="sdpa"
    )
    data = recording(args.nuscenes, args.scene, args.seconds, args.navigation)
    prepared = prepare_model_inputs(data, model.config, model.tokenizer)
    tokens = prepared["tokenized_data"]
    grids = tokens["image_grid_thw"].tolist()
    print(grids, tokens["input_ids"].shape, flush=True)
    frames = data["image_frames"][:, 0].permute(0, 2, 3, 1).contiguous()
    seed = 713
    noise = torch.randn(1, 64, 2, generator=torch.Generator().manual_seed(seed))
    np.savez(
        args.out / "inputs.npz",
        rgb=frames.numpy(),
        grids=np.array(grids),
        ids=tokens["input_ids"][0].int().numpy(),
        noise=noise[0].numpy(),
        xyz=prepared["ego_history_xyz"][0, 0].numpy(),
        rot=prepared["ego_history_rot"][0, 0].numpy(),
    )
    digest = hashlib.sha256((args.out / "inputs.npz").read_bytes()).hexdigest()
    elapsed = []
    preparations = []
    velocities = []
    model.expert.action_out_proj.register_forward_hook(lambda m, x, y: velocities.append(y.detach()))
    for _ in range(args.runs):
        velocities.clear()
        start = time.perf_counter()
        prepared = prepare_model_inputs(data, model.config, model.tokenizer)
        preparations.append(time.perf_counter() - start)
        xyz, rot, _, extra = model.sample_trajectories_from_data(
            prepared,
            top_k=1,
            top_p=1.0,
            temperature=1.0,
            return_extra=True,
            diffusion_kwargs={"generator": torch.Generator().manual_seed(seed)},
        )
        elapsed.append(time.perf_counter() - start)
        ids = extra["generated_ids"].flatten()
        ids = ids[ids >= 0]
        print(elapsed, model.tokenizer.decode(ids), xyz.flatten()[-3:], flush=True)
        np.savez(
            args.out / "oracle.npz",
            seconds=elapsed,
            preparation=preparations,
            ids=ids.numpy(),
            input_sha256=digest,
            scene=args.scene,
            offset=args.seconds,
            seed=seed,
            navigation=args.navigation,
            velocity=torch.stack(velocities).reshape(10, 64, 2).numpy(),
            xyz=xyz.reshape(64, 3).numpy(),
            rot=rot.reshape(64, 3, 3).numpy(),
        )


if __name__ == "__main__":
    main()
