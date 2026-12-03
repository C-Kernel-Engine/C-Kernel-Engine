"""Extract the pinned episode-zero RoboLab observation from public DROID shards."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


DATASET = "nvidia/Cosmos3-DROID"
REVISION = "5c11a20accb11497270a5247a7f1e66ad04c956c"
CAMERA = "observation.image.exterior_image_1_left"
SOURCES = {
    "data": (
        "success/data/chunk-000/file-000.parquet",
        "f1853148a9ccdef22f075167776340d46e9a05ddce3d8f73b3efde6ee0e64157",
    ),
    "episodes": (
        "success/meta/episodes/chunk-000/file-000.parquet",
        "34c4593b97aa4696580ef974b77c711395cec22ed22ae99ef70b2bf4101b9917",
    ),
    "tasks": (
        "success/meta/tasks.parquet",
        "497e5b675bc75460fae7fc6e81d6689a7a1ce85b6cdd136e14616f4b72cf7f44",
    ),
    "video": (
        f"success/videos/{CAMERA}/chunk-000/file-000.mp4",
        "b166618fe3c4599edccbfda885c78376eb670f4c9fbdd7153f848c24d9c21892",
    ),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def capture(data, episodes, tasks, video, output, ffmpeg):
    import pyarrow.parquet as parquet

    for name, path in (("data", data), ("episodes", episodes), ("tasks", tasks), ("video", video)):
        if digest(path) != SOURCES[name][1]:
            raise ValueError(f"{name} does not match the pinned DROID revision")

    def first(shard, columns):
        batch = next(parquet.ParquetFile(shard).iter_batches(batch_size=1, columns=columns))
        return batch.to_pylist()[0]

    camera_key = f"videos/{CAMERA}/"
    source = {
        "episode_index": 0, "dataset_from_index": 0, "data/chunk_index": 0, "data/file_index": 0,
        camera_key + "chunk_index": 0, camera_key + "file_index": 0, camera_key + "from_timestamp": 0.0,
    }
    if first(episodes, list(source)) != source:
        raise ValueError("episode zero does not start in the pinned video and state shards")
    identity = {"episode_index": 0, "frame_index": 0, "index": 0, "task_index": 0, "timestamp": 0.0}
    joint, gripper = "observation.state.joint_positions", "observation.state.gripper_position"
    state = first(data, [*identity, joint, gripper])
    if any(state[name] != value for name, value in identity.items()):
        raise ValueError("recorded state and video are out of sequence")
    task = first(tasks, ["task_index", "task"])
    if task["task_index"] != state["task_index"] or not task["task"].strip():
        raise ValueError("task row does not match the observation")
    prompt = task["task"].partition(" | ")[0]
    joints = np.asarray([state[joint]], dtype=np.float32)
    grip = np.asarray([[state[gripper]]], dtype=np.float32)
    if joints.shape != (1, 7) or not np.isfinite(joints).all() or not np.isfinite(grip).all():
        raise ValueError("invalid recorded joint or gripper observation")
    pixels = subprocess.check_output([
        ffmpeg, "-v", "error", "-threads", "1", "-i", str(video), "-frames:v", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    height, width = 360, 640
    if len(pixels) != height * width * 3:
        raise ValueError("decoded frame disagrees with the pinned video geometry")
    output.mkdir(parents=True)
    packet = output / "observation.npz"
    np.savez(packet, **{
        "prompt": np.asarray(prompt),
        "observation/image": np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3),
        "observation/joint_position": joints,
        "observation/gripper_position": grip,
    })
    # The pinned RoboLab joint policy uses raw joints and reverses the
    # observed gripper convention when building its clean model row.
    state_path = output / "policy_state.npy"
    policy_state = np.concatenate((joints, np.float32(1.0) - grip), axis=1)
    np.save(state_path, policy_state, allow_pickle=False)
    receipt = {
        "dataset": DATASET, "revision": REVISION, "sources": SOURCES,
        **identity, "camera": CAMERA, "prompt": prompt, "observation_sha256": digest(packet),
        "policy_state_sha256": digest(state_path),
        "policy_state_contract": "RoboLab joint_pos: raw joints followed by 1 - observed gripper",
        "policy_state_source": "a3fb34690e157972a9d04244c11b16022c9d6479",
        "decoded_rgb_sha256": hashlib.sha256(pixels).hexdigest(),
        "decoder_version": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new capture directory")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="path to the frame decoder")
    args = parser.parse_args()
    print(json.dumps(capture(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
