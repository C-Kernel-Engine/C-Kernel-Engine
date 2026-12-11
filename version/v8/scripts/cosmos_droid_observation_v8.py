"""Host preparation for the bounded three-camera Cosmos DROID replay profile."""

import hashlib
import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

CAMERAS = ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left")
HEIGHT, WIDTH = 544, 736
MAX_PROMPT_TOKENS = 256


@dataclass(frozen=True)
class Observation:
    canvas: np.ndarray
    state: np.ndarray
    token_ids: tuple[int, ...]
    sha256: str | None = None


def camera_canvas(images):
    """Compose the RoboLab view and reproduce the pinned 480 canvas geometry."""
    import torch
    from torch.nn import functional as F

    if len(images) != 3:
        raise ValueError("expected one wrist and two exterior RGB images")

    def image_tensor(image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected an HWC uint8 RGB image")
        if not all(2 <= dim <= 4096 for dim in image.shape[:2]):
            raise ValueError("camera dimensions are outside the offline profile")
        return torch.from_numpy(np.array(image, copy=True, order="C")).permute(2, 0, 1)

    def bilinear(image, size):
        if image.shape[-2:] == size:
            return image
        return F.interpolate(image[None].float(), size=size, mode="bilinear", align_corners=False)[0].to(torch.uint8)

    wrist, left, right = [image_tensor(image) for image in images]
    height, width = wrist.shape[-2:]
    if width % 2:
        raise ValueError("wrist geometry needs an even width")
    half = (height // 2, width // 2)
    lower = torch.cat((bilinear(left, half), bilinear(right, half)), dim=-1)
    composed = torch.cat((wrist, lower), dim=-2)
    # The publisher's RoboLab server fits the camera mosaic to 540×640
    # before the 480-tier transform. This fits inside 544×736 without scaling.
    composed = bilinear(composed, (540, 640))
    return F.pad(composed, (0, WIDTH - 640, 0, HEIGHT - 540), mode="reflect").contiguous().numpy()


def prepare(images, instruction, joints, gripper, tokenizer):
    """Bind literal text and one current joint-space state. Motion history is excluded."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be nonempty text")
    if len(instruction.encode("utf-8")) > 4096:
        raise ValueError("instruction exceeds the offline profile byte capacity")
    prefix = tuple(tokenizer.encode(instruction, add_special_tokens=False).ids)
    special = {index for index, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    if not 1 <= len(prefix) <= MAX_PROMPT_TOKENS or any(
        token in special or not 0 <= token < 131072 for token in prefix
    ):
        raise ValueError("instruction has an invalid token, control token or exceeds its token capacity")
    joints = np.asarray(joints, dtype=np.float32)
    gripper = np.asarray(gripper, dtype=np.float32)
    if joints.shape not in ((7,), (1, 7)) or not np.isfinite(joints).all():
        raise ValueError("expected seven finite absolute joint positions")
    if gripper.size != 1 or not 0 <= gripper.item() <= 1:
        raise ValueError("expected one observed gripper value between zero and one")
    state = np.concatenate((joints.reshape(1, 7), (np.float32(1) - gripper).reshape(1, 1)), axis=1)
    return Observation(camera_canvas(images), state, (1, *prefix, 11, 20))


def read_observation(path: Path, tokenizer):
    """Read the same NPZ keys as the recorded RoboLab observation packet."""
    data = path.read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as packet:
        result = prepare([packet["observation/" + camera] for camera in CAMERAS], packet["prompt"].item(),
                         packet["observation/joint_position"], packet["observation/gripper_position"], tokenizer)
    return replace(result, sha256=hashlib.sha256(data).hexdigest())



def read_camera_files(paths, instruction, joints, gripper, tokenizer):
    """Load an offline request from three image files plus explicit state."""
    from PIL import Image

    images, hashes = [], []
    for path in paths:
        data = path.read_bytes()
        hashes.append(hashlib.sha256(data).hexdigest())
        with Image.open(io.BytesIO(data)) as image:
            if not all(2 <= dim <= 4096 for dim in image.size):
                raise ValueError("camera dimensions are outside the offline profile")
            images.append(np.asarray(image.convert("RGB")))
    result = prepare(images, instruction, joints, gripper, tokenizer)
    request = json.dumps([hashes, instruction, result.state.tolist()], separators=(",", ":"), allow_nan=False)
    return replace(result, sha256=hashlib.sha256(request.encode()).hexdigest())


def bind_text_geometry(view, namespace, token_ids, positions):
    """Bind a live text span and exclude unused prefix capacity from denoising."""
    token_buffer = view(namespace + "und.token_ids", np.int32)
    capacity = token_buffer.size
    live = len(token_ids)
    if not 1 <= live <= capacity:
        raise ValueError("instruction token count exceeds the loaded prefix capacity")
    joint_end = capacity + len(positions)
    view(namespace + "positions", positions.dtype)[:] = positions
    # Joint attention reads the live text prefix and the whole denoiser span.
    # The range between them is reserved space in the fixed-capacity KV buffer.
    ranges = [0, joint_end, joint_end, joint_end] if live == capacity else [0, live, capacity, joint_end]
    view(namespace + "ranges", np.int32)[:] = ranges
    token_buffer[:] = token_ids[-1]
    token_buffer[:live] = token_ids
    rows = np.arange(capacity, dtype=np.int32)
    view(namespace + "und.positions", np.int32)[:] = rows[:, None]
    # There is a valid causal row even for padding, but its K/V is unreachable
    # from valid text queries and from either denoiser branch.
    prefix_end = rows + 1
    ranges = view(namespace + "und.ranges", np.int32)
    ranges[:, 0] = 0
    ranges[:, 1:] = prefix_end[:, None]
