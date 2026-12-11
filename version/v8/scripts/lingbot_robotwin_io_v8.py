"""Read the RoboTwin release's state and action processor contracts."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def _step(directory, filename, name):
    pipeline = json.loads((directory / filename).read_text(encoding="utf-8"))
    matches = [step for step in pipeline["steps"] if step.get("registry_name") == name]
    if len(matches) != 1:
        raise ValueError(f"expected one {name} step in {filename}")
    return matches[0]


def _slot_indices(joints, spans, raw_width, canonical_width):
    if canonical_width != 55 or any(type(width) is not int or width <= 0 for width in joints.values()):
        raise ValueError("invalid RoboTwin canonical geometry")
    if sum(joints.values()) != canonical_width or not spans.keys() <= joints.keys():
        raise ValueError("slot mapping does not match the declared canonical geometry")
    indices = np.full(raw_width, -1, dtype=np.intp)
    offset = 0
    for joint, width in joints.items():
        used = 0
        for start, end in spans.get(joint, []):
            if not (0 <= start < end <= raw_width and used + end - start <= width):
                raise ValueError(f"invalid raw span for {joint}")
            if np.any(indices[start:end] >= 0):
                raise ValueError(f"overlapping raw span for {joint}")
            indices[start:end] = np.arange(offset + used, offset + used + end - start)
            used += end - start
        offset += width
    if np.any(indices < 0):
        raise ValueError("slot mapping leaves raw coordinates unbound")
    return indices


def _quantiles(directory, step, feature, feature_type):
    config = step["config"]
    if config["norm_map"].get(feature_type) != "QUANTILES" or config["features"][feature]["shape"] != [14]:
        raise ValueError(f"unexpected RoboTwin normalization contract for {feature}")
    state_file = step["state_file"]
    if Path(state_file).name != state_file:
        raise ValueError("processor state must be colocated with its configuration")
    stats = load_file(directory / state_file)
    low, high = (stats[f"{feature}.{quantile}"] for quantile in ("q01", "q99"))
    epsilon = np.float32(config["eps"])
    if (any(v.shape != (14,) or v.dtype != np.float32 or not np.isfinite(v).all() for v in (low, high))
            or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError(f"invalid RoboTwin quantiles for {feature}")
    width = high - low
    if not np.isfinite(width).all() or np.any(width < 0):
        raise ValueError(f"invalid RoboTwin quantile range for {feature}")
    return low, np.where(width == 0, epsilon, width)


def _values(value, width):
    rows = np.asarray(value, dtype=np.float32)
    if rows.ndim == 0 or rows.shape[-1] != width or not np.isfinite(rows).all():
        raise ValueError(f"expected finite rows of width {width}")
    return rows


@dataclass(frozen=True)
class RoboTwinIO:
    """Pack raw 14-D state and unpack canonical 55-D action rows."""

    state_indices: np.ndarray
    action_indices: np.ndarray
    state_low: np.ndarray
    state_width: np.ndarray
    action_low: np.ndarray
    action_width: np.ndarray

    @classmethod
    def load(cls, directory: Path):
        pre, post = "policy_preprocessor.json", "policy_postprocessor.json"
        if (_step(directory, pre, "relative_actions_processor")["config"].get("enabled") is not False
                or _step(directory, post, "absolute_actions_processor")["config"].get("enabled") is not False):
            raise ValueError("this RoboTwin contract requires the published absolute-action policy")
        forward = _step(directory, pre, "lingbot_vla_v2_slot_mapping")["config"]
        inverse = _step(directory, post, "lingbot_vla_v2_inverse_slot_mapping")["config"]
        joints = forward["canonical_joints"]
        if (list(joints.items()) != list(inverse["canonical_joints"].items())
                or forward["action_spans"] != inverse["action_spans"]):
            raise ValueError("RoboTwin processor slot maps disagree")
        state_indices = _slot_indices(joints, forward["state_spans"], 14, forward["max_state_dim"])
        action_indices = _slot_indices(joints, inverse["action_spans"], 14, forward["max_action_dim"])
        state_quantiles = _quantiles(directory, _step(directory, pre, "normalizer_processor"),
                                     "observation.state", "STATE")
        action_quantiles = _quantiles(directory, _step(directory, post, "unnormalizer_processor"),
                                      "action", "ACTION")
        return cls(state_indices, action_indices, *state_quantiles, *action_quantiles)

    def encode_state(self, raw_state):
        rows = _values(raw_state, 14)
        canonical = np.zeros((*rows.shape[:-1], 55), dtype=np.float32)
        canonical[..., self.state_indices] = 2.0 * (rows - self.state_low) / self.state_width - 1.0
        return canonical

    def decode_actions(self, canonical_actions):
        rows = _values(canonical_actions, 55)[..., self.action_indices]
        return (rows + 1.0) * self.action_width / 2.0 + self.action_low
