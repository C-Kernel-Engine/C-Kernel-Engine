"""Replay pinned Cosmos DROID diagnostics against CPU PyTorch.

Use python -m tests.replay_v8_cosmos_policy from the repository root.
The Python process binds the prepared input buffers and runs the oracle.
The model under test runs through one checked generated entry per request.
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from tests.test_v8_cosmos_generator_block import fixture_positions, reference_block, reference_norm
from tests.test_v8_cosmos_native_timestep import load_timestep_weights
from tests.test_v8_cosmos_und_prefix import reference_prefix, released_weights
from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_policy_loop
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_cosmos_native_timestep_v8 import timestep_artifact
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.cosmos_droid_observation_v8 import HEIGHT as THREE_VIEW_HEIGHT, WIDTH as THREE_VIEW_WIDTH

from version.v8.scripts.xray_cosmos_bf16_v8 import diagnose_attention, trace
from version.v8.scripts.xray_operation_bundle_v8 import load_bundle, write_bundle

DEPTH = 28
STEPS = 4
PREFIX = (1, 61083, 2015, 1278, 10991, 4950, 1046, 11, 20)
NEGATIVE = (1, 11, 20)
INTERVAL = (960, 1001)
FRAME_HASH = "8f208f57cf6a4a66f8c5c3b6e440c129d324feed2f0445f1cbf37bf02abea1a2"
THREE_VIEW_HASH = "b0a06df0dfd07525114e80cbbb3dc2e7b2dc4b459ef22ef3194f3cab46c787ea"
THREE_VIEW_STATE_HASH = "2550779f9395d6c303b57ba92ba89118411ac9c7ee84c5d5b803fc27d2cabe72"
TOKENIZER_HASH = "4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c"
MROPE_HASH = "77d5cb6de9319114b8a520829d9352a93bd84f1066a5b468b81c288467a2a501"
SCHEDULER_HASH = "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
ATOL, RTOL = 0.015, 0.025
FIRST_LAYER_TAPS = ("normalized", "q", "k", "v", "q_norm", "k_norm",
                    "q_rotary", "k_rotary", "context", "relu2", "output")


def verify(path, digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"fixture hash mismatch: {path}")


def load_weights(release, schema, times):
    directory = release / "transformer"
    weights = released_weights(torch, directory, DEPTH, schema)
    learned = load_timestep_weights(directory)
    vae_file = release / "vae/diffusion_pytorch_model.safetensors"
    vae_config = release / "vae/config.json"
    verify(vae_file, "230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da")
    verify(vae_config, "2af4752d63e8b308b8bfd29798ec6663886583ab228d7c643f559612c54df1ca")
    with safe_open(vae_file, framework="pt") as source:
        weights.update({n: source.get_tensor(n) for n in schema if n.startswith(("encoder.", "quant_conv."))})
    config = json.loads(vae_config.read_text())
    weights["camera.latents_mean"] = torch.tensor(config["latents_mean"], dtype=torch.bfloat16)
    weights["camera.latents_inv_std"] = 1 / torch.tensor(config["latents_std"], dtype=torch.bfloat16)
    index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    for name in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
        with safe_open(directory / index[name], framework="pt") as source:
            weights[name] = source.get_tensor(name)
    raw = {name: value.contiguous().view(torch.uint16).numpy() for name, value in weights.items()}
    inv = 1 / 100000000.0 ** (torch.arange(0, 128, 2).float() / 128)
    time_weights = timestep_artifact(times, 128, learned)
    raw.update(time_weights, inv_freq=inv.numpy())
    return weights, time_weights, raw, inv, learned


def request(frame, frame_hash, action_rows, state, *, three_view=False):
    verify(frame, frame_hash)
    return request_from_canvas(np.load(frame, allow_pickle=False), action_rows, state, three_view=three_view)


def request_from_canvas(camera, action_rows, state, *, three_view):
    height, width = (THREE_VIEW_HEIGHT, THREE_VIEW_WIDTH) if three_view else (32, 32)
    if camera.shape != (3, height, width) or camera.dtype != np.uint8:
        raise ValueError(f"expected a uint8 {height}×{width} RGB frame in CHW layout")
    pixels = (torch.from_numpy(camera)[:, None].float() / 127.5 - 1).bfloat16()
    if three_view:
        rng = np.random.default_rng(721)
        action = F.pad(torch.from_numpy(rng.standard_normal((action_rows, 8), dtype=np.float32) * 0.15), (0, 56))
        vision_rows = height // 32 * (width // 32) * 8
        vision = torch.from_numpy(rng.standard_normal((vision_rows, 192), dtype=np.float32) * 0.15)
    else:
        seed = torch.Generator().manual_seed(721)
        action = torch.randn(action_rows, 64, generator=seed) * 0.15
        vision = torch.randn(2, 192, generator=seed) * 0.15
        action[:, 8:] = 0
    domains = torch.full((len(state) + action_rows,), 8, dtype=torch.int32)
    return pixels, action, vision, domains, state


def full_camera_positions(reference, action_rows, tokens=(PREFIX, NEGATIVE)):
    # A 33-frame rollout compresses into nine temporal VAE positions.
    path = reference / "cosmos_framework/data/generator/sequence_packing/mrope.py"
    verify(path, MROPE_HASH)
    build = runpy.run_path(str(path))["get_3d_mrope_ids_vae_tokens"]
    positions = []
    for branch in tokens:
        count = len(branch)
        video, _ = build(9, THREE_VIEW_HEIGHT // 32, THREE_VIEW_WIDTH // 32, count, fps=15.0, base_fps=24.0)
        action, _ = build(action_rows, 1, 1, count, fps=15.0, base_fps=24.0,
                          temporal_compression_factor=1, base_temporal_compression_factor=4)
        positions.append(torch.cat((video, action), dim=1).T.contiguous())
    return positions


def bind(view, pixels, action, vision, domains, state, *, positions=None, tokens=(PREFIX, NEGATIVE)):
    if positions is None:
        size = len(domains) + 3
        positions = [fixture_positions(torch, len(tokens), size, True) for tokens in (PREFIX, NEGATIVE)]
    for namespace, branch, position in zip(("", "unconditional."), tokens, positions, strict=True):
        count = len(branch)
        size = len(position)
        position_dtype = np.float32 if position.is_floating_point() else np.int32
        view(namespace + "positions", position_dtype)[:] = position.numpy()
        view(namespace + "ranges", np.int32)[:] = [0, count + size, count + size, count + size]
        view(namespace + "und.positions", np.int32)[:] = np.arange(count)[:, None]
        view(namespace + "und.token_ids", np.int32)[:] = branch
        for row in range(count):
            view(namespace + "und.ranges", np.int32)[row] = [0, row + 1, row + 1, row + 1]
    view("camera.video", np.uint16)[:] = pixels.contiguous().view(torch.uint16).numpy()
    view("initial")[:] = action[:, :8].numpy()
    if len(state):
        view("action_state")[:] = state.numpy()
    view("vision.initial")[:] = vision.numpy()
    view("domains", np.int32)[:] = domains.numpy()
    view("guidance_scale")[:] = 3.0


def predict(encoder, new_scheduler, weights, time_weights, inv, learned, times, geometry, inputs, *,
            positions=None, boundary=None, native_gen_inputs=False, compact_trace=None, camera_override=None):
    pixels, action, vision, domains, state = inputs
    held = len(state)

    def linear(name, rows):
        return F.linear(rows, weights[name + ".weight"], weights[name + ".bias"])

    def indexed(name, rows):
        domain = domains[-len(rows):]
        weight = weights[name + ".weight"][domain]
        return torch.bmm(rows.unsqueeze(1), weight).squeeze(1) + weights[name + ".bias"][domain]

    if camera_override is None:
        camera = encoder.encode(pixels[None]).latent_dist.mode()[0]
        camera = ((camera - weights["camera.latents_mean"][:, None, None, None]) *
                  weights["camera.latents_inv_std"][:, None, None, None])
        channels, frames, height, width = camera.shape
        clean_rows = frames * (height // 2) * (width // 2)
        patches = camera.reshape(channels, frames, height // 2, 2, width // 2, 2)
        clean = linear("proj_in", patches.permute(1, 2, 4, 3, 5, 0).reshape(clean_rows, 192))
    else:
        clean = camera_override
        clean_rows = len(clean)
    vision_span = slice(clean_rows, clean_rows + len(vision))
    if boundary is not None and not native_gen_inputs:
        boundary.camera = boundary.bf16_metrics("camera.vision_prefix", clean)
    if compact_trace is not None:
        compact_trace.camera = compact_trace.bf16_metrics("camera.vision_prefix", clean)
    caches = []
    if positions is None:
        positions = [fixture_positions(torch, len(tokens), geometry["rows"], True) for tokens in (PREFIX, NEGATIVE)]
    for tokens, position in zip((PREFIX, NEGATIVE), positions, strict=True):
        prefix = len(tokens)
        text_positions = torch.arange(prefix, dtype=torch.int32)[:, None].repeat(1, 3)
        hidden = weights["und.embed_tokens.weight"][list(tokens)]
        if compact_trace is not None and not caches:
            stem = "und.layer_0."
            norm = reference_norm(torch, hidden, weights[stem + "input_layernorm.weight"])
            native_norm = compact_trace.bf16(stem + "normalized", norm.shape)
            compact_trace.record(0, "first_text_normalization", stem + "normalized", norm)
            compact_trace.record(0, "first_text_projection_same_input", stem + "q",
                                 F.linear(native_norm, weights[stem + "q_proj.weight"]))
        cache = list(reference_prefix(torch, hidden, text_positions, geometry, DEPTH, weights, inv))
        caches.append((position, cache))

    schedulers = [new_scheduler(), new_scheduler()]
    for scheduler in schedulers:
        scheduler.set_timesteps(STEPS, device="cpu", shift=5.0)
        if tuple(int(t) for t in scheduler.timesteps) != tuple(times):
            raise ValueError("generated and publisher timestep schedules differ")
    blocks = []
    for layer in range(DEPTH):
        block = {name: weights[f"layer_{layer}.{name}"] for name in PUBLISHED}
        blocks.append(dict(block, inv_freq=inv))
    results = []
    for step, timestep in enumerate(times):
        if boundary is not None and step:
            action = boundary.fp32(f"step_{step - 1}_next_latent", action.shape)
            vision = boundary.fp32(f"vision.step_{step - 1}_next_latent", vision.shape)
        phase = 0.001 * timestep * torch.from_numpy(time_weights["time_embedder.frequencies"])
        features = torch.cat((phase.cos(), phase.sin()))[None]
        for layer in (1, 2):
            base = f"time_embedder.linear_{layer}."
            features = F.linear(features, torch.from_numpy(learned[base + "weight"]),
                                torch.from_numpy(learned[base + "bias"]))
            if layer == 1:
                features = F.silu(features)
        time_row = features.bfloat16()
        all_actions = torch.cat((F.pad(state, (0, 56)), action))
        projected = indexed("ingress", all_actions.bfloat16()) + weights["modality_bias"]
        action_embedding = torch.cat((projected[:held], projected[held:] + time_row))
        embedding = torch.cat((clean, linear("proj_in", vision.bfloat16()) + time_row, action_embedding))
        guidance = INTERVAL[0] <= timestep <= INTERVAL[1]
        branches = []
        for branch, (positions, cache) in enumerate(caches if guidance else caches[:1]):
            prefix = "unconditional" if branch else "conditional"
            scope = f"denoise_{step}." + ("unconditional." if branch else "")
            hidden = embedding
            if boundary is not None:
                if native_gen_inputs:
                    hidden = boundary.bf16(scope + "joint_input", embedding.shape)
                else:
                    boundary.record(step, prefix + ".gen_input", scope + "joint_input", embedding)
            for layer, (block, (_, key, value, _, _)) in enumerate(zip(blocks, cache, strict=True)):
                if native_gen_inputs:
                    cache_scope = ("unconditional." if branch else "") + f"und.layer_{layer}."
                    key = boundary.bf16(cache_scope + "cross_key", key.shape)
                    value = boundary.bf16(cache_scope + "v", value.shape)
                output = scope + f"layer_{layer}.output"
                block_result = reference_block(torch, hidden, key, value, positions, geometry, block)
                if compact_trace is not None and not step and not branch and not layer:
                    stem = scope + "layer_0."
                    for name in FIRST_LAYER_TAPS:
                        compact_trace.record(step, f"first_gen_connected.{name}", stem + name, block_result[name])
                    native_x = compact_trace.bf16(scope + "joint_input", hidden.shape)
                    native_k = compact_trace.bf16("und.layer_0.cross_key", key.shape)
                    native_v = compact_trace.bf16("und.layer_0.v", value.shape)
                    local = reference_block(torch, native_x, native_k, native_v, positions, geometry, block)
                    for name in FIRST_LAYER_TAPS:
                        compact_trace.record(step, f"first_gen_native_inputs.{name}", stem + name, local[name])
                if boundary is not None and not native_gen_inputs and scope + f"layer_{layer}.context" == boundary.checkpoint:
                    heads, dim = geometry["heads"], geometry["dim"]
                    kv_heads = geometry["kv_heads"]
                    boundary.attention = {
                        "query": block_result["q_rotary"].reshape(-1, heads, dim),
                        "key": torch.cat((key, block_result["k_rotary"].reshape(-1, kv_heads, dim))),
                        "value": torch.cat((value, block_result["v"].reshape(-1, kv_heads, dim))),
                        "oracle": block_result["context"].float(),
                    }
                hidden = block_result["output"]
                if native_gen_inputs:
                    label = f"{prefix}.layer_{layer}"
                    boundary.record(step, label + ".output_same_gen_inputs", output, hidden)
                    if layer:
                        native_input = boundary.bf16(scope + f"layer_{layer - 1}.output", hidden.shape)
                        local = reference_block(torch, native_input, key, value, positions, geometry, block)["output"]
                    else:
                        local = hidden
                    boundary.record(step, label + ".output_same_layer_inputs", output, local)
            rows = reference_norm(torch, hidden, weights["norm_moe_gen.weight"])
            velocities = (indexed("readout", rows[-len(action):]), linear("proj_out", rows[vision_span]))
            branches.append(velocities)
            if boundary is not None:
                action_port = "noisy_velocity" if held else "velocity"
                suffix = "_same_gen_inputs" if native_gen_inputs else ""
                boundary.record(step, prefix + ".action_velocity" + suffix, scope + action_port, velocities[0])
                boundary.record(step, prefix + ".vision_velocity" + suffix, scope + "vision_velocity", velocities[1])
                if not native_gen_inputs:
                    native_action = boundary.bf16(scope + "action_normalized", (len(domains), rows.shape[-1]))
                    native_vision = boundary.bf16(scope + "vision_normalized", rows[vision_span].shape)
                    boundary.record(step, prefix + ".action_readout", scope + action_port,
                                    indexed("readout", native_action[-len(action):]))
                    boundary.record(step, prefix + ".vision_readout", scope + "vision_velocity",
                                    linear("proj_out", native_vision))
        if guidance:
            proposed_action, proposed_vision = (u + 3.0 * (c - u) for c, u in zip(*branches, strict=True))
        else:
            proposed_action, proposed_vision = branches[0]
        proposed_action = proposed_action.float()
        proposed_action[:, 8:] = 0
        if compact_trace is not None:
            for name, proposed in (("action", proposed_action), ("vision", proposed_vision.float())):
                namespace = "" if name == "action" else "vision."
                native = compact_trace.fp32(f"{namespace}step_{step}_velocity", proposed.shape)
                compact_trace.steps[step][name + "_connected_velocity"] = error_metrics(native.numpy(), proposed.numpy())
        action, vision = [
            scheduler.step(velocity[None], timestep, state[None], return_dict=False)[0][0]
            for scheduler, velocity, state in zip(schedulers, (proposed_action, proposed_vision.float()),
                                                   (action, vision), strict=True)
        ]
        results.append((action[:, :8].numpy(), vision.numpy()))
    return results


def error_metrics(actual, expected):
    error = np.abs(actual - expected)
    if not np.isfinite(error).all():
        raise ValueError("nonfinite Cosmos comparison")
    return {"max_abs": float(error.max()), "elements": error.size,
            "different": int(np.count_nonzero(error)),
            "outside": int(np.count_nonzero(error > ATOL + RTOL * np.abs(expected)))}


class BoundaryReplay:
    def __init__(self, view, steps, new_scheduler):
        self.view = view
        self.steps = [{} for _ in steps]
        self.camera = None
        self.checkpoint = None
        self.attention = None
        self.schedulers = [new_scheduler(), new_scheduler()]
        for scheduler in self.schedulers:
            scheduler.set_timesteps(len(steps), device="cpu", shift=5.0)
            if tuple(int(t) for t in scheduler.timesteps) != tuple(steps):
                raise ValueError("generated and publisher timestep schedules differ")

    def fp32(self, name, shape):
        return torch.from_numpy(self.view(name).copy()).reshape(shape)

    def bf16(self, name, shape):
        return torch.from_numpy(self.view(name, np.uint16).copy()).view(torch.bfloat16).reshape(shape)

    def bf16_metrics(self, name, expected):
        actual = self.bf16(name, expected.shape)
        return error_metrics(actual.float().numpy(), expected.float().numpy())

    def record(self, step, label, name, expected):
        self.steps[step][label] = self.bf16_metrics(name, expected)

    def replay_solver(self, times, inputs):
        # Feed PyTorch the generated velocities and latents, including history.
        # This isolates solver arithmetic from both denoiser branches.
        _, action, vision, _, _ = inputs
        for prefix, scheduler, initial in zip(("", "vision."), self.schedulers, (action, vision), strict=True):
            latent = initial
            for step, timestep in enumerate(times):
                velocity = self.fp32(f"{prefix}step_{step}_velocity", latent.shape)
                result = scheduler.step(velocity[None], timestep, latent[None], return_dict=False)[0][0]
                latent = self.fp32(f"{prefix}step_{step}_next_latent", latent.shape)
                label = "vision_solver" if prefix else "action_solver"
                self.steps[step][label] = error_metrics(latent.numpy(), result.numpy())


def compare(view, reference):
    result = []
    for step, (action, vision) in enumerate(reference):
        padded = view(f"step_{step}_next_latent").reshape(len(action), 64)
        if np.count_nonzero(padded[:, 8:]):
            raise ValueError("generated action padding must be zero")
        row = {}
        for name, actual, expected in (("action", padded[:, :8], action),
                                       ("vision", view(f"vision.step_{step}_next_latent").reshape(vision.shape), vision)):
            row[name] = error_metrics(actual, expected)
        result.append(row)
    np.testing.assert_array_equal(view("action_output").reshape(action.shape), padded[:, :8])
    return result


def standalone_probe(bundle, graph, identity, arena, names, threads):
    """Use the shared C-only arena probe outside the source tree."""
    source = Path(__file__).resolve().parents[1] / "version/v8/testing/checked_arena_probe.c"
    layout = json.loads((bundle / "layout.json").read_text())["memory"]
    buffers = {item["name"]: item for item in layout["activations"]["buffers"]}
    with tempfile.TemporaryDirectory(prefix="cke-native-replay-") as directory:
        work = Path(directory)
        library = work / "generated.so"
        shutil.copyfile(bundle / library.name, library)
        verify(library, identity["library_sha256"])
        subprocess.run([
            "cc", "-std=c11", "-Wall", "-Werror", f"-DENTRY={graph['native_entry']['function']}",
            f"-DARENA_BYTES={len(arena)}", f'-DEXPECTED_ID="{identity["build_identity_sha256"]}"',
            str(source), "-L.", "-Wl,-rpath,$ORIGIN", "-l:generated.so", "-o", "probe",
        ], cwd=work, check=True)
        with tempfile.TemporaryFile(dir=bundle) as source_arena, tempfile.TemporaryFile(dir=bundle) as result:
            source_arena.write(memoryview(arena).cast("B"))
            source_arena.seek(0)
            subprocess.run([str(work / "probe")], cwd=work, stdin=source_arena, stdout=result, check=True,
                           env={"CK_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)})
            if result.tell() != len(arena):
                raise ValueError("native probe returned the wrong arena size")
            checks = {}
            for name in names:
                item = buffers[name]
                result.seek(item["abs_offset"])
                data = result.read(item["size"])
                if len(data) != item["size"]:
                    raise ValueError(f"{name}: incomplete standalone C result")
                checks[name] = hashlib.sha256(data).hexdigest()
            return checks


def measure(function, repetitions):
    durations = []
    for _ in range(repetitions):
        start = perf_counter()
        output = function()
        durations.append(perf_counter() - start)
    return output, durations


def run_offline_requests(args, requests, native, view, positions, identity):
    results = []
    for item in requests:
        current = request_from_canvas(item.canvas, args.action_rows, torch.from_numpy(item.state), three_view=True)
        bind(view, *current, positions=positions, tokens=(item.token_ids, NEGATIVE))
        for _ in range(args.warmups):
            native()
        _, seconds = measure(native, args.repeats)
        actions = view("action_output").copy()
        if not np.isfinite(actions).all():
            raise ValueError("native policy returned nonfinite actions")
        # The RoboLab joint policy exposes the observed gripper convention.
        actions[:, -1] = np.float32(1.0) - actions[:, -1]
        results.append({
            "observation_sha256": item.sha256, "token_ids": item.token_ids,
            "canvas_sha256": hashlib.sha256(item.canvas.tobytes()).hexdigest(),
            "state_sha256": hashlib.sha256(item.state.tobytes()).hexdigest(),
            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "actions": actions.tolist(), "native_seconds": seconds,
        })
    result = {
        "execution": "PASS", "parity": "NOT_TESTED", "seed": 721,
        "profile": "cosmos_droid_joint_480_literal_instruction",
        "action_contract": "32 rows of seven absolute joint positions in radians and one gripper value in observed convention",
        "build_identity": identity["build_identity_sha256"], "tokenizer_sha256": TOKENIZER_HASH,
        "threads": args.threads, "warmups_per_request": args.warmups, "requests": results,
    }
    (args.output / "actions.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="NVIDIA cosmos-framework checkout")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frame", type=Path, help="CHW RGB NumPy frame for the pinned diagnostic")
    source.add_argument("--observation", type=Path, action="append",
                        help="RoboLab NPZ packet with three RGB cameras, instruction and raw joints/gripper")
    source.add_argument("--instruction",
                        help="literal instruction for individual --wrist/--exterior-left/--exterior-right files")
    parser.add_argument("--wrist", type=Path)
    parser.add_argument("--exterior-left", type=Path)
    parser.add_argument("--exterior-right", type=Path)
    parser.add_argument("--joints", type=float, nargs=7, metavar="RAD")
    parser.add_argument("--gripper", type=float, metavar="VALUE")
    parser.add_argument("--native-only", action="store_true", help="run the generated offline policy without the PyTorch oracle")
    parser.add_argument("--solver-xray", action="store_true",
                        help="trace early camera/text/attention edges and replay the solvers on identical native velocities")
    parser.add_argument("--camera-control", action="store_true",
                        help="substitute only the native camera prefix into the independent policy replay")
    parser.add_argument("--three-view", action="store_true",
                        help="replay the pinned 544×736 three-camera canvas with prepared text IDs and noise")
    parser.add_argument("--frame-sha256", help="override the reduced fixture hash")
    parser.add_argument("--output", type=Path, required=True, help="new directory for generated C and report")
    parser.add_argument("--action-rows", type=int, choices=(4, 32), default=32)
    parser.add_argument("--action-state", type=Path, help="prepared normalized FP32 [1, 8] state row")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1,
                        help="untimed executions per runtime; use zero for a first-call diagnostic")
    parser.add_argument("--xray", action="store_true", help="emit standalone projection and attention packets")
    parser.add_argument("--standalone", action="store_true",
                        help="also run the shared C-only probe; needs two arena-sized temporary files")
    parser.add_argument("--compact", action="store_true", help="reuse intermediate activation storage")
    args = parser.parse_args()
    if args.camera_control and not args.solver_xray:
        parser.error("--camera-control requires --solver-xray to retain the camera prefix")
    if args.compact and args.xray:
        parser.error("X-Ray requires a build that retains intermediate activations")
    if args.threads < 1 or args.repeats < 1 or args.warmups < 0:
        parser.error("threads and repeats must be positive and warmups nonnegative")
    files = (args.wrist, args.exterior_left, args.exterior_right)
    raw = (*files, args.joints, args.gripper)
    if args.instruction is not None and any(value is None for value in raw):
        parser.error("--instruction requires three cameras, seven --joints and --gripper")
    if args.instruction is None and any(value is not None for value in raw):
        parser.error("individual cameras and state require --instruction")
    observations = bool(args.observation) or args.instruction is not None
    if observations:
        if (not args.native_only or args.frame_sha256 or args.action_state or args.action_rows != 32
                or args.xray or args.standalone or args.solver_xray):
            parser.error("--observation requires --native-only and uses the fixed three-camera profile")
        args.three_view = args.compact = True
    if args.native_only and not observations:
        parser.error("--native-only requires --observation or --instruction")
    if args.three_view and not observations and (not args.compact or args.action_rows != 32 or args.action_state is None):
        parser.error("--three-view requires --compact, 32 action rows and the pinned state")
    if args.three_view and args.frame_sha256 and args.frame_sha256 != THREE_VIEW_HASH:
        parser.error("--three-view requires the pinned three-camera fixture")
    frame_hash = args.frame_sha256 or (THREE_VIEW_HASH if args.three_view else FRAME_HASH)
    os.environ["CK_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    rows = args.action_rows
    state = np.empty((0, 8), dtype=np.float32)
    state_sha256 = None
    if args.action_state is not None:
        state = np.load(args.action_state, allow_pickle=False)
        if state.shape != (1, 8) or state.dtype != np.float32 or not np.isfinite(state).all():
            parser.error("action state must be a finite normalized FP32 [1, 8] array")
        state_sha256 = hashlib.sha256(args.action_state.read_bytes()).hexdigest()
    if args.three_view and not observations and state_sha256 != THREE_VIEW_STATE_HASH:
        parser.error("--three-view requires the pinned state row")
    tokens = (PREFIX, NEGATIVE)
    if observations:
        from tokenizers import Tokenizer
        from version.v8.scripts.cosmos_droid_observation_v8 import read_camera_files, read_observation

        tokenizer_path = args.checkpoint / "text_tokenizer/tokenizer.json"
        verify(tokenizer_path, TOKENIZER_HASH)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        requests = ([read_observation(path, tokenizer) for path in args.observation] if args.observation
                    else [read_camera_files(files, args.instruction, args.joints, args.gripper, tokenizer)])
        if len({len(item.token_ids) for item in requests}) != 1:
            parser.error("one resident bundle requires equal token counts in all observations")
        state = requests[0].state
        tokens = (requests[0].token_ids, NEGATIVE)
        inputs = request_from_canvas(requests[0].canvas, rows, torch.from_numpy(state), three_view=True)
    else:
        inputs = request(args.frame, frame_hash, rows, torch.from_numpy(state), three_view=args.three_view)
    positions = full_camera_positions(args.reference, len(inputs[3]), tokens) if args.three_view else None
    height, width = (THREE_VIEW_HEIGHT, THREE_VIEW_WIDTH) if args.three_view else (32, 32)
    noisy_rows = len(inputs[2])
    scheduler = args.reference / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    verify(scheduler, SCHEDULER_HASH)
    new_scheduler = None if observations else runpy.run_path(str(scheduler))["FlowUniPCMultistepScheduler"]
    args.output.mkdir(parents=True)
    geometry = dict(width=2048, heads=16, kv_heads=8, dim=128, inner=9216, axis_pairs=(20, 20))
    graph_geometry = {key: value for key, value in geometry.items() if key != "width"}
    if args.three_view:
        graph_geometry["position_dtype"] = "fp32"
    graph, config, schema, times = build_policy_loop(
        DEPTH, rows + len(state), noisy_rows, STEPS, 5.0, observation_rows=len(tokens[0]), vocabulary=131072,
        height=height, width=width, unconditional_prefix_rows=len(NEGATIVE), native_unconditional=True,
        guidance_interval=INTERVAL, raw_action_width=8, conditioned_action_rows=len(state), **graph_geometry,
    )
    weights, time_weights, raw, inv, learned = load_weights(args.checkpoint, schema, times)
    outputs = ["action_output"] + [
        f"{prefix}step_{index}_next_latent"
        for index in range(len(times)) for prefix in ("", "vision.")
    ]
    if args.solver_xray:
        outputs.extend(f"{prefix}step_{index}_velocity" for prefix in ("", "vision.") for index in range(len(times)))
        outputs.extend(("camera.vision_prefix", "und.layer_0.normalized", "und.layer_0.q",
                        "und.layer_0.cross_key", "und.layer_0.v", "denoise_0.joint_input"))
        outputs.extend("denoise_0.layer_0." + name for name in FIRST_LAYER_TAPS)
    run, arena, view, _ = compile_checked_weight_graph(
        args.output, graph, raw, schema, source_config=config,
        preserve_activations=outputs if args.compact else None,
    )
    bind(view, *inputs, positions=positions, tokens=tokens)
    identity = json.loads((args.output / "build-identity.json").read_text())
    standalone = None
    if args.standalone:
        names = ("action_output", f"vision.step_{len(times) - 1}_next_latent")
        standalone = standalone_probe(args.output, graph, identity, arena, names, args.threads)

    def native():
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated entry failed with status {status}")

    if observations:
        return run_offline_requests(args, requests, native, view, positions, identity)

    for _ in range(args.warmups):
        native()
    _, native_seconds = measure(native, args.repeats)
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

    encoder = AutoencoderKLWan.from_pretrained(args.checkpoint / "vae", torch_dtype=torch.bfloat16).eval()
    clean_rows = height // 32 * (width // 32)
    oracle_geometry = dict(geometry, rows=rows + len(state) + clean_rows + noisy_rows, prefix_rows=len(PREFIX))

    compact_trace = BoundaryReplay(view, times, new_scheduler) if args.solver_xray else None

    @torch.inference_mode()
    def oracle(boundary=None, *, native_gen_inputs=False, trace_first=False, camera_override=None):
        return predict(encoder, new_scheduler, weights, time_weights, inv, learned, times, oracle_geometry, inputs,
                       positions=positions, boundary=boundary, native_gen_inputs=native_gen_inputs,
                       compact_trace=compact_trace if trace_first else None, camera_override=camera_override)

    for _ in range(args.warmups):
        oracle()
    reference, oracle_seconds = measure(oracle, args.repeats)
    comparison = compare(view, reference)
    parity = all(not value["outside"] for step in comparison for value in step.values())
    solver_trace = None
    if compact_trace is not None:
        oracle(trace_first=True)
        compact_trace.replay_solver(times, inputs)
        solver_trace = {"camera": compact_trace.camera, "steps": compact_trace.steps}
    camera_control = None
    if args.camera_control:
        shape = (clean_rows, geometry["width"])
        native_camera = compact_trace.bf16("camera.vision_prefix", shape)
        camera_control = compare(view, oracle(camera_override=native_camera))
    if standalone is not None:
        for name, digest in standalone.items():
            if hashlib.sha256(view(name).tobytes()).hexdigest() != digest:
                raise ValueError(f"{name}: standalone C result differs")
    fixture = "three_camera_prepared_policy" if args.three_view else "reduced_camera_policy"
    summary = dict(
        execution="PASS", parity="PASS" if parity else "FAIL", fixture=fixture, camera_shape=[height, width],
        arena_bytes=len(arena), compact=args.compact,
        build_identity=identity["build_identity_sha256"], torch_version=torch.__version__,
        threads=args.threads, architecture=platform.machine(), frame_sha256=frame_hash,
        torch_mkldnn=torch.backends.mkldnn.enabled, noise_seed=721,
        scheduler_sha256=SCHEDULER_HASH, action_rows=rows, conditioned_action_rows=len(state), action_state_sha256=state_sha256,
        depth=DEPTH, timesteps=list(times),
        guidance=3, guidance_interval=INTERVAL, atol=ATOL, rtol=RTOL,
        warmups=args.warmups, native_seconds=native_seconds, oracle_seconds=oracle_seconds, native_median=median(native_seconds),
        oracle_median=median(oracle_seconds), comparisons=comparison,
        standalone="PASS" if standalone is not None else "NOT_TESTED", standalone_output_sha256=standalone,
        compact_boundary_trace=solver_trace, native_camera_only_control=camera_control,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if args.xray:
        diagnostics = trace(torch, view, weights, geometry, depth=DEPTH, runtime=args.output / "generated.so",
              directory=args.output / "xray", generator_input="denoise_0.joint_input")
        boundary = BoundaryReplay(view, times, new_scheduler)
        boundary.checkpoint = diagnostics["first_attention_replay"]["checkpoint"]
        oracle(boundary)
        xray = args.output / "xray"
        packet = xray / "attention" / "bundle.json"
        manifest, _ = load_bundle(packet)
        connected = None
        if boundary.attention is not None:
            tensors = {}
            for name, value in boundary.attention.items():
                spec = manifest["tensors"][name]
                data = value if name == "oracle" else value.view(torch.uint16)
                tensors[name] = data.contiguous().numpy(), spec["dtype"], spec["axes"]
            connected = write_bundle(xray / "connected_attention", operation=manifest["operation"],
                provider=manifest["provider"], contract=manifest["contract"], context=manifest["context"],
                runtime=args.output / "generated.so", tensors=tensors, embed_runtime=True)
        summary["attention_diagnosis"] = diagnose_attention(packet, xray / "attribution_replay", connected)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary["attention_diagnosis"]), flush=True)
        oracle(boundary, native_gen_inputs=True)
        boundary.replay_solver(times, inputs)
        report = {"build_identity": summary["build_identity"], "camera_prefix": boundary.camera,
                  "steps": boundary.steps}
        (args.output / "xray/boundaries.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if parity and summary.get("attention_diagnosis", {}).get("verdict") != "insufficient_capture" else 1


if __name__ == "__main__":
    raise SystemExit(main())
