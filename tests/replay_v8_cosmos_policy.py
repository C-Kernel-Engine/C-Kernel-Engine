"""Replay the pinned reduced-geometry Cosmos DROID request against CPU PyTorch.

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
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from safetensors import safe_open
from torch.nn import functional as F

from tests.test_v8_cosmos_generator_block import fixture_positions, reference_block, reference_norm
from tests.test_v8_cosmos_native_timestep import load_timestep_weights
from tests.test_v8_cosmos_und_prefix import reference_prefix, released_weights
from version.v8.scripts.build_cosmos_camera_policy_step_v8 import build_policy_loop
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_cosmos_native_timestep_v8 import timestep_artifact
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

from version.v8.scripts.xray_cosmos_bf16_v8 import trace

DEPTH = 28
STEPS = 4
PREFIX = (1, 61083, 2015, 1278, 10991, 4950, 1046, 11, 20)
NEGATIVE = (1, 11, 20)
INTERVAL = (960, 1001)
FRAME_HASH = "8f208f57cf6a4a66f8c5c3b6e440c129d324feed2f0445f1cbf37bf02abea1a2"
SCHEDULER_HASH = "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
ATOL, RTOL = 0.015, 0.025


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


def request(frame, frame_hash, action_rows, state):
    verify(frame, frame_hash)
    camera = np.load(frame, allow_pickle=False)
    if camera.shape != (3, 32, 32) or camera.dtype != np.uint8:
        raise ValueError("expected a uint8 32×32 RGB frame in CHW layout")
    pixels = (torch.from_numpy(camera)[:, None].float() / 127.5 - 1).bfloat16()
    seed = torch.Generator().manual_seed(721)
    action = torch.randn(action_rows, 64, generator=seed) * 0.15
    vision = torch.randn(2, 192, generator=seed) * 0.15
    action[:, 8:] = 0
    domains = torch.full((len(state) + action_rows,), 8, dtype=torch.int32)
    return pixels, action, vision, domains, state


def bind(view, pixels, action, vision, domains, state):
    size = len(domains) + 3
    for namespace, tokens in (("", PREFIX), ("unconditional.", NEGATIVE)):
        count = len(tokens)
        view(namespace + "positions", np.int32)[:] = fixture_positions(torch, count, size, True).numpy()
        view(namespace + "ranges", np.int32)[:] = [0, count + size, count + size, count + size]
        view(namespace + "und.positions", np.int32)[:] = np.arange(count)[:, None]
        view(namespace + "und.token_ids", np.int32)[:] = tokens
        for row in range(count):
            view(namespace + "und.ranges", np.int32)[row] = [0, row + 1, row + 1, row + 1]
    view("camera.video", np.uint16)[:] = pixels.contiguous().view(torch.uint16).numpy()
    view("initial")[:] = action[:, :8].numpy()
    if len(state):
        view("action_state")[:] = state.numpy()
    view("vision.initial")[:] = vision.numpy()
    view("domains", np.int32)[:] = domains.numpy()
    view("guidance_scale")[:] = 3.0


def predict(encoder, new_scheduler, weights, time_weights, inv, learned, times, geometry, inputs, *, boundary=None, native_gen_inputs=False):
    pixels, action, vision, domains, state = inputs
    held = len(state)

    def linear(name, rows):
        return F.linear(rows, weights[name + ".weight"], weights[name + ".bias"])

    def indexed(name, rows):
        domain = domains[-len(rows):]
        weight = weights[name + ".weight"][domain]
        return torch.bmm(rows.unsqueeze(1), weight).squeeze(1) + weights[name + ".bias"][domain]

    camera = encoder.encode(pixels[None]).latent_dist.mode()[0]
    camera = ((camera - weights["camera.latents_mean"][:, None, None, None]) *
              weights["camera.latents_inv_std"][:, None, None, None])
    clean = linear("proj_in", camera.permute(1, 2, 3, 0).reshape(1, 192))
    if boundary is not None and not native_gen_inputs:
        boundary.camera = boundary.bf16_metrics("camera.vision_prefix", clean)
    caches = []
    for tokens in (PREFIX, NEGATIVE):
        prefix = len(tokens)
        positions = torch.arange(prefix, dtype=torch.int32)[:, None].repeat(1, 3)
        hidden = weights["und.embed_tokens.weight"][list(tokens)]
        cache = list(reference_prefix(torch, hidden, positions, geometry, DEPTH, weights, inv))
        caches.append((fixture_positions(torch, prefix, geometry["rows"], True), cache))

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
                hidden = reference_block(torch, hidden, key, value, positions, geometry, block)["output"]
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
            velocities = (indexed("readout", rows[-len(action):]), linear("proj_out", rows[1:3]))
            branches.append(velocities)
            if boundary is not None:
                action_port = "noisy_velocity" if held else "velocity"
                suffix = "_same_gen_inputs" if native_gen_inputs else ""
                boundary.record(step, prefix + ".action_velocity" + suffix, scope + action_port, velocities[0])
                boundary.record(step, prefix + ".vision_velocity" + suffix, scope + "vision_velocity", velocities[1])
                if not native_gen_inputs:
                    native_action = boundary.bf16(scope + "action_normalized", (len(domains), rows.shape[-1]))
                    native_vision = boundary.bf16(scope + "vision_normalized", rows[1:3].shape)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="NVIDIA cosmos-framework checkout")
    parser.add_argument("--frame", type=Path, required=True, help="32×32 CHW RGB NumPy frame")
    parser.add_argument("--frame-sha256", default=FRAME_HASH, help="defaults to the recorded DROID fixture")
    parser.add_argument("--output", type=Path, required=True, help="new directory for generated C and report")
    parser.add_argument("--action-rows", type=int, choices=(4, 32), default=32)
    parser.add_argument("--action-state", type=Path, help="prepared normalized FP32 [1, 8] state row")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--xray", action="store_true", help="emit standalone projection and attention packets")
    parser.add_argument("--standalone", action="store_true",
                        help="also run the shared C-only probe; needs two arena-sized temporary files")
    parser.add_argument("--compact", action="store_true", help="reuse intermediate activation storage")
    args = parser.parse_args()
    if args.compact and args.xray:
        parser.error("X-Ray requires a build that retains intermediate activations")
    if args.threads < 1 or args.repeats < 1:
        parser.error("thread and repetition counts must be positive")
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
    inputs = request(args.frame, args.frame_sha256, rows, torch.from_numpy(state))
    scheduler = args.reference / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    verify(scheduler, SCHEDULER_HASH)
    new_scheduler = runpy.run_path(str(scheduler))["FlowUniPCMultistepScheduler"]
    args.output.mkdir(parents=True)
    geometry = dict(width=2048, heads=16, kv_heads=8, dim=128, inner=9216, axis_pairs=(20, 20))
    graph, config, schema, times = build_policy_loop(
        DEPTH, rows + len(state), 2, STEPS, 5.0, observation_rows=len(PREFIX), vocabulary=131072, height=32, width=32,
        unconditional_prefix_rows=len(NEGATIVE), native_unconditional=True, guidance_interval=INTERVAL,
        raw_action_width=8, conditioned_action_rows=len(state), **{
            key: value for key, value in geometry.items() if key != "width"
        },
    )
    weights, time_weights, raw, inv, learned = load_weights(args.checkpoint, schema, times)
    outputs = ["action_output"] + [
        f"{prefix}step_{index}_next_latent"
        for index in range(len(times)) for prefix in ("", "vision.")
    ]
    run, arena, view, _ = compile_checked_weight_graph(
        args.output, graph, raw, schema, source_config=config,
        preserve_activations=outputs if args.compact else None,
    )
    bind(view, *inputs)
    identity = json.loads((args.output / "build-identity.json").read_text())
    standalone = None
    if args.standalone:
        names = ("action_output", f"vision.step_{len(times) - 1}_next_latent")
        standalone = standalone_probe(args.output, graph, identity, arena, names, args.threads)

    def native():
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated entry failed with status {status}")

    native()
    _, native_seconds = measure(native, args.repeats)
    encoder = AutoencoderKLWan.from_pretrained(args.checkpoint / "vae", torch_dtype=torch.bfloat16).eval()
    oracle_geometry = dict(geometry, rows=rows + len(state) + 3, prefix_rows=len(PREFIX))

    @torch.inference_mode()
    def oracle(boundary=None, *, native_gen_inputs=False):
        return predict(encoder, new_scheduler, weights, time_weights, inv, learned, times, oracle_geometry, inputs,
                       boundary=boundary, native_gen_inputs=native_gen_inputs)

    oracle()
    reference, oracle_seconds = measure(oracle, args.repeats)
    comparison = compare(view, reference)
    parity = all(not value["outside"] for step in comparison for value in step.values())
    if standalone is not None:
        for name, digest in standalone.items():
            if hashlib.sha256(view(name).tobytes()).hexdigest() != digest:
                raise ValueError(f"{name}: standalone C result differs")
    summary = dict(
        execution="PASS", parity="PASS" if parity else "FAIL", fixture="reduced_camera_policy",
        arena_bytes=len(arena), compact=args.compact,
        build_identity=identity["build_identity_sha256"], torch_version=torch.__version__,
        threads=args.threads, architecture=platform.machine(), frame_sha256=args.frame_sha256,
        torch_mkldnn=torch.backends.mkldnn.enabled, noise_seed=721,
        scheduler_sha256=SCHEDULER_HASH, action_rows=rows, conditioned_action_rows=len(state), action_state_sha256=state_sha256,
        depth=DEPTH, timesteps=list(times),
        guidance=3, guidance_interval=INTERVAL, atol=ATOL, rtol=RTOL,
        native_seconds=native_seconds, oracle_seconds=oracle_seconds, native_median=median(native_seconds),
        oracle_median=median(oracle_seconds), comparisons=comparison,
        standalone="PASS" if standalone is not None else "NOT_TESTED", standalone_output_sha256=standalone,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if args.xray:
        trace(torch, view, weights, geometry, depth=DEPTH, runtime=args.output / "generated.so",
              directory=args.output / "xray", generator_input="denoise_0.joint_input")
        boundary = BoundaryReplay(view, times, new_scheduler)
        oracle(boundary)
        oracle(boundary, native_gen_inputs=True)
        boundary.replay_solver(times, inputs)
        report = {"build_identity": summary["build_identity"], "camera_prefix": boundary.camera,
                  "steps": boundary.steps}
        (args.output / "xray/boundaries.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if parity else 1


if __name__ == "__main__":
    raise SystemExit(main())
