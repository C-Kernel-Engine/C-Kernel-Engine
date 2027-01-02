"""Bind an already generated, trusted v8 package to a native Linux service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, NamedTuple

V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parents[1]
sys.path.insert(0, str(ROOT))
from server.native.stage_worker import check_native_payload, dependencies
from version.v8.scripts.bf16_targets_v8 import TARGETS, target_flags


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Adapter(NamedTuple):
    symbol: str
    media: str
    max_bytes: int
    slots: set
    commands: list
    limits: dict
    windowed: bool = False


# Registered adapter ABI. Only these trusted C symbols can appear in emitted code.
def sequence_adapter(symbol, paired=False):
    parts = ("encoder", "decoder") if paired else ("encoder",)
    return Adapter(symbol, "audio/wav", 1048576,
                   {part+"_"+key for part in parts for key in ("lib", "weights", "manifest")},
                   [["--audio", "*"], ["--repl"]], {"max_frames": 448000, "sample_rate": 16000})


SEQUENCES = {
    "audio_transducer": sequence_adapter("ck_worker_audio_transducer"),
    "audio_cross": sequence_adapter("ck_worker_audio_cross", True),
    "audio_cached": sequence_adapter("ck_worker_audio_cached"),
}
ADAPTERS = {
    **SEQUENCES,
    "wordpiece_embeddings": Adapter(
        "ck_worker_embeddings", "application/json", 65536, {"encoder_weights", "lexicon"},
        [["--probe"]], {}),
    "audio_window": Adapter(
        "ck_worker_audio_window", "audio/wav", 1048576, {"archive"},
        [["--audio", "*", "--language", "*"], ["--pcm", "*", "--language", "*"], ["--repl", "--language", "*"]],
        {"sample_rate": 16000, "max_frames": 448000, "frame_ms": 1000, "pcm_sessions": 8, "idle_seconds": 3600}, windowed=True),
    "audio_pair": Adapter(
        "ck_worker_audio_pair", "audio/wav", 1048576,
        {"encoder_lib", "encoder_weights", "encoder_manifest",
         "decoder_lib", "decoder_weights", "decoder_manifest"},
        [["--audio", "*"], ["--repl"]], {"max_frames": 448000, "sample_rate": 16000,
         "file_bytes": 4194304, "file_frames": 1440000, "window_frames": 480000,
         "timestamp_frames": 320, "hint_bytes": 1024, "hint_tokens": 64,
         "file_tokens": 224, "file_windows": 16}),
    "lexicon": Adapter(
        "ck_worker_lexicon", "application/json", 65536, {"frontend", "lexicon", "bundle"},
        [["--prompt", "*", "--output", "*"], ["--output-dir", "*"]], {"max_text_bytes": 1024, "output_rate": 24000,
         "stream_bytes": 8192}),
}


def check_identity(service):
    fields = {
        "family": r"[a-z][a-z0-9_-]{0,63}",
        "schema": r"cke\.[a-z][a-z0-9_]*\.capabilities\.v1",
    }
    for key, pattern in fields.items():
        value = service.get(key)
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError("invalid service family or capability schema")


def serving_contract(profile, circuit):
    service = circuit.get("contract", {}).get("serving")
    if (not isinstance(service, dict) or circuit.get("name") != profile["circuit"]
            or service.get("provider") != profile["provider"] or profile["provider"] not in ADAPTERS):
        raise ValueError("incompatible circuit and service provider")
    adapter = ADAPTERS[service["provider"]]
    check_identity(service)
    inputs = profile.get("input_adapters", [])
    if (not isinstance(inputs, list) or any(not isinstance(name, str) or name not in INPUT_ADAPTERS
                                            for name in inputs) or len(inputs) != len(set(inputs))):
        raise ValueError("unknown or duplicate input adapter")
    if any(INPUT_ADAPTERS[name].media != adapter.media for name in inputs):
        raise ValueError("incompatible input adapter")
    keys = {"family", "schema", "provider", "media", "max_bytes", "post", *adapter.limits}
    if adapter.windowed:
        keys.update(("language_required", "cancellable", "pcm_media"))
        if (service.get("language_required") is not True or service.get("cancellable") is not True
                or service.get("pcm_media") != "audio/pcm"):
            raise ValueError("invalid window service capabilities")
    if "file_bytes" in adapter.limits:
        keys.add("full_file")
    if "output_rate" in adapter.limits:
        keys.add("stream")
        if (service.get("output_rate") != adapter.limits["output_rate"] or
                profile.get("stream_identity") not in profile.get("identities", {})):
            raise ValueError("invalid stream identity or output geometry")
    if (set(service) - {"alias"} != keys or service["media"] != adapter.media
            or set(profile["files"]) != adapter.slots):
        raise ValueError("unsupported service contract")
    for field, limit in dict(adapter.limits, max_bytes=adapter.max_bytes).items():
        if type(service.get(field)) is not int or not 0 < service[field] <= limit:
            raise ValueError(f"unsupported service limit {field}")
    if "stream_bytes" in service and service["stream_bytes"] < service["max_text_bytes"]:
        raise ValueError("invalid stream text limit")
    if "sample_rate" in service:
        frontend = circuit["contract"]["audio_frontend"]
        if (service["sample_rate"] != frontend["sample_rate"]
                or service["sample_rate"] != adapter.limits["sample_rate"]
                or (adapter.windowed and service["sample_rate"] != circuit["frontend"]["sample_rate"])):
            raise ValueError("incompatible sample rate")
        if "window_frames" in service and (service["max_frames"] > frontend["sample_extent"]
                or service["window_frames"] != frontend["sample_extent"]
                or service["timestamp_frames"] != 2 * frontend["hop_length"]
                or service["file_frames"] < service["window_frames"]):
            raise ValueError("incompatible waveform geometry")
    paths = [service["post"]] + ([service["alias"]] if "alias" in service else [])
    if "full_file" in service:
        paths.append(service["full_file"])
    if "stream" in service:
        paths.append(service["stream"])
    if any(not isinstance(name, str) or not re.fullmatch(r"/(?:[a-z0-9_-]+/)*[a-z0-9_-]+", name)
           for name in paths) or len(set(paths)) != len(paths):
        raise ValueError("invalid POST route")
    files = [*profile["assets"], *profile["files"].values(), *profile["reports"], *profile["match"],
             *profile.get("identities", {})]
    if "full_file" in service:
        files.append(profile["generation_config"])
    for path in files:
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", path) or Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError("invalid package path")
    for name in profile["files"].values():
        if not any(asset == name or asset.startswith(name + "/") for asset in profile["assets"]):
            raise ValueError("unpackaged service dependency")
    return service


def compatibility_header(profiles, circuits):
    """Legacy CLI hosts require a local stream identity and lack timestamp bindings."""
    lines = ["/* Generated by make generate-service-defaults-v8. Do not edit. */",
             "#ifndef CK_SERVICE_DEFAULTS_V8_H", "#define CK_SERVICE_DEFAULTS_V8_H"]
    for key in ("audio_pair", "lexicon"):
        defaults = [p for p in profiles if p["provider"] == key and p.get("unbound_default") is True]
        if len(defaults) != 1:
            raise ValueError(f"expected one unbound default for {key}")
        profile = defaults[0]
        service = serving_contract(profile, circuits[profile["circuit"]])
        fields = {k: service[k] for k in ("family", "schema", "media", "alias", "max_bytes",
                  "max_text_bytes", "sample_rate", "max_frames", "hint_bytes", "hint_tokens",
                  "output_rate", "stream", "stream_bytes") if k in service}
        fields["path"] = service["post"]
        def members(items):
            return ", ".join(f".{k} = {json.dumps(v)}" for k, v in items.items())

        lines.append(f"#define CK_DEFAULT_{key.upper()} {{ {members(fields)} }}")
        if key == "lexicon":
            lines.append("#define CK_DEFAULT_LEXICON_FILES " + members(profile["files"]))
        else:
            lines.append(f"enum {{ PREVIOUS_HINT_TOKENS = {fields['hint_tokens']}, "
                         f"PREVIOUS_HINT_BYTES = {fields['hint_bytes']} }};")
            fallback = profile.get("unbound_no_prompt", {})
            if set(fallback) != {"family", "schema"}:
                raise ValueError("missing generic unbound identity")
            check_identity(fallback)
            fields.update(fallback, hint_bytes=0, hint_tokens=0)
            lines.append(f"#define CK_DEFAULT_NO_PROMPT {{ {members(fields)} }}")
    return "\n".join(lines + ["#endif", ""])


def resolve_projection(contract, backend):
    key = contract["portable_projection"]
    if not re.fullmatch(r"[a-z0-9_]+", key):
        raise ValueError("invalid projection map id")
    path = V8 / "kernel_maps" / (key + ".json")
    doc = json.loads(path.read_text())
    symbol = doc["impl"]["function"]
    if (doc["id"] != key or symbol != "gemm_nt_bf16_parallel_dispatch"
            or not any(v["name"] == backend for v in doc["impl"]["variants"])):
        raise ValueError("unsupported projection binding")
    return {"map": key, "symbol": symbol, "map_sha256": sha(path)}


def resolve(package, backend=None):
    matches = []
    for profile in json.loads((V8 / "contracts/worker_profiles.json").read_text()):
        metadata = {}
        for name, required in profile["match"].items():
            path = package / name
            if not path.is_file():
                break
            obj = json.loads(path.read_text())
            if not isinstance(obj, dict) or any(
                type(obj.get(k)) is not type(v) or obj[k] != v for k, v in required.items()
            ):
                break
            metadata[path.parent.name] = obj
        else:
            matches.append((profile, metadata))
    if (package / "embedding.json").is_file():
        if matches:
            raise ValueError("ambiguous service package")
        from version.v8.scripts.bind_embedding_worker_v8 import resolve_embedding
        return resolve_embedding(package, sha, serving_contract)
    if len(matches) != 1:
        raise ValueError("expected exactly one supported native worker profile")
    profile, metadata = matches[0]
    for pair in profile["equal"]:
        values = [metadata[group].get(key) for group, key in (p.split(".") for p in pair)]
        if any(type(x) is not int or x <= 0 for x in values) or len(set(values)) != 1:
            raise ValueError(f"incompatible package dimensions {pair}")
    for name, source in profile.get("identities", {}).items():
        group, key = source.split(".")
        if sha(package / name) != metadata[group].get(key):
            raise ValueError(f"provider identity mismatch for {name}")
    circuit = json.loads((V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
    service = serving_contract(profile, circuit)
    if "stream" in service:
        group, key = profile["identities"][profile["stream_identity"]].split(".")
        service["bundle_identity_sha256"] = metadata[group][key]
    if profile["provider"] in SEQUENCES:
        contract = circuit["contract"]
        kernels = contract["sequence_kernels"]
        required = {"audio_resample"}
        if profile["provider"] != "audio_transducer":
            required.add("audio_argmax")
        if set(kernels) != required:
            raise ValueError("invalid sequence operations")
        service["bindings"] = {}
        for op, key in kernels.items():
            if not re.fullmatch(r"audio_[a-z0-9_]+", key):
                raise ValueError("invalid kernel map id")
            path = V8 / "kernel_maps" / (key + ".json")
            doc = json.loads(path.read_text())
            if doc["id"] != key or doc["op"] != op or doc["impl"]["function"] != key:
                raise ValueError("invalid sequence kernel binding")
            service["bindings"][op] = {"symbol": key, "map_sha256": sha(path)}
        if profile["provider"] == "audio_cached":
            from version.v8.scripts.audio_prompt_v8 import build_prompt_ids
            if contract.get("native_backend") != "avx512_onednn_3_12_mkl_sleef":
                raise ValueError("unsupported decoder backend")
            if backend and (backend not in TARGETS or backend not in contract.get("alternate_backends", [])):
                raise ValueError("undeclared numerical backend")
            if backend:
                target_flags(TARGETS[backend], platform.machine())
                service["projection"] = resolve_projection(contract, backend)
            service["native_backend"] = backend or contract["native_backend"]
            prompt = build_prompt_ids(package / "model", None, **contract["prompt_slots"])
            if not 0 < len(prompt) <= 64 or any(i < 0 or i >= metadata["model"]["vocab_size"] for i in prompt):
                raise ValueError("invalid prompt")
            service["prompt"] = prompt
    if backend and (backend not in TARGETS or service.get("native_backend") != backend):
        raise ValueError("unsupported numerical backend")
    return dict(profile, serving=service)


def _bind_g711(profile, adapter):
    service = profile["serving"]
    circuit = json.loads((V8 / "circuits" / (profile["circuit"] + ".json")).read_text())
    frontend = circuit["contract"].get("input_conversion", circuit["contract"].get("audio_frontend", {}))
    radius = frontend.get("resample_radius")
    required = dict(input_modality="wav_bytes", container="riff_wave", sample_encoding="pcm_s16_le",
                    channel_layout="mono_mean", resample="hann_windowed_sinc",
                    resample_identity_when_rate_matches=True, sample_rate=service.get("sample_rate"))
    if (service["media"] != "audio/wav" or type(radius) is not int or not 2 <= radius <= 128
            or any(type(frontend.get(k)) is not type(v) or frontend[k] != v for k, v in required.items())):
        raise ValueError("incompatible audio frontend")
    service["wave_encodings"] = ["pcm_s16_le", "alaw", "mulaw"]
    service["frontend"] = dict(required, adapter=adapter, kernels=audio_bindings("g711_pcm16"), source_channels=[1, 2],
                               source_rate_range=[8000, 48000], resample_radius=radius)


def file_generation_policy(profile, generation):
    """Bind the decoder reduction only into a full-file worker."""
    from version.v8.scripts.codegen_v8 import _emit_generation_policy_api

    name = profile.get("timestamp_policy")
    if name != "max_shifted_mass_f32_v1":
        raise ValueError("unsupported timestamp policy")
    provider = (V8 / "media/max_shifted_mass_f32_v1.h").read_bytes()
    policy = _emit_generation_policy_api(generation, file_worker=True)
    if not policy:
        raise ValueError("missing generation policy")
    profile["serving"]["timestamp_policy"] = dict(
        name=name, sha256=hashlib.sha256(provider).hexdigest())
    return '#include "ck_model_abi_v8.h"\n' + provider.decode("utf-8") + "\n" + policy


def audio_bindings(adapter):
    """Select all required operations from the adapter contract in production mode."""
    from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver

    contract = resolver.load_json(V8 / "contracts" / (adapter + ".json"))
    registry = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    catalog = resolver.load_kernel_capabilities(contracts=registry)
    bindings = []
    for op in contract["required_numerical_contracts"]:
        plan = resolver.resolve_contract(contract, registry, catalog, op, "prefill", mode="production")
        selected = plan["kernel"]
        provider = catalog["kernels"].get(selected.get("id"))
        if (not provider or provider["op"] != op or provider["function"] != selected["function"]
                or not re.fullmatch(r"audio_[a-z0-9_]+", op)
                or not re.fullmatch(r"[a-zA-Z_]\w*", selected["function"], re.ASCII)):
            raise ValueError(f"unexpected audio provider for {op}")
        bindings.append(dict(operation=op, function=selected["function"],
                             contract_id=plan["contract"]["id"], map_sha256=provider["source_hash"]))
    return bindings


def audio_header(bindings):
    return "\n".join(['#include "ck_audio_filterbank.h"', '#include "ck_audio_codec.h"',
                      *(f"#define CK_{b['operation'].upper()} {b['function']}" for b in bindings), ""])


def _bind_mp3(profile, adapter):
    bindings = audio_bindings(adapter)
    _bind_g711(profile, adapter)
    service = profile["serving"]
    service["encoded_media"] = "audio/mpeg"
    service["input_types"] = [service["media"], service["encoded_media"]]
    service["frontend"]["compressed"] = dict(
        codec="mpeg_layer_iii", versions=[1, 2], rates=[16000, 22050, 24000, 32000, 44100, 48000],
        stereo=["independent", "mid_side"], crc=False, free_format=False,
        kernels=bindings)


class InputAdapter(NamedTuple):
    media: str
    bind: Callable
    decoder: str = "NULL"
    sources: str = ""


# Profiles opt in by name. Only trusted bindings supply fields for emitted C.
INPUT_ADAPTERS = {
    "g711_pcm16": InputAdapter("audio/wav", _bind_g711),
    "mp3_pcm16": InputAdapter("audio/wav", _bind_mp3, "ck_mp3_mono",
                             "version/v8/src/ck_mp3_v8.c src/kernels/audio_filterbank.c"),
}


def bind_input_adapter(profile, adapter):
    if adapter not in INPUT_ADAPTERS or adapter not in profile.get("input_adapters", []):
        raise ValueError("unsupported input adapter for this worker")
    INPUT_ADAPTERS[adapter].bind(profile, adapter)


def report(source, target):
    # Run the existing viewer on a private copy of the compiler evidence.
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory)
        for item in source.glob("*.json"):
            shutil.copyfile(item, run / item.name)
        subprocess.run([sys.executable, str(V8 / "tools/open_ir_visualizer_v8.py"),
                        "--generate", "--run", str(run), "--html-only",
                        "--strict-run-artifacts"], check=True, cwd=ROOT)
        shutil.copyfile(run / "ir_report.html", target)


def header(profile, manifest, hashes, policy=""):
    service = profile["serving"]
    adapter = ADAPTERS[service["provider"]]
    ingress = INPUT_ADAPTERS.get(service.get("frontend", {}).get("adapter"))
    lines = ["/* Generated by compile_worker_v8.py */",
             policy,
             *(['#include "audio_bindings.h"'] if ingress else []),
             f"static CKWorkerEntryV8 *const execute_worker = {adapter.symbol};",
             "static const CKWorkerPlanV8 plan = {",
             f'    .portable_bf16 = {int(service.get("native_backend") in TARGETS)},',
             f'    .requires_avx2 = {int(TARGETS.get(service.get("native_backend")) == "avx2")},',
             "    .route = {",
             *(f"        .{key} = {json.dumps(service[key])}," for key in ("family", "schema")),
             "        .prefix = ck_file_build_generation_prefix, .policy = ck_file_apply_generation_policy," if policy else "",
             '        .release = ' + json.dumps(hashlib.sha256((manifest + "\n").encode()).hexdigest()) + ',',
             '        .full_file = ' + (json.dumps(service["full_file"]) if "full_file" in service else "NULL") + ',',
             '        .http = ' + json.dumps(json.dumps(json.loads(manifest).get("http", {}))) + ',',
             '        .stream = ' + (json.dumps(service["stream"]) if "stream" in service else "NULL") + ',',
             '        .bundle_identity = ' + (json.dumps(service["bundle_identity_sha256"])
                                              if "stream" in service else "NULL") + ',',
             '        .path = ' + json.dumps(service["post"]) + ',',
             '        .alias = ' + (json.dumps(service["alias"]) if "alias" in service else "NULL") + ',',
             '        .pcm_media = ' + (json.dumps(service["pcm_media"]) if "pcm_media" in service else "NULL") + ',',
             f'        .language_required = {int(service.get("language_required", False))},',
             f'        .pcm_sessions = {service.get("pcm_sessions", 0)},',
             f'        .idle_seconds = {service.get("idle_seconds", 0)},',
             f'        .cancellable = {int(service.get("cancellable", False))},',
             '        .media = ' + json.dumps(service["media"]) + ',',
             '        .encoded_media = ' + (json.dumps(service["encoded_media"]) if ingress and ingress.sources else "NULL") + ',',
             '        .decode_mono = ' + (ingress.decoder if ingress else "NULL") + ',',
             *(["        .codec = CK_WAVE_BINDINGS,"] if ingress else []),
             f'        .resample_radius = {service.get("frontend", {}).get("resample_radius", 0)},',
             *(f"        .{key} = {service[key]}," for key in adapter.limits),
             f'        .max_bytes = {service["max_bytes"]}', '    },',
             *(f"    .{key} = {json.dumps(value)}," for key, value in profile["files"].items()),
             *(f'    .{op} = {json.dumps(binding["symbol"])},' for op, binding in service.get("bindings", {}).items()),
             *(["    .prompt = {" + ", ".join(map(str, service["prompt"])) + "},",
                f'    .prompt_count = {len(service["prompt"])},'] if "prompt" in service else []),
             "};",
             'static const char manifest[] = ' + json.dumps(manifest) + ';',
             'static const Command commands[] = {']
    for cmd in json.loads(manifest)["commands"]:
        if not 1 <= len(cmd) <= 4:
            raise ValueError("unsupported command length")
        lines.append('    {%d, {%s}},' % (len(cmd), ', '.join(map(json.dumps, cmd))))
    lines.extend(['    {0}', '};', 'static const Asset assets[] = {'])
    for path, digest in hashes.items():
        lines.append('    {%s, "%s"},' % (json.dumps(path), digest))
    return '\n'.join(lines + ['    {0}', '};', ''])


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def stage_math_runtime(stage, profile, package):
    """Relocate the selected native backend. Only package trusted local builds."""
    if "native_backend" not in profile["serving"]:
        return
    if profile["serving"]["native_backend"] in TARGETS:
        target = TARGETS[profile["serving"]["native_backend"]]
        stamp = json.loads((package / "model/.ck_runtime_bundle.json").read_text())
        if stamp["inputs"].get("bf16_target") != target:
            raise ValueError("wrong BF16 target, rebuild components")
        for name in ("libmodel.so", "libckernel_engine.so", "libckernel_tokenizer.so"):
            path = (package / "model" if name == "libckernel_tokenizer.so" else stage / "runtime/model") / name
            if sha(path) != stamp["outputs"][name]["sha256"]:
                raise ValueError("BF16 bundle identity mismatch")
        return
    configured = os.environ.get("CK_WORKER_MATH_DIR")
    if not configured:
        raise ValueError("set CK_WORKER_MATH_DIR to the provisioned native backend")
    src = Path(configured)
    dest = stage / "runtime" / "math"
    dest.mkdir()
    for name in ("libdnnl.so.3", "libsleef.so.3", "libmkl_rt.so.3", "libmkl_core.so.3",
                 "libmkl_gnu_thread.so.3", "libmkl_intel_lp64.so.3", "libmkl_avx512.so.3",
                 "libmkl_avx2.so.3", "libmkl_def.so.3"):
        shutil.copyfile(src / name, dest / name)
    engine = stage / "runtime" / "model" / "libckernel_engine.so"
    if b"[libdnnl.so.3]" not in subprocess.check_output(["readelf", "-dW", engine]):
        raise ValueError("engine lacks required oneDNN backend")
    engine.chmod(0o644)
    # Bind the circuit's existing attention and activation providers locally.
    # Missing libraries must fail at load time, before the first request.
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN/../math",
                    "--add-needed", "libmkl_rt.so.3", "--add-needed", "libsleef.so.3",
                    engine], check=True)
    engine.chmod(0o444)


def build_components(package, backend=None):
    """Compile converted sequence packages using the main build and backend planner."""
    import ck_run_v8 as runner
    profile = resolve(package, backend)
    if profile["provider"] not in SEQUENCES:
        raise ValueError("use the existing model build for this provider")
    for part in profile["reports"]:
        out = package / part
        manifest = out / "weights_manifest.json"
        config = json.loads(manifest.read_text())["config"]
        metadata = json.loads((out / "config.json").read_text())
        for key in profile["match"][part + "/config.json"]:
            if config.get(key) != metadata[key]:
                raise ValueError(f"manifest mismatch for {part}.{key}")
        paths = runner.step_build_ir(manifest, out, prefill_only=config["artifact_scope"] != "audio_decoder")
        source = runner.step_codegen(out, paths, strict_contracts=True)
        runner.step_compile(source, out, bf16_target=TARGETS.get(backend))


def compile_worker(package, out, host, visualize, input_adapter=None, backend=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    profile = resolve(package, backend)
    if input_adapter is not None:
        bind_input_adapter(profile, input_adapter)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "release"
        for name in profile["assets"]:
            dest = stage / "runtime" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package / name, dest)
            dest.chmod(0o555 if (package / name).stat().st_mode & 0o111 else 0o444)
        stage_math_runtime(stage, profile, package)
        if "stream" in profile["serving"]:
            # Retain only the validated identity. Build commands contain private absolute paths.
            identity = {"bundle_identity_sha256": profile["serving"]["bundle_identity_sha256"]}
            target = stage / "runtime" / profile["files"]["bundle"] / "bundle_manifest.json"
            target.write_text(json.dumps(identity) + "\n")
            target.chmod(0o444)
        policy = ""
        if "full_file" in profile["serving"]:
            config = package / profile["generation_config"]
            generation = json.loads(config.read_text())
            # Only accept the bounded integer vocabulary used by this decoder.
            vocab = json.loads((package / "decoder/config.json").read_text())["vocab_size"]
            ids = [generation[k] for k in ("eos_token_id", "decoder_start_token_id", "no_timestamps_token_id")]
            ids.extend(generation.get("suppress_tokens", []))
            ids.extend(generation.get("begin_suppress_tokens", []))
            if (type(vocab) is not int or any(type(i) is not int or not 0 <= i < vocab for i in ids)
                    or not ids[0] < ids[2] < vocab - 1):
                raise ValueError("invalid timestamp generation metadata")
            policy = file_generation_policy(profile, generation)
            profile["serving"]["generation_sha256"] = sha(config)
        inspection = stage / "inspection"
        inspection.mkdir()
        circuit = (package / profile["package_circuit"] if "package_circuit" in profile
                   else V8 / "circuits" / (profile["circuit"] + ".json"))
        shutil.copyfile(circuit, inspection / "circuit.json")
        reports = []
        window = None
        if ADAPTERS[profile["provider"]].windowed:
            from version.v8.scripts.run_tensor_blocks_v8 import compile_audio, select_variant
            doc = json.loads(circuit.read_text())
            for variant in profile["variants"]:
                doc = select_variant(doc, variant)
            if sha(stage / "runtime" / profile["files"]["archive"]) != doc["archive_sha256"]:
                raise ValueError("stream archive identity mismatch")
            profile["serving"]["languages"] = list(doc["stream"]["languages"])
            profile["serving"]["variants"] = profile["variants"]
            profile["serving"]["input_types"] = [*profile["serving"].get("input_types", [profile["serving"]["media"]]), profile["serving"]["pcm_media"]]
            profile["serving"]["pcm"] = {"format": "s16le", "channels": 1, "rate": doc["frontend"]["sample_rate"]}
            profile["serving"]["cancel"] = profile["serving"]["post"] + "/{id}/cancel"
            if profile["serving"]["pcm_sessions"] > 1:
                profile["serving"]["window_batch"] = {
                    "policy": "round_robin", "quantum_windows": 1, "execution_width": 1,
                }
            profile["serving"]["chunk_protocol"] = {
                "sequence": "chunk", "flush": "final", "first": 0,
                "identity": "X-CKE-Request-ID", "response": "cumulative",
            }
            window = Path(temp) / "compiled"
            compile_audio(window, doc, worker=True)
            if visualize:
                report(window, inspection / "stream.html")
                reports.append("inspection/stream.html")

        if visualize:
            for part in profile["reports"]:
                name = "inspection/" + part.replace("/", "-") + ".html"
                report(package / part, stage / name)
                reports.append(name)
        # Use ldd on our local host only. Target OS supplies the loader and system ABI.
        libs = dependencies(subprocess.check_output(["ldd", str(host.resolve())], text=True))
        system = []
        for name, src in libs.items():
            if name.name.startswith(("libmicrohttpd.so.", "libjson-c.so.")):
                shutil.copyfile(src, stage / name.name)
            else:
                system.append(name.name)
        tokenizer = (package / "model" if backend else host.parent) / "libckernel_tokenizer.so"
        shutil.copyfile(tokenizer, stage / "libckernel_tokenizer.so")
        hashes = inventory(stage)
        manifest = json.dumps({
            "schema": "cke.native.worker.v1", "circuit": profile["circuit"],
            "target": platform.machine(), "http": {"loopback": True, **profile["serving"]},
            "commands": [["--server"], ["--server", "--port", "*"], *ADAPTERS[profile["provider"]].commands],
            "reports": reports, "sha256": hashes, "host_system_libraries": sorted(system),
        }, sort_keys=True)
        (stage / "manifest.json").write_text(manifest + "\n")
        hashes["manifest.json"] = sha(stage / "manifest.json")
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as build:
            path = Path(build)
            (path / "binding.h").write_text(header(profile, manifest, hashes, policy))
            sources = ""
            if input_adapter:
                frontend = profile["serving"]["frontend"]
                bindings = frontend["kernels"] + frontend.get("compressed", {}).get("kernels", [])
                (path / "audio_bindings.h").write_text(audio_header(bindings))
                sources = "src/kernels/audio_codec.c " + INPUT_ADAPTERS[input_adapter].sources
            if profile["provider"] in SEQUENCES:
                sources += (" version/v8/src/ck_worker_sequence_v8.c"
                            " version/v8/src/ck_audio_encoder_decoder_transcribe_v8.c")
            if "binding" in profile:
                from version.v8.scripts.bind_embedding_worker_v8 import emit_binding
                sources = emit_binding(path, profile, package, sha)
                shutil.copyfile(path / "embedding_ports.h", inspection / "embedding_ports.h")
            if window:
                shutil.copyfile(window / "window.o", path / "window.o")
                sources += " " + str(path.relative_to(ROOT) / "window.o")
            link_args = []
            if backend:
                target = TARGETS[backend]
                _, link_args = target_flags(target, platform.machine())
                link_args.append("BUILD_DIR=build/asr-" + target)
            subprocess.run(["make", "worker-link-v8", *link_args, "WORKER_INPUT_SOURCES=" + sources,
                            "WORKER_BUILD=" + str(path.relative_to(ROOT))],
                           check=True, cwd=ROOT)
            shutil.copy2(path / "worker", stage / "worker")
            shutil.copyfile(path / "binding.h", inspection / "binding.h")
        check_native_payload(stage)
        # Exercise the native loader before publishing. No checkout, PATH or
        # inherited library search paths are available to the generated worker.
        subprocess.run([str((stage / "worker").resolve()), *profile["probe"]],
                       check=True, stdin=subprocess.DEVNULL, timeout=180, cwd=temp,
                       env={"PATH": "/nonexistent", "CK_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
        (stage / "SHA256SUMS").write_text(
            "".join(f"{h}  {p}\n" for p, h in inventory(stage).items()))
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "out", "host"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--input-adapter", choices=sorted(INPUT_ADAPTERS))
    parser.add_argument("--build-components", action="store_true")
    parser.add_argument("--backend", choices=sorted(TARGETS))
    args = parser.parse_args()
    if args.build_components:
        build_components(args.package, args.backend)
    compile_worker(args.package, args.out, args.host, args.visualize, args.input_adapter, args.backend)
