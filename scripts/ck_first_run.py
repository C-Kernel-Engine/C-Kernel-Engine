"""Prepare pinned checkpoints for the existing generated v8 text hosts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# Repository, immutable revision, minimum space for a cold download, CPU flags.
MODELS = {
    "bison": ("baselabs/bison-1", "bf8350b2c59eb6c36e95d02a2af870aec18724a7",
              62, {"avx2"}),
    "sigma": ("nvidia/Nemotron-Labs-Sigma-3B", "7eff02e0b72dace46d9084430330c192bf5a4386",
              8, {"avx2", "fma"}),
    "zaya": ("Zyphra/ZAYA1.5-8B-Diffusion", "78515d407392a24f39c3791254ec3e149de85153",
             20, {"avx512f", "avx512_bf16"}),
}


def cpu_flags():
    return set(Path("/proc/cpuinfo").read_text().split("\n\n")[0].split())


def verify_files(folder, name):
    required = ["config.json", "tokenizer.json", "model.safetensors.index.json"]
    if name == "zaya":
        required.extend(["generation_config.json", "chat_template.jinja", "draft-heads.safetensors"])
    else:
        required.append("tokenizer_config.json")
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict):
        raise ValueError("missing checkpoint weight map")
    shards = mapping.values()
    if not shards or any(not isinstance(s, str) or Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise ValueError("invalid checkpoint shard index")
    for file in required + sorted(set(shards)):
        if not (folder / file).is_file() or not (folder / file).stat().st_size:
            raise ValueError(f"incomplete checkpoint, missing {file}")
    return folder


def resolve(args):
    repo, rev, gib, _ = MODELS[args.model]
    if args.checkpoint:
        return verify_files(args.checkpoint.resolve(), args.model)
    from huggingface_hub import constants, snapshot_download
    cache = Path(constants.HF_HUB_CACHE)
    # A filtered download is only a complete cache hit with the same filter.
    files = ["config.json", "tokenizer*.json", "model.safetensors.index.json",
             "model-*.safetensors", "draft-heads.safetensors", "generation_config.json",
             "chat_template.jinja"]
    try:
        local = snapshot_download(repo, revision=rev, allow_patterns=files, local_files_only=True)
        return verify_files(Path(local), args.model)
    except (OSError, ValueError):
        if args.offline or constants.HF_HUB_OFFLINE:
            raise ValueError(f"no complete offline snapshot for {repo}@{rev}") from None
    base = cache.resolve()
    while not base.exists():
        base = base.parent
    reserve = 0
    if args.model == "bison":
        arena = (args.run or Path("build")).resolve()
        while not arena.exists():
            arena = arena.parent
        if arena.stat().st_dev == base.stat().st_dev:
            reserve = 62
    if shutil.disk_usage(base).free < (gib + reserve) * 2**30:
        raise ValueError(f"allow {gib + reserve} GiB free on {cache} before downloading {repo}")
    if args.check:
        return None
    print(f"Fetching {repo}@{rev} into {cache}", file=sys.stderr)
    local = snapshot_download(repo, revision=rev, allow_patterns=files)
    return verify_files(Path(local), args.model)


def prepare_bison(args):
    import ctypes
    import torch
    provider = os.environ.setdefault("CK_BLAS_LIBRARY", str(Path(torch.__file__).parent / "lib/libtorch_cpu.so"))
    if not hasattr(ctypes.CDLL(provider), "dgemm_"):
        raise ValueError("Bison requires an LP64 dgemm_ provider in CK_BLAS_LIBRARY")
    base = (args.run or Path("build")).resolve()
    while not base.exists():
        base = base.parent
    if shutil.disk_usage(base).free < 62 * 2**30:
        raise ValueError("allow 62 GiB for the Bison temporary arena")


def command(args, folder):
    if args.model == "bison":
        output = args.run or Path("build") / f"bison-{time.time_ns()}"
        ticket = args.input or ROOT / "tests/fixtures/decision/bison_choices.json"
        mode = ["--repl" if args.repl else "--run"]
        return [sys.executable, "-m", "version.v8.decision.render_bison_choices",
                "--checkpoint", str(folder), "--input", str(ticket), "--output", str(output), *mode]
    if args.model == "sigma" and not args.chat:
        cmd = [sys.executable, "-m", "version.v8.scripts.run_sigma_text_v8",
               "--checkpoint", str(folder), "--projection-backend", "native", "--threads", "6",
               "--seed", "41", "--sampler", "ddpm", "--steps", "16", "--guidance", "1",
               "--block", "8", "--budget", "8", "--frequency-mode", "portable", "--json"]
    else:
        cmd = [sys.executable, str(ROOT / "scripts/ck_resident.py"),
               "run", str(folder), "--runtime", args.model,
               "--context-len", "256", "--max-tokens", "12"]
        if args.run:
            cmd.extend(["--run", str(args.run.resolve())])
        if args.generate_visualizer:
            cmd.append("--generate-visualizer")
    if args.prompt:
        cmd.extend(["--prompt", args.prompt])
    return cmd


def main(argv=None):
    p = argparse.ArgumentParser(prog="cks-v8-run", description=__doc__)
    p.add_argument("model", choices=[*MODELS, "daisyrose"], help="DaisyRose supports CPU --check only")
    p.add_argument("--checkpoint", type=Path, help="use a prepared local directory without downloading")
    p.add_argument("--offline", action="store_true", help="require the pinned Hub cache entry")
    p.add_argument("--check", action="store_true", help="inspect prerequisites without fetching weights")
    p.add_argument("--input", type=Path, help="Bison request JSON, defaults to the bundled ticket")
    p.add_argument("--chat", action="store_true", help="use the resident chat host (default for ZAYA)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--repl", action="store_true", help="Bison ticket REPL")
    group.add_argument("--prompt", help="one request, omit for the REPL")
    group.add_argument("--serve", action="store_true", help="serve chat on loopback")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--run", type=Path, help="fresh chat artifact directory")
    p.add_argument("--generate-visualizer", action="store_true", help="write chat IR report")
    args = p.parse_args(argv)
    if args.model == "daisyrose":
        if not args.check:
            p.error("DaisyRose currently supports --check only")
        if not cpu_flags().intersection({"avx512_bf16", "amx_bf16"}):
            p.error("no native AVX-512 BF16 or AMX BF16 for the DaisyRose oneDNN profile")
        print("Native BF16 CPU flags present. oneDNN identity and execution still require validation.")
        return
    if args.serve:
        if not args.checkpoint or not (args.checkpoint / "libmodel.so").is_file():
            p.error("--serve requires a prepared native text bundle via --checkpoint. "
                    "Use ck-host-v8 --decision DIR --server for decision packages.")
        if args.model == "bison" or args.check or args.run or args.generate_visualizer or args.chat:
            p.error("use cks-v8-run serve BUNDLE --port PORT for native text serving")
        launcher = ROOT / "version/v8/scripts/cks-v8-run"
        os.execv(launcher, [str(launcher), "serve", str(args.checkpoint), "--port", str(args.port)])
        return
    if args.prompt is not None and not args.prompt.strip():
        p.error("empty prompt")
    if args.run and args.run.exists():
        p.error("--run needs a fresh directory")
    if args.model == "bison":
        if args.prompt or args.chat or args.generate_visualizer:
            p.error("Bison uses --input or --repl")
        if args.input and not args.input.is_file():
            p.error("missing Bison input file")
    elif args.input or args.repl:
        p.error("--input and --repl are for Bison")
    if args.model == "sigma" and not args.chat and (args.run or args.generate_visualizer):
        p.error("use --chat for Sigma IR reports")
    if not 1 <= args.port <= 65535:
        p.error("invalid port")
    repo, rev, gib, flags = MODELS[args.model]
    print(f"Target {repo}@{rev} (cold download requires {gib} GiB free)", file=sys.stderr)
    if args.checkpoint:
        print(f"Using local weights from {args.checkpoint}", file=sys.stderr)
    try:
        missing = flags - cpu_flags()
        if missing:
            raise ValueError("CPU missing " + ", ".join(sorted(missing)))
        packages = ["torch", "tokenizers", "safetensors", "huggingface_hub", "numpy"]
        absent = [k for k in packages if importlib.util.find_spec(k) is None]
        if absent:
            raise ValueError(f"install with {sys.executable} -m pip install " + " ".join(absent))
        if args.model == "bison":
            prepare_bison(args)
        folder = resolve(args)
        if args.check:
            print(f"Local checkpoint: {folder}" if folder else "Ready to download", file=sys.stderr)
            return
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    for key in ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "6")
    cmd = command(args, folder)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.getenv("PYTHONPATH"))))
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
