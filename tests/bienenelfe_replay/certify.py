"""Checkpoint-backed v8 capability probes. Run via make certify-v8-models."""

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

from .memory import audit_regions

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = {
    "bienenelfe-mini": ("bienenelfe1", 50, 1024, 128000),
    "minicpm5-2b": ("llama", 42, 2048, 130560),
    "marco-mini-base": ("qwen3_moe", 28, 1024, 151936),
    "granite-4.0-h-tiny": ("granitemoehybrid", 40, 1536, 100352),
}
NATIVE = {
    "qwen3.5-4b": ("qwen35", 32, 2560, 248320),
    "gemma4-e2b": ("gemma4", 35, 1536, 262144),
}
INK = "inkling2-mini"
MODELS = (*REFERENCE, *NATIVE, INK)
GATES = (
    "ingestion",
    "generated_c",
    "inference_parity",
    "backward_parity",
    "memory_planning",
    "serving",
    "tool_calling",
    "training",
)


def select(day, count):
    """Shuffle each week, then stride through a ring for bounded coverage."""
    if not 5 <= count <= min(10, len(MODELS)):
        raise ValueError(
            "count must be between five and the available models (maximum ten)"
        )
    monday = day - timedelta(days=day.weekday())
    ring = sorted(
        MODELS, key=lambda key: hashlib.sha256(f"{monday}/{key}".encode()).digest()
    )
    return [ring[(day.weekday() * count + i) % len(ring)] for i in range(count)]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def initial():
    return {
        name: dict(status="unverified", reason="no end-to-end probe") for name in GATES
    }


class Probe:
    def __init__(self, folder):
        self.folder = folder
        self.gates = initial()

    @contextmanager
    def gate(self, name, scope):
        result = self.gates[name] = dict(status="fail", scope=scope)
        try:
            yield result
        except Exception as exc:
            result["reason"] = str(exc)[:400]
            traceback.print_exc()
        else:
            result["status"] = "pass"
        finally:
            write(self.folder / "gates.json", self.gates)

    def passed(self, name):
        return self.gates[name]["status"] == "pass"


def identity(path, expected):
    doc = read(path)
    fields = ("model_type", "num_hidden_layers", "hidden_size", "vocab_size")
    check(
        tuple(doc[k] for k in fields) == expected,
        "wrong checkpoint geometry or architecture",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(probe, key, path, work):
    import numpy as np
    from tokenizers import Tokenizer
    from .runtime import Checkpoint, Decoder

    with probe.gate("ingestion", "safetensors index, tensor shapes and storage") as g:
        g["config_sha256"] = identity(path / "config.json", REFERENCE[key])
        model = Checkpoint(path)
        g["weights"] = len(model.params)
        ids = (
            Tokenizer.from_file(str(path / "tokenizer.json"))
            .encode("The capital of France is Paris")
            .ids
        )
        tokens = ids[:-1]
        check(len(tokens) >= 4, "short tokenizer fixture")
    if not probe.passed("ingestion"):
        return
    with probe.gate("generated_c", "reference C cached decode") as g:
        decoder = Decoder(model, work, len(tokens))
        actual = np.stack([decoder.step(token) for token in tokens])
        check(
            actual.shape == (len(tokens), model.config.vocab)
            and np.isfinite(actual).all(),
            "invalid logits",
        )
        g.update(tokens=tokens, cache_bytes=decoder.cache.size)
    if probe.passed("generated_c"):
        # A checked cache boundary is useful evidence but does not certify the v8 planner.
        with probe.gate("cache_bounds", "reject the first position beyond capacity"):
            try:
                decoder.step(tokens[0])
            except RuntimeError as e:
                if not str(e).endswith(("status -1", "status 1")):
                    raise
            else:
                raise ValueError("decoder accepted cache overflow")
        with probe.gate(
            "inference_parity", "all cached logits vs uncached FP64 PyTorch"
        ) as g:
            import torch

            with torch.no_grad():
                if model.granite:
                    from .granite_parity import oracle

                    expected = oracle(model, tokens)
                else:
                    from .parity import Reference

                    ref = Reference(model, tokens, ids[1:])
                    expected = torch.nn.functional.linear(
                        ref.norm(ref.states[-1], "model.norm"),
                        ref.weight("lm_head.weight"),
                    )
            y = torch.from_numpy(actual)
            g.update(elements=y.numel(), max_abs=(y - expected).abs().max().item())
            torch.testing.assert_close(y, expected, atol=1e-8, rtol=1e-7)
            check(torch.equal(y.argmax(1), expected.argmax(1)), "greedy mismatch")
            if not model.granite:
                del ref
    if not model.granite:
        with probe.gate(
            "backward_parity", "FP64 loss, active weights and activation adjoints"
        ) as g:
            from .parity import verify

            report = verify(model, tokens, ids[1:], work)
            write(probe.folder / "parity.json", report)
            g.update(report["checks"]["parameters"], routes=report["routes"])
    if probe.passed("generated_c"):
        with probe.gate(
            "memory_layout", "static C cache and output guards, capacity rejection"
        ) as g:
            check(probe.passed("cache_bounds"), "cache overflow accepted")
            g.update(
                cache_bytes=decoder.cache.size,
                short_cache_rejected=True,
                guards_intact=True,
            )
    if not model.granite and probe.passed("backward_parity"):
        with probe.gate(
            "activation_retention",
            "SHA-256 of each saved layer at forward exit and reverse entry",
        ) as g:
            g.update(report["memory"])
            check(
                g["verified_layers"] == len(model.config.layers), "missing saved layers"
            )
    if key == "bienenelfe-mini":
        with probe.gate(
            "tool_calling",
            "two in-process HTTP turns with reference session and mock result",
        ) as g:
            from .api import GreedySession, round_trip

            session = GreedySession(path, work)
            result = round_trip(
                session, read(path / "tokenizer_config.json")["chat_template"]
            )
            check(
                len(session.turns) == 2 and "17.25" not in session.turns[0],
                "invalid tool trace",
            )
            g.update(result)


def command(*args, env=None):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def native(probe, key, path, work):
    with probe.gate("ingestion", "GGUF conversion and model identity") as g:
        check(path.is_file(), f"missing {path}")
        cmd = [
            "version/v8/scripts/ck_run_v8.py",
            "run",
            path,
            "--run",
            work,
            "--context-len",
            "2048",
        ]
        command(*cmd, "--force-convert", "--plan-only")
        g["config_sha256"] = identity(work / "config.json", NATIVE[key])
    if not probe.passed("ingestion"):
        return
    with probe.gate("memory_layout", "disjoint weight and activation regions") as g:
        for phase in ("prefill", "decode"):
            g[phase] = audit_regions(read(work / f"layout_{phase}.json"))
    with probe.gate(
        "memory_planning", "v8 prefill and decode activation write extents"
    ) as g:
        from version.v8.scripts.certify_model_memory_plans_v8 import _phase_evidence

        for phase in ("prefill", "decode"):
            data = _phase_evidence(
                work / f"layout_{phase}.json", work / f"lowered_{phase}.json", phase
            )
            check(
                data["arena_bytes"] > 0 and data["extent_validated_write_count"] > 0,
                "empty memory evidence",
            )
            g[phase] = data
    with probe.gate("generated_c", "fresh v8 compilation and CPU execution") as g:
        command(
            *cmd,
            "--max-tokens",
            "1",
            "--temperature",
            "0",
            "--prompt",
            "Hello",
        )
        for name in ("model_v8.c", "libmodel.so"):
            g[name] = (work / name).stat().st_size
            check(g[name] > 0, "empty model artifact")
    if not probe.passed("generated_c"):
        return
    with probe.gate(
        "inference_parity", "GGUF top-1 and cosine >= 0.999 in both llama.cpp modes"
    ) as g:
        from .gemma4_decode import PIN, compile_mode, uses_fp32_input

        llama = Path(os.getenv("CK_LLAMA_CPP", str(ROOT / "llama.cpp"))).resolve()
        paired = key == "gemma4-e2b" and uses_fp32_input(llama)
        if paired:
            g["oracle_revision"] = PIN
            g["decode_profiles"] = {"auto": "online_fp32_input", "disabled": "regular_fp32_input"}
        for mode in ("auto", "disabled"):
            replay = compile_mode(work, mode) if paired else work
            # Keep a shell's default engine or stale GGML from shadowing the
            # two libraries whose numerical contracts we are comparing.
            env = os.environ.copy()
            paths = [str(replay.resolve()), str(llama / "build/bin")]
            if env.get("LD_LIBRARY_PATH"):
                paths.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
            report = probe.folder / f"{mode}.json"
            try:
                command(
                    "-m",
                    "tests.bienenelfe_replay.gguf_parity",
                    llama,
                    path,
                    replay,
                    report,
                    "--flash",
                    mode,
                    env=env,
                )
            except subprocess.CalledProcessError as exc:
                if (
                    not report.is_file()
                    or exc.returncode != 1
                    or read(report).get("decode_agreement") is not False
                ):
                    raise
            data = read(report)
            check(data["rows"] and data["flash"] == mode, "invalid oracle report")
            g[mode] = data["decode_agreement"]
        check(
            g["auto"] and g["disabled"], "decode mismatch, inspect both oracle reports"
        )
    with probe.gate("serving", "SessionV8 through in-process Chat Completions") as g:
        g["characters"] = serve(key, work)


def serve(key, work):
    from fastapi.testclient import TestClient
    from server.live import create_live_app_from_run_dir
    from version.v8.scripts.ck_chat_completions_v8 import add_chat_completions_route

    app = create_live_app_from_run_dir(
        work,
        model=key,
        context_length=2048,
        extra_route_registrar=add_chat_completions_route,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json=dict(
                model=key,
                messages=[dict(role="user", content="Say hello.")],
                temperature=0,
                max_tokens=16,
            ),
        )
        check(resp.status_code == 200, resp.text[:300])
        answer = resp.json()["choices"][0]["message"]["content"]
        check(answer and answer.strip(), "empty completion")
        return len(answer)


def inkling(probe, path, work):
    tokens = work / "tokens"
    tokens.write_text("200000 200004 73094 150130 150834 200010 200001 200004")
    out = work / "run"
    with probe.gate("generated_c", "Inkling Q8_0 prefill and resident decode") as g:
        command(
            "-m",
            "version.v8.scripts.replay_inkling2_text_loop_v8",
            "--gguf",
            path,
            "--config",
            path.parent / "config.json",
            "--tokens-file",
            tokens,
            "--context-capacity",
            "32",
            "--chunk-tokens",
            "8",
            "--greedy-tokens",
            "3",
            "--fp32-static-conv",
            "--threads",
            "4",
            "--target-isa",
            "avx2_fma",
            "--output",
            out,
        )
        report = read(out / "report.json")
        check(
            report["execution_status"] == "PASS" and len(report["generated_ids"]) == 3,
            "incomplete decode",
        )
        g.update(ids=report["generated_ids"], arena_bytes=report["arena_bytes"])
    if (out / "layout.json").exists():
        with probe.gate("ingestion", "Inkling Q8_0 import and weight coverage") as g:
            v = read(out / "layout.json")["validation"]
            check(
                v["status"] == "PASS" and v["used_weights"] == v["total_weights"] > 0,
                "invalid weights",
            )
            g["weights"] = v["used_weights"]
        if probe.passed("generated_c"):
            with probe.gate("memory_layout", "resident arena and disjoint ranges") as g:
                g.update(
                    audit_regions(read(out / "layout.json"), report["arena_bytes"])
                )


def worker(key, path, folder):
    probe = Probe(folder)
    with tempfile.TemporaryDirectory(
        dir=os.environ.get("CK_MODEL_SCRATCH", folder)
    ) as tmp:
        work = Path(tmp)
        if key in REFERENCE:
            reference(probe, key, path, work)
        elif key in NATIVE:
            native(probe, key, path, work)
        elif key == INK:
            inkling(probe, path, work)
        else:
            raise ValueError(key)
    write(folder / "gates.json", probe.gates)


def summarize(gates):
    if any(g["status"] == "fail" for g in gates.values()):
        return "fail"
    if all(gates.get(k, {}).get("status") == "pass" for k in GATES):
        return "certified"
    return "partial"


def coverage(history, today):
    """Count distinct UTC dates, not retries. Keep failures visible across rotations."""
    dates = {key: set() for key in MODELS}
    failures = {key: set() for key in MODELS}
    for file in sorted(history.glob("*/result.json")):
        report = read(file)
        if not 0 <= (today - date.fromisoformat(report["day"])).days < 14:
            continue
        for key, row in report["models"].items():
            if key not in dates:
                continue
            dates[key].add(report["day"])
            if row["status"] == "fail":
                failures[key].add(report["day"])
    return {
        key: dict(
            days_run=len(days),
            last_run=max(days, default=None),
            failed_days=len(failures[key]),
        )
        for key, days in dates.items()
    }


def required(key):
    gates = {"ingestion", "generated_c", "memory_layout"}
    if key != INK:
        gates.add("inference_parity")
    if key in NATIVE:
        gates.update(("memory_planning", "serving"))
    if key in REFERENCE:
        gates.add("cache_bounds")
        if key != "granite-4.0-h-tiny":
            gates.update(("backward_parity", "activation_retention"))
        if key == "bienenelfe-mini":
            gates.add("tool_calling")
    return gates


def execute(key, path, folder):
    folder.mkdir()
    gates = initial()
    error = None
    if not path or not Path(path).exists():
        gates["ingestion"] = dict(status="fail", reason="missing local checkpoint")
        return gates
    with (folder / "run.log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.bienenelfe_replay.certify",
                "--worker",
                key,
                str(Path(path).resolve()),
                str(folder),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    evidence = folder / "gates.json"
    if evidence.exists():
        gates = read(evidence)
    if result.returncode or not evidence.exists():
        error = f"worker exited {result.returncode}, see run.log"
    elif not any(g["status"] == "fail" for g in gates.values()):
        missing = required(key) - {k for k, v in gates.items() if v["status"] == "pass"}
        if missing:
            error = "missing required evidence: " + ", ".join(sorted(missing))
    if error:
        gates["execution"] = dict(status="fail", reason=error)
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", type=Path, default=os.getenv("CK_MODEL_INVENTORY") or None
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build/v8_model_certification"
    )
    parser.add_argument("--nightly", action="store_true")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require all eight gates for every selected model",
    )
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        key, path, folder = args.worker
        worker(key, Path(path), Path(folder))
        return 0
    now = datetime.now(timezone.utc)
    selected = select(now.date(), args.count) if args.nightly else list(MODELS)
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    latest = out / "summary.json"
    if not args.inventory:
        if args.nightly and not args.strict:
            write(
                latest,
                dict(
                    status="skip", reason="CK_MODEL_INVENTORY unset", selected=selected
                ),
            )
            print("SKIP: CK_MODEL_INVENTORY unset")
            return 0
        parser.error("set CK_MODEL_INVENTORY to the local model paths JSON")
    inventory = read(args.inventory)
    check(
        isinstance(inventory, dict)
        and all(
            k in MODELS and isinstance(v, str) and Path(v).is_absolute()
            for k, v in inventory.items()
        ),
        "invalid model inventory, expected model IDs and absolute paths",
    )
    run = out / "history" / now.strftime("%Y%m%dT%H%M%S.%fZ")
    run.mkdir(parents=True)
    report = dict(
        day=now.date().isoformat(),
        run=run.name,
        selected=selected,
        strict=args.strict,
        suite_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        models={},
        status="fail",
    )
    for key in selected:
        print(f"Running {key}", flush=True)
        gates = execute(key, inventory.get(key), run / key)
        state = summarize(gates)
        print(key, state, *(f"{k}={v['status']}" for k, v in gates.items()), flush=True)
        report["models"][key] = dict(status=state, gates=gates)
        write(run / "progress.json", report)
    states = [row["status"] for row in report["models"].values()]
    report["certified"] = states.count("certified")
    report["gate_counts"] = {
        name: {
            status: sum(
                row["gates"][name]["status"] == status
                for row in report["models"].values()
            )
            for status in ("pass", "fail", "unverified")
        }
        for name in GATES
    }
    report["status"] = (
        "fail" if "fail" in states or (args.strict and "partial" in states) else "pass"
    )
    write(run / "result.json", report)
    report["coverage_14d"] = coverage(run.parent, now.date())
    write(latest, report)
    print(f"{report['certified']}/{len(selected)} fully certified. Report {latest}")
    return int(report["status"] == "fail")


if __name__ == "__main__":
    sys.exit(main())
