"""Check service ownership across all circuits and shared native HTTP sources."""
import functools
import json
import re

from version.v8.scripts import compile_worker_v8 as compiler
from version.v8.scripts.resolve_serving_bundle_v8 import resolve_serving_profile

V8 = compiler.V8


def load():
    return (json.loads((V8 / "contracts/worker_profiles.json").read_text()),
            {p.stem: json.loads(p.read_text()) for p in (V8 / "circuits").glob("*.json")})


def validate(profiles, circuits):
    for key, circuit in circuits.items():
        if "serving" in circuit:
            try:
                resolve_serving_profile(circuit)
            except (ValueError, OSError) as exc:
                raise ValueError(f"{key}: invalid text serving profile: {exc}") from exc
    registered = [p["circuit"] for p in profiles]
    declared = {k for k, c in circuits.items() if "serving" in c.get("contract", {})}
    duplicate = {name for name in registered if registered.count(name) > 1}
    unmatched = set(registered) ^ declared
    if duplicate or unmatched:
        raise ValueError(f"duplicate workers {sorted(duplicate)}, unmatched declarations {sorted(unmatched)}")
    for profile in profiles:
        compiler.serving_contract(profile, circuits[profile["circuit"]])


def families(circuits):
    # Include family stems from the full inventory, even before worker onboarding.
    names = set()
    for key, circuit in circuits.items():
        for name in (key, circuit.get("family", ""), circuit.get("contract", {}).get("serving", {}).get("family", "")):
            stem = re.split(r"[_0-9-]", name.lower())[0]
            if len(stem) >= 3 and stem not in {"audio", "text", "vision", "decision", "bounded", "multimodal", "transformer"}:
                names.add(stem)
    return names


@functools.lru_cache(maxsize=1)
def numerical_symbols():
    registry = json.loads((V8 / "kernel_maps/KERNEL_REGISTRY.json").read_text())
    return {m["impl"]["function"] for m in registry["kernels"] if m.get("impl", {}).get("sources")}


def check_source(path, source, names=None):
    names = families(load()[1]) if names is None else names
    # Keep string contents, including URLs. Ignore comments and join adjacent C strings.
    source = re.sub(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*.*?\*/',
                    lambda m: m[1] or " ", source.replace("\\\n", ""), flags=re.S)
    source = re.sub(r'"\s*"', '', source)
    # Include function pointers as well as calls. Data movement from libc
    # has no kernel source and remains available to the shared host.
    code = re.sub(r'"(?:\\.|[^"\\])*"', "", source)
    direct = set(re.findall(r"\b[A-Za-z_]\w*\b", code)) & numerical_symbols()
    if direct:
        raise ValueError(f"{path}: direct numerical binding {sorted(direct)}. Generate it from a kernel map.")
    rules = {
        "family literal or symbol": r"(?<![a-z])(?:" + "|".join(map(re.escape, sorted(names))) + r")(?![a-z])",
        "literal model comparison": r'\b(?:str(?:n?cmp|n?casecmp|str|casestr)|memcmp)\s*\(\s*(?:[\w.>-]+(?:->|\.))?model\s*,\s*"',
        "model dispatch": r"\b(?:str(?:n?cmp|n?casecmp|str|casestr)|memcmp)\s*\([^;{}]*?\b(?:family|model_id|model_name|architecture)\b",
        "hardcoded worker metadata": r'(?:->|\.)\s*(?:family|schema|hint_bytes|hint_tokens|stream_bytes|file_tokens|file_windows|max_text_bytes|max_frames|pcm_sessions|idle_seconds)\s*=\s*(?:"|[0-9])',
        "speech route or schema": r'/(?:v1/)?audio/(?:speech|transcriptions)|cke\.[\w.-]+\.capabilities\.v\d+',
        "direct weights access": r'\b(?:open|fopen|openat)\s*\([^;]*?\.bump"',
        "package asset": r'"[^"\n]*\.(?:ckvoice|cklex|gguf|safetensors)"',
    }
    for reason, pattern in rules.items():
        match = re.search(pattern, source, re.I)
        if match:
            raise ValueError(f"{path}: {reason} {match[0]!r}. Declare it in contract.serving or the package profile.")


def write_defaults():
    profiles, circuits = load()
    validate(profiles, circuits)
    (V8 / "src/ck_service_defaults_v8.h").write_text(compiler.compatibility_header(profiles, circuits))


def check_transport(src, names):
    pending = [p for p in src.rglob("*") if p.suffix in {".h", ".c"}
               and p.name.startswith(("ck_http", "ck_worker"))]
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        source = path.read_text()
        if path == (V8 / "src/ck_http_tool_templates_v8.h").resolve():
            from server.native.protocol_codegen import generate
            if source != generate():
                raise ValueError("tool template header differs from the pinned compiler output")
            continue
        check_source(path, source, names)
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', source, re.M):
            dependency = path.parent / name
            if dependency.is_file():
                pending.append(dependency)


def check_adapters(names):
    for name in ("ck_audio_window_worker.h", "ck_audio_window_main.c"):
        source = V8 / "src" / name
        check_source(source, source.read_text(), names)
    lexicon = V8 / "tts/ck_lexicon_host_v8.c"
    check_source(lexicon, lexicon.read_text(), names)
    # Scope the mixed CLI translation unit to its speech and bound worker code.
    cli = V8 / "src/ck_cli_v8.c"
    source = cli.read_text()
    for start, stop in (("static int run_audio_window(", "static int run_bridge_report_with_prefix("),
                        ("int ck_worker_audio_pair(", "\n}")):
        begin = source.index(start)
        check_source(cli, source[begin:source.index(stop, begin)], names)


def check():
    profiles, circuits = load()
    validate(profiles, circuits)
    names = families(circuits)
    src = V8 / "src"
    check_transport(src, names)
    check_adapters(names)
    if (src / "ck_service_defaults_v8.h").read_bytes() != compiler.compatibility_header(profiles, circuits).encode():
        raise ValueError("Stale unbound host defaults. Run make generate-service-defaults-v8")
    print(f"{len(circuits)} circuits inspected, {len(profiles)} generated services, "
          f"{sum('serving' in c for c in circuits.values())} separate template declarations")


if __name__ == "__main__":
    check()
