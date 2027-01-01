"""Enforce one shared inference listener and family-neutral host source."""
from pathlib import Path
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
SUFFIXES = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hxx", ".hh", ".inc", ".inl", ".cu", ".cuh"}
# Each existing owner has a fixed entry point budget. AF_ALG accept is a hash
# operation in the standalone asset verifier, not an inference connection.
OWNERS = {
    "version/v8/src/ck_http_v8.c": {"MHD_start_daemon": 1},
    "server/control/node_adapter.c": {"zmq_bind": 1},
    "tools/ck_server.c": {"listen": 1, "accept": 1},
    "version/v8/src/ck_text_main_v8.c": {"accept": 1},
}
SESSION_OWNERS = {"version/v8/src/ck_cli_v8.c", "version/v8/src/ck_session_state_v8.c"}
PRIVATE_SESSION = re.compile(r'^\s*#\s*include\s*[<"](?:[^">]*/)?ck_session_internal_v8\.h[">]', re.M)
LISTENER = re.compile(r"\b(?:MHD_start_daemon(?:_va)?|listen|accept4?|zmq_bind|evhttp_bind_socket(?:_with_handle)?|"
                      r"mg_http_listen|mg_start|uv_listen|evconnlistener_new_bind|g_socket_listener_add_address)\b")
TOKENS = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*.*?\*/', re.S)
# Kernel dispatch translation units name registered mathematical providers.
# All other native files under the shared host roots are checked by default.
HOST = re.compile(r"^(?:server/|tools/ck_server\.c$|version/v8/src/(?!ck_parallel_(?:decode|prefill)_v8\.[ch]$"
                  r"|ck_service_defaults_v8\.h$|ck_kernel_dispatch_policy_v8\.inc$))")
IDENTITY = re.compile(r'\b(?:str(?:n?cmp|n?casecmp|str|casestr)|memcmp)\s*\([^;{}]*?\b'
                      r'(?:family|model_family|model_name|model_type|architecture|model_id)\b[^;{}]*?"')


def sources(root):
    if (root / ".git").exists():
        paths = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)
        entries = (root / name.decode() for name in paths.split(b"\0") if name)
    else:
        entries = root.rglob("*")
    return {p for p in entries if p.suffix.lower() in SUFFIXES and not p.is_symlink() and p.is_file()}


def provider_symbols(root):
    path = root / "version/v8/kernel_maps/KERNEL_REGISTRY.json"
    registry = json.loads(path.read_bytes())
    return {m["impl"]["function"] for m in registry["kernels"]
            if m.get("impl", {}).get("sources")}


# Catch local transforms even when an author bypasses the kernel registry.
# This is a source guard, not a proof that arbitrary C is transport-only.
TRANSFORM = re.compile(
    r"\b(?:expf|powf|sqrtf|sinf|cosf|logf|log10f|roundf|tanhf|fmaf|lrintf|"
    r"png_image_\w+|jpeg_(?:read|start|finish|create)_\w+)\s*\("
    r"|\b\w+\s*\[[^;{}\]]+\]\s*(?:[*/]=|=\s*[^;{}]*?[*/]\s*[-+]?\d+\.\d+f?\b)"
)


def check_math(path, source, providers):
    # Discard comments and literals, retain address-taking and macro references.
    code = TOKENS.sub(" ", source)
    direct = sorted(providers.intersection(re.findall(r"\b[A-Za-z_]\w*\b", code)))
    if direct:
        raise ValueError(f"{path}: direct kernel binding {direct}. Resolve the map in the circuit.")
    # Existing sampler softmax has two reviewed operations. Do not exempt the file.
    if path == "version/v8/src/ck_sampler_v8.c":
        for line in ("logits[i] = expf((logits[i] - max_logit) / temperature);", "logits[i] /= sum;"):
            code = code.replace(line, "", 1)
    match = TRANSFORM.search(code)
    if match:
        raise ValueError(f"{path}: possible inline transform {match[0]!r}. "
                         "Use a circuit operation and a declared numerical provider.")


def check(root=ROOT):
    root = root.resolve()
    paths = sources(root)
    providers = provider_symbols(root)
    stems = {re.split("[0-9_]", p.stem)[0] for p in (root / "version/v8/circuits").glob("*.json")}
    names = "|".join(sorted(stems - {"audio", "text", "vision", "decision"}))
    family = re.compile(r"(?<![a-z])(?:" + (names or "(?!)") + r")(?![a-z])", re.I)
    forbidden = re.compile(r"\beos_ids\s*\[[^]]+\]\s*=\s*[0-9]|<\|im_start\|>|<start_of_turn>"
                           r"|\b(?:detect_chat_template|legacy_chat_select|load_eos_from_vocab_json)\b", re.I)
    shared = {p for p in paths if HOST.match(p.relative_to(root).as_posix())}
    # Generated service data is allowed only when the worker compiler can
    # reproduce the complete file. The listener scan still covers it.
    defaults = root / "version/v8/src/ck_service_defaults_v8.h"
    if defaults in paths:
        from version.v8.scripts.audit_server_architecture_v8 import load, validate
        from version.v8.scripts.compile_worker_v8 import compatibility_header
        profiles, circuits = load()
        validate(profiles, circuits)
        if defaults.read_bytes() != compatibility_header(profiles, circuits).encode():
            raise ValueError("Regenerate the unbound service defaults from the worker contracts")
    audio = root / "version/v8/src/ck_audio_defaults_v8.h"
    if audio in paths:
        from server.native.protocol_codegen import audio_defaults
        if audio.read_text() != audio_defaults():
            raise ValueError("Regenerate the audio defaults from the compatibility profile")
        shared.discard(audio)
    templates = root / "version/v8/src/ck_http_tool_templates_v8.h"
    if templates in paths:
        from server.native.protocol_codegen import generate
        data = templates.read_text()
        if data != generate() or not all(
            re.fullmatch(r'static const char [a-z0-9_]+\[\] = "(?:[^"\\]|\\.)*";', line)
            for line in data.splitlines()[1:]
        ):
            raise ValueError("Tool template data must be reproducible constant strings")
        shared.discard(templates)
    include_dirs = (root / "include", root / "version/v8/include", root / "version/v8/src", root)
    visited = set()
    while shared:
        p = shared.pop()
        if p in visited:
            continue
        visited.add(p)
        source = TOKENS.sub(lambda m: m[1] or " ", p.read_text().replace("\\\n", ""))
        for delimiter, name in re.findall(r'^\s*#\s*include\s*([<"])([^">]+)[">]', source, re.M):
            search = (p.parent, *include_dirs) if delimiter == '"' else include_dirs
            for directory in search:
                dep = (directory / name).resolve()
                if dep in paths:
                    if dep not in (defaults, templates, audio):
                        shared.add(dep)
                    break
        relative = p.relative_to(root).as_posix()
        if HOST.match(relative):
            check_math(relative, source, providers)
        source = re.sub(r'"\s*"', '', source)
        # Public kernel headers declare named providers. Keep their declarations
        # legal while checking literals and dispatch in inline implementations.
        checked = source
        if p.is_relative_to(root / "include") or p.is_relative_to(root / "version/v8/include"):
            source = re.sub(r"^\s*#\s*include\s+.*$", "", source, flags=re.M)
            checked = " ".join(m[0] for m in TOKENS.finditer(source) if m[1])
        match = family.search(checked) or forbidden.search(source) or IDENTITY.search(source) or re.search(
            r'\b(?:str(?:n?cmp|n?casecmp|str|casestr)|memcmp)\s*\(\s*(?:[\w.>-]+(?:->|\.))?model\s*,\s*"', source)
        if match:
            raise ValueError(f"{p.relative_to(root)}: {match[0]!r} belongs in a generated contract")
    for p in sorted(paths):
        name = p.relative_to(root).as_posix()
        text = p.read_text(errors="replace").replace("\\\n", "")
        if name not in SESSION_OWNERS and "ck_session_internal_v8.h" in text:
            source = TOKENS.sub(lambda m: m[1] or " ", text)
            if PRIVATE_SESSION.search(source):
                raise ValueError(f"{name}: private session layout. Use the opaque ck_session_v8.h API.")
        if not LISTENER.search(text):
            continue
        allowed = OWNERS.get(name, {}).copy()
        for call in LISTENER.findall(TOKENS.sub(" ", text)):
            if not allowed.get(call):
                raise ValueError(f"{name}: unregistered {call}. Use the shared native server and a generated provider.")
            allowed[call] -= 1
    return len(paths), len(visited)


if __name__ == "__main__":
    total, hosts = check()
    print(f"Native listener audit checked {total} files and {hosts} shared host sources")
