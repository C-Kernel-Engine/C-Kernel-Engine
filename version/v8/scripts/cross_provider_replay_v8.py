"""Run checked, buffer-only diagnostic entries on an emulated CPU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import struct

from .compile_checked_bundle_v8 import ROOT, build_ir_v8
from codegen_checked_calls_v8 import emit_checked_calls
from checked_bundle_evidence_v8 import check_provider_warnings, digest_json


def replay_aarch64(directory, entry, operation, values):
    return replay_cross(directory, entry, operation, values, "armv8.2-dotprod")


def replay_cross(directory, entry, operation, values, target):
    """Pass fixed-width arguments via stdin and return every writable buffer."""
    directory = Path(directory)
    plan = dict(entry=entry, mode="prefill", operations=[operation],
                runtime_extent_contract=dict(version=1, runtime_lengths={}))
    key = operation["call_abi"]["kernel_id"]
    providers = {row["id"]: row for row in build_ir_v8.load_kernel_registry()["kernels"]}
    provider = providers[key]
    if provider["modes"].get("backward"):
        plan["mode"] = "backward"
    generated = emit_checked_calls(plan, ROOT, provider_replay=True)
    if (provider["impl"].get("abi_target") != target
            or provider["selection"]["status"] != "diagnostic"):
        raise ValueError("expected a matching diagnostic provider")
    text = [generated, "#include <stdio.h>", "int main(void) {"]
    payload = bytearray()
    args, outputs = [], {}
    for param in entry["params"]:
        name, typ = param["name"], param["c_type"]
        value = values[name]
        args.append(name)
        if typ == "int" and type(value) is int:
            text.append(f"int {name};")
            payload += value.to_bytes(4, "little", signed=True)
        elif typ == "float":
            text.append(f"float {name};")
            payload += struct.pack("<f", value)
        elif typ in ("int *", "size_t *", "__m512 *", "const block_q4_K *",
                     "const block_q8_K *", "const block_q4_0 *", "const block_q8_0 *"):
            base = typ.removeprefix("const ").removesuffix(" *")
            size = len(value)
            if not 0 < size <= 1048576:
                raise ValueError("invalid typed buffer")
            text.append(f'_Static_assert({size} % sizeof({base}) == 0, "whole objects");')
            text.append(f"_Alignas(64) static {base} {name}[{size}/sizeof({base})];")
            payload += value
            if not typ.startswith("const"):
                outputs[name] = size
        elif typ.removeprefix("const ") in ("float *", "void *", "uint16_t *", "int8_t *", "int32_t *") and isinstance(value, bytes):
            base = typ.removeprefix("const ").removesuffix(" *")
            width = {"float": 4, "uint16_t": 2, "int32_t": 4}.get(base, 1)
            size = len(value)
            if not 0 < size <= 1048576 or size % width:
                raise ValueError("invalid diagnostic buffer extent")
            base, count = ("unsigned char" if base == "void" else base), size // width
            text.append(f"_Alignas(64) static {base} {name}[{count}];")
            payload += value
            if not typ.startswith("const"):
                outputs[name] = size
        else:
            raise ValueError(f"unsupported cross replay argument {name}")
        text.append(f"if (fread(&{name}, sizeof {name}, 1, stdin) != 1) return 2;")
    if not outputs:
        raise ValueError("cross replay requires a writable buffer")
    text.append(f"if ({entry['function']}({', '.join(args)}) != 0) return 3;")
    for name in outputs:
        text.append(f"if (fwrite({name}, sizeof {name}, 1, stdout) != 1) return 4;")
    text.append("return 0; }")
    unit = directory / "generated.c"
    unit.write_text("\n".join(text))
    exe = directory / "provider"
    if target == "armv8.2-dotprod":
        tools = ("aarch64-linux-gnu-gcc", "qemu-aarch64")
        machine, options = 183, ["-cpu", "max"]
        arch = ["-static", "-march=armv8.2-a+dotprod"]
    elif target == "sapphirerapids":
        tools = ("gcc", "sde64")
        machine, options = 62, ["-spr", "--"]
        arch = ["-march=sapphirerapids", "-DCK_Q6_SLAB_M4", "-DCK_Q8_TILE_4X4"]
    else:
        raise ValueError("unsupported replay target")
    compiler, emulator = map(shutil.which, tools)
    if not compiler or not emulator:
        raise RuntimeError(f"Install replay tools {tools}")
    flags = ["-std=gnu11", "-O2", *arch, "-ffp-contract=off",
             "-fdata-sections", "-ffunction-sections", "-Wall", "-Wno-unknown-pragmas", "-Werror"]
    sources = provider["impl"]["sources"]
    if "src/kernels/attention_kernels.c" in sources:
        flags.append("-Wno-error=unused-function")
    build = subprocess.run([compiler, *flags, "-I", ROOT / "include", unit, *(ROOT / p for p in sources),
                    "-Wl,--gc-sections", "-lm", "-o", exe], check=True, text=True,
                    stderr=subprocess.PIPE, env={**os.environ, "LC_ALL": "C"})
    warnings = check_provider_warnings(build.stderr)
    image = exe.read_bytes()
    if image[:6] != b"\x7fELF\x02\x01" or int.from_bytes(image[18:20], "little") != machine:
        raise ValueError("cross compiler did not produce the requested ELF")
    result = subprocess.run([emulator, *options, exe], input=payload, capture_output=True,
                            check=True, timeout=30)
    if len(result.stdout) != sum(outputs.values()):
        raise ValueError("unexpected cross replay output length")

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    evidence = dict(warnings=warnings, target=target, options=options, flags=flags, compiler=sha(Path(compiler).read_bytes()),
                    emulator=sha(Path(emulator).read_bytes()), binary=sha(image), generated=sha(unit.read_bytes()),
                    provider=digest_json(provider), sources={p: sha((ROOT / p).read_bytes()) for p in sources},
                    input=sha(payload), output=sha(result.stdout))
    (directory / "cross-replay.json").write_text(json.dumps(evidence, indent=2))
    sys.audit("cke.cross.replayed", {"name": entry["function"]}, plan, providers, digest_json(evidence))
    return result.stdout
