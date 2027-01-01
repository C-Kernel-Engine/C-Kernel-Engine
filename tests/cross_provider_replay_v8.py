"""Run checked, buffer-only diagnostic entries on an emulated CPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import struct

from version.v8.scripts.compile_checked_bundle_v8 import ROOT, build_ir_v8
from codegen_checked_calls_v8 import emit_checked_calls
from checked_bundle_evidence_v8 import check_provider_warnings, digest_json


def replay_aarch64(directory, entry, operation, values):
    return replay_cross(directory, entry, operation, values, "armv8.2-dotprod")


def _provider_mode(provider):
    if provider["modes"].get("backward"):
        return "backward"
    return "decode" if provider.get("selection", {}).get("phases") == ["decode"] else "prefill"


def replay_vnni(directory, entry, operation, args, buffers, *, mode=None, reject_short_workspace=False):
    """Keep the native check on capable hosts and use the same generated call under SDE elsewhere."""
    from checked_bundle_evidence_v8 import checked_target_flags
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay
    if not os.environ.get("CK_TEST_EMULATE_VNNI"):
        try:
            checked_target_flags("avx_vnni")
        except ValueError as exc:
            if "unavailable on this host" not in str(exc):
                raise
        else:
            key = operation["call_abi"]["kernel_id"]
            provider = next(row for row in build_ir_v8.load_kernel_registry()["kernels"] if row["id"] == key)
            *_, run = compile_checked_provider_replay(
                directory, entry, [operation], mode=_provider_mode(provider) if mode is None else mode,
                target_isa="avx_vnni", provider_warnings="report")
            if reject_short_workspace:
                before = buffers["output"].tobytes()
                assert run(*args[:-1], 1) != 0
                assert buffers["output"].tobytes() == before
            assert run(*args) == 0
            return
    values, outputs = {}, []
    for param, arg in zip(entry["params"], args, strict=True):
        name, typ = param["name"], param["c_type"]
        if "*" not in typ:
            values[name] = arg
            continue
        array = buffers[name.split("_", 1)[1]]
        values[name] = array.tobytes()
        if not typ.startswith("const"):
            outputs.append(array)
    data = replay_cross(directory, entry, operation, values, "avx_vnni",
                        mode=mode, reject_short_workspace=reject_short_workspace)
    for array in outputs:
        view = memoryview(array).cast("B")
        view[:] = data[:len(view)]
        data = data[len(view):]
    assert not data


def replay_cross(directory, entry, operation, values, target, *, mode=None, reject_short_workspace=False):
    """Pass fixed-width arguments via stdin and return every writable buffer."""
    directory = Path(directory)
    key = operation["call_abi"]["kernel_id"]
    providers = {row["id"]: row for row in build_ir_v8.load_kernel_registry()["kernels"]}
    provider = providers[key]
    plan = dict(entry=entry, mode=_provider_mode(provider) if mode is None else mode, operations=[operation],
                runtime_extent_contract=dict(version=1, runtime_lengths={}))
    generated = emit_checked_calls(plan, ROOT, provider_replay=True)
    # A dispatch wrapper may also have a separate emulated test target.
    # This never changes the host ABI, resolver status or production selection.
    diagnostic = (provider["impl"].get("abi_target") == target
                  and provider.get("selection", {}).get("status") == "diagnostic")
    if not diagnostic and provider["impl"].get("replay_target") != target:
        raise ValueError("expected a matching replay target")
    text = [generated, "#include <stdio.h>", "int main(void) {"]
    payload = bytearray()
    args, outputs = [], {}
    guards = []
    for param in entry["params"]:
        name, typ = param["name"], param["c_type"]
        value = values[name]
        args.append(name)
        if typ in ("int", "ck_attention_reduction_t") and type(value) is int:
            text.append(f"{typ} {name};")
            payload += value.to_bytes(4, "little", signed=True)
        elif typ == "size_t":
            text.append(f"size_t {name};")
            payload += value.to_bytes(8, "little")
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
        elif typ.removeprefix("const ") in ("float *", "void *", "uint16_t *", "int8_t *", "int32_t *", "int *") and isinstance(value, bytes):
            base = typ.removeprefix("const ").removesuffix(" *")
            width = {"float": 4, "uint16_t": 2, "int32_t": 4, "int": 4}.get(base, 1)
            size = len(value)
            if not 0 < size <= 2**21 or size % width:
                raise ValueError("invalid diagnostic buffer extent")
            base, count = ("unsigned char" if base == "void" else base), size // width
            if reject_short_workspace and name.endswith("_workspace"):
                assert base == "unsigned char"
                text += [f"_Alignas(64) static unsigned char guarded[{count}+128];",
                         "__builtin_memset(guarded, 0xca, sizeof guarded);",
                         f"#define {name} (*(unsigned char (*)[{count}])(guarded+64))"]
                guards.append(f"for (int i=0;i<64;i++) if (guarded[i]!=0xca || guarded[{count}+64+i]!=0xca) return 7;")
            else:
                text.append(f"_Alignas(64) static {base} {name}[{count}];")
            payload += value
            if not typ.startswith("const"):
                outputs[name] = size
        else:
            raise ValueError(f"unsupported cross replay argument {name}")
        text.append(f"if (fread(&{name}, sizeof {name}, 1, stdin) != 1) return 2;")
    if not outputs:
        raise ValueError("cross replay requires a writable buffer")
    if reject_short_workspace:
        assert guards and args[-1].endswith("_workspace_bytes")
        out = next(name for name in outputs if name.endswith("_output"))
        text += [f"unsigned char before[sizeof {out}];",
                 f"__builtin_memcpy(before, {out}, sizeof {out});",
                 f"if ({entry['function']}({', '.join(args[:-1])}, 1) == 0) return 5;",
                 f"if (__builtin_memcmp(before, {out}, sizeof {out})) return 6;"]
    text.append(f"if ({entry['function']}({', '.join(args)}) != 0) return 3;")
    text.extend(guards)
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
    elif target == "avx_vnni":
        tools = ("gcc", "sde64")
        machine, options = 62, ["-spr", "--"]
        arch = ["-march=x86-64", "-mavx2", "-mfma", "-mavxvnni"]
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
    runtime = provider["impl"].get("cross_runtime")
    deps, libraries = {}, []
    env = dict(os.environ, OMP_NUM_THREADS="1", CK_NUM_THREADS="1")
    if runtime:
        variable, folder, revision = {
            "onednn312": ("DNNL_ROOT", "dnnl", "80afa71049cd69a3df32adcccb623b12cd7baa22"),
            "onednn37": ("DNNL37_ROOT", "dnnl37", "8d263e693366ef8db40acc569cc7d8edf644556d"),
        }[runtime]
        prefix = Path(env.get(variable, ROOT / "build" / folder)).resolve()
        header = prefix / "include/oneapi/dnnl/dnnl_version_hash.h"
        if f'"{revision}"' not in header.read_text():
            raise ValueError("unexpected oneDNN source revision")
        flags.extend(["-DUSE_ONEDNN", "-I", str(prefix / "include")])
        lib = prefix / "lib/libdnnl.so"
        libraries.extend([lib, "-Wl,-rpath," + str(lib.parent)])
        deps[runtime] = hashlib.sha256(lib.read_bytes()).hexdigest()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(lib.parent), env.get("LD_LIBRARY_PATH"))))
    if provider["impl"].get("replay_math_library") == "torch_cpu" or (
            runtime and any(p.endswith(("attention_kernels.c", "swiglu_kernels.c",
                                        "recurrent_gate_kernels.c")) for p in sources)):
        torch = Path(importlib.util.find_spec("torch").origin).parent / "lib/libtorch_cpu.so"
        env["CK_SLEEF_LIBRARY"] = env["CK_MKL_LIBRARY"] = str(torch)
        if provider["impl"].get("replay_mkl"):
            flags.append("-DUSE_MKL")
            libraries.extend([torch, "-Wl,-rpath," + str(torch.parent)])
        with torch.open("rb") as handle:
            deps["torch_cpu"] = hashlib.file_digest(handle, "sha256").hexdigest()
    build = subprocess.run([compiler, *flags, "-I", ROOT / "include", unit, *(ROOT / p for p in sources),
                    "-Wl,--gc-sections", *libraries, "-lm", "-o", exe], text=True,
                    stderr=subprocess.PIPE, env={**os.environ, "LC_ALL": "C"})
    if build.returncode:
        raise RuntimeError(build.stderr)
    warnings = check_provider_warnings(build.stderr)
    image = exe.read_bytes()
    if image[:6] != b"\x7fELF\x02\x01" or int.from_bytes(image[18:20], "little") != machine:
        raise ValueError("cross compiler did not produce the requested ELF")
    result = subprocess.run([emulator, *options, exe], input=payload, capture_output=True,
                            env=env, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
    if len(result.stdout) != sum(outputs.values()):
        raise ValueError("unexpected cross replay output length")

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    evidence = dict(dependencies=deps, warnings=warnings, target=target, options=options, flags=flags, compiler=sha(Path(compiler).read_bytes()),
                    emulator=sha(Path(emulator).read_bytes()), binary=sha(image), generated=sha(unit.read_bytes()),
                    provider=digest_json(provider), sources={p: sha((ROOT / p).read_bytes()) for p in sources},
                    input=sha(payload), output=sha(result.stdout))
    (directory / "cross-replay.json").write_text(json.dumps(evidence, indent=2))
    sys.audit("cke.cross.replayed", {"name": entry["function"]}, plan, providers, digest_json(evidence))
    return result.stdout
