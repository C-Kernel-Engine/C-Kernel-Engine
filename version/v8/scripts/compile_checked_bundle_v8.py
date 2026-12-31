"""Build a bounded checked graph through the ordinary v8 compiler and providers."""
import contextlib
import ctypes
import io
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import os

ROOT = Path(__file__).resolve().parents[3]
CHECKED_PROVIDER_DEFINES = {'-DCK_F16_FP32_INPUT'}
sys.path.insert(0, str(ROOT / 'version/v8/scripts'))
import build_ir_v8
from checked_bundle_evidence_v8 import (
    IDENTITY_SYMBOL, WARNING_POLICY, check_provider_warnings, checked_target_flags, digest_json,
    load_verified_checked_bundle,
)


def compile_native_graph(root, source, circuit, extra_exports=(), mode="prefill", *,
                         runtime_sources=(), openmp=False, fp_contract="off",
                         provider_warnings="error", c_standard="c11", target_isa="portable",
                         preserve_activations=None, emit_object=False):
    """Compile resolved providers, with explicit native-shell support and policy.

    Neural sources come exclusively from resolved maps. Extra sources are limited
    to src/runtime, for native host shells, and are separately recorded. Generated
    code always passes strict C11 checks, even when legacy providers report warnings.
    Passing preserve_activations opts into reuse and names intermediates that
    callers still need to inspect. Reused intermediates must be initialized
    by their producer over the extent their consumers read.
    With emit_object, retain the relocatable code linked into the checked
    library so a static frontend can reuse the same compiled providers.
    """
    root = Path(root)
    if type(openmp) is not bool or fp_contract not in ("off", "fast") or provider_warnings not in ("error", "report") or c_standard not in ("c11", "gnu11"):
        raise ValueError("invalid native build policy")
    if type(emit_object) is not bool or (emit_object and openmp):
        raise ValueError("relocatable output requires a serial build policy")
    if preserve_activations is not None and (
            not isinstance(preserve_activations, (tuple, list))
            or any(not isinstance(name, str) or not name for name in preserve_activations)):
        raise ValueError("preserve_activations must be a list or tuple of buffer names")
    if preserve_activations is not None and (extra_exports or runtime_sources):
        raise ValueError("activation reuse cannot expose a second arena entry")
    checked_target_flags(target_isa)
    support = set()
    for name in runtime_sources:
        path = (ROOT / name).resolve()
        if not path.is_relative_to((ROOT / "src/runtime").resolve()) or path.suffix != ".c" or not path.is_file():
            raise ValueError("extra native support must be a declared src/runtime C source")
        support.add(str(path.relative_to(ROOT)))
    entry = source['template']['native_entry']
    exported = {entry['function'], *extra_exports,
                *(segment['function'] for segment in entry.get('segments', [])),
                *(spec['function'] for spec in source['template'].get('execution_exports',{}).get('provider_entries',{}).values())}
    if any(not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) for name in exported):
        raise ValueError("invalid native export name")
    if IDENTITY_SYMBOL in exported:
        raise ValueError("native entry collides with reserved build-identity export")
    exported.add(IDENTITY_SYMBOL)
    registry = build_ir_v8.load_kernel_registry()
    with contextlib.redirect_stdout(io.StringIO()):
        ir1 = build_ir_v8.build_ir1_direct(source, circuit, mode=mode)
        lower1 = build_ir_v8.generate_ir_lower_1(ir1, registry, source, mode)
        layout = build_ir_v8.generate_memory_layout(
            lower1, source, registry, mode=mode, context_len=source['config']['context_length'])
        lower2 = build_ir_v8.generate_ir_lower_2(lower1, layout, source, registry, mode=mode)
        call_ir = build_ir_v8.generate_ir_lower_3(lower2, mode=mode)
        if preserve_activations is not None and not call_ir.get("errors"):
            from version.v8.scripts.checked_activation_reuse_v8 import compact_activations

            compact_activations(layout, call_ir, source["template"], preserve_activations)
            lower2 = build_ir_v8.generate_ir_lower_2(lower1, layout, source, registry, mode=mode)
            call_ir = build_ir_v8.generate_ir_lower_3(lower2, mode=mode)
    if call_ir.get('errors'):
        raise ValueError("checked graph lowering failed: " + str(call_ir['errors']))
    providers = {provider["id"]: provider for provider in registry["kernels"]}
    from version.v8.scripts.checked_lowered_plan_v8 import verify_physical_calls
    verify_physical_calls(lower2, call_ir, layout, providers)
    (root / 'layout.json').write_text(json.dumps(layout))
    (root / 'call.json').write_text(json.dumps(call_ir))
    generated = root / 'generated.c'
    codegen = subprocess.run([sys.executable, str(ROOT / 'version/v8/scripts/codegen_v8.py'),
                    '--ir', str(root / 'call.json'), '--layout', str(root / 'layout.json'),
                    '--output', str(generated)], capture_output=True, text=True)
    if codegen.returncode:
        raise RuntimeError('native graph generation failed:\n' + codegen.stdout + codegen.stderr)
    policy = {"openmp": openmp, "fp_contract": fp_contract, "provider_warnings": provider_warnings,
              "c_standard": c_standard, "target_isa": target_isa}
    if emit_object:
        policy["emit_object"] = True
    return _compile_checked_plan(
        root, source, circuit, layout, call_ir, providers, exported, support, generated, policy,
    )


def compile_checked_provider_replay(root, entry, operations, *, mode="prefill", provider_warnings="error", target_isa="portable"):
    """Compile an explicitly borrowed-buffer replay of canonical checked providers."""
    from codegen_checked_calls_v8 import emit_checked_calls, _kernel_map

    root = Path(root)
    providers = {key: _kernel_map(ROOT, key, replay=True)
                 for key in {op["call_abi"]["kernel_id"] for op in operations}}
    circuit = {"name": entry["function"], "native_entry": entry}
    plan = {"entry": entry, "mode": mode, "operations": operations,
            "runtime_extent_contract": {"version": 1, "runtime_lengths": {}}}
    layout = {}
    (root / "layout.json").write_text(json.dumps(layout))
    (root / "call.json").write_text(json.dumps(plan))
    generated = root / "generated.c"
    generated.write_text(emit_checked_calls(plan, ROOT, provider_replay=True))
    policy = {"openmp": False, "fp_contract": "off", "provider_warnings": provider_warnings,
              "c_standard": "gnu11", "target_isa": target_isa, "provider_replay": True}
    exports = {entry["function"], IDENTITY_SYMBOL}
    # Pool lifetime belongs to the replay caller, using the same runtime as the kernel.
    if any(arg["source"] == "param:conv_worker_pool"
           for op in operations for arg in op["args"]):
        exports.update(("ck_threadpool_create", "ck_threadpool_destroy"))
    return _compile_checked_plan(
        root, {"template": circuit}, circuit, layout, plan, providers,
        exports, set(), generated, policy,
    )


def _compile_checked_plan(root, source, circuit, layout, call_ir, providers, exported, support, generated,
                          policy):
    for call in call_ir["operations"]:
        semantics = call.get("resolved_contract", {}).get("semantics", {})
        if policy["fp_contract"] != "off" and semantics.get("compute", {}).get("contraction") == "disabled":
            raise ValueError(f"{call['function']}: numerical contract forbids floating-point contraction")
    target_flags = checked_target_flags(policy["target_isa"])
    # Portable replay uses the engine's serial-build treatment of legacy pragmas.
    pragma_flags = ["-Wno-unknown-pragmas"] if policy.get("provider_replay") else []
    function = source['template']['native_entry']['function']
    exports = root / 'exports.map'
    exports.write_text('{ global: ' + '; '.join(sorted(exported)) +
                       '; local: *; };\n')
    from version.v8.scripts.checked_execution_exports_v8 import resolve_exports, canonical_hash
    execution_exports=resolve_exports(source['template'],layout,call_ir,providers,exported)
    if execution_exports is not None:
        (root/'execution-bindings.json').write_text(json.dumps(execution_exports,indent=2)+'\n')
    internal = set()
    sources = set()
    selected = {}
    provider_defines = set()
    for op in call_ir['operations']:
        provider = providers[op['call_abi']['kernel_id']]
        # Reject ISA-specific providers before compiling an unsupported implementation.
        for flag in provider['impl'].get('requires_flags', []):
            if flag.startswith('-m') and flag not in target_flags:
                raise ValueError(f"{provider['id']} requires target flag {flag}")
        sources.update(provider['impl']['sources'])
        if policy.get('provider_replay') and provider['impl'].get('linkage') == 'internal':
            internal.add(provider['impl']['sources'][0])
        for variant in provider["impl"].get("variants", []):
            provider_defines.update(CHECKED_PROVIDER_DEFINES.intersection(variant.get("compile_flags", [])))
        selected[provider['id']] = hashlib.sha256(json.dumps(provider, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if internal:
        # Compile the call and its private callee in the same translation unit.
        includes = "".join(f'#include "{(ROOT / name).resolve()}"\n' for name in sorted(internal))
        generated.write_text(includes + generated.read_text())
    if not policy["openmp"] and "src/kernels/attention_kernels.c" in sources:
        provider_defines.add("-DCK_SERIAL_ATTENTION")
    if provider_defines:
        policy = {**policy, "provider_defines": sorted(provider_defines)}
    oracle_flags = []
    if policy.get("provider_replay"):
        dependencies = {providers[key]["impl"]["replay_dependency"] for key in selected
                        if "replay_dependency" in providers[key]["impl"]}
        if dependencies:
            catalog = json.loads((ROOT / "version/v8/contracts/diagnostic_dependencies.json").read_text())
            hashes = {}
            for name in sorted(dependencies):
                item = catalog[name]
                directory = (ROOT / item["include"]).resolve()
                if (not directory.is_relative_to(ROOT / "third_party/oracles")
                        or not (directory / item["required_header"]).is_file()):
                    raise RuntimeError(f"Initialize the pinned oracle submodule for {name}")
                hashes.update({str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(directory.glob("*.h"))})
                oracle_flags.extend(["-I", str(directory)])
            policy = {**policy, "oracle_headers": hashes}
    # Generated code remains ISO C checked. Legacy dependencies include POSIX
    # dlsym conversions; compile/link them under their established conventions.
    compiler_env = dict(os.environ, LC_ALL="C", LANG="C")
    syntax = subprocess.run(
        ['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic',
         *pragma_flags, '-fsyntax-only', str(generated), '-I', str(ROOT / 'include')],
        capture_output=True, text=True, env=compiler_env)
    (root / 'generated-diagnostics.txt').write_text(syntax.stdout + syntax.stderr)
    if syntax.returncode:
        raise RuntimeError('generated graph syntax validation failed:\n' + syntax.stderr)
    compiler = subprocess.check_output(['cc', '--version'], text=True, env=compiler_env).splitlines()[0]
    identity_inputs = dict(
        schema="cke.checked-native-build.v1", compiler=compiler, build_policy=policy,
        target_flags=list(target_flags),
        compiler_executable_sha256=hashlib.sha256(Path(shutil.which("cc")).resolve().read_bytes()).hexdigest(),
        builder_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selected_provider_sha256=selected,
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(sources | support)},
        header_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "include").rglob("*.h"))},
        generated_source_sha256=hashlib.sha256(generated.read_bytes()).hexdigest(),
        call_ir_sha256=hashlib.sha256((root / 'call.json').read_bytes()).hexdigest(),
        layout_sha256=hashlib.sha256((root / 'layout.json').read_bytes()).hexdigest(),
        warning_policy_sha256=hashlib.sha256(WARNING_POLICY.read_bytes()).hexdigest(),
        exports=sorted(exported),
        circuit_sha256=(digest_json(circuit) if isinstance(circuit, dict)
                        else hashlib.sha256(Path(circuit).read_bytes()).hexdigest()),
        execution_exports_sha256=canonical_hash(execution_exports) if execution_exports is not None else None,
    )
    build_digest = digest_json(identity_inputs)
    identity_source = root / 'build-identity.c'
    identity_source.write_text('const char *' + IDENTITY_SYMBOL + '(void) { return "' + build_digest + '"; }\n')
    library = root / 'generated.so'
    staged_fd, staged_name = tempfile.mkstemp(prefix='checked-build-', suffix='.so', dir=root)
    os.close(staged_fd)
    staged_library = Path(staged_name)
    openmp, fp_contract, provider_warnings = (
        policy["openmp"], policy["fp_contract"], policy["provider_warnings"])
    obj = root / 'generated.o'
    object_build = None
    try:
        compile_flags = [
            'cc', '-std=' + policy["c_standard"], '-O2', '-Wall', '-Wextra', *oracle_flags, *target_flags, *pragma_flags, *sorted(provider_defines),
            *(['-Werror'] if provider_warnings == 'error' else []), '-fPIC',
            '-ffp-contract=' + fp_contract, *(['-fopenmp'] if openmp else []), '-ffunction-sections', '-fdata-sections',
        ]
        inputs = [str(generated), str(identity_source), *[str(ROOT / name) for name in sorted((sources | support) - internal)],
                  '-I', str(ROOT / 'include')]
        if policy.get("emit_object"):
            # Link both executable and verified shared library from these exact objects.
            object_build = subprocess.run(
                [*compile_flags, '-r', '-nostdlib', *inputs, '-o', str(obj)],
                capture_output=True, text=True, env=compiler_env)
            if object_build.returncode:
                raise RuntimeError('native object compilation failed:\n' + object_build.stderr)
            inputs = [str(obj)]
        result = subprocess.run([
            *compile_flags, '-shared', '-Wl,--gc-sections', '-Wl,--no-undefined',
            '-Wl,--version-script=' + str(exports), *inputs,
            '-lm', '-lpthread', '-ldl', '-o', str(staged_library),
        ], capture_output=True, text=True, env=compiler_env)
        if object_build:
            result.stderr = object_build.stderr + result.stderr
            result.stdout = object_build.stdout + result.stdout
    except BaseException:
        staged_library.unlink(missing_ok=True)
        raise
    (root / 'compiler-diagnostics.txt').write_text(result.stdout + result.stderr)
    if result.returncode:
        staged_library.unlink(missing_ok=True)
        raise RuntimeError('native graph compilation failed:\n' + result.stderr)
    try:
        accepted_warnings = check_provider_warnings(result.stdout + "\n" + result.stderr)
        os.replace(staged_library, library)
    finally:
        staged_library.unlink(missing_ok=True)
    identity = {
        'identity_inputs': identity_inputs,
        'build_identity_sha256': build_digest,
        'accepted_provider_warnings': accepted_warnings,
        'build_policy': policy,
        'selected_provider_sha256': selected,
        'runtime_support_sources': sorted(support),
        'exports': sorted(exported),
        'call_ir_sha256': hashlib.sha256((root / 'call.json').read_bytes()).hexdigest(),
        'layout_sha256': hashlib.sha256((root / 'layout.json').read_bytes()).hexdigest(),
        'compiler_diagnostics_sha256': hashlib.sha256((root / 'compiler-diagnostics.txt').read_bytes()).hexdigest(),
        'compiler_warning_lines': sum('warning:' in line for line in result.stderr.splitlines()),
        'compiler': subprocess.check_output(['cc', '--version'], text=True, env=compiler_env).splitlines()[0],
        'compile_command': result.args,
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(sources | support)},
        'generated_source_sha256': hashlib.sha256(generated.read_bytes()).hexdigest(),
        'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest(),
        'embedded_runtime_build_identity': 'NOT_VERIFIED',
    }
    if object_build:
        identity['object_sha256'] = hashlib.sha256(obj.read_bytes()).hexdigest()
        identity['object_command'] = object_build.args
    (root / 'build-identity.json').write_text(json.dumps(identity, indent=2))
    loaded = load_verified_checked_bundle(library, root / 'build-identity.json',
        hashlib.sha256((root / 'build-identity.json').read_bytes()).hexdigest())
    identity['embedded_runtime_build_identity'] = 'VERIFIED'
    (root / 'build-identity.json').write_text(json.dumps(identity, indent=2))
    fn = getattr(loaded, function)
    scalar_types = {"uint64_t": ctypes.c_uint64, "int64_t": ctypes.c_int64, "int16_t": ctypes.c_int16, "ck_attention_reduction_t": ctypes.c_int, "CKDataType": ctypes.c_int, "float": ctypes.c_float, "int32_t": ctypes.c_int32,
                    "size_t": ctypes.c_size_t, "int8_t": ctypes.c_int8, "uint8_t": ctypes.c_uint8, "uint16_t": ctypes.c_uint16,
                    "int": ctypes.c_int}
    from codegen_checked_calls_v8 import PACKED_BLOCK_POINTER
    from diagnostic_records_v8 import CALLBACK_HEADERS, RECORD_HEADERS, callback_type

    def parameter_type(parameter):
        if policy.get("provider_replay"):
            if parameter["c_type"] == "const CKTokenizer*":
                return ctypes.c_void_p
            if parameter["c_type"] in ("const char*", "const char *"):
                return ctypes.c_char_p
            if parameter["c_type"] in CALLBACK_HEADERS:
                return callback_type(parameter["c_type"])
            if parameter["c_type"] in RECORD_HEADERS:
                return ctypes.c_void_p
            if parameter["c_type"] == "const void *const *":
                return ctypes.POINTER(ctypes.c_void_p)
            diagnostic = {"uint64_t *": ctypes.c_uint64, "double *": ctypes.c_double, "bool *": ctypes.c_bool,
                          "const char **": ctypes.c_char_p}
            if parameter["c_type"] in diagnostic:
                return ctypes.POINTER(diagnostic[parameter["c_type"]])
        if policy.get("provider_replay") and PACKED_BLOCK_POINTER.fullmatch(parameter["c_type"]):
            # The compiled entry keeps the exact block pointer. Python only
            # passes an address and never interprets the packed layout.
            return ctypes.c_void_p
        declared = parameter["c_type"].replace("const ", "").strip()
        pointers = declared.count("*")
        base = declared.replace("*", "").strip()
        if base == "void" and pointers == 1:
            return ctypes.c_void_p
        if base not in scalar_types:
            raise ValueError(f"unsupported native entry parameter type: {declared}")
        result = scalar_types[base]
        for _ in range(pointers):
            result = ctypes.POINTER(result)
        return result
    fn.argtypes = [parameter_type(p) for p in source["template"]["native_entry"]["params"]]
    fn.restype = ctypes.c_int
    sys.audit("cke.checked_bundle.loaded", source["template"], call_ir, providers, build_digest)
    return layout, call_ir, library, loaded, fn


def compile_declared_f32_graph(folder,graph,weights, *, source_config=None, **build_policy):
    """Load declared FP32 arrays into an ordinary checked generated bundle.

    Callers may supply the normal source configuration explicitly. The default
    accepts the bounded authoring convention's geometry metadata; it never
    dispatches on a model name. Unsupported weight-port shapes reject.
    """
    from version.v8.scripts.checked_circuit_authoring_v8 import declared_f32_weight_shapes as weight_shapes
    declarations = {name: (shape, "F32") for name, shape in weight_shapes(graph).items()}
    return compile_checked_weight_graph(
        folder, graph, {name: weights[name] for name in declarations}, declarations,
        source_config=source_config, **build_policy
    )


class SharedWeightArena:
    """Serial checked variants with identical weight layouts and overlapping scratch space."""

    def __init__(self, *, directory=None, backing_path=None):
        # Large models use a reclaimable temporary file. Secondary variants
        # map it copy-on-write so that scratch writes cannot corrupt live state.
        if backing_path is not None:
            if directory is not None:
                raise ValueError("choose either temporary or persistent storage")
            self.backing = open(backing_path, "x+b")
            self.private_variants = True
            self.layout = None
            return
        self.private_variants = directory is not None
        self.backing = (tempfile.TemporaryFile(dir=directory) if self.private_variants
                        else os.fdopen(os.memfd_create("cke-weights"), "w+b"))
        self.layout = None

    def bind(self, layout, declarations):
        import mmap
        import numpy as np

        memory = layout["memory"]
        entries = memory["weights"]["entries"]
        if self.layout is not None:
            if self.layout != memory["weights"] or self.declarations != declarations:
                raise ValueError("shared weight layouts differ")
        elif any(dtype not in ("BF16", "F32") for _, dtype in declarations.values()):
            raise ValueError("shared arena requires BF16 or FP32 weights")
        size = memory["arena"]["total_size"]
        if size > os.fstat(self.backing.fileno()).st_size:
            if self.private_variants:
                os.posix_fallocate(self.backing.fileno(), 0, size)
            else:
                self.backing.truncate(size)
        private = self.private_variants and self.layout is not None
        raw = mmap.mmap(self.backing.fileno(), size, access=mmap.ACCESS_COPY if private else mmap.ACCESS_WRITE)
        arena = (ctypes.c_uint8 * size).from_buffer(raw)
        if self.layout is None:
            self.layout = memory["weights"]
            self.declarations = declarations
            self.weights = {}
            for item in entries:
                name = item["name"]
                shape, dtype = declarations[name]
                self.weights[name] = np.ndarray(tuple(shape), np.uint16 if dtype == "BF16" else np.float32,
                                                buffer=arena, offset=item["abs_offset"])
        return arena


def compile_checked_weight_graph(folder, graph, weights, declarations, *, source_config=None,
                                 file_backed=False, shared_arena=None, weight_loader=None, plan_only=False, **build_policy):
    """Compile a checked graph with explicit logical shapes and stored tensor types.

    plan_only builds and verifies the same native artifacts without binding
    payloads. Return the layout for a native host to initialize its own arena.
    """
    import numpy as np

    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFError, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, ggml_row_bytes,
    )

    packed_types = {"Q4_K": GGML_TYPE_Q4_K, "Q5_0": GGML_TYPE_Q5_0, "Q5_K": GGML_TYPE_Q5_K,
                    "Q5_1": GGML_TYPE_Q5_1, "Q6_K": GGML_TYPE_Q6_K,
                    "Q3_K": GGML_TYPE_Q3_K, "IQ2_S": GGML_TYPE_IQ2_S, "IQ2_XS": GGML_TYPE_IQ2_XS,
                    "IQ3_S": GGML_TYPE_IQ3_S, "IQ3_XXS": GGML_TYPE_IQ3_XXS,
                    "IQ4_NL": GGML_TYPE_IQ4_NL, "IQ4_XS": GGML_TYPE_IQ4_XS,
                    "IQ1_S": GGML_TYPE_IQ1_S, "IQ1_M": GGML_TYPE_IQ1_M,
                    "IQ2_XXS": GGML_TYPE_IQ2_XXS, "Q2_K": GGML_TYPE_Q2_K,
                    "NVFP4": GGML_TYPE_NVFP4, "Q8_0": GGML_TYPE_Q8_0}
    if plan_only and (weights is not None or shared_arena is not None or weight_loader is not None or file_backed):
        raise ValueError("a native weight plan cannot bind host payloads")
    if shared_arena is not None:
        if file_backed or (shared_arena.layout is not None and weights is not shared_arena.weights):
            raise ValueError("shared variants must reuse the original weights")
    # Stream large dense banks directly into a fresh arena. Each key must supply
    # its full logical shape or a sequence of consecutive leading-axis slices.
    if weight_loader is not None:
        if weights is not None or (shared_arena is not None and shared_arena.layout is not None) or not callable(weight_loader):
            raise ValueError("streamed weights require a fresh arena and a single loader")
    elif not plan_only and weights.keys() != declarations.keys():
        raise ValueError("weight declarations and payloads disagree")
    entries = []
    offset = 4096
    for name, (shape, dtype) in declarations.items():
        if weight_loader is not None or plan_only:
            widths = {"F32": 4, "BF16": 2}
            if plan_only:
                widths.update(I8=1, I32=4)
            if dtype not in widths or not shape or any(type(x) is not int or x <= 0 for x in shape):
                raise ValueError(f"invalid streamed declaration: {name}")
            offset = (offset + 63) & ~63
            size = int(np.prod(shape, dtype=object)) * widths[dtype]
            entries.append({"name": name, "shape": shape, "dtype": dtype, "size": size, "file_offset": offset})
            offset += size
            continue
        w = weights[name]
        if isinstance(w, memoryview):
            w = np.asarray(w)
        if dtype in {"F32", "BF16", "I8", "I32"}:
            storage_dtype = {"F32": np.float32, "BF16": np.uint16, "I8": np.int8, "I32": np.int32}[dtype]
            valid = list(w.shape) == shape and w.dtype == storage_dtype
        elif dtype in packed_types:
            try:
                row_bytes = ggml_row_bytes(packed_types[dtype], shape[-1])
            except GGUFError as error:
                raise ValueError(f"weight storage disagrees with declaration: {name}") from error
            rows = int(np.prod(shape[:-1], dtype=object))
            valid = w.ndim == 1 and w.dtype == np.uint8 and w.nbytes == rows * row_bytes
        else:
            raise ValueError(f"unknown weight storage: {name} ({dtype})")
        if not valid:
            raise ValueError(f"weight storage disagrees with declaration: {name}")
        offset = (offset + 63) & ~63
        entries.append({"name": name, "shape": shape, "dtype": dtype, "size": w.nbytes, "file_offset": offset})
        offset += w.nbytes
    if source_config is None:
        c=graph['contract']['runtime_invariants'];width=c['width'];tokens=c['tokens'];heads=c['heads']
        source_config={'model':graph['name'],'arch':graph['name'],'num_layers':1,'embed_dim':width,
            'num_heads':heads,'num_kv_heads':c.get('kv_heads',heads),'head_dim':width//heads,
            'intermediate_size':c.get('inner',width*c['mult']),'context_length':tokens,
            'max_seq_len':tokens,'vocab_size':c.get('vocab',1)}
    source={'config':dict(source_config),'entries':entries,'quant_summary':{},'template':graph}
    path=folder/'circuit.json';path.write_text(json.dumps(graph))
    layout,calls,library,loaded,fn=compile_native_graph(folder,source,path,**build_policy)
    if plan_only:
        return layout
    size = layout['memory']['arena']['total_size']
    if shared_arena is not None:
        arena = shared_arena.bind(layout, declarations)
    elif file_backed:
        # A page-aligned, reclaimable arena for large connected graphs.
        import mmap
        with tempfile.TemporaryFile(dir=folder) as backing:
            os.posix_fallocate(backing.fileno(), 0, size)
            raw = mmap.mmap(backing.fileno(), size)
        arena = (ctypes.c_uint8 * size).from_buffer(raw)
    else:
        raw = (ctypes.c_uint8 * (size + 63))()
        arena = (ctypes.c_uint8 * size).from_buffer(raw, (-ctypes.addressof(raw)) & 63)
    if weight_loader is not None:
        for item in layout['memory']['weights']['entries']:
            name = item['name']
            shape, dtype = declarations[name]
            target = np.ndarray(tuple(shape), np.uint16 if dtype == "BF16" else np.float32,
                                buffer=arena, offset=item['abs_offset'])
            cursor = 0
            for block in weight_loader(name):
                if (not isinstance(block, np.ndarray) or block.dtype != target.dtype or
                        block.ndim != target.ndim or block.shape[1:] != target.shape[1:] or
                        not 0 < block.shape[0] <= len(target) - cursor):
                    raise ValueError(f"invalid streamed weight slice: {name}")
                target[cursor:cursor + len(block)] = block
                cursor += len(block)
            if cursor != len(target):
                raise ValueError(f"incomplete streamed weight: {name}")
    elif shared_arena is None or weights is not shared_arena.weights:
        for item in layout['memory']['weights']['entries']:
            w=np.ascontiguousarray(weights[item['name']]);start=item['abs_offset']
            ctypes.memmove(ctypes.addressof(arena)+start,w.ctypes.data,w.nbytes)
    buffers={b['name']:b for b in layout['memory']['activations']['buffers']}
    ephemeral = set(layout["memory"].get("activation_reuse", {}).get("ephemeral", ()))

    def view(name, dtype=np.float32):
        if name in ephemeral:
            raise ValueError(f"{name}: activation is ephemeral in this build")
        return np.ndarray(tuple(graph["activation_buffers"][name]["shape"]), dtype,
                          buffer=arena, offset=buffers[name]["abs_offset"])

    return fn,arena,view,loaded


def export_checked_ir(folder, destination):
    """Preserve a checked stage for the v8 viewer without exporting weights or binaries."""
    from version.v8.tools.open_ir_visualizer_v8 import generate_html_report

    calls = json.loads((folder / "call.json").read_text())
    mode = calls["mode"]
    if mode not in ("prefill", "decode") or not calls.get("operations"):
        raise ValueError("expected a nonempty lowered inference stage")
    destination.mkdir()
    for filename in ("generated.c", "circuit.json", "build-identity.json"):
        shutil.copyfile(folder / filename, destination / filename)
    shutil.copyfile(folder / "layout.json", destination / f"layout_{mode}.json")
    shutil.copyfile(folder / "call.json", destination / f"lowered_{mode}_call.json")
    generate_html_report(destination, output_path=destination / "ir_report.html",
                         run_dir=destination, strict_run_artifacts=True)


def dense_f32_loader(path, declarations, constants, sources):
    """Adapt immutable dense file slices and build-time constants to the checked graph loader.

    Each source declares its file offset, scalar encoding, physical shape and
    optional axis permutation before flattening to the logical matrix shape.
    """
    import numpy as np

    if set(constants) & set(sources) or set(constants) | set(sources) != set(declarations):
        raise ValueError("incompatible dense tensor inventory")

    def load(name):
        shape, dtype = declarations[name]
        if dtype != "F32":
            raise ValueError("expected a dense F32 target")
        if name in constants:
            yield np.asarray(constants[name], dtype=np.float32)
            return
        offset, encoding, physical, axes = sources[name]
        if encoding not in ("<f2", "<f4", "BF16") or offset < 0:
            raise ValueError(f"invalid source format: {name}")
        storage = "<u2" if encoding == "BF16" else encoding
        value = np.memmap(path, mode="r", offset=offset, dtype=storage, shape=physical)
        if encoding == "BF16":
            value = (value.astype("<u4") << 16).view("<f4")
        if axes is not None:
            value = value.transpose(axes).reshape(shape)
        yield np.asarray(value, dtype=np.float32)

    return load


def export_image_arena(folder, decoder, width, arena, view, boundary, *, output="output"):
    """Bind a fresh checked arena to the decoder and the image marker contract."""
    import hashlib
    import json
    from server.vision_bundle import sha

    if view(output).shape[1] != width:
        raise ValueError("incompatible decoder embedding width")
    with (folder / "arena.bin").open("wb") as stream:
        stream.write(arena)
    profile = {
        "arena": hashlib.sha256(arena).hexdigest(),
        "decoder": {file: sha(decoder / file) for file in ("config.json", "libmodel.so", "weights.bump")},
        "identity": sha(folder / "build-identity.json"),
        **boundary,
    }
    (folder / "image.json").write_text(json.dumps(profile, indent=2) + "\n")
