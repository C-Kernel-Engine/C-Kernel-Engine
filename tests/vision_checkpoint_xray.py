"""Record checked activation views and independent dense references for v8 X-Ray."""

import json

import numpy as np

from version.v8.scripts.build_xray_checkpoint_manifest_v8 import capture_runtime_library_identity
from version.v8.scripts.xray_numerical_parity_v8 import compare_manifests, sha256_file


def certify(
    folder,
    loaded,
    view,
    expected,
    tolerance,
    *,
    rmse=None,
    relative=1e-4,
    mixed=None,
    source="seeded dense image fixture",
):
    calls = json.loads((folder / "call.json").read_text())
    model = calls["config"]["model"]
    operations = {op["template_op_id"]: op for op in calls["operations"]}
    library = folder / "generated.so"
    profile = {
        "schema": "cke.parity_profile",
        "schema_version": 1,
        "name": "dense_vision",
        "backend": "numpy",
        "contract_schema_version": 1,
        "required_match_fields": [
            "checkpoint_id",
            "producer",
            "logical_shape",
            "logical_layout",
            "axis_names",
        ],
        "observed_storage": {"default": "fp32", "checkpoints": {}},
        "dtype_thresholds": {
            "fp32": {
                "cosine_min": 0.99999,
                "rmse_max": tolerance if rmse is None else rmse,
                "relative_rmse_max": relative,
                "max_abs_max": tolerance,
                "finite_required": True,
            }
        },
        "checkpoint_order": list(expected),
        "interval_expansions": {},
        "backend_mappings": {},
    }

    if mixed is not None:
        profile["dtype_thresholds"]["fp32"].update(elementwise_atol=mixed[0], elementwise_rtol=mixed[1])

    def save(name, data):
        (folder / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")

    def manifest(backend):
        native = backend == "ck"
        run = {"model": model, "phase": "prefill", "source": source}
        if native:
            run["artifact_library"] = {"path": str(library), "sha256": sha256_file(library)}
            run["runtime_library"] = capture_runtime_library_identity(loaded, calls["entry"]["function"])
        entries = []
        for name, reference in expected.items():
            op = operations[name]
            value = np.asarray(view(name) if native else reference, dtype=np.float32)
            path = folder / f"{backend}.{name}.f32"
            value.tofile(path)
            entry = {
                "checkpoint_id": name,
                "producer": name,
                "phase": "prefill",
                "layer": op["layer"],
                "tensor_path": str(path),
                "sha256": sha256_file(path),
                "storage_dtype": "fp32",
                "exported_dtype": "fp32",
                "logical_shape": list(value.shape),
                "physical_shape": list(value.shape),
                "logical_layout": "token_major",
                "axis_names": ["token", "channel"],
                "physical_axis_names": ["token", "channel"],
                "resolved_contract_id": f"{model}.{name}.fp32",
                "kernel_id": op["call_abi"]["kernel_id"] if native else "numpy",
                "function": op["function"] if native else "numpy_reference",
            }
            if native:
                entry.update(call_idx=op["idx"], call_section=op["section"], call_op=op["op"])
            entries.append(entry)
        result = {
            "schema": "cke.checkpoint_manifest",
            "schema_version": 1,
            "backend": backend,
            "run": run,
            "checkpoints": entries,
        }
        save(backend + ".manifest", result)
        return result

    save("profile", profile)
    report = compare_manifests(manifest("ck"), manifest("numpy"), profile)
    save("xray", report)
    if report["status"] != "pass":
        raise AssertionError(report["first_divergence"])


def checkpoint_fixture(folder, graph, name, rng, dims):
    """Write physical F16/F32 slices independently of the declared transform rules."""
    from types import SimpleNamespace

    from version.v8.scripts.compile_checked_bundle_v8 import dense_f32_loader
    from version.v8.scripts.vision_checkpoint_v8 import bind_sources, contract

    cfg = {"image_mean": [0.4, 0.5, 0.6], "image_std": [0.25, 0.2, 0.3]}
    weights = {
        "rgb.weight": np.diag(1.0 / np.array(cfg["image_std"]) / 255).astype("f"),
        "rgb.bias": (-np.array(cfg["image_mean"]) / cfg["image_std"]).astype("f"),
    }
    if name == "pixtral":
        for start, axis, indices in zip((0, 2), "yx", np.indices((4, 6))):
            weights[axis + ".positions"] = indices.ravel()
            weights[axis + ".frequencies"] = np.array([10000 ** (-j / 8) for j in (start, start + 4)], "f")
    else:
        weights["quick_gelu.scale"] = np.full(64, 1.702, dtype="f")
    tensors = {}
    path = folder / "slices.bin"
    with path.open("wb") as out:
        for key, (shape, _) in graph.weights.items():
            if key in weights:
                continue
            if len(shape) == 4:
                shape = (shape[0] * 32, shape[2])
                values = rng.normal(0, 0.09, shape).astype("<f2")
            else:
                values = rng.normal(0, 0.15 if name == "clip_hd" else 0.3, shape).astype("<f4")
            weights[key] = values
            if key in ("v.patch_embd.weight", "mm.patch_merger.weight"):
                values = values.reshape(shape[0], 2, 2, -1).transpose(0, 3, 1, 2)
                if key == "mm.patch_merger.weight":
                    values = values.reshape(shape)
            elif key == "v.position_embd.weight":
                values = values.reshape(17, 32)
            elif key in ("v.sub_gn", "v.glb_gn"):
                values = values.reshape((1, 1, 1, 128) if key == "v.sub_gn" else (1, 1, 128))
            tensors[key] = SimpleNamespace(
                offset=out.tell(), dims=values.shape[::-1], ggml_type=int(values.itemsize == 2)
            )
            out.write(values.tobytes())
    constants, sources = bind_sources(
        contract(name), graph, cfg, {"clip.rope.freq_base": 10000}, tensors, 0, dims
    )
    return weights, dense_f32_loader(path, graph.weights, constants, sources)


def check_fault(folder, checkpoint, function):
    """Corrupt a copy, re-sign the capture and require numerical localization, then replay clean."""

    def read(name):
        return json.loads((folder / f"{name}.json").read_text())

    subject = read("ck.manifest")
    oracle = read("numpy.manifest")
    profile = read("profile")
    entry = next(row for row in subject["checkpoints"] if row["checkpoint_id"] == checkpoint)
    path = folder / f"fault.{checkpoint}.f32"
    values = np.fromfile(entry["tensor_path"], dtype=np.float32)
    values[0] += 0.01
    values.tofile(path)
    entry.update(tensor_path=str(path), sha256=sha256_file(path))
    report = compare_manifests(subject, oracle, profile)
    (folder / "fault.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["status"] == "fail"
    first = report["first_divergence"]
    assert first["classification"] == "KERNEL_IMPLEMENTATION_DIVERGENCE"
    assert first["checkpoint_id"] == checkpoint
    call = report["first_failing_call"]
    assert call["function"] == function
    assert call["kernel_id"] == entry["kernel_id"]
    assert call["call_idx"] == entry["call_idx"]
    assert compare_manifests(read("ck.manifest"), oracle, profile)["status"] == "pass"
