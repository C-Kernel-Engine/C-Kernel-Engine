"""Measure selected native U8 x I8 projections in the generated DeiT-Tiny graph."""
import argparse
import json
import os
from statistics import median
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "version/v8/scripts")]
from benchmarks import scheduler_probe
from benchmarks import xray_precision_sensitivity_v8 as xr
from benchmarks.plan_precision_sensitivity import plan, record
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.ocria_generated_latin_v8 import pack_pointwise
from version.v8.scripts.performance_ledger_v8 import database, digest, target


def pack(matrix, bias, xs, xz, ys):
    ws = np.max(np.abs(matrix), axis=1) / np.float32(127)
    bs = xs * ws
    if not np.all(np.isfinite(bs) & (bs > 0)):
        raise ValueError("invalid per-channel scale")
    qw = np.rint(matrix / ws[:, None]).clip(-127, 127).astype(np.int8)
    qb = np.rint(bias / bs)
    if not np.all(np.isfinite(qb) & (np.abs(qb) < 2**31)):
        raise ValueError("invalid integer bias")
    packed = pack_pointwise(qw, ws, qb.astype(np.int32), bs, xs, xz, ys)
    if packed is None:
        raise ValueError("unsupported or unsafe integer projection")
    return packed


def mixed(weights, scales, sites, *, flat=True):
    graph = xr.model.graph()
    values = weights.copy()
    types = {}
    projections = []
    ops = list(graph.ops)
    graph.ops.clear()

    def emit(name, kernel, source, shape, constants, refs=None, **dims):
        graph.buffers[name] = {"shape": shape}
        if kernel.endswith("_u8"):
            types[name] = "u8"
        op = dict(id=name, op=kernel+"_checked", kernel=kernel, returns_status=True,
                  graph_slots=dict(inputs=dict(input=source), outputs=dict(output=name)),
                  params=dict(call_constants=constants, **dims))
        if refs:
            op["weight_refs"] = refs
        graph.ops.append(op)

    for op in ops:
        site = op["graph_slots"]["inputs"].get("input")
        if op["kernel"] != "linear_rows_panel32_checked_f32" or site not in sites:
            graph.ops.append(op)
            continue
        name = op["id"]
        projections.append(name)
        p, k, n = (op["params"][key] for key in "MKN")
        xs, xz = scales[site]
        ys, yz = scales[name]
        source = site + "_bytes"
        if source not in types:
            emit(source, "affine_quantize_f32_u8", site, [p, k], dict(n=p*k, zero=xz),
                 N=p*k, scale=xs)
        w, b = (op["weight_refs"][key] for key in ("weight", "bias"))
        matrix = values.pop(w).transpose(0, 1, 3, 2).reshape(n, k)
        panel, bias, ratio = pack(matrix, values.pop(b).reshape(n), np.float32(xs), xz, np.float32(ys))
        r = w + ".ratio"
        for key, data, dtype in [(w, panel, "I8"), (b, bias, "I32"), (r, ratio, "F32")]:
            values[key] = data
            graph.weights[key] = (list(data.shape), dtype)
        blocks = panel.shape[0]
        emit(name+"_bytes", "affine_pointwise_u8_i8_u8", source, [p, n],
             dict(input_bytes=p*k, weight_bytes=panel.nbytes, bias_elements=bias.size,
                  scale_elements=ratio.size, output_bytes=p*n, channels=k, outputs=n,
                  positions=p, blocks=blocks, output_zero=yz),
             dict(weights=w, bias=b, scales=r), K=k, O=n, P=p, B=blocks)
        if flat:
            emit(name, "affine_dequantize_pc_u8_f32", name+"_bytes", [p, n],
                 dict(n=p*n, positions=1, channels=p*n, zero=yz), P=1, C=p*n, scale=ys)
            continue
        emit(name+"_cp", "affine_dequantize_pc_u8_f32", name+"_bytes", [n, p],
             dict(n=p*n, positions=p, channels=n, zero=yz), P=p, C=n, scale=ys)
        emit(name, "transpose_strided_f32_checked", name+"_cp", [p, n],
             dict(transpose_input_elements=n*p, transpose_input_stride=p,
                  transpose_output_elements=n*p, transpose_output_stride=n,
                  transpose_rows=n, transpose_columns=p), R=n, C=p)
        graph.ops[-1]["op"] = "transpose_strided_checked"
    if any(site+"_bytes" not in types for site in sites):
        raise ValueError("expected a panel32 consumer at each intervention")
    config = dict(model=graph.circuit["name"], arch=graph.circuit["name"], num_layers=1,
                  embed_dim=192, num_heads=3, num_kv_heads=3, head_dim=64, intermediate_size=768,
                  context_length=197, max_seq_len=197, vocab_size=1, activation_buffer_dtypes=types)
    return graph.finish(), values, config, projections


def transition_groups(graph, sites):
    """Count shared conversions from the actual generated operation graph."""
    groups = []
    for site in sites:
        source = site + "_bytes"
        dots = [op for op in graph.ops if op["kernel"] == "affine_pointwise_u8_i8_u8"
                and op["graph_slots"]["inputs"]["input"] == source]
        outputs = [op["id"].removesuffix("_bytes") for op in dots]
        count = sum(op["id"] in outputs and op["kernel"] == "transpose_strided_f32_checked"
                    for op in graph.ops)
        size = lambda key: int(np.prod(graph.buffers[key]["shape"]))
        groups.append(dict(site=site, projections=outputs, input_quantizations=1,
                           output_dequantizations=len(outputs), transposes=count,
                           conversion_bytes=5*(size(site)+sum(map(size, outputs))) +
                           8*sum(size(k) for k in outputs if k+"_cp" in graph.buffers)))
    return groups


def repeat_windows(runs, images, outputs, times):
    forecast = {key: median(values) for key, values in times.items()}
    windows = []
    if len(images) < 36:
        raise ValueError("qualification requires at least 36 evaluation images")
    keys = list(runs)
    for repeat in range(3):
        window = {k: [] for k in keys}
        for i in range(12):
            index = repeat*12+i
            keys = keys[1:] + keys[:1]
            for key in keys:
                fn, arena, view, *_ = runs[key]
                view("input")[:] = images[index].reshape(-1, 3)
                before = scheduler_probe.workers()
                start = perf_counter_ns()
                status = fn(arena, len(arena))
                elapsed = perf_counter_ns()-start
                counters = scheduler_probe.delta(before, scheduler_probe.workers())
                actual = view("output")[0].tobytes()
                if status or actual != outputs[key][index].tobytes():
                    raise RuntimeError("repeat changed logits")
                window[key].append(dict(index=index, ns=elapsed, scheduler=counters,
                                        logits_sha256=digest(actual)))
        windows.append(window)
    return dict(policy="linux-schedstat-v1", forecast_ns=forecast, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "dataset", "weights", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--target", default="portable")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--qualify", action="store_true", help="Run three additional 12-pair scheduler gates")
    args = parser.parse_args()
    if args.qualify and (len(os.sched_getaffinity(0)) != 1 or os.environ.get("CK_NUM_THREADS") != "1"):
        parser.error("qualification requires one pinned CPU and CK_NUM_THREADS=1")
    report = json.loads(args.report.read_text())
    proposal = plan(report)
    with np.load(args.dataset, allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    start = report["split"][1]
    if (report["checkpoint_sha256"] != xr.model.SHA256 or images.dtype != np.uint8
            or images.shape != (len(labels), 224, 224, 3) or start >= len(labels)
            or len(labels)-start != report["held_out"]["fp32"]["n"]
            or len({digest(image.tobytes()) for image in images}) != len(labels)
            or digest(images.tobytes()) != report["images_sha256"]
            or digest(labels.tobytes()) != report["labels_sha256"]):
        raise ValueError("corpus or checkpoint mismatch")
    weights = xr.load_weights(args.weights, xr.model.graph().weights)
    control = proposal["control"]
    if not proposal["queue"] or proposal["queue"][0] == control:
        raise ValueError("need distinct positive candidate and local control")
    best = proposal["queue"][0]
    variants = dict(fp32=[], transpose=[best, control], both=[best, control], restore_best=[control], restore_local=[best])
    host = target()
    host["environment_sha256"] = digest(json.dumps(host.pop("overrides"), sort_keys=True).encode())
    host["workers"] = os.getenv("CK_NUM_THREADS")
    builds = {}
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, sites in variants.items():
            graph, values, config, names = mixed(weights, report["scales"], sites, flat=key != "transpose")
            folder = Path(tmp) / key
            folder.mkdir()
            fn, arena, view, lib = compile_checked_weight_graph(
                folder, graph.circuit, values, graph.weights, source_config=config,
                c_standard="gnu11", target_isa=args.target)
            identity = json.loads((folder/"build-identity.json").read_text())
            builds[key] = dict(circuit_sha256=digest((folder/"circuit.json").read_bytes()),
                               providers=identity["selected_provider_sha256"],
                               build_sha256=identity["build_identity_sha256"],
                               transitions=transition_groups(graph, sites))
            runs[key] = (fn, arena, view, lib, names, digest(Path(lib._name).read_bytes()))
        outputs = {k: [] for k in runs}
        times = {k: [] for k in runs}
        keys = list(runs)
        for i in range(start-1, len(labels)):
            keys = keys[1:] + keys[:1]
            for key in keys:
                fn, arena, view, *_ = runs[key]
                view("input")[:] = images[i].reshape(-1, 3)
                t = perf_counter_ns()
                status = fn(arena, len(arena))
                elapsed = perf_counter_ns() - t
                if status:
                    raise RuntimeError(f"{key} failed on image {i}")
                if i >= start:
                    times[key].append(elapsed)
                    outputs[key].append(view("output")[0].copy())
        if args.qualify:
            # Freeze the forecast before running the disjoint timing windows.
            qualification = repeat_windows(runs, images[start:], outputs, times)
    logits = {k: np.stack(v) for k, v in outputs.items()}
    if logits["both"].tobytes() != logits["transpose"].tobytes():
        raise RuntimeError("flat conversion changed evaluation logits")
    results = {}
    for key, values in logits.items():
        results[key] = dict(xr.paired(logits["fp32"], logits["both"], values, labels[start:]),
                            arena_bytes=len(runs[key][1]), logits_sha256=digest(values.tobytes()),
                            projections=runs[key][4], library_sha256=runs[key][5],
                            median_ms=float(np.median(times[key]))/1e6, ns=times[key])
    trial = dict(schema="cke.precision.native.v1", report_sha256=proposal["report_sha256"], target=args.target, host=host,
                 best=best, control=control, results=results)
    trial["builds"] = builds
    if args.qualify:
        trial["qualification"] = qualification
    args.out.write_text(json.dumps(trial, indent=2, allow_nan=False)+"\n")
    if args.record:
        record(database(), report, trial)


if __name__ == "__main__":
    main()
