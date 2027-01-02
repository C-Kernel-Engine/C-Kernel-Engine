"""Author independently exportable RNNT stages for the native worker."""
from version.v8.scripts.build_nemotron_asr_waveform_frontend import build_frontend
from version.v8.scripts.run_nemotron_asr_waveform import build_acoustic


def build_frontend_stage(samples, name):
    # Preemphasize before padding to avoid an impulse after the final sample.
    graph, config = build_frontend(samples)
    body = graph["block_types"]["block"]["body"]
    ops = body["ops"]
    if name == "emphasis":
        ports = {"pcm", "preemphasized"}
        body["ops"] = ops[:1]
    elif name == "features":
        ports = set(graph["activation_buffers"]) - {"pcm"}
        body["ops"] = ops[1:]
        stft, = (op for op in body["ops"] if op["id"] == "stft")
        stft["graph_slots"]["inputs"]["samples"] = "external:preemphasized"
    else:
        raise ValueError("unknown RNNT frontend stage")
    graph["name"] = "nemotron_asr_" + name
    graph["native_entry"]["function"] = "ck_" + name
    for field in ("activation_buffers", "activation_bindings"):
        graph[field] = {k: v for k, v in graph[field].items() if k in ports}
    return graph, config


def build_chunk(rows, past):
    graph, config, schema = build_acoustic(8 * rows - (7 if not past else 0), past, first=not past)
    graph["native_entry"]["function"] += f"_{past}"
    return graph, config, schema
