"""Perturb one generated decoder residual checkpoint at a time on the final prompt token."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.xray_precision_sensitivity_v8 import calibrate, mse
from version.v8.scripts.performance_ledger_v8 import canonical, digest

# Two calibration, three ranking and five separate evaluation prompts.
PROMPTS = ("The sun rises in the", "Three plus five equals", "Ice melts into",
           "The capital of Italy is", "A bird builds a", "A week has seven",
           "The opposite of hot is", "The Moon orbits the", "Two times six equals",
           "In winter the days are")


def qdq(x, scale, zero):
    if not np.isfinite(x).all() or not np.isfinite(scale) or scale <= 0 or not 0 <= zero <= 255:
        raise ValueError("invalid activation or range")
    s = np.float32(scale)
    return np.clip(np.rint(x/s), -zero, 255-zero)*s


def sweep(replay, prompts, sites):
    if len(prompts) < 6 or len(set(map(tuple, prompts))) != len(prompts) or not sites:
        raise ValueError("need unique prompts and nonempty sites")
    references = [replay(ids) for ids in prompts]
    scales = calibrate([x for _, x in references[:2]])
    if set(scales) != set(sites):
        raise ValueError("checkpoint coverage mismatch")
    ranking = {}
    for site in sites:
        local, drift, matches = [], [], []
        for i in range(2, len(prompts)):
            logits, states = references[i]
            x = states[site]
            y = qdq(x, *scales[site])
            if i == 2:
                identity = replay(prompts[i], site, x)[0]
                if not np.array_equal(identity, logits):
                    raise ValueError("identity replay changed logits")
            perturbed = replay(prompts[i], site, y)[0]
            local.append(mse(x, y))
            drift.append(mse(logits, perturbed))
            matches.append(int(logits.argmax() == perturbed.argmax()))
        ranking[site] = dict(activation_mse=float(np.mean(local[:3])),
                             probe_logit_mse=float(np.mean(drift[:3])),
                             held_out_logit_mse=float(np.mean(drift[3:])),
                             top1_matches=sum(matches[3:]))
    return dict(schema="cke.xray.text_qdq.v1", scales=scales, ranking=ranking,
                split=[2, 5], n=len(prompts), tokens=prompts,
                tokens_sha256=digest(canonical(prompts)))


def measure(lib, config, tmp):
    lib.ck_model_get_token_buffer.restype = ct.POINTER(ct.c_int32)
    lib.ck_model_get_logits.restype = ct.POINTER(ct.c_float)
    lib.ck_model_decode.argtypes = [ct.c_int32, ct.c_void_p]
    lib.ck_model_encode_text.argtypes = [ct.c_char_p, ct.c_int]
    vocab = lib.ck_model_get_vocab_size()
    layers = config.get("num_hidden_layers") or config["num_layers"]
    width = config.get("hidden_size") or config["embed_dim"]
    sites = [f"layer_{i:03d}_layer_input" for i in (0, layers//2, layers-1)]
    tokens = []
    for text in PROMPTS:
        raw = text.encode()
        count = lib.ck_model_encode_text(raw, len(raw))
        if not 0 < count <= 128:
            raise ValueError("tokenization failed or prompt too long")
        tokens.append(lib.ck_model_get_token_buffer()[:count])

    def replay(ids, site=None, values=None):
        lib.ck_model_kv_cache_reset()
        for token in ids[:-1]:
            if lib.ck_model_decode(token, None):
                raise RuntimeError("prefix decode failed")
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            settings = dict(CK_DEBUG_EXPORT_HIDDEN=folder, CK_DEBUG_EXPORT_HIDDEN_NAME="layer_input")
            if site:
                path = Path(folder) / "import.bin"
                values.tofile(path)
                settings.update(CK_DEBUG_IMPORT_LAYER=site.split("_")[1],
                                CK_DEBUG_IMPORT_CHECKPOINT="layer_input", CK_DEBUG_IMPORT_HIDDEN=str(path))
            os.environ.update(settings)
            try:
                if lib.ck_model_decode(ids[-1], None):
                    raise RuntimeError("last token decode failed")
                logits = np.ctypeslib.as_array(lib.ck_model_get_logits(), shape=(vocab,)).copy()
                states = {}
                for key in ([site] if site else sites):
                    path, = Path(folder).glob("tok_*_"+key+".f32")
                    states[key] = np.fromfile(path, dtype=np.float32)
                    if states[key].size != width:
                        raise ValueError("checkpoint size mismatch")
                if site and not np.array_equal(states[site], values):
                    raise ValueError("checkpoint was not installed")
                return logits, states
            finally:
                for name in settings:
                    os.environ.pop(name, None)

    return sweep(replay, tokens, sites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sequence-steps", type=int, help="Evaluate repeated layer-zero interventions and greedy steps")
    args = parser.parse_args()
    if any(k.startswith(("CK_DEBUG_IMPORT_", "CK_DEBUG_EXPORT_HIDDEN")) for k in os.environ):
        raise ValueError("unset existing checkpoint controls")
    config = json.loads((args.model/"config.json").read_text())
    weights = args.model/"weights.bump"
    library = args.model/"libmodel.so"
    lib = ct.CDLL(str(library.resolve()))
    lib.ck_model_init.argtypes = [ct.c_char_p]
    if lib.ck_model_init(os.fsencode(weights.resolve())):
        raise RuntimeError("initialization failed")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if args.sequence_steps is None:
                report = measure(lib, config, tmp)
            else:
                from benchmarks.precision_decoder_eval import evaluate
                report = evaluate(lib, config, tmp, calibrate, qdq, args.sequence_steps)
    finally:
        lib.ck_model_free()
    with weights.open("rb") as f:
        checkpoint = hashlib.file_digest(f, "sha256").hexdigest()
    report.update(checkpoint_sha256=checkpoint, model=config["model_type"],
                  library_sha256=digest(library.read_bytes()))
    args.out.write_bytes(canonical(report)+b"\n")


if __name__ == "__main__":
    main()
