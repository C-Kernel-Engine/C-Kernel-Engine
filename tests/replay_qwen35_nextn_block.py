"""Teacher-forced dense Qwen NextN parity against a full-sequence Transformers decoder layer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextConfig, Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding,
)

from version.v8.scripts.qwen35_nextn_v8 import NextNSession


def reference(text, weights, table, tokens, hidden, lm_head=None):
    """Use publisher-layout weights directly, without the CKE splitting or RMS conversion."""
    config = Qwen3_5TextConfig.from_dict(text)
    config._attn_implementation = "eager"
    layer = Qwen3_5DecoderLayer(config, config.layer_types.index("full_attention")).eval()
    prefix = "mtp.layers.0."
    layer.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})

    def norm(x, name):
        module = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        module.load_state_dict({"weight": weights["mtp."+name+".weight"]})
        return module(x)

    joined = torch.cat((norm(table[tokens].float(), "pre_fc_norm_embedding"),
                        norm(hidden, "pre_fc_norm_hidden")), dim=-1)
    projected = torch.nn.functional.linear(joined, weights["mtp.fc.weight"].float())
    positions = torch.arange(len(tokens))[None]
    rotary = Qwen3_5TextRotaryEmbedding(config)(projected, positions)
    mask = torch.full((1, 1, len(tokens), len(tokens)), -torch.inf).triu(1)
    out = layer(projected[None], position_embeddings=rotary, attention_mask=mask, position_ids=positions)[0]
    final = norm(out, "norm")
    logits = torch.cat([final @ shard.float().T for shard in (table if lm_head is None else lm_head).split(8192)], dim=1)
    return dict(joined=joined, projected=projected, ffn_residual=out, draft_hidden=final, draft_logits=logits)


@torch.inference_mode()
def replay(text, weights, table, tokens, hidden, output, storage, ggml, lm_head=None):
    if not tokens or any(type(t) is not int or not 0 <= t < len(table) for t in tokens) or hidden.shape != (len(tokens), text["hidden_size"]) or hidden.dtype != torch.float32:
        raise ValueError("expected one FP32 target predecessor per token")
    if storage != "F32":
        from tests.replay_zaya_draft_precision import pack_reference

    payloads, decoded = {}, {}
    tables = {"lookup": table} if lm_head is None else {"lookup": table, "head": lm_head}
    for name, tensor in {**weights, **tables}.items():
        if storage != "F32" and tensor.ndim == 2:
            payloads[name], decoded[name] = pack_reference(ggml, tensor, storage)
        else:
            payloads[name], decoded[name] = tensor.view(torch.uint16).numpy(), tensor
    draft_table = decoded.pop("lookup")
    draft_head = decoded.pop("head", None)
    expected = reference(text, decoded, draft_table, tokens, hidden, draft_head)
    packed_table = payloads.pop("lookup")
    packed_head = payloads.pop("head", None)
    session = NextNSession(output, text, payloads, packed_table, len(tokens)+6, 3, storage=storage, lm_head=packed_head)
    rows = []
    for i, token in enumerate(tokens):
        proposal = session.advance(token, hidden[i].numpy())
        report = dict(position=i, token=token, proposal=proposal, reference=int(expected["draft_logits"][i].argmax()))
        for name, values in expected.items():
            actual = session.view(name)[0]
            ref = values[i].numpy()
            delta = np.abs(actual - ref)
            report[name] = dict(max_abs=float(delta.max()), over=int((delta > 0.0005 + 0.0001*np.abs(ref)).sum()))
            if not np.isfinite(actual).all() or not np.isfinite(ref).all():
                raise ValueError(f"nonfinite {name} at {i}")
        print(json.dumps(report), flush=True)
        rows.append(report)
    (output / "rows.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        for name in expected:
            if row[name]["over"]:
                raise ValueError(f"first mismatch at {row['position']} in {name}")
        if row["proposal"] != row["reference"]:
            raise ValueError(f"proposal mismatch at {row['position']}")
    return session, decoded, draft_table, draft_head


def load_target(folder, text, weights):
    """Use the publisher text tensors, excluding vision. Refuse a companion from another base."""
    from safetensors import safe_open

    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model."
    state = {}
    head = None
    found = set()
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("invalid shard")
        with safe_open(folder / shard, framework="pt") as f:
            for name in f.keys():
                if index.get(name) != shard:
                    raise ValueError(f"index disagreement for {name}")
                if name == "lm_head.weight":
                    head = f.get_tensor(name)
                elif name.startswith(prefix):
                    state[name[len(prefix):]] = f.get_tensor(name)
                elif name.startswith("mtp."):
                    original = f.get_tensor(name)
                    if (name not in weights or original.dtype != weights[name].dtype
                            or not torch.equal(original.view(torch.uint8), weights[name].view(torch.uint8))):
                        raise ValueError(f"companion mismatch at {name}")
                    found.add(name)
    if found != set(weights):
        raise ValueError("companion inventory mismatch")
    config = Qwen3_5TextConfig.from_dict(text)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
    model.load_state_dict(state, assign=True)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    return model.eval(), head


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--companion", type=Path, required=True)
    parser.add_argument("--prompt", required=True, help="Raw text, without a chat template")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage", choices=("F32", "Q8_0", "Q4_K", "Q5_K"), default="F32")
    parser.add_argument("--ggml", type=Path, help="Reference packing and independent dequantization only")
    parser.add_argument("--trials", type=int, default=0, help="Time warm one-token proposals at fixed position")
    args = parser.parse_args()
    if args.trials < 0 or (args.storage != "F32" and not args.ggml):
        parser.error("packed storage requires --ggml and trials must be nonnegative")
    torch.set_num_threads(6)
    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config["text_config"]
    if "tie_word_embeddings" in config:
        if text.setdefault("tie_word_embeddings", config["tie_word_embeddings"]) is not config["tie_word_embeddings"]:
            raise ValueError("conflicting embedding sharing flags")
    weights = load_file(args.companion)
    if any(t.dtype != torch.bfloat16 for t in weights.values()):
        raise ValueError("expected BF16 draft tensors")
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt).ids
    if len(ids) < 2:
        parser.error("need at least two tokens")
    target, head = load_target(args.checkpoint, text, weights)
    table = target.embed_tokens.weight
    if text["tie_word_embeddings"] is not (head is None):
        raise ValueError("LM head disagrees with checkpoint tying")
    projection = table if head is None else head
    if table.dtype != torch.bfloat16 or projection.dtype != torch.bfloat16 or projection.shape != table.shape:
        raise ValueError("expected matching BF16 embedding and output dimensions")

    def target_rows(tokens):
        return target(input_ids=torch.tensor([tokens]), use_cache=False).last_hidden_state[0]

    hidden = target_rows(ids)
    session, decoded, draft_table, draft_head = replay(text, weights, table, ids[1:], hidden[:-1].float(),
                                           args.output, args.storage, args.ggml, head)
    anchor = int((hidden[-1] @ projection.T).argmax())
    times_ms = []
    predecessor = hidden[-1].float().numpy()
    if args.trials:
        warm = session.propose(anchor, predecessor, 1)
        session.cancel()
        for _ in range(args.trials):
            start = perf_counter_ns()
            result = session.propose(anchor, predecessor, 1)
            times_ms.append((perf_counter_ns() - start) / 1e6)
            session.cancel()
            if result != warm:
                raise ValueError("proposal changed on identical input")
    drafts = session.propose(anchor, predecessor, 3)
    # Score the actual proposed suffix in one target call. Rows beyond the
    # first rejection must never enter the next committed prefix.
    candidates = [*ids, anchor, *drafts]
    states = target_rows(candidates)[len(ids):]
    scores = states @ projection.T
    committed = session.verify(scores.view(torch.uint16).numpy())
    greedy = scores.argmax(-1).tolist()
    accepted = 0
    while accepted < len(drafts) and drafts[accepted] == greedy[accepted]:
        accepted += 1
    if committed != tuple(greedy[:accepted+1]):
        raise ValueError("prefix verification mismatch")
    session.commit(len(committed), states[:accepted].float().numpy())
    next_id = session.advance(committed[-1], states[accepted].float().numpy())
    tokens = [*ids[1:], anchor, *committed]
    predecessors = torch.cat([hidden, states[:accepted+1]]).float()
    ref = reference(text, decoded, draft_table, tokens, predecessors, draft_head)["draft_logits"][-1]
    actual = session.view("draft_logits")[0]
    np.testing.assert_allclose(actual, ref.numpy(), atol=5e-4, rtol=1e-4, equal_nan=False)
    if next_id != int(ref.argmax()):
        raise ValueError("continuation proposal mismatch")
    with args.companion.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    summary = dict(native_capabilities=session.capabilities, companion_sha256=digest, torch=torch.__version__, transformers=transformers.__version__,
                   vocab=text["vocab_size"], atol=0.0005, rtol=0.0001, prompt_tokens=len(ids), anchor=anchor, drafts=drafts, committed=committed,
                   accepted=accepted, next_id=next_id, continuation_max_abs=float(np.abs(actual-ref.numpy()).max()),
                   storage=args.storage, arena_bytes=len(session._arena), warm_proposal_ms=times_ms,
                   median_ms=float(np.median(times_ms)) if times_ms else None,
                   ck_threads=os.getenv("CK_NUM_THREADS", "auto"), arithmetic="FP32 activations", target="Transformers BF16", status="pass")
    print(json.dumps(summary))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
