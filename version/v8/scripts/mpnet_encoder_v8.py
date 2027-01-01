"""Fixed, unpadded MPNet embedding circuit with learned relative attention."""
import json

from jsonschema import Draft202012Validator

from version.v8.scripts.bert_encoder_v8 import _postnorm, publisher_pooling
from version.v8.scripts.attention_positions_v8 import relative_buckets


def encoder(config, tokens):
    spec = {"model_type": "mpnet", "hidden_act": "gelu", "relative_attention_num_buckets": 32}
    if not Draft202012Validator({"type": "object", "required": list(spec),
                                 "properties": {k: {"const": v} for k, v in spec.items()}}).is_valid(config):
        raise ValueError("unsupported relative encoder")
    pad = config["pad_token_id"]
    if type(pad) is not int or pad < 0 or type(tokens) is not int or tokens + pad >= config["max_position_embeddings"]:
        raise ValueError("invalid unpadded position extent")
    return _postnorm(dict(config, type_vocab_size=1, max_position_embeddings=tokens),
                     tokens, "F32", 1, None, relative=True)


def compile_checkpoint(folder, checkpoint, tokens):
    from version.v8.scripts.convert_safetensors_to_bump_v8 import dense_checkpoint_reader, zero_table
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    config = json.loads((checkpoint / "config.json").read_text())
    width, heads = config["hidden_size"], config["num_attention_heads"]
    if publisher_pooling(json.loads((checkpoint / "1_Pooling/config.json").read_text()), width) != "mean":
        raise ValueError("expected mean pooling")
    graph, source = encoder(config, tokens)
    _, read = dense_checkpoint_reader(checkpoint)

    def load(key):
        if key == "position_bias":
            table = read("encoder.relative_attention_bias.weight", "F32")
            if table.shape != (32, heads):
                raise ValueError("invalid relative attention table")
            yield table[relative_buckets(tokens)]
        elif key == "embeddings.token_type_embeddings.weight":
            yield zero_table(1, width)
        elif key == "embeddings.position_embeddings.weight":
            start = config["pad_token_id"] + 1
            yield read(key, "F32")[start:start+tokens]
        else:
            name = key.replace("attention.output.LayerNorm", "attention.LayerNorm").replace(
                "attention.output.dense", "attention.attn.o")
            for role in ("query", "key", "value"):
                name = name.replace("attention.self." + role, "attention.attn." + role[0])
            value = read(name, "F32")
            # The additive-bias provider takes an unscaled dot product.
            if ".attention.attn.q." in name:
                value = value * ((width // heads) ** -0.5)
            yield value

    return compile_checked_weight_graph(folder, graph.circuit, None, graph.weights,
                                        source_config=source, weight_loader=load)
