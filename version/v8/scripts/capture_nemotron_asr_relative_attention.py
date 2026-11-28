"""Capture the first released FP32 attention context and its streaming operands."""

import argparse
from pathlib import Path
import wave

import numpy as np

from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest


def capture(checkpoint, audio, output, *, block=False, stack=False):
    if block and stack:
        raise ValueError("choose one capture boundary")
    import torch
    from transformers import AutoProcessor, NemotronAsrStreamingForRNNT

    if digest(checkpoint / "model.safetensors") != MODEL_SHA256:
        raise ValueError("expected the pinned Nemotron streaming checkpoint")
    with wave.open(str(audio), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError("reference audio must be mono 16 kHz PCM16")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = NemotronAsrStreamingForRNNT.from_pretrained(checkpoint, local_files_only=True).eval()
    layer = model.encoder.layers[0]
    attention = layer.self_attn
    packet = {} if stack else {name: getattr(attention, name).detach().numpy() for name in ("bias_u", "bias_v")}

    if block:
        for name, tensor in layer.state_dict().items():
            if name not in ("self_attn.bias_u", "self_attn.bias_v"):
                packet["weight." + name] = tensor.detach().numpy()

    def keep(suffix):
        def record(_module, _inputs, result):
            packet[key + suffix] = result[0].detach().numpy().copy()
        return record

    def keep_mask(_module, _inputs, kwargs):
        packet[key + "mask"] = kwargs["attention_mask"][0, 0].numpy().copy()

    def keep_context(_module, inputs):
        packet[key + "context"] = inputs[0][0].detach().numpy().copy()

    def keep_stack_input(_module, inputs, kwargs):
        packet[key + "input"] = inputs[0][0].numpy().copy()
        packet[key + "relative_input"] = kwargs["position_embeddings"][0].numpy().copy()
        packet[key + "mask"] = kwargs["attention_mask"][0, 0].numpy().copy()

    if stack:
        handles = [layer.register_forward_pre_hook(keep_stack_input, with_kwargs=True)]
    else:
        handles = [getattr(attention, module).register_forward_hook(keep(suffix))
                   for module, suffix in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"),
                                          ("relative_k_proj", "relative"))]
        handles.append(attention.register_forward_pre_hook(keep_mask, with_kwargs=True))
        handles.append(attention.o_proj.register_forward_pre_hook(keep_context))
    if block:
        def keep_layer_input(_module, inputs, kwargs):
            packet[key + "block_input"] = inputs[0][0].numpy().copy()
            packet[key + "relative_input"] = kwargs["position_embeddings"][0].numpy().copy()

        handles.extend((layer.register_forward_pre_hook(keep_layer_input, with_kwargs=True),
                        layer.register_forward_hook(keep("block_output"))))

    try:
        with torch.inference_mode():
            for lookahead in (1, 6):
                processor.set_num_lookahead_tokens(lookahead)
                features = processor(pcm, sampling_rate=16000, return_tensors="pt")["input_features"]
                first = processor.num_mel_frames_first_audio_chunk
                rest = processor.num_mel_frames_per_audio_chunk
                if features.shape[1] < first + rest:
                    raise ValueError("reference requires a complete first and continuation chunk")
                cache = padding = None
                for chunk, rows in enumerate((features[:, :first], features[:, first:first + rest])):
                    key = f"lk{lookahead}_{chunk}_"
                    result = model.encoder(rows, past_key_values=cache, padding_cache=padding,
                                           use_cache=True, num_lookahead_tokens=lookahead)
                    cache, padding = result.past_key_values, result.padding_cache
                    if stack:
                        packet[key + "output"] = result.last_hidden_state[0].numpy().copy()
    finally:
        for handle in handles:
            handle.remove()
    with output.open("xb") as stream:
        np.savez(stream, **packet)
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "audio", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--block", action="store_true")
    modes.add_argument("--stack", action="store_true")
    args = parser.parse_args()
    print(capture(args.checkpoint, args.audio, args.output, block=args.block, stack=args.stack))
