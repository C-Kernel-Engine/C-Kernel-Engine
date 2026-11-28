"""Capture released Nemotron RNNT prediction vectors and LSTM states."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


MODEL_SHA256 = "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473"
FIXTURE_TOKENS = (1024, 297, 32, 944, 142, 42, 112, 998, 988)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def capture(checkpoint, output):
    import torch
    from transformers import NemotronAsrStreamingForRNNT
    from transformers.models.nemotron_asr_streaming.generation_nemotron_asr_streaming import (
        NemotronAsrStreamingRNNTDecoderCache,
    )

    if digest(checkpoint / "model.safetensors") != MODEL_SHA256:
        raise ValueError("unexpected Nemotron ASR checkpoint hash")
    torch.set_num_threads(4)
    model = NemotronAsrStreamingForRNNT.from_pretrained(checkpoint, local_files_only=True).eval()
    config = model.config
    if (config.blank_token_id, config.decoder_hidden_size, config.num_decoder_layers) != (1024, 640, 2):
        raise ValueError("unexpected RNNT predictor geometry")
    cache = NemotronAsrStreamingRNNTDecoderCache(config)
    data = {"tokens": np.asarray(FIXTURE_TOKENS, dtype=np.int32)}
    pred, hidden, cell = [], [], []
    with torch.inference_mode():
        for index, token in enumerate(FIXTURE_TOKENS):
            scores = model.decoder(torch.tensor([[token]]), cache=cache)
            pred.append(scores.reshape(-1).numpy().copy())
            hidden.append(cache.hidden_state.squeeze(1).numpy().copy())
            cell.append(cache.cell_state.squeeze(1).numpy().copy())
            if index == 0:
                repeated_blank = model.decoder(torch.tensor([[config.blank_token_id]]), cache=cache)
                assert torch.equal(scores, repeated_blank)
                np.testing.assert_array_equal(cache.cell_state.squeeze(1).numpy(), cell[-1])
                np.testing.assert_array_equal(cache.hidden_state.squeeze(1).numpy(), hidden[-1])
    data.update(projected=np.stack(pred), hidden=np.stack(hidden), cell=np.stack(cell))
    data.update((name, value.numpy()) for name, value in model.decoder.state_dict().items())
    with output.open("xb") as stream:
        np.savez(stream, **data)
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(capture(args.checkpoint, args.output))
