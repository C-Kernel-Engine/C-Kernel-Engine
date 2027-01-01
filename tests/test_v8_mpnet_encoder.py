import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.mpnet_encoder_v8 import compile_checkpoint, relative_buckets


def test_relative_positions():
    table = np.asarray(relative_buckets(140))
    assert table[0, [0, 1, 7, 8, 16, 128, 139]].tolist() == [0, 17, 23, 24, 26, 31, 31]
    assert table[139, [139, 138, 131, 123, 0]].tolist() == [0, 1, 8, 10, 15]
    assert relative_buckets(3, causal=True) == [[0, 0, 0], [1, 0, 0], [2, 1, 0]]
    with pytest.raises(ValueError):
        relative_buckets(4, 3)


def test_mpnet_checkpoint(tmp_path):
    if not os.getenv("CK_MPNET_CHECKPOINT"):
        pytest.skip("set CK_MPNET_CHECKPOINT to an all-mpnet-base-v2 directory")
    import torch
    from transformers import MPNetModel
    from tokenizers import Tokenizer
    root = Path(os.environ["CK_MPNET_CHECKPOINT"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_padding()
    ids = tok.encode("Wind and solar power generate electricity without burning fossil fuels.").ids
    model, report = MPNetModel.from_pretrained(root, local_files_only=True, add_pooling_layer=False,
                                               use_safetensors=True, output_loading_info=True)
    assert not report["missing_keys"] and not report["mismatched_keys"]
    with torch.no_grad():
        ref = model.float().eval()(torch.tensor([ids])).last_hidden_state.mean(1)
        expected = torch.nn.functional.normalize(ref).numpy()
    run, arena, view, library = compile_checkpoint(tmp_path, root, len(ids))
    view("word_ids", np.int32)[:] = ids
    view("type_ids", np.int32)[:] = 0
    assert library and run(arena, len(arena)) == 0
    actual = view("vectors")
    print(len(ids), len(arena), float(np.max(np.abs(actual - expected))))
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=0)
