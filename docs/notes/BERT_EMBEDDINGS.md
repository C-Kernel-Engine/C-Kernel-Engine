# Thirteen embedding checkpoints from one BERT circuit

The Python builder declares a graph. The existing CKE DSL resolves its providers, validates the numerical contracts, plans the arena and emits C. A checkpoint profile supplies revision and file hashes, including the tokenizer, configuration, weights and publisher pooling metadata where available. Twelve profiles use the publisher readout. Plain BERT uses mean pooling for this diagnostic.

## Inspect the circuit without weights

```sh
python version/v8/scripts/export_diagnostic_circuit_v8.py --name bert_encoder
python -m pytest -q tests/test_v8_bert_encoder.py tests/test_v8_embedding_batch.py
```

The pinned export uses MiniLM-L6 geometry, a four-sequence batch, capacity ten, BF16 matrix storage and mean pooling. The generated request follows this path.

```text
right-padding mask ─► prefix_mask_ranges_i32 ─► key ranges and pooling spans
word, type and position embeddings ─► LayerNorm
    ┌── repeat for the configured encoder depth
    │   Q/K/V projections ─► range attention ─► output projection
    │   residual ─► LayerNorm ─► expansion ─► GELU ─► contraction
    └── residual ─► LayerNorm
span mean (one token for CLS) ─► l2_normalize_rows_f32 ─► FP32 vectors
```

The two new operations serve different purposes. The first validates all masks before publishing ranges. Each query can see only its own sequence's valid prefix. The second uses an FP64 sum of squares and divides by the larger of the norm and 1e-12. The existing attention and pooling operations consume the ranges and spans. The loader repeats the learned position prefix for each example. It shares the other weights across the batch.

## Reproduce one profile

Use a local directory containing the files pinned in [embedding_sources.json](../../version/v8/regression/embedding_sources.json). For example, with the Hugging Face CLI installed, run from the repository root.

```sh
export CK_EMBEDDING_PROFILE=minilm-l6
export CK_BERT_CHECKPOINT="$PWD/build/checkpoints/$CK_EMBEDDING_PROFILE"
hf download sentence-transformers/all-MiniLM-L6-v2 \
  config.json tokenizer.json model.safetensors 1_Pooling/config.json \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir "$CK_BERT_CHECKPOINT"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CK_NUM_THREADS=2 python -m pytest -qs \
  tests/test_v8_bert_checkpoint.py::test_embedding_batch
```

For the plain bert-base profile set CK_BERT_POOLING=mean and omit the pooling file. Checkpoint conversion uses the existing SafeTensors and Torch importer. The live tests also use Transformers and Tokenizers. The synthetic tests need no downloaded weights.

## Results

| Profile | Readout | FP32 min cosine | BF16 min cosine | BF16 max absolute error |
|---|---|---:|---:|---:|
| minilm-l6 | mean | 1.00000000 | 0.99999456 | 0.0005079 |
| minilm-l12 | mean | 1.00000000 | 0.99999337 | 0.0005864 |
| minilm-multilingual | mean | 1.00000000 | 0.99999708 | 0.0004449 |
| bge-small | cls | 1.00000000 | 0.99999528 | 0.0005650 |
| e5-small | mean | 1.00000000 | 0.99999752 | 0.0003662 |
| e5-base | mean | 1.00000000 | 0.99999785 | 0.0002510 |
| gte-small | mean | 1.00000000 | 0.99999814 | 0.0003603 |
| bert-base | mean | 1.00000000 | 0.99999129 | 0.0009977 |
| bge-base | cls | 1.00000000 | 0.99999567 | 0.0003634 |
| gte-base | mean | 1.00000000 | 0.99999777 | 0.0002653 |
| bge-large | cls | 1.00000000 | 0.99999577 | 0.0003239 |
| gte-large | mean | 1.00000000 | 0.99999887 | 0.0001755 |
| e5-large | mean | 1.00000000 | 0.99999740 | 0.0002703 |

[Machine-readable measurements](../../version/v8/reports/bert_embedding_batches.json) include each input length, arena bytes, circuit digest and precision. For each profile and storage selection, the test encoded four short strings in one batch and compared the normalized vectors to four separate unpadded Hugging Face calls. The test changed the padded token IDs and required bit-identical vectors. The minimum cosine and maximum absolute difference are across this batch. BF16 applies to projection matrices. The reference computes in FP32 using the original checkpoint weights. The BF16 comparison therefore includes storage rounding.

The host was an Intel Core i7-14700T with Torch 2.12.1+cpu and Transformers 5.13.0. These are numerical checks on short inputs. They do not measure retrieval ranking, throughput or long-context accuracy. Raw text handling, task prefixes, tokenization, request batching and serving remain host responsibilities. The generated entry is forward-only.

## Pinned embedding variants

The file `version/v8/regression/embedding_sources.json` records the thirteen source revisions, pooling selections and expected SHA-256 hashes. Provide the files listed for the desired profile in a local checkpoint directory. The generator reads dimensions directly from the verified configuration. A fresh build directory keeps the profile and generated artifacts together.

```python
from pathlib import Path
from version.v8.scripts.embedding_profiles_v8 import compile_profile

run, arena, view, library = compile_profile(
    "minilm-l6", Path("build/minilm-l6"), Path("checkpoint"),
    tokens=32, batch=4, projection_dtype="BF16")
```

Each profile.json records the checkpoint identity, batch and capacity, projection storage and circuit digest. Two checkpoints with identical graphs can share a circuit digest. Keep the profile with the graph to identify the weights. The generated library requires the initialized model arena.

```sh
CK_EMBEDDING_PROFILE=minilm-l6 CK_BERT_CHECKPOINT=/path/to/checkpoint \
  python -m pytest -qs tests/test_v8_bert_checkpoint.py::test_embedding_batch
```

For plain BERT set CK_BERT_POOLING=mean for the independent diagnostic reference. For a compatible new checkpoint, first validate it with compile_checkpoint and record its tested inputs in the catalog.
