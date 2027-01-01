# Native embedding and text acceptance

The worker runs on Linux and binds one trusted local model at build time. It listens on loopback. Python checkpoint conversion, graph authoring, testing and reference libraries stay on the build host. Ship the whole release directory. The build directory contains development artifacts and can be omitted.

## Build and certify a WordPiece encoder

Provide the local files and revisions listed in [the embedding profiles](regression/embedding_sources.json). Use the normal CKE native worker build environment including libmicrohttpd, json-c and libcrypto development headers. The acceptance host also needs strace, the Python testing dependencies, PyTorch, tokenizers and Transformers.

```sh
make certify-native-embeddings-v8 CK_EMBEDDING_PROFILE=minilm-l6 \
    CK_BERT_CHECKPOINT="$MINILM" OUT="$PWD/build/qualified-mini" CAPACITY=32 STORAGE=BF16
cd build/qualified-mini/release
./worker --verify
./worker --capabilities
./worker --server --port 8080
```

Use a fresh OUT directory per build. BF16 stores projection weights only. Select F32 for full precision. The gate uses a two-row batch. The authoring tool accepts a fixed batch of 1 to 32 rows and 2 to 512 positions within the encoder limit. Allocate for the full fixed shape. The model's position table limit can exceed its recommended sentence length.

```sh
curl --fail http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","input":["Test a database restore","Check a backup"],"encoding_format":"float"}'
```

The API accepts a string or an array of strings. It returns normalized vectors in input order and counts the special tokens in usage. Requests exceeding capacity, unknown models, embedded NULs, unsupported options and numeric inputs are rejected. Supply retrieval prefixes explicitly. The fixed-batch worker processes one request at a time. Unused rows repeat a valid sequence and are excluded from output and usage. The current adapter rejects the multilingual MiniLM Unigram configuration. It requires a different normalizer and special-token contract.

## Ownership and verification

The checkpoint profile verifies publisher files. The authored circuit declares the service and named execution ports. The compiler checks their types, shapes and writes against the provider maps. The worker links the same verified relocatable object as the checked graph, with offsets taken from execution-bindings.json. The native tokenizer uses the frozen Unicode contract and the checkpoint vocabulary. The checked graph owns attention, pooling and L2 normalization. No scalar token IDs or checkpoint names are dispatched by the HTTP server.

The acceptance suite checks the release inventory, artifact hashes, real HTTP requests, error recovery and independent unpadded reference vectors. It runs with executable lookup disabled and traces file opens and process execution using the speech release verifier. These results cover the exercised paths. Keep the deployment read-only and roll back by restarting the prior verified release. No checkpoint data is committed.

See [HTTP evidence](reports/native_embedding_workers.json) and [retrieval and position evidence](reports/bert_retrieval.json). The labelled corpus has six queries and ten documents. BGE-small missed one bicycle query in both implementations. E5-small matched all six. The 512-position checks compare two endings after a shared prefix. They test the compiled graph separately from the 32-position HTTP builds.

## Native text gate

Text staging scans the model bundle, Linux worker and control adapter with the same native payload guard as speech and embeddings. Install readelf on the builder. Stage into a dedicated generated directory. The only permitted symlink in a text bundle is the compiler compatibility name `ck-kernel-inference.so` pointing to the sibling `libmodel.so`. The runtime trace remains necessary to check what the binaries actually open and execute.

```sh
make certify-native-text-v8 CK_NATIVE_TEXT_BUNDLE="$BUNDLE" \
    CK_NATIVE_TEXT_CIRCUIT=version/v8/circuits/qwen35.json
```

This gate needs a trusted staged text release, strace and pyzmq on the test host. It verifies the source circuit, publisher Jinja digest, sidecar and resolved contract, runs a completion through native HTTP and checks the ZeroMQ status transition across shutdown. A nonempty answer and an EOS stop are required. Evaluate coherence separately. Both certification targets fail if a required case skips.

## Training and other model boundaries

Run `python -m pytest -q tests/test_v8_bert_backward.py` with the v8 engine built. The synthetic two-layer FP32 token-selection fixture compares gradients, optimizer moments and 20 updates against PyTorch and checks a fresh-process replay. Padded training, retrieval loss and real-checkpoint fine-tuning remain open.

[Additional model evidence](reports/native_model_probes.json) separates full-prefix execution, component tests and serving. Reproduce with the checkpoint variables in the corresponding tests. Muse has a generated fixed-prefix graph and a CKE differential reference. Instella compares against NumPy on the same GGUF row order. The Instella test covers full prefill and an independent sequence starting with an empty cache. Run `CK_INSTELLA_Q8_GGUF=/path/to/Instella-3B-Q8.gguf python -m pytest -qs tests/test_v8_instella_dense.py` with the pinned file. The cached circuit accepts one ID and an explicit position per call. The generated operations rotate Q and K, update sequence-owned K and V for all 36 layers and produce logits. A two-token replay checks all logits, position zero reuse and capacity rejection. A prefill-to-decode handoff, publisher chat template and service qualification are still open. Kimi and Laguna cover only the named components.
