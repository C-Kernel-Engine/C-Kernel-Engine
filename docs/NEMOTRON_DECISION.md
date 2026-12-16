# NVIDIA Nemotron 3.5 Decision 8B on CPU

This experimental v8 runner scores named questions about text or JSON state.
The [pinned BF16 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/23d5cfcfa6df559b92b1d4be81c7d980055f829e)
uses a bidirectional Ministral 3 backbone. It returns probabilities without
decoding any text tokens.

## Try the invoice example

Start from the repository root in a CKE Python environment with Python 3.11+
and an AVX2 Linux host, a C compiler and an LP64 BLAS library exporting
`dgemm_`. Use a trusted library path. Allow 17 GB for the model and at
least another 19 GB for temporary arena storage. A 64 GB host is recommended.
This example uses the MKL runtime on the test host. Adjust its path locally.

```sh
python -m pip install numpy tokenizers jinja2 jsonschema huggingface_hub
export CK_NEMOTRON_DECISION="$PWD/checkpoints/nemotron-decision"
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --revision 23d5cfcfa6df559b92b1d4be81c7d980055f829e \
  --include '*.safetensors' model.safetensors.index.json config.json tokenizer.json decision.json decision_template.jinja \
  --local-dir "$CK_NEMOTRON_DECISION"
export CK_BLAS_LIBRARY=/opt/intel/oneapi/mkl/2026.0/lib/libmkl_rt.so
export MKL_THREADING_LAYER=GNU MKL_NUM_THREADS=8 CK_NUM_THREADS=8 OMP_NUM_THREADS=8
python -m version.v8.decision.nemotron_decision "$CK_NEMOTRON_DECISION" \
  tests/fixtures/nemotron_decision/request.json build/decision-invoice
```

Use a fresh output directory. Inspect `report.json` for scores in the input
option order, answers, token counts and native call time. The directory also
contains the generated C source, circuit, layout and shared library. The
temporary arena is deleted after execution. The library requires a populated
arena. It cannot run by itself. Input state should be treated as sensitive.

## Execution contract

Python verifies the pinned metadata and tensor shards, renders the publisher
template, tokenizes each read and binds the compact embedding and option rows.
No checkpoint Python modules are executed during CKE inference. Each question
gets its own copy of the state. Positions restart and half-open attention
ranges isolate reads in one graph. All 34 layers execute through the checked
C compiler, including grouped-query attention, YaRN rotary embeddings,
SwiGLU and the final masked-row readout. The CKE projection provider uses
BF16 storage and double precision BLAS accumulation. Python applies softmax
and formats choice, boolean (`noul`) and ordered score results.

The current limit is 512 total input tokens including repeated state. Longer
requests, supplied media and reserved control tokens fail closed. Shared-state
layout variants, NVFP4, training, HTTP and a native terminal host are outside
this implementation.

## Verification

```sh
python -m pytest -q -rs tests/test_v8_nemotron_decision.py
```

The small generated two-block fixture compares against separate PyTorch
reads and checks isolation after a token change. The asset checks require
`CK_NEMOTRON_DECISION`. The token hashes in `reads.json` cover little-endian
32-bit IDs from NVIDIA's `prepare_decisions` with Transformers 5.25.1.
