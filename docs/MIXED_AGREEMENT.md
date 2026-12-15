# Training a mixed prefix on a CPU

From a Linux checkout use the v8 development Python environment, a GNU C compiler with OpenMP and Make. The serving example also needs FastAPI and Uvicorn. The example generates its own 23-word vocabulary, data, fixed embeddings and initial weights. There is no pretrained download.

```bash
python -m version.v8.examples.mixed_agreement base
python -m version.v8.examples.mixed_agreement varied --varied
python tests/mixed_agreement_reference.py varied
python -m version.v8.examples.mixed_agreement varied --serve 18397
```

Use another terminal in the same environment for the HTTP check.

```bash
curl -sS http://127.0.0.1:18397/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"mixed-agreement","messages":[{"role":"user","content":"the dogs near the small cat now"}],"temperature":0,"max_tokens":1}'
python -m tests.check_mixed_http varied
```

The expected answer is **run**. Substitute **dog** for **dogs** and expect **runs**. The session handles one seven-word prompt and returns the greedy next word. The server rebuilds the forward library once at startup from the known graph, loads trained.npz and compares its scores with expected.npy. Keep both files. Repeated requests reuse the loaded function, recomputing the full prefix each time. The saved checkpoint contains inference weights only. Optimizer resume is outside this example.

## What the notebook compiles

Open version/v8/notebooks/06_train_mixed_prefix.ipynb in the v8 environment. The forward compiler writes circuit.json, layout.json, call.json and generated.c. A separate recipe emits backward.c for precisely this bounded graph. It checks for the supported topology before generating derivatives. Its reverse calls use the forward arena offsets. The repeated last block contributes twice to one gradient per parameter. AdamW visits the unique weights once per example. The final token alone contributes cross entropy. The DeltaNet adjoint recomputes seven recurrent states and propagates their cotangents in reverse, including query/key normalization and the decay projection.

The five visits use GQA, DeltaNet, a three-token window, full causal attention and the same full causal block again. Each has a SwiGLU MLP. The 10,831 FP32 trainable scalars exclude the fixed 23 × 16 embedding table. The recurrence is a reduced mixer without convolution or persistent decode state. The forward registry entry remains inference-only. The companion backward generator is specific to this example.

## What the scores mean

On Ryzen 9 9950X3D, the original order scored 144/144 on withheld noun pairs. Moving the prepositional phrase to the front reduced that to 72/144. Switching the order of half the examples on each epoch gave 144/144 on both orders at the same 2,880-update budget. The follow-up reuses the test pairs after seeing the baseline. This measures agreement in two synthetic templates. A position-aware rule can also solve this task. There is no evidence that the architecture was necessary.

Inspect metrics.json, test-5.json, front-5.json and http.json. The optional PyTorch oracle reads first.npz and gradient.npz in a separate process. It compares the initial supervised step only. The CPU training run does not import PyTorch for gradients or updates.
