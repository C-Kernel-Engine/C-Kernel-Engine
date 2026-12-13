# Frozen packed projections in generated training

Use `attach_packed_lora` on a unique, biasless projection of a fixed training
graph. Pass the original GGML weight bytes in output-major order, without a
file header. The projection shape comes from the IR. The compiler replaces
its FP32 placeholder before generating the training layout.

```python
from version.v8.training.packed_projection import attach_packed_lora
from version.v8.training.lora_weights import prepare_lora_weights

ir, spec = attach_packed_lora(ir, target="bridge", name="demo", rank=2,
                              alpha=3, quant="q4_k", packed=bridge_bytes)
values, report = prepare_lora_weights(ir, remaining_fp32_weights, seeds={"demo": 27})
```

The activation, residual, adapter weights and gradients are FP32. The
frozen base contributes dX = dY W and has no parameter gradient or AdamW
state. Other trainability flags remain in force. The base is embedded in
the generated library using immutable words. Its contents participate in
runtime identity and the adapter preparation digest. Changing the base
requires recompilation. Treat the generated library and IR as weight data.

This path supports little-endian GGML Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K,
Q5_K and Q6_K, whole blocks only, up to 1 MiB per projection. It does not
support arbitrary GGUF import, NF4, quantized activations, quantizer
derivatives or the public two-layer LoRA session API. The reference C
provider decodes one block at a time. On a nonzero return, discard the
output. The generated runtime rejects a failed step before optimization.

Run `make test-v8-packed-lora`. The suite tests all eight native formats and
compares generated Q4_K and Q8_0 training with PyTorch on small synthetic
graphs, including an upstream trainable matrix and a separate Q4_K
adapter-only case. Each run checks 40 AdamW updates, resume and export.
