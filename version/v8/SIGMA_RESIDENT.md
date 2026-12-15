# Sigma through the resident v8 host

Use the pinned nvidia/Nemotron-Labs-Sigma-3B snapshot 7eff02e0b72dace46d9084430330c192bf5a4386
in a CKE development environment on AVX2 Linux. Set SIGMA to the snapshot directory.
The first invocation checks the weights and builds the native graph.

```bash
host=version/v8/scripts/cks-v8-run
opts=(--runtime sigma --context-len 64 --max-tokens 8)
bash "$host" run "$SIGMA" "${opts[@]}" --prompt "What is the capital of France?"
bash "$host" run "$SIGMA" "${opts[@]}" --memory
bash "$host" serve "$SIGMA" "${opts[@]}" --generate-visualizer --port 8080
```

Use /exit to leave the REPL. In a second terminal run

```bash
curl -fsS localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"sigma","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":8,"temperature":0}'
```

The chat template is pinned. The fixed profile uses native projections, DDPM,
16 updates, unit guidance, seed 41, and eight positions per block. Only the
requested number of IDs are exposed. The sampler completes the padded budget
before the host streams text or applies textual stops. Reported decode time
includes prefill, since the native request has a single timer. Python hosts
the generated C session. Use run_sigma_text_v8 for raw prompts or other schedules.
