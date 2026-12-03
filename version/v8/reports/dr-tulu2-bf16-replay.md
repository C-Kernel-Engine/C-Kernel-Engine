# DR-Tulu2-4B BF16 text and tool replay

Use the [Ai2 checkpoint at bde87918](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9) with the existing Qwen3.5 circuit. The Ryzen BF16 lane uses pinned oneDNN 3.7.1 OpenMP, plus the selected MKL and SLEEF symbols. Set `CK_ONEDNN_LIBRARY`, `CK_ONEDNN_INCLUDE`, `CK_MKL_LIBRARY`, and `CK_SLEEF_LIBRARY` for that environment before the build and replay.

```sh
export CK_ENABLE_OPENMP=1 CK_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python version/v8/scripts/ck_run_v8.py run "$CK_DR_TULU2_CHECKPOINT" \
    --run "$CK_DR_TULU2_RUNTIME" --context-len 512 --prefill-chunk-len 512 \
    --logits-layout last --generate-only --resolve-serving
python -m pytest -q -s server/tests/test_dr_tulu2_bf16_assets.py
version/v8/scripts/cks-v8-run serve "$CK_DR_TULU2_RUNTIME" \
    --no-build --host 127.0.0.1 --model-name dr-tulu2-4b --temperature 0
```

The logit test checks native BPE IDs, prefill, teacher-forced continuation, and fresh requests against CPU PyTorch. The separate HTTP trial used a local tool fixture and verified a generated search call, an answer from the tool result and ordinary streamed and repeated replies. The Qwen publisher serving profile consumes the chat turn marker. Ai2's generation config still declares its original EOS ID. See [the replay results](dr-tulu2-bf16-20261203.json).
