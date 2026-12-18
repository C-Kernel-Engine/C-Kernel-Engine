# Model bring-up checklist for agents

Copy the boxes into the PR. Record checkpoint revision, circuit, phase, dtype, shapes, CPU, command, result and artifact path for every claim. Use **pass**, **fail**, **blocked** or **unverified**. Stop promotion at the first missing proof. Keep partial work in draft and name the missing operation or test. A child circuit only earns coverage for that child.

## Before changing code

- [ ] Check open PRs and current main for the family, shared operations and related fixes. Pin the publisher config, weight index, tokenizer, preprocessing and independent oracle. Inventory shapes, packing, variants, state, modalities and optional draft heads.
- [ ] Write a small failing test first. Specify which incorrect result it must reject. Record elapsed time per stage separately from checkpoint transfer.

## 1. Circuit and providers

- [ ] Declare operation order, dependencies, input and output ports, repeats, state transitions, weight transforms and position initialization. Cover prefill, decode, verification and training where claimed. Describe dtype, reduction axis, accumulation, rounding, ordering, epsilon and tie handling as applicable. Map each sensitive site to a registered contract and a named X-Ray checkpoint.
- [ ] Run circuit preflight in production mode. Test missing, ambiguous and incompatible declarations. Require a unique compatible resolution before performance selection. Keep legitimate alternative reductions available. Never use a provider pin to resolve a numerical ambiguity.
- [ ] Inventory every required operation against its kernel maps. For gaps, test the kernel independently, then declare ABI, layout, scalar units, pointer roles, status, arithmetic capabilities and evidence. Keep model math in registered C operations. Add negative range and stride tests. Regenerate inventories after changing maps and stage the intended generated files.

```sh
make v8-regenerate-provider-inventories
make v8-validate-contracts v8-provider-generated v8-provider-ownership
python version/v8/scripts/audit_kernel_map_interfaces_v8.py --check
make test-v8-circuit-replay test-numerical-contracts
```

## 2. Generated C and memory

- [ ] Generate and compile the complete claimed path through CKE. Preserve original circuit, layout, emitted source, selected contracts and build identity. Compare the original circuit against actual compiled calls. Reject missing, extra, reordered or substituted dependent operations. Require explicit equivalence rules and tests for fusion, tiling or independent reordering.
- [ ] Independently recompute byte spans and verify input ownership, producer before consumer, shape, strides, alignment, lifetimes, alias permissions, bounds, scalar arguments and failure propagation. Mutate one valid pointer to another valid buffer. Sanitizers alone can miss this case.
- [ ] Exercise real generated C and providers with Clang ASan and UBSan. Compare synthetic outputs, test short arenas and boundary lengths, then test cache transitions, reset and rollback where applicable.

For trusted straight-line checked prefill entries with contiguous disjoint buffers, use the following commands. The verifier compiles and executes supplied C with GCC recording functions and reads the Clang AST. Use the original graph saved before lowering. Keep the JSON and open the HTML to inspect buffer owners and ordered accesses.

```sh
python -m pytest -q tests/test_v8_translation_validation.py
python version/v8/scripts/validate_generated_entry_v8.py "$original_graph" "$bundle" \
    --html "$bundle/verification.html" > "$bundle/verification.json"
```

The standalone command checks the call boundary. The pytest fixture separately links real router kernels under sanitizers. Add that fixture for each new entry. Loops, dynamic aliasing, optimized equivalences, packed views and stateful schedules require additional proof. Mark unsupported cases blocked. A passing trace cannot prove arbitrary C safe.

## 3. Numerical and release evidence

- [ ] Compare X-Ray checkpoints in producer order with an independent oracle on identical inputs and weights. Confirm matched layout, arithmetic semantics and state first. Preserve first divergence, tolerances, maximum errors and input seed. Corrupt a saved activation and require localization. Run a real checkpoint through the full path before claiming model parity.
- [ ] Test CKE tokenizer and preprocessing through CLI, REPL, server and harness. Check streaming, EOS, tool boundaries, cancellation and independent static deployment outside the checkout. For speculation compare committed tokens and cache state against ordinary decoding.
- [ ] Measure matched latency, throughput, peak memory and acceptance on each claimed ISA. Register offline mutations and synthetic cases in nightly, then add provisioned real-weight cases separately. Run PR gates and document skips, unsupported shapes and reproduction commands.

## Worked example — Mistral 5 Nano preview

The [publisher checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2) and [routing reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py#L154-L195) define this test. The optional download retrieves metadata and hashed router slices. Omit the flag to replay offline. Install NumPy and PyTorch for the oracle and provide GCC with LTO, Clang and its sanitizer runtime.

```sh
python -m tests.replay_nemochonk_nano build/nano --download
python -m tests.replay_nemochonk_nano build/nano
```

Inspect `build/nano/router-report.json` and `build/nano/rows-8/verification.html`. The test widens BF16 gates to FP32 and uses synthetic normalized rows. It covers projection, biased expert selection and normalized unbiased weights for 28 backbone routers and one MTP router at one and eight rows. The offline mutation suite runs under `test-numerical-contracts`. The checkpoint replay is opt-in.

**Partial**. Next verify the upstream shortcut and residual streams on real activations, then connect recurrent and sparse attention blocks, quantized experts, decoder and tokenizer. Vision, MTP decoding, full X-Ray, deployment and performance remain unverified.
