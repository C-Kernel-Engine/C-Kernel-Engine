# Model Circuits (v8)

This directory holds model circuits. A circuit defines the per-layer operation
sequence, graph edges, and required numerical semantics. It is the missing
piece between the weights manifest (what tensors exist) and the kernel maps
(what implementations can execute the graph correctly).

Circuits are architecture-level, not checkpoint-specific. They are parameterized by
model config and the weights manifest.

Do not confuse circuits with the buffer templates used inside
`version/v8/scripts/build_ir_v8.py`. Those are memory layout templates.
These files describe compute graphs.

## Inspect a circuit from the repository root

Run these commands in a shell with the checkout's Python environment. The command
prints the path to inspect. A named declaration points to its tracked JSON. A
named diagnostic runs its builder, checks the original SHA-256, and writes
`version/v8/circuits/generated/<name>_generated.json`. No weights or inference
are needed for the examples below.

```sh
circuit() { python3 version/v8/scripts/export_diagnostic_circuit_v8.py "$@"; }
circuit --list
circuit --list-builders
less "$(circuit --name glm4)"
less "$(circuit --name qwen3_tts_codec_waveform_bounded)"
```

| Family or workflow | What to inspect | Arguments to `circuit` |
|---|---|---|
| GLM, Kimi-VL, Muse, Llama, Instella, Laguna, RWKV, Nemotron-H | Stored declarations. Kimi-VL's file here describes the decoder. | `--name glm4`, `--name kimi_vl`, `--name muse_glimmer_text`, `--name llama`, `--name instella_moe`, `--name laguna`, `--name rwkv7`, `--name nemotron_h` |
| Qwen and Gemma | Text, vision and composite entries have separate names in the listing. | `--name qwen35`, `--name qwen3_vl_vision`, `--name gemma4_vision`, `--name gemma4_speculative_pair` |
| Cohere | Compass composes text and vision; Transcribe has its own declaration. | `--name cohere_compass`, `--name cohere_transcribe` |
| Checked Pixtral and Phi-3.5 Vision encoders | Parameterized header, repeated block, output projection and separator wiring | `--name vision/pixtral`, `--name vision/clip_hd` |
| Audio and vision frontends | Shared audio transformer, Parakeet, Whisper and SigLIP declarations | `--name audio_transformer_encoder`, `--name parakeet_tdt`, `--name whisper_audio_frontend`, `--name siglip_vit` |
| Kokoro | Published phoneme encoder, fixed waveform and runtime-length waveform references | `--name kokoro_phoneme_encoder_bounded`, `--name kokoro_waveform_bounded`, `--name kokoro_runtime_waveform_bounded` |
| Qwen3-TTS | Stored text projection example; generated talker, predictor and codec stages | `--name qwen3_tts_text_projection_bounded`, `--name qwen3_tts_codec_waveform_bounded` |
| Fish Audio Drama 3 | Generated code-to-feedback graph | `--builder tts.build_drama3_feedback_circuit:build_circuit` |
| LingBot | Action router for nine rows | `--builder scripts.build_lingbot_action_router_v8:build_circuit --kwargs '{"rows":9}'` |
| Ming3-TTS | Stored spectrum-to-waveform example; generated aggregator, diffusion and decoder stages | `--name ming3_tts_waveform_from_spectrum_bounded`, `--name ming3_audio_decoder_fp32_bounded` |
| Clef Flash | Stored complete bounded head; generated evidence-routing and option-summary stages | `--name clef_flash_complete_head_bounded`, `--name clef_flash_option_summary_bounded` |
| Inkling 2 Mini | First decoder block at its default geometry | `--builder scripts.build_inkling2_decoder_block_v8:first_decoder_block` |
| Unlimited OCR | CLIP encoder stage | `--builder scripts.unlimited_ocr_clip_v8:unlimited_ocr_clip_circuit` |
| Granite Docling | Fine connector route | `--builder scripts.granite_docling_connector_v8:granite_docling_connector_circuit --kwargs '{"route":"fine"}'` |
| Cosmos | Camera observation stage for one frame | `--builder scripts.build_cosmos_camera_observation_v8:build_circuit --kwargs '{"frames":1,"height":16,"width":16}'` |
| SmolVLA and Microduck | Action ingress and velocity policy, respectively | `--builder scripts.build_smolvla_action_ingress_v8:build_circuit`, `--builder scripts.build_microduck_velstand_v8:build_circuit` |
| Nemotron ASR | RNNT joint for two rows | `--builder scripts.build_nemotron_asr_rnnt_joint:build_circuit --kwargs '{"rows":2}'` |

`--list` enumerates top-level declarations and pinned diagnostic recipes with
their source paths. `--list-builders` reuses the ownership auditor to list modules named
`build_*.py` with a top-level `build_circuit` in the three authoring areas. Builders
with other function names, such as the OCR stages above, can also be called explicitly.
For parameterized builders, pass a local
`scripts`, `decision` or `tts` module and function with `--builder`.
It accepts a graph or a tuple beginning with a graph. These previews go under
`generated/previews/`; rerunning a builder with the same graph name replaces
that preview. To review a change, save the first export and diff it against the
second. Examine operation order, input/output slots, weight references, runtime
lengths and state ownership. Compiling, executing, and comparing to an
independent reference are separate checks.

## Why this exists

1) We need an explicit op order for each model family (Qwen2, LLaMA, Mistral).
2) Kernel selection uses the weights manifest to pick quant variants, but
   it needs a canonical op sequence to know which kernels to try.
3) Fusion is a graph rewrite. We need a graph first.
4) Prefill vs decode are execution plans derived from the same graph
   (e.g., KV cache vs full attention), not separate circuits.
5) Numerical requirements are explicit and resolved against kernel-map
   capabilities before lowering can emit C.

## What a circuit does

- Defines the forward pass op sequence for each block.
- Allows per-layer overrides (for MoE or hybrid blocks).
- Declares branch taps, branch-local subgraphs, and stitch points when a model
  has fixed side paths such as DeepStack.
- Encodes architecture flags (bias usage, rope type, activation type).
- Provides a stable op vocabulary for IR1.
- Declares graph control primitives such as branch/collect/stitch without
  teaching the lowerer model-family names.
- Declares complete numerical contract IDs for operations whose reduction,
  partitioning, or intermediate precision affects parity.

## What a circuit does not do

- A trainable graph needs supported backward providers and a training lowering. An inference circuit alone does not establish that coverage.
- It does not store weights or offsets (that is `weights_manifest.json`).
- It does not name concrete kernels for numerical contracts. The kernel-map
  resolver must find exactly one compatible implementation.
- It does not define memory layout (that is IR2 + memory planner).

## Design Contract

- The circuit language should stay architecture-agnostic.
- The lowerer should only see declared operations, graph edges, and stitch
  points. It should not branch on names like DeepStack, MoE, SSM, encoder, or
  decoder.
- If a model needs side paths, the circuit should express them via generic
  control primitives such as `branch`, `collect`, and `stitch`.
- If a model needs routed experts later, that should extend the same contract
  with `route`, `dispatch`, and `combine`.
- Operation objects may carry `id`, `status`, `inputs`, or other metadata. The
  lowerer can consume the active subset while planned ops remain declared in the
  schema for future bring-up.
- `required_contracts` entries state semantic requirements only. Zero matching
  providers and multiple matching providers are compile-time errors.
- Contract-bearing operations name the circuit op IDs they govern through
  `template_ops`. The resolver selects the provider before GraphIR construction;
  lowering and codegen may not select a replacement.
- Unknown or incomplete contract fields are hard faults. Follow
  `version/v8/CONTRACT_POLICY.md`; do not introduce a fallback or bypass.

## File naming

- One JSON per model family. Examples: `qwen2.json`, `llama.json`, `mistral.json`.
- Keep names lowercase and stable; they are referenced by IR tooling.

## Bring-up Notes

- Use `llama_nanbeige_contract.md` as the working checklist for Llama-family
  model onboarding when output quality is gibberish despite successful compile.
- It captures tokenizer/chat-stop semantics and strict gate ordering needed
  before interactive generation is considered valid.

## Schema Evolution

### Version 1 (Legacy - Text-only Models)

Original schema for decoder-only text models with per-layer type overrides.

```json
{
  "version": 1,
  "name": "qwen2",
  "family": "llama",
  "flags": {
    "use_qkv_bias": "from_weights",
    "activation": "swiglu",
    "rope": "rope"
  },
  "block_types": {
    "dense": {
      "ops": [
        "rmsnorm",
        "qkv_proj",
        "rope_qk",
        "attn",
        "out_proj",
        "residual_add",
        "rmsnorm",
        "mlp_gate_up",
        "silu_mul",
        "mlp_down",
        "residual_add"
      ]
    }
  },
  "layer_map": {
    "default": "dense",
    "overrides": {
      "2": "moe",
      "6": "moe"
    }
  }
}
```

**Limitations of v1:**
- Cannot represent multi-modal models (vision, audio encoders)
- `layer_map` is decoder-centric (assumes single repeating block)
- No way to specify execution order across different model components
- JSON objects are unordered; sequence must be inferred

### Version 2 (Current - Multi-Modal Support)

Extended schema for multi-modal models with explicit execution sequences.

```json
{
  "version": 2,
  "name": "qwen2_vlm",
  "family": "llama",
  "flags": {
    "use_qkv_bias": "from_weights",
    "activation": "swiglu",
    "rope": "rope"
  },
  "sequence": ["vision_encoder", "decoder"],
  "block_types": {
    "vision_encoder": {
      "sequence": ["header", "body", "footer"],
      "header": [
        "image_tokenizer",
        "vision_embedding"
      ],
      "body": {
        "type": "dense",
        "ops": [
          "layernorm",
          "qkv_proj",
          "attn",
          "out_proj",
          "residual_add",
          "layernorm",
          "mlp_up",
          "gelu",
          "mlp_down",
          "residual_add"
        ]
      },
      "footer": [
        "vision_projection"
      ]
    },
    "decoder": {
      "sequence": ["header", "body", "footer"],
      "header": [
        "tokenizer",
        "dense_embedding_lookup"
      ],
      "body": {
        "type": "dense",
        "ops": [
          "rmsnorm",
          "qkv_proj",
          "rope_qk",
          "attn",
          "out_proj",
          "residual_add",
          "rmsnorm",
          "mlp_gate_up",
          "silu_mul",
          "mlp_down",
          "residual_add"
        ]
      },
      "footer": [
        "weight_tying",
        "logits"
      ]
    }
  }
}
```

**Key changes in v2:**
- **Top-level `"sequence"`**: Array explicitly defining block execution order
  (critical since JSON objects are unordered). For text-only models: `["decoder"]`.
- **Block-level `"sequence"`**: Each block defines its phase execution order
  (typically `["header", "body", "footer"]`). This makes execution flow explicit
  rather than relying on convention.
- `block_types`: Each block now has three phases:
  - `header`: Operations run once at block start (tokenization, embeddings)
  - `body`: Repeating layer operations with explicit `type` field
    - `type`: Layer variant (`"dense"`, `"moe"`, `"sparse"`, etc.)
    - `ops`: Per-layer operation sequence
  - `footer`: Operations run once at block end (projections, output heads)
- `layer_map`: **Removed**. Body type is specified inline via `body.type`.

**Migration from v1 to v2:**
- Set `"version": 2`
- Add top-level `"sequence": ["decoder"]` for text-only models
- Add block-level `"sequence": ["header", "body", "footer"]` to each block
- Wrap ops in block structure:
  - Move one-time ops (tokenizer, embeddings) to `header`
  - Move repeating layer ops to `body.ops`
  - Move output ops (logits) to `footer`
  - Set `body.type` based on layer type (usually `"dense"`)
- Remove `layer_map` field

**Notes:**
- Top-level `sequence` defines block execution order (required in v2)
- Block-level `sequence` defines phase execution order within each block (required in v2)
- `body.type` indicates layer variant (dense, moe, etc.)
- Ops are stable IDs; IR1 maps them to op builders and kernel variants
- For per-layer type mixing (e.g., layers 2,6 are MoE), define separate blocks
  in `block_types` and list them explicitly in `sequence`
- Both sequence arrays are critical: JSON objects have no guaranteed order

### Circuit-owned graph ports and activation bindings

Operation objects may declare semantic edges with `graph_slots`:

```json
{"op":"two_stream_combine","graph_slots":{
  "inputs":{"main":"main_stream","aux":"aux_stream"},
  "outputs":{"next_main":"main_stream","next_aux":"aux_stream"}
}}
```

When a logical slot must persist independently, the circuit binds it to an
existing layout region at top level:

```json
"activation_bindings": {
  "main_stream": "embedded_input",
  "aux_stream": "layer_output"
}
```

These declarations are generic. The compiler records ports and validates that
the target buffers exist; it must not infer model-family connectivity. Kernel
maps own function ABIs and providers own transformations. Existing circuits
without `activation_bindings` retain the legacy planner defaults.

### Version 3 (Current Direction - Branch-Aware Graphs)

Version 3 keeps the v2 block/phase structure but allows op objects with stable
`id` fields plus block-local `branches` declarations.

```json
{
  "version": 3,
  "sequence": ["vision_encoder"],
  "block_types": {
    "vision_encoder": {
      "sequence": ["header", "body", "footer"],
      "body": {
        "type": "dense",
        "ops": [
          { "id": "attn_norm", "op": "attn_norm" },
          { "id": "mlp_residual", "op": "residual_add" }
        ]
      },
      "branches": [
        {
          "name": "deepstack",
          "kind": "fixed_branch",
          "tap": {
            "from": "body.mlp_residual.out",
            "layers_from_config": "deepstack_layer_indices"
          },
          "producer": {
            "ops": [
              { "id": "merge", "op": "spatial_merge" },
              { "id": "norm", "op": "layernorm" },
              { "id": "fc1", "op": "branch_fc1" },
              { "id": "gelu", "op": "branch_gelu" },
              { "id": "fc2", "op": "branch_fc2" }
            ]
          },
          "collect": {
            "mode": "concat",
            "axis": "feature",
            "target": "branch.deepstack",
            "rows_from_config": "vision_merged_tokens",
            "slice_dim_from_config": "projector_out_dim",
            "num_slices_from_config": "num_deepstack_layers"
          }
        }
      ],
      "footer": [
        { "id": "proj2", "op": "projector_fc2" },
        {
          "id": "deepstack_concat",
          "op": "branch_concat",
          "inputs": ["footer.proj2.out", "branch.deepstack"],
          "params": {
            "rows_from_config": "vision_merged_tokens",
            "main_dim_from_config": "projector_out_dim",
            "branch_slice_dim_from_config": "projector_out_dim",
            "num_branch_slices_from_config": "num_deepstack_layers"
          },
          "axis": "feature",
          "output": "vision_embeddings"
        }
      ]
    }
  }
}
```

**Design rules for v3:**
- Use stable op ids and reference them from branch taps (`body.mlp_residual.out`)
  instead of ordinal selectors like "second residual add".
- Keep the lowerer architecture-agnostic. Templates declare branch/collect/stitch;
  the builder only lowers declared operations and records graph metadata.
- Keep per-op sizing or stitch metadata in `params`, ideally via
  `*_from_config` keys, so the lowerer does not infer encoder/decoder-specific
  dims out of band.
- Use `branches` for orthogonal side paths. Keep `body.type` / `ops_by_kind` for
  genuinely different mainline block families.
- Future routed patterns such as MoE should extend the same style with explicit
  control ops (`route`, `dispatch`, `combine`) instead of model-specific branches
  in the IR builder.

### Version 3 (Current Evolution - Op Objects + Branch Planning)

Version 3 keeps the v2 block/phase structure, but allows op objects and
block-local branch declarations. This is the direction for vision side branches,
future routed experts, and other non-linear graph features.

```json
{
  "version": 3,
  "name": "qwen3_vl_vision",
  "sequence": ["vision_encoder"],
  "block_types": {
    "vision_encoder": {
      "sequence": ["header", "body", "footer"],
      "header": [
        { "id": "patchify", "op": "patchify" },
        { "id": "patch_proj", "op": "patch_proj" }
      ],
      "body": {
        "type": "dense",
        "ops": [
          { "id": "attn_norm", "op": "attn_norm" },
          { "id": "mlp_residual", "op": "residual_add" }
        ]
      },
      "branches": [
        {
          "name": "deepstack",
          "status": "planned",
          "kind": "fixed_branch",
          "tap": {
            "from": "body.mlp_residual.out",
            "layers_from_config": "deepstack_layer_indices"
          },
          "producer": {
            "collect_target": "branch.deepstack",
            "ops": [
              { "id": "merge", "op": "spatial_merge" },
              { "id": "norm", "op": "layernorm" },
              { "id": "fc1", "op": "deepstack_fc1" },
              { "id": "gelu", "op": "deepstack_gelu" },
              { "id": "fc2", "op": "deepstack_fc2" }
            ]
          },
          "collect": {
            "mode": "concat",
            "axis": "feature",
            "target": "branch.deepstack"
          }
        }
      ],
      "footer": [
        { "id": "projector_fc2", "op": "projector_fc2" },
        {
          "id": "deepstack_concat",
          "op": "branch_concat",
          "status": "planned",
          "inputs": ["footer.projector_fc2.out", "branch.deepstack"],
          "axis": "feature",
          "output": "vision_embeddings"
        }
      ]
    }
  }
}
```

**Version 3 rules:**
- Strings and op objects are both valid in `header`, `body.ops`, and `footer`.
- Use op objects when a stable `id` is needed for taps or future rewrites.
- `status: "planned"` keeps a declared op/branch in the schema without claiming
  that the current runtime can already lower it.
- `branches` are block-local side paths, not separate top-level blocks.
- `footer` stitch ops should explicitly name their symbolic inputs.

## Optional fields

- `op_defs`: map of op id -> metadata (inputs/outputs, params). If present,
  the validator checks that every op in sequences exists in this map.
- `constraints`: architecture limits (e.g., `num_kv_heads <= num_heads`).
- `defaults`: default params used by op builders.

## Validation

Run the validator before wiring into IR:

```bash
python3 version/v8/scripts/build_ir_v8.py --help
```

The validator checks structure and basic consistency. It does not verify
kernel availability; that happens during IR build.

## How IR uses templates

1) Load template by name (e.g., `qwen2.json`).
2) Fill dims/flags from model config and weights manifest.
3) Build IR1 graph from op sequence.
4) Derive execution plans from graph:
   - **Prefill/decode**: Different KV cache strategies from same forward graph
   - **Backpropagation**: Reverse traversal of forward sequence (automatic)
5) Run fusion passes using kernel registry metadata.
6) Emit IR2 + memory plan + codegen.

**Note on backprop**: The template only defines the forward pass. Backward pass is
derived by reversing the sequence and using op-specific gradient rules. No separate
backward template is needed.
