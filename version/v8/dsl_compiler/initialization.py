"""Tokenizer and one-time initialization IR."""

import copy
from typing import List, Dict, Any, Optional

from .configuration import (
    _c_string_literal,
    _collect_chat_marker_strings,
    _generate_chat_contract_c_api,
)
from .circuits import _normalize_manifest_config
from .ir_lower_2 import load_kernel_call_abis


# ═══════════════════════════════════════════════════════════════════════════════
# INIT OPS GENERATION
# ═══════════════════════════════════════════════════════════════════════════════
# Init ops are run ONCE at model load time (not per-token).
# Examples: rope_init (precompute cos/sin tables), ALiBi init, etc.
#
# The init.json file is separate from decode.json and prefill.json because:
#   1. Init ops run once, inference ops run per-token
#   2. Different architectures may need different init ops
#   3. Clean separation of concerns
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_tokenizer_contract(
    template: Dict[str, Any],
    config: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    flags = template.get("flags", {}) if isinstance(template.get("flags"), dict) else {}
    template_type = str(flags.get("tokenizer") or "").strip().lower()
    template_contract = template.get("contract")
    if template_contract is not None and not isinstance(template_contract, dict):
        raise ValueError("invalid circuit contract")
    circuit_contract = (template_contract or {}).get("tokenizer_contract", {})
    if not isinstance(circuit_contract, dict):
        raise ValueError("invalid circuit tokenizer_contract")

    explicit_contract = None
    for doc in (manifest, config):
        if not isinstance(doc, dict):
            continue
        tok_contract = doc.get("tokenizer_contract")
        if isinstance(tok_contract, dict):
            explicit_contract = tok_contract
            break
        nested = doc.get("config")
        if isinstance(nested, dict):
            tok_contract = nested.get("tokenizer_contract")
            if isinstance(tok_contract, dict):
                explicit_contract = tok_contract
                break

    circuit_type = str(circuit_contract.get("tokenizer_type") or "").strip().lower()
    accepted = circuit_contract.get("accepted_tokenizer_types", [circuit_type])
    if not isinstance(accepted, list) or circuit_type not in accepted:
        raise ValueError("invalid circuit tokenizer alternatives")

    if isinstance(explicit_contract, dict):
        explicit_type = str(explicit_contract.get("tokenizer_type") or "").strip().lower()
        if explicit_type:
            if circuit_type and explicit_type not in accepted:
                raise ValueError("circuit/imported tokenizer type mismatch")
            resolved = copy.deepcopy(explicit_contract)
            if "bos_policy" in circuit_contract:
                resolved["bos_policy"] = circuit_contract["bos_policy"]
            return resolved

    special_tokens = manifest.get("special_tokens", {}) if isinstance(manifest.get("special_tokens"), dict) else {}
    tok_model = str(special_tokens.get("tokenizer_model") or "").strip().lower()
    fallback_type = None
    if tok_model in {"bpe", "gpt2"}:
        fallback_type = "bpe"
    elif tok_model == "wordpiece":
        fallback_type = "wordpiece"
    elif tok_model in {"llama", "sentencepiece", "spm", "unigram"}:
        fallback_type = "sentencepiece"
    else:
        fallback_type = template_type
    if fallback_type and circuit_type and fallback_type not in accepted:
        raise ValueError("circuit/imported tokenizer type mismatch")
    resolved = {"tokenizer_type": fallback_type or circuit_type} if (fallback_type or circuit_type) else {}
    if "bos_policy" in circuit_contract:
        resolved["bos_policy"] = circuit_contract["bos_policy"]
    return resolved


def _resolve_tokenizer_type(
    template: Dict[str, Any],
    config: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Optional[str]:
    contract = _resolve_tokenizer_contract(template, config, manifest)
    return str(contract.get("tokenizer_type") or "").strip().lower() or None


def _generate_tokenizer_c_code(tokenizer_type: str, vocab_size: int, num_merges: int,
                               special_tokens: Optional[Dict] = None,
                               model_type: Optional[str] = None,
                               template_name: Optional[str] = None,
                               chat_contract: Optional[Dict[str, Any]] = None,
                               tokenizer_contract: Optional[Dict[str, Any]] = None,
                               has_vocab_types: bool = False) -> Optional[Dict]:
    """
    Generate tokenizer-specific C code based on tokenizer type from template.

    The tokenizer type comes from template flags (e.g., "bpe", "wordpiece", "sentencepiece").
    This function generates ALL the C code - codegen just emits it blindly.

    model_type and template_name are ignored compatibility parameters.
    """
    chat_contract_api = _generate_chat_contract_c_api(chat_contract, special_tokens)

    if tokenizer_type == "bpe":
        add_bos = None
        add_eos = None
        add_space_prefix = None
        unk_id = None
        bos_id = None
        eos_id = None
        pad_id = None
        if special_tokens:
            add_bos = special_tokens.get("add_bos_token")
            add_eos = special_tokens.get("add_eos_token")
            add_space_prefix = special_tokens.get("add_space_prefix")
            unk_id = special_tokens.get("unk_token_id")
            bos_id = special_tokens.get("bos_token_id")
            eos_id = special_tokens.get("eos_token_id")
            pad_id = special_tokens.get("pad_token_id")
        bos_policy = (tokenizer_contract or {}).get("bos_policy", "model_defined")
        if bos_policy == "publisher_template_no_implicit_bos":
            # Transformers applies a publisher chat template and encodes its
            # rendered bytes without adding another BOS. A GGUF tokenizer may
            # still advertise automatic BOS for raw prompt use; the circuit
            # explicitly selects the publisher prompt contract here.
            add_bos = False
        elif bos_policy == "decoder_start_token":
            # Encoder-decoder runners construct the complete decoder prefix.
            # Encoding vocabulary context must not inject another BOS.
            add_bos = False
        elif bos_policy != "model_defined":
            raise ValueError(f"unsupported BPE bos_policy: {bos_policy}")

        bpe_contract_lines = []
        if any(v is not None for v in [unk_id, bos_id, eos_id, pad_id]):
            bpe_contract_lines.append(
                "        ck_true_bpe_set_special_ids(g_model->tokenizer,"
            )
            bpe_contract_lines.append(
                "            " + (str(unk_id) if unk_id is not None else "-1") + ","
            )
            bpe_contract_lines.append(
                "            " + (str(bos_id) if bos_id is not None else "-1") + ","
            )
            bpe_contract_lines.append(
                "            " + (str(eos_id) if eos_id is not None else "-1") + ","
            )
            bpe_contract_lines.append(
                "            " + (str(pad_id) if pad_id is not None else "-1") + ");"
            )
        pretokenizer = str((tokenizer_contract or {}).get("pretokenizer") or "").strip().lower()
        if add_bos is not None or add_eos is not None or add_space_prefix is not None or pretokenizer:
            pretokenizer_profiles = {
                "unicode_split_isolated": "CK_BPE_PRETOKENIZER_UNICODE_SPLIT_ISOLATED",
                "bytelevel_simple": "CK_BPE_PRETOKENIZER_BYTELEVEL_SIMPLE",
                "digit_triples": "CK_BPE_PRETOKENIZER_DIGIT_TRIPLES",
            }
            if pretokenizer and pretokenizer not in pretokenizer_profiles:
                raise ValueError(f"unsupported BPE pretokenizer profile: {pretokenizer}")
            pretokenizer_enum = pretokenizer_profiles.get(
                pretokenizer, "CK_BPE_PRETOKENIZER_GPT2"
            )
            bpe_contract_lines.extend(
                [
                    "        {",
                    "            CKBPEConfig cfg = {0};",
                    f"            cfg.add_bos = {'true' if add_bos else 'false'};",
                    f"            cfg.add_eos = {'true' if add_eos else 'false'};",
                    "            cfg.byte_fallback = true;",
                    "            cfg.space_prefix_style = CK_SPACE_PREFIX_AUTO;",
                    f"            cfg.pretokenizer = {pretokenizer_enum};",
                    "            ck_true_bpe_set_config(g_model->tokenizer, &cfg);",
                    f"            ck_true_bpe_set_suppress_dummy_prefix(g_model->tokenizer, {'true' if add_space_prefix is False else 'false'});",
                    "        }",
                ]
            )
        bpe_contract_block = "\n".join(bpe_contract_lines)
        special_marker_candidates = [
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<|eot_id|>", "<|begin_of_text|>", "<|end_of_text|>",
            "</s>", "<s>", "<bos>", "<eos>",
            "<start_of_turn>", "<end_of_turn>",
        ]
        for marker in _collect_chat_marker_strings(chat_contract):
            if marker not in special_marker_candidates:
                special_marker_candidates.append(marker)
        special_token_lines = "\n".join(
            f"            {_c_string_literal(marker)},"
            for marker in special_marker_candidates
        )
        if has_vocab_types:
            special_registration = f"""
            /* The imported token types are authoritative for exact-match
             * CONTROL and USER_DEFINED tokens, including tool delimiters. */
            if (ck_true_bpe_register_token_types(
                    g_model->tokenizer,
                    (const uint8_t*)(g_model->bump + W_VOCAB_TYPES),
                    {vocab_size}) != 0) {{
                ck_true_bpe_free(g_model->tokenizer);
                g_model->tokenizer = NULL;
                return -1;
            }}"""
        else:
            # Older bundles have no per-token type metadata. Keep their
            # explicit chat contract as a compatibility path.
            special_registration = f"""
            static const char *special_tokens[] = {{
{special_token_lines}
                NULL
            }};
            for (int i = 0; special_tokens[i] != NULL; i++) {{
                int32_t id = ck_true_bpe_lookup(g_model->tokenizer, special_tokens[i]);
                const char *check = ck_true_bpe_id_to_token(g_model->tokenizer, id);
                if (check && strcmp(check, special_tokens[i]) == 0 &&
                    ck_true_bpe_add_special_token(g_model->tokenizer, special_tokens[i], id) != 0) {{
                    ck_true_bpe_free(g_model->tokenizer);
                    g_model->tokenizer = NULL;
                    return -1;
                }}
            }}"""
        return {
            "type": "bpe",
            "include": '#include "tokenizer/true_bpe.h"',
            "struct_field": "CKTrueBPE *tokenizer;    /* BPE tokenizer */",
            "init": f"""
    /* Full BPE encode-side tokenizer initialization is enabled by default so
     * generated runtimes work end-to-end with raw text prompts. Large
     * vocabularies can still run in token-id/display-only mode by setting
     * CK_DISABLE_FULL_BPE_TOKENIZER=1 to skip encode-side merge/rank tables. */
    const char *ck_disable_full_bpe = getenv("CK_DISABLE_FULL_BPE_TOKENIZER");
    if (!ck_disable_full_bpe || strcmp(ck_disable_full_bpe, "0") == 0) {{
        g_model->tokenizer = ck_true_bpe_create();
        if (g_model->tokenizer) {{
            if (ck_true_bpe_load_binary(
                g_model->tokenizer,
                {vocab_size},
                (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS),
                (const char*)(g_model->bump + W_VOCAB_STRINGS),
                {num_merges},
                (const int32_t*)(g_model->bump + W_VOCAB_MERGES)
            ) != 0) {{
                ck_true_bpe_free(g_model->tokenizer);
                g_model->tokenizer = NULL;
                return -1;
            }}
{bpe_contract_block}

{special_registration}
        }}
    }}""",
            "free": """
    if (g_model->tokenizer) {
        ck_true_bpe_free(g_model->tokenizer);
        g_model->tokenizer = NULL;
    }""",
            "api_functions": """
/* ============================================================================
 * TOKENIZER API - Encode text to tokens using C tokenizer
 * ============================================================================
 * Full native text encoding is enabled by default for end-to-end raw prompts.
 * Token-id prompts and generated-token display can still use the lightweight
 * BUMP vocab tables if CK_DISABLE_FULL_BPE_TOKENIZER=1 is set.
 */
CK_EXPORT int ck_model_encode_text(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return 0;
    if (text_len < 0) text_len = (int)strlen(text);
    if (text_len == 0) return 0;

    int32_t *token_buf = (int32_t*)(g_model->bump + A_TOKEN_IDS);
    int max_tokens = MAX_SEQ_LEN;
    return ck_true_bpe_encode(g_model->tokenizer, text, text_len, token_buf, max_tokens);
}

/* Complete BPE output in caller-owned storage. The true BPE encoder rejects
 * insufficient capacity instead of returning a truncated token sequence. */
CK_EXPORT int ck_model_encode_prompt_ids(const char *text, int text_len,
                                        int32_t *output, int capacity) {
    if (!g_model || !g_model->tokenizer || !text || !output || capacity <= 0) return -1;
    return ck_true_bpe_encode(g_model->tokenizer, text, text_len, output, capacity);
}

/* Count without writing past the generated context-sized token buffer. The
 * worst case is one token per input byte, plus BOS/EOS. Serving can therefore
 * reject an oversized prompt before a generation call mutates model state. */
CK_EXPORT int ck_model_count_text_tokens(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    if (text_len < 0) {
        size_t inferred = strlen(text);
        if (inferred > INT32_MAX - 2) return -1;
        text_len = (int)inferred;
    }
    if (text_len == 0) return 0;
    if (text_len > INT32_MAX - 2) return -1;
    size_t capacity = (size_t)text_len + 2;
    if (capacity > SIZE_MAX / sizeof(int32_t)) return -1;
    int32_t *tokens = (int32_t *)malloc(capacity * sizeof(int32_t));
    if (!tokens) return -1;
    int count = ck_true_bpe_encode(g_model->tokenizer, text, text_len,
                                   tokens, (int)capacity);
    free(tokens);
    return count;
}

static const char *ck_model_vocab_piece(int32_t id, int *len_out) {
#ifndef W_VOCAB_OFFSETS
    (void)id; (void)len_out;
    return NULL;
#else
    if (!g_model || id < 0 || id >= VOCAB_SIZE || !len_out) return NULL;
    const int32_t *offsets = (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS);
    const char *strings = (const char*)(g_model->bump + W_VOCAB_STRINGS);
    int start = offsets[id];
    int end = (id + 1 < VOCAB_SIZE) ? offsets[id + 1] : VOCAB_STRINGS_SIZE;
    if (start < 0 || end < start || end > VOCAB_STRINGS_SIZE) return NULL;
    *len_out = end - start;
    return strings + start;
#endif
}

static int ck_model_append_vocab_piece(int32_t id, char *text, int pos, int max_len) {
    int len = 0;
    const unsigned char *piece = (const unsigned char*)ck_model_vocab_piece(id, &len);
    if (!piece || max_len <= 0) return pos;
    for (int i = 0; i < len && pos < max_len - 1; ) {
        if (i + 1 < len && piece[i] == 0xC4 && piece[i + 1] == 0xA0) {
            text[pos++] = ' ';
            i += 2;
        } else if (i + 1 < len && piece[i] == 0xC4 && piece[i + 1] == 0x8A) {
            text[pos++] = '\\n';
            i += 2;
        } else if (i + 2 < len && piece[i] == 0xE2 && piece[i + 1] == 0x96 && piece[i + 2] == 0x81) {
            text[pos++] = ' ';
            i += 3;
        } else {
            text[pos++] = (char)piece[i++];
        }
    }
    text[pos] = '\\0';
    return pos;
}

/* Decode tokens back to text */
CK_EXPORT int ck_model_decode_tokens(const int32_t *ids, int num_ids, char *text, int max_len) {
    if (!g_model || !ids || !text || max_len <= 0) return 0;
    if (g_model->tokenizer) {
        return ck_true_bpe_decode(g_model->tokenizer, ids, num_ids, text, max_len);
    }
    int pos = 0;
    text[0] = '\\0';
    for (int i = 0; i < num_ids; i++) {
        pos = ck_model_append_vocab_piece(ids[i], text, pos, max_len);
    }
    return pos;
}

/* Check if tokenizer data is available */
CK_EXPORT int ck_model_has_tokenizer(void) {
#ifdef W_VOCAB_OFFSETS
    return g_model ? 1 : 0;
#else
    return (g_model && g_model->tokenizer) ? 1 : 0;
#endif
}

/* Check if raw text encoding is available.
 * BPE models can decode from compact vocab tables without constructing the
 * full tokenizer, but text encoding needs the tokenizer merge/rank state.
 */
CK_EXPORT int ck_model_can_encode_text(void) {
    return (g_model && g_model->tokenizer) ? 1 : 0;
}

/* Get pointer to token buffer (for reading encoded tokens) */
CK_EXPORT const int32_t* ck_model_get_token_buffer(void) {
    return g_model ? (const int32_t*)(g_model->bump + A_TOKEN_IDS) : NULL;
}

/* Lookup single token by text (returns token ID or -1 if not found) */
CK_EXPORT int32_t ck_model_lookup_token(const char *text) {
    if (!g_model || !text) return -1;
    if (g_model->tokenizer) {
        int32_t id = ck_true_bpe_lookup(g_model->tokenizer, text);
        const char *token_str = ck_true_bpe_id_to_token(g_model->tokenizer, id);
        return (token_str && strcmp(token_str, text) == 0) ? id : -1;
    }
#ifdef W_VOCAB_OFFSETS
    int text_len = (int)strlen(text);
    for (int32_t id = 0; id < VOCAB_SIZE; id++) {
        int piece_len = 0;
        const char *piece = ck_model_vocab_piece(id, &piece_len);
        if (piece && piece_len == text_len && memcmp(piece, text, (size_t)text_len) == 0) return id;
    }
#endif
    return -1;
}
""" + chat_contract_api
        }

    elif tokenizer_type == "sentencepiece":
        add_bos = None
        add_eos = None
        add_space_prefix = None
        tokenizer_model = None
        unk_id = None
        bos_id = None
        eos_id = None
        pad_id = None
        mask_id = None
        if special_tokens:
            add_bos = special_tokens.get("add_bos_token")
            add_eos = special_tokens.get("add_eos_token")
            add_space_prefix = special_tokens.get("add_space_prefix")
            tokenizer_model = special_tokens.get("tokenizer_model")
            unk_id = special_tokens.get("unk_token_id")
            bos_id = special_tokens.get("bos_token_id")
            eos_id = special_tokens.get("eos_token_id")
            pad_id = special_tokens.get("pad_token_id")
            mask_id = special_tokens.get("mask_token_id")

        # The artifact owns merge ranks vs. unigram scores. Generic SPM tags
        # and legacy artifacts without a tag use the native tokenizer default.
        if tokenizer_model is not None and not isinstance(tokenizer_model, str):
            raise ValueError("SentencePiece tokenizer_model must be a string")
        algorithm = (tokenizer_model or "").strip().lower()
        if algorithm not in {"", "sentencepiece", "spm", "unigram", "llama"}:
            raise ValueError(f"unsupported SentencePiece tokenizer_model: {algorithm!r}")
        merge_mode = algorithm == "llama"
        if add_space_prefix is None:
            add_space_prefix = merge_mode

        # Build config setters (only when provided)
        config_lines = []
        if add_bos is not None:
            config_lines.append(
                "            g_model->tokenizer->config.add_bos = %s;" %
                ("true" if add_bos else "false")
            )
        if add_eos is not None:
            config_lines.append(
                "            g_model->tokenizer->config.add_eos = %s;" %
                ("true" if add_eos else "false")
            )
        config_lines.append(
            "            g_model->tokenizer->config.add_space_prefix = %s;" %
            ("true" if add_space_prefix else "false")
        )
        spm_mode = "CK_SPM_MODE_LLAMA" if merge_mode else "CK_SPM_MODE_UNIGRAM"
        config_lines.append(f"            g_model->tokenizer->config.spm_mode = {spm_mode};")

        # Special IDs: fall back to current if missing
        special_ids_lines: List[str] = []
        if any(v is not None for v in [unk_id, bos_id, eos_id, pad_id, mask_id]):
            special_ids_lines.append("            ck_tokenizer_set_special_ids(g_model->tokenizer,")
            special_ids_lines.append("                " + (str(unk_id) if unk_id is not None else "g_model->tokenizer->unk_id") + ",")
            special_ids_lines.append("                " + (str(bos_id) if bos_id is not None else "g_model->tokenizer->bos_id") + ",")
            special_ids_lines.append("                " + (str(eos_id) if eos_id is not None else "g_model->tokenizer->eos_id") + ",")
            special_ids_lines.append("                " + (str(pad_id) if pad_id is not None else "g_model->tokenizer->pad_id") + ",")
            special_ids_lines.append("                " + (str(mask_id) if mask_id is not None else "g_model->tokenizer->mask_id") + ");")
            config_lines.extend(special_ids_lines)

        rstrip = (chat_contract or {}).get("rstrip_special_tokens", [])
        if not isinstance(rstrip, list) or any(
            marker not in _collect_chat_marker_strings(chat_contract) for marker in rstrip
        ):
            raise ValueError("rstrip requires declared special tokens")
        if rstrip:
            pieces = ", ".join(_c_string_literal(marker) for marker in rstrip)
            config_lines.extend([
                f"            static const char *const rstrip[] = {{{pieces}, NULL}};",
                "            g_model->tokenizer->rstrip_special_tokens = rstrip;",
            ])
        config_block = "\n".join(config_lines)
        special_ids_reset_block = ""
        if special_ids_lines:
            special_ids_reset_block = "\n".join([
                "            /* Re-apply GGUF special IDs after alias registration. */",
                *special_ids_lines
            ])
        # Match exact vocabulary pieces from the selected chat contract, as
        # the BPE path does. Never split an instruction delimiter as plain text.
        spm_markers = dict.fromkeys((
            "<unk>", "<s>", "</s>", "<bos>", "<eos>", "<pad>", "<mask>",
            "<start_of_turn>", "<end_of_turn>",
            "<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            *_collect_chat_marker_strings(chat_contract),
        ))
        special_token_lines = "\n".join(
            f"                    {_c_string_literal(marker)}," for marker in spm_markers
        )
        return {
            "type": "spm",
            "include": '#include "tokenizer/tokenizer.h"',
            "struct_field": "CKTokenizer *tokenizer;    /* SPM tokenizer */",
            "init": f"""
    /* Initialize SPM tokenizer from bump data */
    if (getenv("CK_DISABLE_TOKENIZER")) {{
        g_model->tokenizer = NULL;
    }} else {{
        if (getenv("CK_DEBUG_TOKENIZER_INIT")) {{
            fprintf(stderr, "[Tokenizer] SPM init: begin\\n");
        }}
        g_model->tokenizer = ck_tokenizer_create(CK_TOKENIZER_SPM);
        if (g_model->tokenizer) {{
            if (getenv("CK_DEBUG_TOKENIZER_INIT")) {{
                fprintf(stderr, "[Tokenizer] SPM load: begin\\n");
            }}
            #if defined(W_VOCAB_SCORES) && defined(W_VOCAB_TYPES)
            ck_tokenizer_load_binary_with_scores(
                g_model->tokenizer,
                {vocab_size},
                (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS),
                (const char*)(g_model->bump + W_VOCAB_STRINGS),
                (const float*)(g_model->bump + W_VOCAB_SCORES),
                (const uint8_t*)(g_model->bump + W_VOCAB_TYPES),
                0,  /* No BPE merges for SPM */
                NULL
            );
            #else
            ck_tokenizer_load_binary(
                g_model->tokenizer,
                {vocab_size},
                (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS),
                (const char*)(g_model->bump + W_VOCAB_STRINGS),
                0,  /* No BPE merges for SPM */
                NULL
            );
            #endif
            if (getenv("CK_DEBUG_TOKENIZER_INIT")) {{
                fprintf(stderr, "[Tokenizer] SPM load: done\\n");
            }}

{config_block if config_block else ""}

            /* Register special tokens for SPM matching. */
            if (!getenv("CK_SKIP_SPM_SPECIALS")) {{
                static const char *special_tokens[] = {{
{special_token_lines}
                    NULL
                }};
                for (int i = 0; special_tokens[i] != NULL; i++) {{
                    if (getenv("CK_DEBUG_TOKENIZER_INIT")) {{
                        fprintf(stderr, "[Tokenizer] SPM special: %s\\n", special_tokens[i]);
                    }}
                    int32_t id = ck_tokenizer_lookup(g_model->tokenizer, special_tokens[i]);
                    const char *check = ck_tokenizer_id_to_token(g_model->tokenizer, id);
                    if (check && strcmp(check, special_tokens[i]) == 0) {{
                        ck_tokenizer_add_special_token(g_model->tokenizer, special_tokens[i], id);
                        #ifdef CK_DEBUG_TOKENIZER
                        printf("[Tokenizer] Registered special: %s -> %d\\n", special_tokens[i], id);
                        #endif
                    }}
                }}
            }}
{special_ids_reset_block if special_ids_reset_block else ""}
            if (getenv("CK_DEBUG_TOKENIZER_INIT")) {{
                fprintf(stderr, "[Tokenizer] SPM init: done\\n");
            }}
        }}
    }}""",
            "free": """
    if (g_model->tokenizer) {
        ck_tokenizer_free(g_model->tokenizer);
        g_model->tokenizer = NULL;
    }""",
            "api_functions": """
/* ============================================================================
 * TOKENIZER API - Encode text to tokens using C tokenizer (SPM)
 * ============================================================================
 * Returns: number of tokens written to internal buffer
 * The tokens are written to the same buffer that prefill() reads from.
 * After encoding, call ck_model_prefill() with the returned count.
 */
CK_EXPORT int ck_model_encode_text(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return 0;
    if (text_len < 0) text_len = (int)strlen(text);
    if (text_len == 0) return 0;

    /* Encode directly into the token_ids buffer that prefill uses */
    int32_t *token_buf = (int32_t*)(g_model->bump + A_TOKEN_IDS);
    int max_tokens = MAX_SEQ_LEN;

    int num_tokens = ck_tokenizer_encode(
        g_model->tokenizer,
        text,
        text_len,
        token_buf,
        max_tokens
    );

    return num_tokens;
}

CK_EXPORT int ck_model_count_text_tokens(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    if (text_len < 0) {
        size_t inferred = strlen(text);
        if (inferred > (INT32_MAX - 2) / 7) return -1;
        text_len = (int)inferred;
    }
    if (text_len == 0) return 0;
    /* Each SPM plain segment may gain a dummy prefix. Preprocessing expands
     * each source byte by at most 3, each segment adds at most 3 prefix bytes,
     * and each special token adds one ID. There can be at most text_len
     * segments and text_len specials, so 7 IDs per byte plus BOS/EOS bounds
     * the complete output. Smaller buffers can silently omit EOS. */
    if (text_len > (INT32_MAX - 2) / 7) return -1;
    size_t capacity = (size_t)text_len * 7 + 2;
    if (capacity > SIZE_MAX / sizeof(int32_t)) return -1;
    int32_t *tokens = (int32_t *)malloc(capacity * sizeof(int32_t));
    if (!tokens) return -1;
    int count = ck_tokenizer_encode(g_model->tokenizer, text, text_len,
                                    tokens, (int)capacity);
    free(tokens);
    return count;
}

/* Decode tokens back to text */
CK_EXPORT int ck_model_decode_tokens(const int32_t *ids, int num_ids, char *text, int max_len) {
    if (!g_model || !g_model->tokenizer || !ids || !text || max_len <= 0) return 0;
    return ck_tokenizer_decode(g_model->tokenizer, ids, num_ids, text, max_len);
}

/* Check if tokenizer is available */
CK_EXPORT int ck_model_has_tokenizer(void) {
    return (g_model && g_model->tokenizer) ? 1 : 0;
}

/* Check if raw text encoding is available. */
CK_EXPORT int ck_model_can_encode_text(void) {
    return (g_model && g_model->tokenizer) ? 1 : 0;
}

/* Get pointer to token buffer (for reading encoded tokens) */
CK_EXPORT const int32_t* ck_model_get_token_buffer(void) {
    return g_model ? (const int32_t*)(g_model->bump + A_TOKEN_IDS) : NULL;
}

/* Lookup single token by text (returns token ID or -1 if not found)
 * Uses DIRECT vocabulary lookup, not encoding.
 */
CK_EXPORT int32_t ck_model_lookup_token(const char *text) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    int32_t id = ck_tokenizer_lookup(g_model->tokenizer, text);
    if (id < 0) return -1;
    const char *token_str = ck_tokenizer_id_to_token(g_model->tokenizer, id);
    if (token_str && strcmp(token_str, text) == 0) {
        return id;
    }
    return -1;
}
""" + chat_contract_api
        }

    elif tokenizer_type == "rwkv_world_trie":
        # RWKV World tokenizers are GPT-2 ByteLevel vocabularies encoded with
        # greedy longest-match. There is no BOS, no pretokenizer, and no
        # normalization; id 0 is <|endoftext|>.
        unk_id = 0
        eos_id = 0
        pad_id = 0
        bos_id = -1
        if special_tokens:
            def _special_id(default: int, key: str) -> int:
                value = special_tokens.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
                return default

            unk_id = _special_id(unk_id, "unk_token_id")
            eos_id = _special_id(eos_id, "eos_token_id")
            pad_id = _special_id(pad_id, "pad_token_id")
            bos_id = -1
        return {
            "type": "rwkv_world_trie",
            "include": '#include "tokenizer/tokenizer.h"',
            "struct_field": "CKTokenizer *tokenizer;    /* RWKV World trie tokenizer */",
            "init": f"""
    /* Initialize RWKV World tokenizer from bump data */
    if (getenv("CK_DISABLE_TOKENIZER")) {{
        g_model->tokenizer = NULL;
    }} else {{
        g_model->tokenizer = ck_tokenizer_create(CK_TOKENIZER_RWKV_WORLD_TRIE);
        if (g_model->tokenizer) {{
            /* Enable the trie before load so the vocabulary is indexed. */
            ck_tokenizer_set_use_trie(g_model->tokenizer, true);
            ck_tokenizer_set_add_bos_eos(g_model->tokenizer, false, false);
            if (ck_tokenizer_load_binary(
                    g_model->tokenizer,
                    {vocab_size},
                    (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS),
                    (const char*)(g_model->bump + W_VOCAB_STRINGS),
                    0,  /* Greedy longest-match, no merge rules */
                    NULL) != 0) {{
                ck_tokenizer_free(g_model->tokenizer);
                g_model->tokenizer = NULL;
            }} else {{
                ck_tokenizer_set_special_ids(
                    g_model->tokenizer, {unk_id}, {bos_id}, {eos_id}, {pad_id}, -1);
            }}
        }}
    }}""",
            "free": """
    if (g_model->tokenizer) {
        ck_tokenizer_free(g_model->tokenizer);
        g_model->tokenizer = NULL;
    }""",
            "api_functions": """
/* ============================================================================
 * TOKENIZER API - Encode text to tokens using C tokenizer (RWKV World)
 * ============================================================================
 * Returns: number of tokens written to internal buffer
 * The tokens are written to the same buffer that prefill() reads from.
 * After encoding, call ck_model_prefill() with the returned count.
 */
CK_EXPORT int ck_model_encode_text(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    if (text_len < 0) {
        size_t inferred = strlen(text);
        if (inferred > INT32_MAX) return -1;
        text_len = (int)inferred;
    }
    if (text_len == 0) return 0;

    /* Encode directly into the token_ids buffer that prefill uses */
    int32_t *token_buf = (int32_t*)(g_model->bump + A_TOKEN_IDS);
    int max_tokens = MAX_SEQ_LEN;

    int num_tokens = ck_tokenizer_encode(
        g_model->tokenizer,
        text,
        text_len,
        token_buf,
        max_tokens
    );

    return num_tokens;
}

CK_EXPORT int ck_model_count_text_tokens(const char *text, int text_len) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    if (text_len < 0) {
        size_t inferred = strlen(text);
        if (inferred > INT32_MAX - 1) return -1;
        text_len = (int)inferred;
    }
    if (text_len == 0) return 0;
    /* Each source byte becomes at most one token, so text_len plus the
     * terminator bounds the complete output. */
    if (text_len > INT32_MAX - 1) return -1;
    size_t capacity = (size_t)text_len + 1;
    if (capacity > SIZE_MAX / sizeof(int32_t)) return -1;
    int32_t *tokens = (int32_t *)malloc(capacity * sizeof(int32_t));
    if (!tokens) return -1;
    int count = ck_tokenizer_encode(g_model->tokenizer, text, text_len,
                                    tokens, (int)capacity);
    free(tokens);
    return count;
}

/* Decode tokens back to text */
CK_EXPORT int ck_model_decode_tokens(const int32_t *ids, int num_ids, char *text, int max_len) {
    if (!g_model || !g_model->tokenizer || !ids || !text || max_len <= 0) return 0;
    return ck_tokenizer_decode(g_model->tokenizer, ids, num_ids, text, max_len);
}

/* Check if tokenizer is available */
CK_EXPORT int ck_model_has_tokenizer(void) {
    return (g_model && g_model->tokenizer) ? 1 : 0;
}

/* Check if raw text encoding is available. */
CK_EXPORT int ck_model_can_encode_text(void) {
    return (g_model && g_model->tokenizer) ? 1 : 0;
}

/* Get pointer to token buffer (for reading encoded tokens) */
CK_EXPORT const int32_t* ck_model_get_token_buffer(void) {
    return g_model ? (const int32_t*)(g_model->bump + A_TOKEN_IDS) : NULL;
}

/* Lookup single token by text (returns token ID or -1 if not found)
 * Uses DIRECT vocabulary lookup, not encoding.
 */
CK_EXPORT int32_t ck_model_lookup_token(const char *text) {
    if (!g_model || !g_model->tokenizer || !text) return -1;
    return ck_tokenizer_lookup(g_model->tokenizer, text);
}
""" + chat_contract_api
        }

    # Unknown tokenizer type
    return None


def generate_init_ops(manifest: Dict, config: Dict) -> List[Dict]:
    """
    Generate initialization ops based on model config and template flags.

    Returns list of init ops in IR1 format:
        {
            "op_id": 0,
            "kernel": "rope_precompute_cache",
            "op": "rope_init",
            "section": "init",
            "layer": -1,
            "instance": 0,
            "params": {...},
            "outputs": {...}
        }
    """
    config = _normalize_manifest_config(config)
    init_ops = []
    op_id = 0

    template = manifest.get("template", {})
    flags = template.get("flags", {})
    template_kernels = template.get("kernels", {}) if isinstance(template.get("kernels"), dict) else {}
    kernel_call_abis = load_kernel_call_abis(legacy_bindings={})

    # ═══════════════════════════════════════════════════════════
    # ROPE INIT: Precompute cos/sin tables if model uses RoPE
    # ═══════════════════════════════════════════════════════════
    rope_type = flags.get("rope", None)
    if rope_type in ("rope", "rope_qk", "partial_rope_concat", "partial_pairwise_concat", True):
        # Get config values
        rope_theta = config["rope_theta"]
        rotary_dim_key = str(flags.get("rope_cache_rotary_dim_config_key") or "").strip()
        if rotary_dim_key:
            if rotary_dim_key not in config:
                raise RuntimeError(
                    "rope cache rotary-dimension config key is missing: "
                    f"{rotary_dim_key!r}"
                )
            rotary_dim = int(config.get(rotary_dim_key) or config["rotary_dim"])
        else:
            rotary_dim = int(
                config.get("max_rotary_dim", config["rotary_dim"])
                or config["rotary_dim"]
            )
        head_dim = max(int(config["head_dim"]), rotary_dim)
        max_seq_len = config["context_length"]

        if max_seq_len > config.get("attention_temperature_context_limit", max_seq_len):
            raise ValueError("context requires position-dependent attention temperature scaling")

        # RoPE scaling (for extended context models like Llama 3.1)
        rope_scaling_type = config["rope_scaling_type"]
        rope_scaling_factor = config["rope_scaling_factor"]
        rope_layout = config.get("rope_layout", "")
        rope_original_context_length = config.get("rope_original_context_length", max_seq_len)
        rope_beta_fast = config.get("rope_beta_fast", 0.0)
        rope_beta_slow = config.get("rope_beta_slow", 0.0)
        rope_attn_factor = config.get("rope_attn_factor", 1.0)

        rope_init_kernel = template_kernels.get("rope_init", "rope_precompute_cache")
        factors = config.get("rope_freq_factors")
        if factors is not None:
            if max_seq_len > config.get("rope_factor_context_limit", max_seq_len):
                raise ValueError("requested context requires long RoPE scaling")
            rope_init_kernel = template_kernels["rope_init_factored"]
        rope_init_abi = kernel_call_abis.get(rope_init_kernel, {})
        rope_init_op = str(rope_init_abi.get("op") or "rope_init")
        rope_init_params = {
            "max_seq_len": {"source": "dim:max_seq_len", "value": max_seq_len},
            "head_dim": {"source": "dim:head_dim", "value": head_dim},
            "base": {"source": "config:rope_theta", "value": rope_theta},
            "freq_base": {"source": "config:rope_theta", "value": rope_theta},
            "factor": {"source": "config:rope_scaling_factor", "value": rope_scaling_factor},
            "original_context": {
                "source": "config:rope_original_context_length",
                "value": rope_original_context_length,
            },
            "beta_fast": {"source": "config:rope_beta_fast", "value": rope_beta_fast},
            "beta_slow": {"source": "config:rope_beta_slow", "value": rope_beta_slow},
            "mscale": {
                "source": "config:rope_mscale",
                "value": float(config.get("rope_mscale", 1.0)),
            },
            "mscale_all_dim": {
                "source": "config:rope_mscale_all_dim",
                "value": float(config.get("rope_mscale_all_dim", 1.0)),
            },
        }
        if factors is not None:
            rope_init_params["freq_factors"] = {"source": "config:rope_freq_factors", "value": factors}
        if rope_init_kernel != "rope_precompute_cache_split":
            rope_init_params["rotary_dim"] = {"source": "dim:rotary_dim", "value": rotary_dim}
            rope_init_params["scaling_type"] = {"source": "config:rope_scaling_type", "value": rope_scaling_type}
            rope_init_params["scaling_factor"] = {"source": "config:rope_scaling_factor", "value": rope_scaling_factor}

        init_ops.append({
            "op_id": op_id,
            "kernel": rope_init_kernel,
            "op": rope_init_op,
            "section": "init",
            "layer": -1,
            "instance": 0,
            "dataflow": {
                "inputs": {},  # No inputs - pure computation from config
                "outputs": {
                    "cos_cache": {"dtype": "fp32", "buffer": "rope_cache"},
                    "sin_cache": {"dtype": "fp32", "buffer": "rope_cache"},
                }
            },
            "params": rope_init_params,
            "config": {
                "rope_theta": rope_theta,
                "rotary_dim": rotary_dim,
                "rope_scaling_type": rope_scaling_type,
                "rope_scaling_factor": rope_scaling_factor,
                "rope_layout": rope_layout,
                "rope_original_context_length": rope_original_context_length,
                "rope_beta_fast": rope_beta_fast,
                "rope_beta_slow": rope_beta_slow,
                "rope_attn_factor": rope_attn_factor,
            },
            "notes": f"RoPE cache init: theta={rope_theta}, rotary_dim={rotary_dim}, scaling={rope_scaling_type}/{rope_scaling_factor}, max_seq={max_seq_len}"
        })
        op_id += 1

    # ═══════════════════════════════════════════════════════════
    # TOKENIZER INIT: Load tokenizer from bump data
    # ═══════════════════════════════════════════════════════════
    # Prefer the explicit tokenizer contract emitted during conversion. Falling
    # back to template flags keeps older manifests working.
    tokenizer_contract = _resolve_tokenizer_contract(template, config, manifest)
    tokenizer_type = str(tokenizer_contract.get("tokenizer_type") or "").strip().lower() or None

    # Check if vocab data is in manifest (entries list, not weights dict)
    entries = manifest.get("entries", [])
    entry_names = {e.get("name") for e in entries}
    has_vocab = all(k in entry_names for k in ["vocab_offsets", "vocab_strings", "vocab_merges"])

    if has_vocab and tokenizer_type:
        vocab_size = config.get("vocab_size", 151936)
        special_tokens = manifest.get("special_tokens", {}) or {}
        # Build entry lookup dict
        entry_by_name = {e.get("name"): e for e in entries}
        vocab_offsets_info = entry_by_name.get("vocab_offsets", {})
        vocab_strings_info = entry_by_name.get("vocab_strings", {})
        vocab_merges_info = entry_by_name.get("vocab_merges", {})
        vocab_scores_info = entry_by_name.get("vocab_scores", {})
        vocab_types_info = entry_by_name.get("vocab_types", {})
        if tokenizer_type == "bpe" and vocab_types_info:
            if vocab_types_info.get("dtype") != "u8" or vocab_types_info.get("size") != vocab_size:
                raise ValueError("BPE vocab_types must contain one u8 entry per vocabulary token")

        # Calculate number of merges from size (each merge is 3 int32s = 12 bytes)
        merges_size = vocab_merges_info.get("size", 0)
        num_merges = merges_size // 12  # 3 * sizeof(int32_t)

        # Generate tokenizer-specific c_code based on type from template
        explicit_chat_contract = config.get("chat_contract") if isinstance(config.get("chat_contract"), dict) else None
        if explicit_chat_contract is None:
            template_contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
            explicit_chat_contract = (
                template_contract.get("chat_contract")
                if isinstance(template_contract.get("chat_contract"), dict)
                else None
            )

        c_code = _generate_tokenizer_c_code(
            tokenizer_type,
            vocab_size,
            num_merges,
            special_tokens,
            chat_contract=explicit_chat_contract,
            tokenizer_contract=tokenizer_contract,
            has_vocab_types=bool(vocab_types_info),
        )

        if c_code:
            # Build inputs dict - include scores/types if available (for SPM)
            inputs = {
                "vocab_offsets": {"dtype": "i32", "source": "weight:vocab_offsets"},
                "vocab_strings": {"dtype": "u8", "source": "weight:vocab_strings"},
            }
            # Add vocab_merges for BPE
            if "vocab_merges" in entry_names:
                inputs["vocab_merges"] = {"dtype": "i32", "source": "weight:vocab_merges"}
            # Add vocab_scores for SPM
            if "vocab_scores" in entry_names:
                inputs["vocab_scores"] = {"dtype": "f32", "source": "weight:vocab_scores"}
            # Add vocab_types for SPM
            if "vocab_types" in entry_names:
                inputs["vocab_types"] = {"dtype": "u8", "source": "weight:vocab_types"}

            init_ops.append({
                "op_id": op_id,
                "kernel": f"tokenizer_{tokenizer_type}_init",
                "op": "tokenizer_init",
                "section": "init",
                "layer": -1,
                "instance": 0,
                "dataflow": {
                    "inputs": inputs,
                    "outputs": {}
                },
                "params": {
                    "vocab_size": {"source": "config:vocab_size", "value": vocab_size},
                    "num_merges": {"source": "computed", "value": num_merges},
                },
                "c_code": c_code,
                "notes": f"{tokenizer_type.upper()} tokenizer init: vocab_size={vocab_size}, num_merges={num_merges}"
            })
            op_id += 1

    # ═══════════════════════════════════════════════════════════
    # FUTURE: Add other init ops here
    # ═══════════════════════════════════════════════════════════
    # Examples:
    #   - ALiBi slope computation (for models using ALiBi instead of RoPE)
    #   - Learned positional embedding init
    #   - Custom attention bias init

    return init_ops


def generate_init_ir(manifest: Dict, config: Dict) -> Dict:
    """
    Generate the complete init IR (init.json) with all initialization ops.

    Returns:
        {
            "format": "ir1-init-v7",
            "version": 1,
            "config": {...},
            "special_tokens": {...},  # EOS, BOS, etc. from GGUF
            "ops": [...]
        }
    """
    config = _normalize_manifest_config(config)
    init_ops = generate_init_ops(manifest, config)

    # Extract special tokens from manifest for propagation to generated code
    # These come from GGUF metadata (tokenizer.ggml.eos_token_id, etc.)
    special_tokens = manifest.get("special_tokens", {})

    return {
        "format": "ir1-init-v7",
        "version": 1,
        "description": "Model initialization ops (run once at load time)",
        "config": {
            "model": config.get("model", "unknown"),
            "rope_theta": config["rope_theta"],
            "rotary_dim": config["rotary_dim"],
            "rope_scaling_type": config["rope_scaling_type"],
            "rope_scaling_factor": config["rope_scaling_factor"],
            "head_dim": config["head_dim"],
            "max_seq_len": config["context_length"],
            "num_heads": config.get("num_heads", 0),
            "num_kv_heads": config.get("num_kv_heads", 0),
        },
        # Special tokens from GGUF - used by orchestrator for EOS detection
        "special_tokens": special_tokens if special_tokens else None,
        "ops": init_ops,
        "stats": {
            "total_ops": len(init_ops),
            "has_rope_init": any(
                op["op"] in {"rope_init", "yarn_rope_init"} for op in init_ops
            ),
        }
    }
