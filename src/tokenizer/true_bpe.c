/*
 * True BPE (Byte-Pair Encoding) Tokenizer  [v4 - correctness complete, optimization pending]
 *
 * Implements the actual BPE algorithm used by GPT-2, LLaMA, Qwen, etc.
 * Unlike greedy longest-match, this applies merge rules in priority order.
 * Achieves 100% token-exact parity with HuggingFace (8/8 tests passing).
 *
 * Algorithm:
 * 1. Split text into initial tokens (characters or bytes)
 * 2. Find the highest-priority merge that can be applied
 * 3. Apply that merge (combine two adjacent tokens into one)
 * 4. Repeat until no more merges possible
 * 5. Look up final tokens in vocabulary to get IDs
 *
 * Data Structures:
 * - Vocabulary: token string -> token ID (hash table, FNV-1a, 65K buckets)
 * - Merge rules: (left_id, right_id) -> (merged_id, priority) (hash table, MurmurHash3, 65K buckets)
 * - Token list: dynamic array for the working token sequence
 *
 * TODO: Performance optimizations (correctness is done, these are for throughput):
 *
 *   1. Arena allocator for token strings
 *      - token_list_append() and token_list_merge_at() malloc/free per token string
 *      - Replace with scratch arena (~64KB) on CKTrueBPE struct, reset per encode_chunk()
 *      - Strings only live for one encode call, so arena lifetime matches perfectly
 *
 *   2. Linked list instead of array shift in merge loop
 *      - token_list_merge_at() shifts entire tail array left by 1: O(n) per merge
 *      - Use doubly-linked list of nodes (allocated from arena): O(1) per merge
 *      - Store only token ID per node, use id_to_token[] for string when needed
 *
 *   3. Priority queue for find_best_merge()
 *      - Currently rescans ALL adjacent pairs every iteration: O(n) per merge
 *      - Total merge loop is O(n * m) where m = merges applied
 *      - Use min-heap of candidate merges, pop best, re-insert affected neighbors
 *      - Would reduce to O(n log n) total
 *
 *   4. Eliminate redundant string storage
 *      - CKBPEToken stores both .str (malloc'd) and .id
 *      - After initial char->ID lookup, only IDs needed for merge lookup
 *      - Use id_to_token[merged_id] to get string when constructing merged tokens
 *
 *   Current profile: tokenizer runs 2x per prompt (not per token), so these
 *   matter for batch tokenization / server use / 32K+ context, not for
 *   interactive chat where GEMM kernels dominate at 57% of compute.
 *
 * By Anthony Shivakumar
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>

#include "tokenizer/true_bpe.h"

/* ═══════════════════════════════════════════════════════════════════════════════
 * Constants
 * ═══════════════════════════════════════════════════════════════════════════════ */

#define MERGE_HASH_SIZE 65536      /* Size of merge lookup hash table */
#define INITIAL_TOKEN_CAPACITY 256 /* Initial capacity for token list */
#define MAX_TOKEN_LEN 128          /* Maximum length of a single token string */

/* ═══════════════════════════════════════════════════════════════════════════════
 * Data Structures
 * ═══════════════════════════════════════════════════════════════════════════════ */

/* A single merge rule */
typedef struct {
    int32_t left_id;      /* Left token ID */
    int32_t right_id;     /* Right token ID */
    int32_t merged_id;    /* Resulting merged token ID */
    int32_t priority;     /* Lower = higher priority (applied first) */
} CKBPEMerge;

/* Hash table entry for merge lookup */
typedef struct CKMergeEntry {
    uint64_t key;                /* Hash key: (left_id << 32) | right_id */
    CKBPEMerge merge;            /* The merge rule */
    struct CKMergeEntry *next;   /* Chain for collision handling */
} CKMergeEntry;

/* Merge lookup hash table */
typedef struct {
    CKMergeEntry **buckets;
    size_t num_buckets;
    size_t num_entries;
} CKMergeTable;

/* A working token during BPE encoding */
typedef struct {
    char *str;           /* Token string */
    int32_t id;          /* Token ID (-1 if not yet looked up) */
    uint16_t len;        /* String length */
    bool is_merged;      /* True if this is result of a merge */
} CKBPEToken;

/* Dynamic token list for BPE processing */
typedef struct {
    CKBPEToken *tokens;
    size_t count;
    size_t capacity;
} CKBPETokenList;

/* Special token entry for pre-BPE matching */
typedef struct {
    char *token;      /* Token string to match */
    int32_t id;       /* Token ID to output */
    int len;          /* Length of token string (for faster matching) */
} CKSpecialToken;

/* Main True BPE tokenizer structure */
struct CKTrueBPE {
    /* Vocabulary: token string -> token ID */
    CKTokenizerHashTable *vocab;

    /* Reverse vocabulary: token ID -> token string */
    char **id_to_token;
    size_t vocab_size;
    size_t vocab_capacity;

    /* Merge rules: (left_id, right_id) -> merged_id with priority */
    CKMergeTable *merges;
    int32_t num_merges;

    /* Special token IDs */
    int32_t unk_id;
    int32_t bos_id;
    int32_t eos_id;
    int32_t pad_id;

    /* Special tokens to match before BPE (sorted by length, longest first) */
    CKSpecialToken *special_tokens;
    unsigned char special_first[256];
    int num_special_tokens;
    size_t special_tokens_capacity;

    /* Configuration */
    CKBPEConfig config;
    bool suppress_dummy_prefix;

    /* String buffer for token operations */
    char *str_buffer;
    size_t str_buffer_size;
};

/* ═══════════════════════════════════════════════════════════════════════════════
 * Merge Table Operations
 * ═══════════════════════════════════════════════════════════════════════════════ */

static uint64_t merge_key(int32_t left_id, int32_t right_id) {
    return ((uint64_t)left_id << 32) | (uint32_t)right_id;
}

static size_t merge_hash(uint64_t key, size_t num_buckets) {
    /* Simple hash mixing */
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key % num_buckets;
}

static CKMergeTable *merge_table_create(size_t num_buckets) {
    CKMergeTable *table = (CKMergeTable *)malloc(sizeof(CKMergeTable));
    if (!table) return NULL;

    table->buckets = (CKMergeEntry **)calloc(num_buckets, sizeof(CKMergeEntry *));
    if (!table->buckets) {
        free(table);
        return NULL;
    }

    table->num_buckets = num_buckets;
    table->num_entries = 0;
    return table;
}

static void merge_table_free(CKMergeTable *table) {
    if (!table) return;

    for (size_t i = 0; i < table->num_buckets; i++) {
        CKMergeEntry *entry = table->buckets[i];
        while (entry) {
            CKMergeEntry *next = entry->next;
            free(entry);
            entry = next;
        }
    }

    free(table->buckets);
    free(table);
}

static int merge_table_insert(CKMergeTable *table, const CKBPEMerge *merge) {
    uint64_t key = merge_key(merge->left_id, merge->right_id);
    size_t bucket = merge_hash(key, table->num_buckets);

    /* Check if already exists */
    CKMergeEntry *entry = table->buckets[bucket];
    while (entry) {
        if (entry->key == key) {
            /* Update existing */
            entry->merge = *merge;
            return 0;
        }
        entry = entry->next;
    }

    /* Create new entry */
    entry = (CKMergeEntry *)malloc(sizeof(CKMergeEntry));
    if (!entry) return -1;

    entry->key = key;
    entry->merge = *merge;
    entry->next = table->buckets[bucket];
    table->buckets[bucket] = entry;
    table->num_entries++;

    return 0;
}

static const CKBPEMerge *merge_table_lookup(const CKMergeTable *table, int32_t left_id, int32_t right_id) {
    uint64_t key = merge_key(left_id, right_id);
    size_t bucket = merge_hash(key, table->num_buckets);

    CKMergeEntry *entry = table->buckets[bucket];
    while (entry) {
        if (entry->key == key) {
            return &entry->merge;
        }
        entry = entry->next;
    }

    return NULL;
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Token List Operations
 * ═══════════════════════════════════════════════════════════════════════════════ */

static CKBPETokenList *token_list_create(size_t initial_capacity) {
    CKBPETokenList *list = (CKBPETokenList *)malloc(sizeof(CKBPETokenList));
    if (!list) return NULL;

    list->tokens = (CKBPEToken *)calloc(initial_capacity, sizeof(CKBPEToken));
    if (!list->tokens) {
        free(list);
        return NULL;
    }

    list->count = 0;
    list->capacity = initial_capacity;
    return list;
}

static void token_list_free(CKBPETokenList *list) {
    if (!list) return;

    for (size_t i = 0; i < list->count; i++) {
        if (list->tokens[i].str) {
            free(list->tokens[i].str);
        }
    }

    free(list->tokens);
    free(list);
}

static void token_list_clear(CKBPETokenList *list) {
    for (size_t i = 0; i < list->count; i++) {
        if (list->tokens[i].str) {
            free(list->tokens[i].str);
            list->tokens[i].str = NULL;
        }
    }
    list->count = 0;
}

static int token_list_append(CKBPETokenList *list, const char *str, size_t len, int32_t id) {
    if (list->count >= list->capacity) {
        size_t new_cap = list->capacity * 2;
        CKBPEToken *new_tokens = (CKBPEToken *)realloc(list->tokens, new_cap * sizeof(CKBPEToken));
        if (!new_tokens) return -1;
        list->tokens = new_tokens;
        list->capacity = new_cap;
        /* Zero new entries */
        memset(list->tokens + list->count, 0, (new_cap - list->count) * sizeof(CKBPEToken));
    }

    CKBPEToken *tok = &list->tokens[list->count];
    tok->str = (char *)malloc(len + 1);
    if (!tok->str) return -1;

    memcpy(tok->str, str, len);
    tok->str[len] = '\0';
    tok->len = (uint16_t)len;
    tok->id = id;
    tok->is_merged = false;

    list->count++;
    return 0;
}

/* Merge tokens at positions i and i+1 into a single token */
static int token_list_merge_at(CKBPETokenList *list, size_t pos, const char *merged_str, size_t merged_len, int32_t merged_id) {
    if (pos + 1 >= list->count) return -1;

    /* Free old strings */
    free(list->tokens[pos].str);
    free(list->tokens[pos + 1].str);

    /* Create merged token */
    list->tokens[pos].str = (char *)malloc(merged_len + 1);
    if (!list->tokens[pos].str) return -1;

    memcpy(list->tokens[pos].str, merged_str, merged_len);
    list->tokens[pos].str[merged_len] = '\0';
    list->tokens[pos].len = (uint16_t)merged_len;
    list->tokens[pos].id = merged_id;
    list->tokens[pos].is_merged = true;

    /* Shift remaining tokens left */
    for (size_t i = pos + 1; i < list->count - 1; i++) {
        list->tokens[i] = list->tokens[i + 1];
    }
    list->count--;

    /* Clear the now-unused last slot */
    list->tokens[list->count].str = NULL;

    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * True BPE Tokenizer API
 * ═══════════════════════════════════════════════════════════════════════════════ */

CKTrueBPE *ck_true_bpe_create(void) {
    CKTrueBPE *bpe = (CKTrueBPE *)calloc(1, sizeof(CKTrueBPE));
    if (!bpe) return NULL;

    /* Create vocabulary hash table */
    bpe->vocab = ck_tokenizer_hash_table_create(CK_TOKENIZER_HT_BUCKETS_LARGE);
    if (!bpe->vocab) {
        free(bpe);
        return NULL;
    }

    /* Create merge table */
    bpe->merges = merge_table_create(MERGE_HASH_SIZE);
    if (!bpe->merges) {
        ck_tokenizer_hash_table_free(bpe->vocab, true);
        free(bpe);
        return NULL;
    }

    /* Initialize reverse vocabulary */
    bpe->vocab_capacity = 4096;
    bpe->id_to_token = (char **)calloc(bpe->vocab_capacity, sizeof(char *));
    if (!bpe->id_to_token) {
        merge_table_free(bpe->merges);
        ck_tokenizer_hash_table_free(bpe->vocab, true);
        free(bpe);
        return NULL;
    }

    /* String buffer for token operations */
    bpe->str_buffer_size = 4096;
    bpe->str_buffer = (char *)malloc(bpe->str_buffer_size);
    if (!bpe->str_buffer) {
        free(bpe->id_to_token);
        merge_table_free(bpe->merges);
        ck_tokenizer_hash_table_free(bpe->vocab, true);
        free(bpe);
        return NULL;
    }

    /* Default special token IDs */
    bpe->unk_id = 0;
    bpe->bos_id = -1;
    bpe->eos_id = -1;
    bpe->pad_id = -1;

    /* Special tokens grow with the publisher vocabulary's declared types. */
    bpe->num_special_tokens = 0;
    bpe->special_tokens = NULL;
    bpe->special_tokens_capacity = 0;

    /* Default config */
    bpe->config.add_bos = false;
    bpe->config.add_eos = false;
    bpe->config.byte_fallback = true;
    bpe->config.space_prefix_style = CK_SPACE_PREFIX_AUTO;
    bpe->config.pretokenizer = CK_BPE_PRETOKENIZER_GPT2;

    return bpe;
}

void ck_true_bpe_free(CKTrueBPE *bpe) {
    if (!bpe) return;

    if (bpe->vocab) {
        ck_tokenizer_hash_table_free(bpe->vocab, true);
    }

    if (bpe->merges) {
        merge_table_free(bpe->merges);
    }

    if (bpe->id_to_token) {
        for (size_t i = 0; i < bpe->vocab_size; i++) {
            if (bpe->id_to_token[i]) {
                free(bpe->id_to_token[i]);
            }
        }
        free(bpe->id_to_token);
    }

    if (bpe->str_buffer) {
        free(bpe->str_buffer);
    }

    /* Free special tokens */
    for (int i = 0; i < bpe->num_special_tokens; i++) {
        if (bpe->special_tokens[i].token) {
            free(bpe->special_tokens[i].token);
        }
    }
    free(bpe->special_tokens);

    free(bpe);
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Vocabulary Management
 * ═══════════════════════════════════════════════════════════════════════════════ */

/* Token info stored in vocab hash table */
typedef struct {
    int32_t id;
    float score;
} BPETokenInfo;

int ck_true_bpe_add_token(CKTrueBPE *bpe, const char *token, int32_t id, float score) {
    if (!bpe || !token) return -1;

    /* Ensure reverse vocab has space */
    if (id >= (int32_t)bpe->vocab_capacity) {
        size_t new_cap = bpe->vocab_capacity * 2;
        while (new_cap <= (size_t)id) new_cap *= 2;

        char **new_array = (char **)realloc(bpe->id_to_token, new_cap * sizeof(char *));
        if (!new_array) return -1;

        memset(new_array + bpe->vocab_capacity, 0, (new_cap - bpe->vocab_capacity) * sizeof(char *));
        bpe->id_to_token = new_array;
        bpe->vocab_capacity = new_cap;
    }

    /* Check if token exists */
    BPETokenInfo *existing = (BPETokenInfo *)ck_tokenizer_hash_table_lookup(bpe->vocab, token);
    if (existing) {
        existing->id = id;
        existing->score = score;
        if (bpe->id_to_token[id]) free(bpe->id_to_token[id]);
        bpe->id_to_token[id] = strdup(token);
        return 0;
    }

    /* Create new token info */
    BPETokenInfo *info = (BPETokenInfo *)malloc(sizeof(BPETokenInfo));
    if (!info) return -1;

    info->id = id;
    info->score = score;

    if (ck_tokenizer_hash_table_insert(bpe->vocab, token, info) != 0) {
        free(info);
        return -1;
    }

    if (id >= (int32_t)bpe->vocab_size) {
        bpe->vocab_size = id + 1;
    }

    if (bpe->id_to_token[id]) free(bpe->id_to_token[id]);
    bpe->id_to_token[id] = strdup(token);

    return 0;
}

int ck_true_bpe_add_merge(CKTrueBPE *bpe, int32_t left_id, int32_t right_id, int32_t merged_id, int32_t priority) {
    if (!bpe) return -1;

    CKBPEMerge merge = {
        .left_id = left_id,
        .right_id = right_id,
        .merged_id = merged_id,
        .priority = priority
    };

    int ret = merge_table_insert(bpe->merges, &merge);
    if (ret == 0) {
        bpe->num_merges++;
    }
    return ret;
}

int ck_true_bpe_add_merge_by_tokens(CKTrueBPE *bpe, const char *left, const char *right, int32_t priority) {
    if (!bpe || !left || !right) return -1;

    /* Look up token IDs */
    BPETokenInfo *left_info = (BPETokenInfo *)ck_tokenizer_hash_table_lookup(bpe->vocab, left);
    BPETokenInfo *right_info = (BPETokenInfo *)ck_tokenizer_hash_table_lookup(bpe->vocab, right);

    if (!left_info || !right_info) {
        return -1;  /* Tokens not in vocabulary */
    }

    /* Create merged token string */
    size_t left_len = strlen(left);
    size_t right_len = strlen(right);
    size_t merged_len = left_len + right_len;

    if (merged_len >= bpe->str_buffer_size) {
        return -1;  /* Too long */
    }

    memcpy(bpe->str_buffer, left, left_len);
    memcpy(bpe->str_buffer + left_len, right, right_len);
    bpe->str_buffer[merged_len] = '\0';

    /* Look up or create merged token */
    BPETokenInfo *merged_info = (BPETokenInfo *)ck_tokenizer_hash_table_lookup(bpe->vocab, bpe->str_buffer);
    int32_t merged_id;

    if (merged_info) {
        merged_id = merged_info->id;
    } else {
        /* Merged token should already exist in vocabulary */
        return -1;
    }

    return ck_true_bpe_add_merge(bpe, left_info->id, right_info->id, merged_id, priority);
}

void ck_true_bpe_set_special_ids(CKTrueBPE *bpe, int32_t unk, int32_t bos, int32_t eos, int32_t pad) {
    if (!bpe) return;
    bpe->unk_id = unk;
    bpe->bos_id = bos;
    bpe->eos_id = eos;
    bpe->pad_id = pad;
}

void ck_true_bpe_set_config(CKTrueBPE *bpe, const CKBPEConfig *config) {
    if (!bpe || !config) return;
    bpe->config = *config;
}

void ck_true_bpe_set_suppress_dummy_prefix(CKTrueBPE *bpe, bool suppress) {
    if (bpe) bpe->suppress_dummy_prefix = suppress;
}

static int reserve_special_tokens(CKTrueBPE *bpe, size_t needed) {
    if (!bpe || needed > INT_MAX || needed > SIZE_MAX / sizeof(CKSpecialToken)) return -1;
    if (needed <= bpe->special_tokens_capacity) return 0;
    size_t capacity = bpe->special_tokens_capacity ? bpe->special_tokens_capacity : 32;
    while (capacity < needed) {
        if (capacity > INT_MAX / 2) {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    CKSpecialToken *items = realloc(bpe->special_tokens, capacity * sizeof(*items));
    if (!items) return -1;
    bpe->special_tokens = items;
    bpe->special_tokens_capacity = capacity;
    return 0;
}

int ck_true_bpe_add_special_token(CKTrueBPE *bpe, const char *token, int32_t id) {
    if (!bpe || !token || id < 0) return -1;

    int token_len = (int)strlen(token);
    if (token_len == 0) return -1;

    /* Check if already exists */
    for (int i = 0; i < bpe->num_special_tokens; i++) {
        if (bpe->special_tokens[i].token &&
            strcmp(bpe->special_tokens[i].token, token) == 0) {
            /* Update ID for existing token */
            bpe->special_tokens[i].id = id;
            return 0;
        }
    }
    if (reserve_special_tokens(bpe, (size_t)bpe->num_special_tokens + 1) != 0) return -1;

    char *copy = strdup(token);
    if (!copy) return -1;

    /* Find insertion point (keep sorted by length, longest first) */
    int insert_idx = bpe->num_special_tokens;
    for (int i = 0; i < bpe->num_special_tokens; i++) {
        if (token_len > bpe->special_tokens[i].len) {
            insert_idx = i;
            break;
        }
    }

    /* Shift existing entries down */
    for (int i = bpe->num_special_tokens; i > insert_idx; i--) {
        bpe->special_tokens[i] = bpe->special_tokens[i - 1];
    }

    /* Insert new entry */
    bpe->special_first[(unsigned char)token[0]] = 1;
    bpe->special_tokens[insert_idx].token = copy;
    bpe->special_tokens[insert_idx].id = id;
    bpe->special_tokens[insert_idx].len = token_len;
    bpe->num_special_tokens++;

    return 0;
}

int ck_true_bpe_load_binary(CKTrueBPE *bpe,
                            int vocab_size,
                            const int32_t *offsets,
                            const char *strings,
                            int num_merges,
                            const int32_t *merges) {
    if (!bpe || !offsets || !strings || vocab_size <= 0) return -1;

    for (int i = 0; i < vocab_size; i++) {
        const char *token = strings + offsets[i];
        if (ck_true_bpe_add_token(bpe, token, i, 0.0f) != 0) {
            return -1;
        }
    }

    if (merges && num_merges > 0) {
        for (int i = 0; i < num_merges; i++) {
            int32_t left = merges[i * 3 + 0];
            int32_t right = merges[i * 3 + 1];
            int32_t merged = merges[i * 3 + 2];
            if (left < 0 || right < 0 || merged < 0) {
                continue;
            }
            if (ck_true_bpe_add_merge(bpe, left, right, merged, i) != 0) {
                return -1;
            }
        }
    }

    return 0;
}

int ck_true_bpe_register_token_types(CKTrueBPE *bpe,
                                     const uint8_t *types,
                                     size_t count) {
    if (!bpe || !types || count != bpe->vocab_size) return -1;
    size_t needed = 0;
    for (size_t id = 0; id < count; id++) {
        if (types[id] != 3 && types[id] != 4) continue;
        const char *token = bpe->id_to_token[id];
        if (!token || !*token) return -1;
        needed++;
    }
    if (needed > (size_t)INT_MAX - (size_t)bpe->num_special_tokens ||
        reserve_special_tokens(bpe, needed + (size_t)bpe->num_special_tokens) != 0) return -1;
    for (size_t id = 0; id < count; id++) {
        if (types[id] != 3 && types[id] != 4) continue;
        if (ck_true_bpe_add_special_token(bpe, bpe->id_to_token[id], (int32_t)id) != 0) return -1;
    }
    return 0;
}

static int32_t lookup_token_exact(const CKTrueBPE *bpe, const char *token) {
    if (!bpe || !token) return -1;
    BPETokenInfo *info = (BPETokenInfo *)ck_tokenizer_hash_table_lookup(bpe->vocab, token);
    return info ? info->id : -1;
}

int32_t ck_true_bpe_lookup(const CKTrueBPE *bpe, const char *token) {
    int32_t id = lookup_token_exact(bpe, token);
    if (id >= 0) return id;
    return bpe ? bpe->unk_id : -1;
}

const char *ck_true_bpe_id_to_token(const CKTrueBPE *bpe, int32_t id) {
    if (!bpe || id < 0 || id >= (int32_t)bpe->vocab_size) return NULL;
    return bpe->id_to_token[id];
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Space Prefix Detection
 * ═══════════════════════════════════════════════════════════════════════════════ */

CKSpacePrefixStyle ck_true_bpe_detect_space_style(CKTrueBPE *bpe) {
    if (!bpe) return CK_SPACE_PREFIX_GPT2;

    if (bpe->config.space_prefix_style != CK_SPACE_PREFIX_AUTO) {
        return bpe->config.space_prefix_style;
    }

    /* Count tokens starting with each style */
    int gpt2_count = 0;  /* Ġ (0xC4 0xA0) */
    int spm_count = 0;   /* ▁ (0xE2 0x96 0x81) */

    for (size_t i = 0; i < bpe->vocab_size; i++) {
        const char *token = bpe->id_to_token[i];
        if (!token) continue;

        unsigned char c0 = (unsigned char)token[0];
        unsigned char c1 = (unsigned char)token[1];

        if (c0 == 0xC4 && c1 == 0xA0) {
            gpt2_count++;
        } else if (c0 == 0xE2 && c1 == 0x96 && (unsigned char)token[2] == 0x81) {
            spm_count++;
        }
    }

    CKSpacePrefixStyle detected;
    if (spm_count > gpt2_count * 2 && spm_count > 0) {
        detected = CK_SPACE_PREFIX_SPM;
    } else if (gpt2_count > 0) {
        detected = CK_SPACE_PREFIX_GPT2;
    } else {
        /* No Ġ/▁ markers found: treat vocab as ASCII identity BPE. */
        detected = CK_SPACE_PREFIX_ASCII;
    }
    bpe->config.space_prefix_style = detected;

    return detected;
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * True BPE Encoding
 * ═══════════════════════════════════════════════════════════════════════════════ */

/*
 * GPT-2 Byte-Level BPE Character Mapping
 *
 * GPT-2 uses a byte-level encoding where certain bytes are mapped to
 * special Unicode characters to avoid issues with control characters:
 *
 * - Space (0x20) → Ġ (U+0120, bytes 0xC4 0xA0)
 * - Newline (0x0A) → Ċ (U+010A, bytes 0xC4 0x8A)
 * - Tab (0x09) → ĉ (U+0109, bytes 0xC4 0x89)
 * - Carriage return (0x0D) → č (U+010D, bytes 0xC4 0x8D)
 *
 * Bytes represented directly by Unicode keep their value. The remaining 68
 * bytes map, in byte order, to U+0100..U+0143. This is the exact GPT-2 table;
 * it is not equivalent to adding 0x100 to the original byte.
 */

static bool gpt2_byte_is_identity(unsigned int byte) {
    return (byte >= 0x21 && byte <= 0x7E) ||
           (byte >= 0xA1 && byte <= 0xAC) ||
           (byte >= 0xAE && byte <= 0xFF);
}

static unsigned int gpt2_byte_to_codepoint(unsigned int byte) {
    if (gpt2_byte_is_identity(byte)) return byte;

    unsigned int mapped_index = 0;
    for (unsigned int candidate = 0; candidate < byte; candidate++) {
        if (!gpt2_byte_is_identity(candidate)) mapped_index++;
    }
    return 0x100 + mapped_index;
}

/* Convert a byte to GPT-2 byte-level BPE representation */
static int byte_to_gpt2(unsigned char byte, char *out) {
    unsigned int codepoint = gpt2_byte_to_codepoint(byte);

    /* Encode as UTF-8 */
    if (codepoint < 0x80) {
        out[0] = (char)codepoint;
        return 1;
    } else if (codepoint < 0x800) {
        out[0] = (char)(0xC0 | (codepoint >> 6));
        out[1] = (char)(0x80 | (codepoint & 0x3F));
        return 2;
    } else {
        out[0] = (char)(0xE0 | (codepoint >> 12));
        out[1] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
        out[2] = (char)(0x80 | (codepoint & 0x3F));
        return 3;
    }
}

/* Preprocess text: convert to byte-level BPE representation */
static int preprocess_text(const CKTrueBPE *bpe, const char *text, int text_len, char *out, int out_max) {
    CKSpacePrefixStyle style = bpe->config.space_prefix_style;
    int out_len = 0;

    if (style == CK_SPACE_PREFIX_ASCII) {
        if (text_len > out_max) return -1;
        memcpy(out, text, (size_t)text_len);
        return text_len;
    }

    /* For SentencePiece, add ▁ at start */
    if (style == CK_SPACE_PREFIX_SPM && !bpe->suppress_dummy_prefix &&
        text_len > 0 && text[0] != ' ') {
        if (out_len + 3 > out_max) return -1;
        out[out_len++] = (char)0xE2;
        out[out_len++] = (char)0x96;
        out[out_len++] = (char)0x81;
    }

    for (int i = 0; i < text_len; i++) {
        unsigned char byte = (unsigned char)text[i];

        if (style == CK_SPACE_PREFIX_SPM) {
            /* SentencePiece style: only convert spaces */
            if (byte == ' ') {
                if (out_len + 3 > out_max) return -1;
                out[out_len++] = (char)0xE2;
                out[out_len++] = (char)0x96;
                out[out_len++] = (char)0x81;
            } else {
                if (out_len + 1 > out_max) return -1;
                out[out_len++] = (char)byte;
            }
        } else {
            /* GPT-2 style: full byte-level encoding */
            char encoded[4];
            int enc_len = byte_to_gpt2(byte, encoded);
            if (out_len + enc_len > out_max) return -1;
            for (int j = 0; j < enc_len; j++) {
                out[out_len++] = encoded[j];
            }
        }
    }

    return out_len;
}

/* Get UTF-8 character length */
static int utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;       /* 0xxxxxxx */
    if ((c & 0xE0) == 0xC0) return 2;    /* 110xxxxx */
    if ((c & 0xF0) == 0xE0) return 3;    /* 1110xxxx */
    if ((c & 0xF8) == 0xF0) return 4;    /* 11110xxx */
    return 1;  /* Invalid, treat as single byte */
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * GPT-2 Style Pretokenizer
 *
 * The GPT-2 pretokenizer uses a regex to split text into chunks BEFORE BPE:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *
 * Key behaviors:
 * - Words get an optional leading space attached: "hello world" -> ["hello", " world"]
 * - Multiple spaces before a word: "   hello" -> ["  ", " hello"] (n-1 spaces, then space+word)
 * - Numbers stay together: "123" -> ["123"]
 * - Punctuation may get leading space: " ," -> [" ,"]
 *
 * This implementation provides a simplified version that handles common cases.
 * ═══════════════════════════════════════════════════════════════════════════════ */

/* Character classification helpers */
static bool is_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static bool is_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static bool is_whitespace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* Check if this is the GPT-2 Ġ character (0xC4 0xA0) */
static bool is_gpt2_space(const char *s, int len) {
    return len >= 2 && (unsigned char)s[0] == 0xC4 && (unsigned char)s[1] == 0xA0;
}

/* Check if this is a GPT-2 encoded letter (regular ASCII letter in byte-level) */
static bool is_bpe_letter(const char *s, int len) {
    if (len == 1) {
        unsigned char c = (unsigned char)s[0];
        return is_letter(c);
    }
    /* Keep mapped UTF-8 bytes in one word chunk so BPE merges can reconstruct
     * accented and non-ASCII letters. Exclude GPT-2 whitespace controls. */
    if (len >= 2 && (unsigned char)s[0] == 0xC4) {
        unsigned char c1 = (unsigned char)s[1];
        if (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D) {
            return false; /* space, newline, tab, carriage return */
        }
    }
    return true;
}

/* Check if this is a GPT-2 encoded digit */
static bool is_bpe_digit(const char *s, int len) {
    if (len == 1) {
        unsigned char c = (unsigned char)s[0];
        return is_digit(c);
    }
    return false;
}

/* The isolated Unicode Split profile keeps a contraction on the end of its
 * word match. GPT-2 instead gives contractions their own pretokenizer chunk. */
static int isolated_contraction_len(const char *s, int available) {
    static const char *suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    if (available < 2 || s[0] != '\'') return 0;
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
        const char *suffix = suffixes[i];
        size_t length = strlen(suffix);
        if ((size_t)available < length + 1) continue;
        bool matches = true;
        for (size_t j = 0; j < length; ++j) {
            unsigned char c = (unsigned char)s[j + 1];
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (c != (unsigned char)suffix[j]) {
                matches = false;
                break;
            }
        }
        if (matches) return (int)length + 1;
    }
    return 0;
}

/* Pretokenizer chunk types */
typedef enum {
    CHUNK_WORD,        /* Letters (with optional leading space) */
    CHUNK_NUMBER,      /* Digits */
    CHUNK_WHITESPACE,  /* Whitespace (not attached to word) */
    CHUNK_OTHER        /* Punctuation, etc. */
} ChunkType;

/* A chunk from pretokenization */
typedef struct {
    const char *start;
    int len;
    ChunkType type;
} PretokChunk;

/* Check if character is a newline (Ċ = 0xC4 0x8A in byte-level BPE) */
static bool is_bpe_newline(const char *s, int len) {
    return len >= 2 && (unsigned char)s[0] == 0xC4 && (unsigned char)s[1] == 0x8A;
}

/* Byte-level mapped ASCII whitespace: space, tab, line feed and return. */
static bool is_bpe_whitespace(const char *s, int len) {
    if (len < 2 || (unsigned char)s[0] != 0xC4) return false;
    unsigned char c = (unsigned char)s[1];
    return c == 0xA0 || c == 0x89 || c == 0x8A || c == 0x8D;
}

/* Check if this is a non-letter, non-digit, non-newline character that can prefix a word */
static bool is_word_prefix_char(const char *s, int len) {
    /* In GPT-2 regex: [^\r\n\p{L}\p{N}]? matches any char except newline, letter, digit */
    if (len == 1) {
        unsigned char c = (unsigned char)s[0];
        return !is_letter(c) && !is_digit(c) && c != '\n' && c != '\r';
    }
    /* Multi-byte: check if it's not a letter/digit (newline is Ċ which we handle separately) */
    if (is_gpt2_space(s, len)) return true;  /* Space can prefix */
    if (is_bpe_newline(s, len)) return false;  /* Newline cannot prefix */
    return true;  /* Other multi-byte chars can prefix */
}

/* Check if character is punctuation (not space, not letter, not digit) */
static bool is_bpe_punct(const char *s, int len) {
    if (len == 1) {
        unsigned char c = (unsigned char)s[0];
        return !is_letter(c) && !is_digit(c) && c != ' ' && c != '\t' && c != '\n' && c != '\r';
    }
    /* Multi-byte: not Ġ (space) or Ċ (newline) */
    if (is_gpt2_space(s, len)) return false;
    if (len >= 2 && (unsigned char)s[0] == 0xC4) {
        unsigned char c1 = (unsigned char)s[1];
        /* Ċ (newline), ĉ (tab), č (CR) etc. are not punctuation */
        if (c1 == 0x8A || c1 == 0x89 || c1 == 0x8D) return false;
    }
    return true;
}

/*
 * GPT-2 Pretokenizer
 *
 * Splits byte-level encoded text into chunks for independent BPE processing.
 *
 * The GPT-2 regex pattern (in order of matching):
 *   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)      - Contractions
 *   2. [^\r\n\p{L}\p{N}]?\p{L}+          - Words with optional prefix
 *   3. \p{N}                              - Single digit
 *   4.  ?[^\s\p{L}\p{N}]+[\r\n]*         - Optional space + punctuation + newlines
 *   5. \s*[\r\n]+                         - Whitespace + newlines
 *   6. \s+(?!\S)                          - Trailing whitespace
 *   7. \s+                                - Whitespace
 *
 * Returns array of chunks (caller provides buffer).
 */
static int gpt2_pretokenize(const char *text, int text_len, PretokChunk *chunks, int max_chunks,
                            CKBPEPretokenizer pretokenizer) {
    int num_chunks = 0;
    int pos = 0;
    const bool simple = pretokenizer == CK_BPE_PRETOKENIZER_BYTELEVEL_SIMPLE;

    while (pos < text_len && num_chunks < max_chunks) {
        int chunk_start = pos;
        int char_len = utf8_char_len((unsigned char)text[pos]);
        if (pos + char_len > text_len) char_len = text_len - pos;

        if (simple && is_bpe_whitespace(text + pos, text_len - pos)) {
            int run_end = pos;
            while (run_end < text_len &&
                   is_bpe_whitespace(text + run_end, text_len - run_end))
                run_end += 2;
            if (run_end - pos > 2) {
                /* The trailing-whitespace regex consumes the run, except
                 * its final character before non-whitespace text. That last
                 * space can prefix the next word or punctuation chunk. */
                bool before_digit = run_end < text_len &&
                    is_bpe_digit(text + run_end,
                                 utf8_char_len((unsigned char)text[run_end]));
                pos = run_end < text_len && !before_digit ? run_end - 2 : run_end;
                chunks[num_chunks].start = text + chunk_start;
                chunks[num_chunks].len = pos - chunk_start;
                chunks[num_chunks].type = CHUNK_WHITESPACE;
                num_chunks++;
                continue;
            }
        }

        /* Pattern 2: [^\r\n\p{L}\p{N}]?\p{L}+ - Words with optional punctuation prefix */
        /* This pattern MUST be checked before pattern 4 (punctuation) */
        /* Check if we have: letter, or punctuation followed by letter */
        bool is_word = false;
        int word_start = pos;
        int prefix_len = 0;

        if (is_bpe_letter(text + pos, char_len)) {
            /* Word without prefix */
            is_word = true;
        } else if ((!simple && is_word_prefix_char(text + pos, char_len)) ||
                   (simple && is_gpt2_space(text + pos, text_len - pos))) {
            /* Check if punctuation is followed by a letter */
            int after = pos + char_len;
            if (after < text_len) {
                int next_len = utf8_char_len((unsigned char)text[after]);
                if (is_bpe_letter(text + after, next_len)) {
                    /* This is pattern 2: punctuation + letters */
                    is_word = true;
                    prefix_len = char_len;
                }
            }
        }

        if (is_word) {
            /* Collect the word (with optional prefix) */
            pos = word_start + prefix_len;  /* Skip prefix if any */
            while (pos < text_len) {
                int clen = utf8_char_len((unsigned char)text[pos]);
                if (is_bpe_letter(text + pos, clen)) {
                    pos += clen;
                } else {
                    break;
                }
            }
            if (pretokenizer == CK_BPE_PRETOKENIZER_UNICODE_SPLIT_ISOLATED)
                pos += isolated_contraction_len(text + pos, text_len - pos);
            chunks[num_chunks].start = text + chunk_start;
            chunks[num_chunks].len = pos - chunk_start;
            chunks[num_chunks].type = CHUNK_WORD;
            num_chunks++;
            continue;
        }

        /* Pattern 3: \p{N} - Single digit */
        if (is_bpe_digit(text + pos, char_len)) {
            pos += char_len;
            /* The isolated Split regex groups up to three digits; GPT-2 does not. */
            if (pretokenizer == CK_BPE_PRETOKENIZER_UNICODE_SPLIT_ISOLATED) {
                for (int digits = 1; digits < 3 && pos < text_len; ++digits) {
                    int next_len = utf8_char_len((unsigned char)text[pos]);
                    if (pos + next_len > text_len ||
                        !is_bpe_digit(text + pos, next_len)) break;
                    pos += next_len;
                }
            }
            chunks[num_chunks].start = text + chunk_start;
            chunks[num_chunks].len = pos - chunk_start;
            chunks[num_chunks].type = CHUNK_NUMBER;
            num_chunks++;
            continue;
        }

        /* Pattern 4:  ?[^\s\p{L}\p{N}]+[\r\n]* - Optional space + punctuation + newlines */
        /* At this point, we know the current char is NOT followed by letters (checked above) */
        /* Check for space (Ġ) followed by punctuation, OR just punctuation */
        bool has_leading_space = is_gpt2_space(text + pos, text_len - pos);
        int punct_start = has_leading_space ? pos + 2 : pos;

        if (punct_start < text_len) {
            int pchar_len = utf8_char_len((unsigned char)text[punct_start]);
            if (is_bpe_punct(text + punct_start, pchar_len)) {
                /* This matches pattern 4: space? + punctuation + newlines? */
                if (has_leading_space) {
                    pos += 2;  /* Include the leading space */
                }
                /* Collect punctuation characters */
                /* Pattern 4 collects ALL consecutive punctuation, NOT stopping before letters */
                /* The key insight: if we have " (" before "int", the " (" is pattern 4, */
                /* and "(int" would be pattern 2, but pattern 4 matches first since " (" */
                /* is a complete match for pattern 4 (space + one punctuation). */
                while (pos < text_len) {
                    int clen = utf8_char_len((unsigned char)text[pos]);
                    if (is_bpe_punct(text + pos, clen)) {
                        pos += clen;
                    } else {
                        break;
                    }
                }
                /* The isolated Split pattern allows slashes after line breaks;
                 * GPT-2's punctuation branch only includes line breaks. */
                while (!simple && pos < text_len) {
                    if (is_bpe_newline(text + pos, text_len - pos)) {
                        pos += 2;
                    } else if (pretokenizer == CK_BPE_PRETOKENIZER_UNICODE_SPLIT_ISOLATED &&
                               text[pos] == '/') {
                        pos++;
                    } else {
                        break;
                    }
                }
                chunks[num_chunks].start = text + chunk_start;
                chunks[num_chunks].len = pos - chunk_start;
                chunks[num_chunks].type = CHUNK_OTHER;
                num_chunks++;
                continue;
            }
        }

        /* Pattern 5/6/7: Whitespace handling */
        if (is_gpt2_space(text + pos, text_len - pos)) {
            /* Count consecutive spaces */
            int space_count = 0;
            int space_end = pos;
            while (space_end < text_len && is_gpt2_space(text + space_end, text_len - space_end)) {
                space_count++;
                space_end += 2;
            }

            /* Check if spaces are followed by newlines (pattern 5) */
            if (space_end < text_len && is_bpe_newline(text + space_end, text_len - space_end)) {
                /* Whitespace + newlines */
                while (space_end < text_len && is_bpe_newline(text + space_end, text_len - space_end)) {
                    space_end += 2;
                }
                chunks[num_chunks].start = text + pos;
                chunks[num_chunks].len = space_end - pos;
                chunks[num_chunks].type = CHUNK_WHITESPACE;
                num_chunks++;
                pos = space_end;
                continue;
            }

            /* Check what follows the spaces */
            if (space_end < text_len) {
                int next_len = utf8_char_len((unsigned char)text[space_end]);
                if (space_count > 1 && is_bpe_punct(text + space_end, next_len)) {
                    /* The optional space in the punctuation branch belongs to
                     * the punctuation chunk; preceding spaces form their own
                     * whitespace chunk. */
                    chunks[num_chunks].start = text + pos;
                    chunks[num_chunks].len = (space_count - 1) * 2;
                    chunks[num_chunks].type = CHUNK_WHITESPACE;
                    num_chunks++;
                    pos += (space_count - 1) * 2;
                    continue;
                }
                if (is_bpe_letter(text + space_end, next_len)) {
                    /* Letters follow - output (n-1) spaces, then space+word (pattern 2) */
                    if (space_count > 1) {
                        chunks[num_chunks].start = text + pos;
                        chunks[num_chunks].len = (space_count - 1) * 2;
                        chunks[num_chunks].type = CHUNK_WHITESPACE;
                        num_chunks++;
                        pos += (space_count - 1) * 2;
                        if (num_chunks >= max_chunks) break;
                    }
                    /* Collect space + word */
                    chunk_start = pos;
                    pos += 2;  /* Skip the Ġ */
                    while (pos < text_len) {
                        int clen = utf8_char_len((unsigned char)text[pos]);
                        if (is_bpe_letter(text + pos, clen)) {
                            pos += clen;
                        } else {
                            break;
                        }
                    }
                    if (pretokenizer == CK_BPE_PRETOKENIZER_UNICODE_SPLIT_ISOLATED)
                        pos += isolated_contraction_len(text + pos, text_len - pos);
                    chunks[num_chunks].start = text + chunk_start;
                    chunks[num_chunks].len = pos - chunk_start;
                    chunks[num_chunks].type = CHUNK_WORD;
                    num_chunks++;
                    continue;
                } else if (pretokenizer == CK_BPE_PRETOKENIZER_GPT2 &&
                           is_bpe_digit(text + space_end, next_len)) {
                    /* Digit follows - output (n-1) spaces, then space+digit */
                    if (space_count > 1) {
                        chunks[num_chunks].start = text + pos;
                        chunks[num_chunks].len = (space_count - 1) * 2;
                        chunks[num_chunks].type = CHUNK_WHITESPACE;
                        num_chunks++;
                        pos += (space_count - 1) * 2;
                        if (num_chunks >= max_chunks) break;
                    }
                    /* Space + single digit */
                    chunk_start = pos;
                    pos += 2 + 1;  /* Ġ + digit */
                    chunks[num_chunks].start = text + chunk_start;
                    chunks[num_chunks].len = pos - chunk_start;
                    chunks[num_chunks].type = CHUNK_NUMBER;
                    num_chunks++;
                    continue;
                }
                /* Pattern 4 would have caught space+punct, so this is trailing space before something else */
            }

            /* Just whitespace */
            chunks[num_chunks].start = text + pos;
            chunks[num_chunks].len = space_count * 2;
            chunks[num_chunks].type = CHUNK_WHITESPACE;
            num_chunks++;
            pos = space_end;
            continue;
        }

        /* Pattern 5: Newlines (Ċ) */
        if (is_bpe_newline(text + pos, text_len - pos)) {
            while (pos < text_len && is_bpe_newline(text + pos, text_len - pos)) {
                pos += 2;
            }
            chunks[num_chunks].start = text + chunk_start;
            chunks[num_chunks].len = pos - chunk_start;
            chunks[num_chunks].type = CHUNK_OTHER;
            num_chunks++;
            continue;
        }

        /* Fallback: single character chunk */
        pos += char_len;
        chunks[num_chunks].start = text + chunk_start;
        chunks[num_chunks].len = pos - chunk_start;
        chunks[num_chunks].type = CHUNK_OTHER;
        num_chunks++;
    }

    return num_chunks;
}

/* Initialize token list from preprocessed text */
static int init_tokens_from_text(CKTrueBPE *bpe, CKBPETokenList *list, const char *text, int text_len) {
    token_list_clear(list);

    CKSpacePrefixStyle style = bpe->config.space_prefix_style;
    if (style == CK_SPACE_PREFIX_AUTO) {
        style = ck_true_bpe_detect_space_style(bpe);
    }

    int pos = 0;
    while (pos < text_len) {
        int char_len = (style == CK_SPACE_PREFIX_ASCII)
                           ? 1
                           : utf8_char_len((unsigned char)text[pos]);
        if (pos + char_len > text_len) {
            char_len = text_len - pos;  /* Truncated UTF-8 */
        }

        /* Look up this character/byte in vocabulary */
        char char_buf[8];
        memcpy(char_buf, text + pos, char_len);
        char_buf[char_len] = '\0';

        int32_t id = lookup_token_exact(bpe, char_buf);

        if (token_list_append(list, char_buf, char_len, id) != 0) {
            return -1;
        }

        pos += char_len;
    }

    return 0;
}

/* Find the best (highest priority = lowest number) merge in the token list */
static int find_best_merge(const CKTrueBPE *bpe, const CKBPETokenList *list,
                           size_t *best_pos, const CKBPEMerge **best_merge) {
    *best_pos = 0;
    *best_merge = NULL;
    int32_t best_priority = INT32_MAX;

    for (size_t i = 0; i + 1 < list->count; i++) {
        int32_t left_id = list->tokens[i].id;
        int32_t right_id = list->tokens[i + 1].id;

        if (left_id < 0 || right_id < 0) continue;  /* Unknown tokens can't merge */

        const CKBPEMerge *merge = merge_table_lookup(bpe->merges, left_id, right_id);
        if (merge && merge->priority < best_priority) {
            best_priority = merge->priority;
            *best_pos = i;
            *best_merge = merge;
        }
    }

    return (*best_merge != NULL) ? 0 : -1;
}

/* Apply BPE merges until no more possible */
static int apply_bpe_merges(CKTrueBPE *bpe, CKBPETokenList *list) {
    char merged_buf[MAX_TOKEN_LEN * 2];

    while (list->count > 1) {
        size_t best_pos;
        const CKBPEMerge *best_merge;

        if (find_best_merge(bpe, list, &best_pos, &best_merge) != 0) {
            break;  /* No more merges possible */
        }

        /* Get merged token string */
        const char *merged_str = bpe->id_to_token[best_merge->merged_id];
        if (!merged_str) {
            /* Construct from left + right */
            size_t left_len = list->tokens[best_pos].len;
            size_t right_len = list->tokens[best_pos + 1].len;

            if (left_len + right_len >= sizeof(merged_buf)) {
                return -1;  /* Cannot encode this merge completely */
            }

            memcpy(merged_buf, list->tokens[best_pos].str, left_len);
            memcpy(merged_buf + left_len, list->tokens[best_pos + 1].str, right_len);
            merged_buf[left_len + right_len] = '\0';
            merged_str = merged_buf;
        }

        /* Apply the merge */
        if (token_list_merge_at(list, best_pos, merged_str, strlen(merged_str), best_merge->merged_id) != 0) {
            return -1;
        }
    }

    return 0;
}

/*
 * Encode a single chunk (after pretokenization) using BPE
 */
static int encode_chunk(CKTrueBPE *bpe, const char *chunk, int chunk_len,
                        int32_t *ids, int max_ids, CKBPETokenList *list) {
    if (chunk_len <= 0) return 0;

    /* First, try to look up the entire chunk as a single token */
    char chunk_buf[256];
    if (chunk_len < (int)sizeof(chunk_buf)) {
        memcpy(chunk_buf, chunk, chunk_len);
        chunk_buf[chunk_len] = '\0';
        int32_t chunk_id = lookup_token_exact(bpe, chunk_buf);
        if (chunk_id >= 0) {
            /* Entire chunk is a single token */
            if (max_ids >= 1) {
                ids[0] = chunk_id;
                return 1;
            }
            return -1;
        }
    }

    /* Initialize token list from chunk characters */
    if (init_tokens_from_text(bpe, list, chunk, chunk_len) != 0) {
        return -1;
    }

    /* Apply BPE merges to this chunk */
    if (apply_bpe_merges(bpe, list) != 0) return -1;

    /* Extract token IDs from this chunk */
    int out_idx = 0;
    CKSpacePrefixStyle style = bpe->config.space_prefix_style;
    for (size_t i = 0; i < list->count; i++) {
        int32_t id = list->tokens[i].id;

        /* Handle unknown tokens */
        if (id < 0) {
            if (bpe->config.byte_fallback) {
                /* Output each byte as separate token (byte fallback) */
                for (size_t j = 0; j < list->tokens[i].len; j++) {
                    if (out_idx >= max_ids) return -1;
                    unsigned char raw_b = (unsigned char)list->tokens[i].str[j];
                    int32_t byte_id = -1;

                    if (style == CK_SPACE_PREFIX_ASCII) {
                        char raw_tok[2] = { (char)raw_b, '\0' };
                        byte_id = lookup_token_exact(bpe, raw_tok);
                    }

                    /*
                     * Keep legacy <0xHH> fallback for older tokenizers,
                     * then try GPT-2 byte-level piece fallback for modern BPE vocabs.
                     */
                    if (byte_id < 0) {
                        char byte_token[8];
                        snprintf(byte_token, sizeof(byte_token), "<0x%02X>", raw_b);
                        byte_id = lookup_token_exact(bpe, byte_token);
                    }

                    if (byte_id < 0) {
                        char mapped[8];
                        int mapped_len = byte_to_gpt2(raw_b, mapped);
                        if (mapped_len > 0 && mapped_len < (int)sizeof(mapped)) {
                            mapped[mapped_len] = '\0';
                            byte_id = lookup_token_exact(bpe, mapped);
                        }
                    }

                    ids[out_idx++] = (byte_id >= 0) ? byte_id : bpe->unk_id;
                }
            } else {
                if (out_idx >= max_ids) return -1;
                ids[out_idx++] = bpe->unk_id;
            }
        } else {
            if (out_idx >= max_ids) return -1;
            ids[out_idx++] = id;
        }
    }

    return out_idx;
}

/*
 * Helper: Encode a segment of text (no special tokens) using BPE
 */
int ck_true_bpe_encode_byte_spans(CKTrueBPE *bpe, const char *text, int text_len,
                                  const int32_t *ends, int count, int32_t *ids, int max_ids) {
    if (!bpe || bpe->config.space_prefix_style != CK_SPACE_PREFIX_GPT2 ||
        !text || !ends || !ids || text_len <= 0 || text_len > (INT_MAX - 4) / 3 ||
        count <= 0 || count > text_len || max_ids <= 0 || ends[count-1] != text_len)
        return -1;
    int longest = 0, previous = 0;
    for (int i = 0; i < count; ++i) {
        if (ends[i] <= previous || ends[i] > text_len) return -1;
        if (ends[i] < text_len && ((unsigned char)text[ends[i]] & 0xc0) == 0x80) return -1;
        if (ends[i] - previous > longest) longest = ends[i] - previous;
        previous = ends[i];
    }
    char *mapped = malloc((size_t)longest * 3 + 1);
    if (!mapped) return -1;
    CKBPETokenList *list = token_list_create(INITIAL_TOKEN_CAPACITY);
    if (!list) { free(mapped); return -1; }
    int used = 0, start = 0;
    for (int i = 0; i < count; ++i) {
        int len = preprocess_text(bpe, text + start, ends[i] - start, mapped, longest * 3);
        if (len <= 0 || used == max_ids) { used = -1; break; }
        mapped[len] = '\0';
        int n = encode_chunk(bpe, mapped, len, ids + used, max_ids - used, list);
        if (n <= 0) { used = -1; break; }
        used += n;
        start = ends[i];
    }
    token_list_free(list);
    free(mapped);
    return used;
}

/* Original UTF-8 boundaries for the case-sensitive Split + ByteLevel policy.
 * Upper and lower overlap for modifier/other letters and combining marks. */
enum { UP = 1, LOW = 2, MARK = 4, NUMBER = 8, SPACE = 16, NL = 32,
       SLASH = 64, BLANK = 128 };

static unsigned char split_class(int cp) {
    static const struct { int last; unsigned char type; } ranges[] = {
#include "bpe_unicode.inc"
    };
    if (cp == '\r' || cp == '\n') return SPACE | NL;
    if (cp == ' ') return SPACE | BLANK;
    if (cp == '/') return SLASH;
    size_t lo = 0, hi = sizeof(ranges)/sizeof(*ranges) - 1;
    while (lo < hi) {
        size_t mid = (lo + hi)/2;
        if (cp > ranges[mid].last) lo = mid+1;
        else hi = mid;
    }
    return ranges[lo].type;
}

static int split_word(const unsigned char *c, int i, int n, int require_lower) {
    int j = i, last_lower = i;
    while (j < n && (c[j] & UP)) {
        if (c[j] & LOW) last_lower = j+1;
        ++j;
    }
    if (!require_lower && j == i) return i;
    if (require_lower && (j == n || !(c[j] & LOW))) return last_lower;
    while (j < n && (c[j] & LOW)) ++j;
    return j;
}

static int split_next(const unsigned char *c, int i, int n) {
    int prefix = (c[i] & MARK) || !(c[i] & (NL|UP|LOW|NUMBER));
    /* Preserve alternation order and backtracking of the optional prefix. */
    for (int lower = 1; lower >= 0; --lower) {
        for (int p = prefix; p >= 0; --p) {
            int end = split_word(c, i+p, n, lower);
            if (end > i+p) return end;
        }
    }
    if (c[i] & NUMBER) return i+1;
    int start = i + !!(c[i] & BLANK), j = start;
    while (j < n && ((c[j] & MARK) || !(c[j] & (SPACE|NUMBER|UP|LOW)))) ++j;
    if (j > start) {
        while (j < n && (c[j] & (NL|SLASH))) ++j;
        return j;
    }
    int last_nl = i;
    j = i;
    while (j < n && (c[j] & SPACE)) {
        if (c[j] & NL) last_nl = j+1;
        ++j;
    }
    if (last_nl > i) return last_nl;
    return j < n && j > i+1 ? j-1 : j;
}

static int decode_utf8_scalar(const unsigned char *, int, int *, int *);

int ck_true_bpe_case_split_policy(void) { return CK_BPE_PRETOKENIZER_CASE_SPLIT; }

static int encode_case_split(CKTrueBPE *bpe, const char *text, int len,
                             int32_t *ids, int capacity) {
    if ((size_t)len > SIZE_MAX / sizeof(int32_t)) return -1;
    unsigned char *classes = malloc((size_t)len);
    int32_t *ends = malloc((size_t)len * sizeof(*ends));
    int result = -1, n = 0, count = 0;
    if (!classes || !ends) goto done;
    for (int pos = 0; pos < len;) {
        int cp, width;
        if (decode_utf8_scalar((const unsigned char *)text+pos, len-pos, &cp, &width) ||
            !cp || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) ||
            (width == 2 && cp < 128) || (width == 3 && cp < 2048) ||
            (width == 4 && cp < 65536)) goto done;
        classes[n] = split_class(cp);
        pos += width;
        ends[n++] = pos;
    }
    for (int i = 0; i < n;) {
        int next = split_next(classes, i, n);
        if (next <= i) goto done;
        ends[count++] = ends[next-1];
        i = next;
    }
    result = ck_true_bpe_encode_byte_spans(bpe, text, len, ends, count, ids, capacity);
done:
    free(classes);
    free(ends);
    return result;
}

static int encode_text_segment(CKTrueBPE *bpe, const char *text, int text_len,
                                int32_t *ids, int max_ids) {
    if (text_len <= 0) return 0;

    if (bpe->config.pretokenizer == CK_BPE_PRETOKENIZER_CASE_SPLIT)
        return encode_case_split(bpe, text, text_len, ids, max_ids);

    /* Preprocess text (byte-level encoding) */
    /* GPT-2 byte mapping can expand one input byte to three UTF-8 bytes. */
    if (text_len > (INT_MAX - 4) / 3) return -1;
    size_t pp_capacity = (size_t)text_len * 3 + 4;
    char *preprocessed = malloc(pp_capacity);
    if (!preprocessed) return -1;
    int pp_len = preprocess_text(bpe, text, text_len, preprocessed, (int)pp_capacity - 1);
    if (pp_len < 0) {
        free(preprocessed);
        return -1;
    }
    preprocessed[pp_len] = '\0';

    int out_idx = 0;
    CKSpacePrefixStyle style = bpe->config.space_prefix_style;

    /* For GPT-2 style, use pretokenizer to split into chunks */
    if (style == CK_SPACE_PREFIX_GPT2 || style == CK_SPACE_PREFIX_AUTO) {

        /* Pretokenize */
        /* Every chunk consumes at least one preprocessed byte. */
        if ((size_t)pp_len > SIZE_MAX / sizeof(PretokChunk)) {
            free(preprocessed);
            return -1;
        }
        PretokChunk *chunks = malloc((size_t)pp_len * sizeof(*chunks));
        if (!chunks) {
            free(preprocessed);
            return -1;
        }
        int num_chunks = gpt2_pretokenize(
            preprocessed, pp_len, chunks, pp_len, bpe->config.pretokenizer);

        /* Create reusable token list */
        CKBPETokenList *list = token_list_create(INITIAL_TOKEN_CAPACITY);
        if (!list) {
            free(chunks);
            free(preprocessed);
            return -1;
        }

        /* Process each chunk independently with BPE */
        for (int c = 0; c < num_chunks; c++) {
            int chunk_ids = encode_chunk(bpe, chunks[c].start, chunks[c].len,
                                         ids + out_idx, max_ids - out_idx, list);
            if (chunk_ids < 0) {
                token_list_free(list);
                free(chunks);
                free(preprocessed);
                return -1;
            }
            out_idx += chunk_ids;
        }

        token_list_free(list);
        free(chunks);
    } else {
        /* SentencePiece style: no pretokenization, process entire text */
        CKBPETokenList *list = token_list_create(INITIAL_TOKEN_CAPACITY);
        if (!list) {
            free(preprocessed);
            return -1;
        }

        int chunk_ids = encode_chunk(bpe, preprocessed, pp_len,
                                     ids + out_idx, max_ids - out_idx, list);
        if (chunk_ids < 0) {
            token_list_free(list);
            free(preprocessed);
            return -1;
        }
        out_idx += chunk_ids;

        token_list_free(list);
    }

    free(preprocessed);
    return out_idx;
}

/*
 * Check if text at position matches a special token
 * Returns: matched special token index, or -1 if no match
 */
static int match_special_token(const CKTrueBPE *bpe, const char *text, int text_len, int pos) {
    if (!bpe->special_first[(unsigned char)text[pos]]) return -1;
    int remaining = text_len - pos;
    const char *cur = text + pos;

    /* Special tokens are sorted longest first, so first match is best */
    for (int i = 0; i < bpe->num_special_tokens; i++) {
        int tok_len = bpe->special_tokens[i].len;
        if (tok_len <= remaining &&
            memcmp(cur, bpe->special_tokens[i].token, tok_len) == 0) {
            return i;
        }
    }
    return -1;
}

int ck_true_bpe_encode(CKTrueBPE *bpe, const char *text, int text_len, int32_t *ids, int max_ids) {
    if (!bpe || !text || !ids || max_ids <= 0) return -1;
    if (text_len < 0) {
        size_t inferred_len = strlen(text);
        if (inferred_len > INT_MAX) return -1;
        text_len = (int)inferred_len;
    }
    if (text_len == 0) return 0;

    /* Auto-detect space style if needed */
    if (bpe->config.space_prefix_style == CK_SPACE_PREFIX_AUTO) {
        ck_true_bpe_detect_space_style(bpe);
    }

    int out_idx = 0;

    /* A publisher template may already spell out BOS. Do not prepend it a
     * second time when it is the first exact special token in the prompt. */
    int leading_special = match_special_token(bpe, text, text_len, 0);
    bool explicit_bos = leading_special >= 0 &&
        bpe->special_tokens[leading_special].id == bpe->bos_id;
    if (bpe->config.add_bos && bpe->bos_id >= 0 && !explicit_bos) {
        if (out_idx >= max_ids) return -1;
        ids[out_idx++] = bpe->bos_id;
    }

    /* If no special tokens registered, use fast path */
    if (bpe->num_special_tokens == 0) {
        int segment_count = encode_text_segment(bpe, text, text_len, ids + out_idx, max_ids - out_idx);
        if (segment_count < 0) return -1;
        out_idx += segment_count;
    } else {
        /* Scan for special tokens and encode segments between them */
        int pos = 0;
        int segment_start = 0;

        while (pos < text_len) {
            int match = match_special_token(bpe, text, text_len, pos);

            if (match >= 0) {
                /* Found special token - first encode any text before it */
                if (pos > segment_start) {
                    int seg_len = pos - segment_start;
                    int segment_count = encode_text_segment(bpe, text + segment_start, seg_len,
                                                            ids + out_idx, max_ids - out_idx);
                    if (segment_count < 0) return -1;
                    out_idx += segment_count;
                }

                /* Output the special token ID */
                if (out_idx >= max_ids) return -1;
                ids[out_idx++] = bpe->special_tokens[match].id;

                /* Advance past the special token */
                pos += bpe->special_tokens[match].len;
                segment_start = pos;
            } else {
                /* No special token here, advance to next character */
                pos++;
            }
        }

        /* Encode any remaining text after last special token */
        if (segment_start < text_len) {
            int segment_count = encode_text_segment(bpe, text + segment_start, text_len - segment_start,
                                                    ids + out_idx, max_ids - out_idx);
            if (segment_count < 0) return -1;
            out_idx += segment_count;
        }
    }

    /* Add EOS token if configured */
    if (bpe->config.add_eos && bpe->eos_id >= 0) {
        if (out_idx >= max_ids) return -1;
        ids[out_idx++] = bpe->eos_id;
    }

    return out_idx;
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Decoding
 * ═══════════════════════════════════════════════════════════════════════════════ */

/* Decode one UTF-8 scalar from s[0..len) and report codepoint + bytes consumed. */
static int decode_utf8_scalar(const unsigned char *s, int len, int *out_cp, int *out_used) {
    if (!s || len <= 0 || !out_cp || !out_used) return -1;
    unsigned char c0 = s[0];
    if ((c0 & 0x80) == 0) {
        *out_cp = (int)c0;
        *out_used = 1;
        return 0;
    }
    if ((c0 & 0xE0) == 0xC0) {
        if (len < 2) return -1;
        if ((s[1] & 0xC0) != 0x80) return -1;
        *out_cp = ((int)(c0 & 0x1F) << 6) | (int)(s[1] & 0x3F);
        *out_used = 2;
        return 0;
    }
    if ((c0 & 0xF0) == 0xE0) {
        if (len < 3) return -1;
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return -1;
        *out_cp = ((int)(c0 & 0x0F) << 12) |
                  ((int)(s[1] & 0x3F) << 6) |
                  (int)(s[2] & 0x3F);
        *out_used = 3;
        return 0;
    }
    if ((c0 & 0xF8) == 0xF0) {
        if (len < 4) return -1;
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return -1;
        *out_cp = ((int)(c0 & 0x07) << 18) |
                  ((int)(s[1] & 0x3F) << 12) |
                  ((int)(s[2] & 0x3F) << 6) |
                  (int)(s[3] & 0x3F);
        *out_used = 4;
        return 0;
    }
    return -1;
}

/* Invert byte_to_gpt2(): convert mapped codepoint back to original byte if possible. */
static int gpt2_codepoint_to_byte(int cp) {
    if (cp >= 0 && cp <= 0xFF && gpt2_byte_is_identity((unsigned int)cp)) {
        return cp;
    }
    if (cp >= 0x100 && cp <= 0x143) {
        int mapped_index = cp - 0x100;
        for (int byte = 0; byte <= 0xFF; byte++) {
            if (gpt2_byte_is_identity((unsigned int)byte)) continue;
            if (mapped_index-- == 0) return byte;
        }
    }
    return -1;
}

int ck_true_bpe_decode(const CKTrueBPE *bpe, const int32_t *ids, int num_ids, char *text, int max_len) {
    if (!bpe || !ids || !text || max_len <= 0) return 0;

    if (bpe->config.space_prefix_style == CK_SPACE_PREFIX_AUTO) {
        ck_true_bpe_detect_space_style((CKTrueBPE *)bpe);
    }
    CKSpacePrefixStyle style = bpe->config.space_prefix_style;

    int len = 0;
    for (int i = 0; i < num_ids && len < max_len - 1; i++) {
        int32_t id = ids[i];
        if (id < 0) continue;

        /* Skip special tokens */
        if (id == bpe->bos_id || id == bpe->eos_id || id == bpe->pad_id) {
            continue;
        }

        const char *token = ck_true_bpe_id_to_token(bpe, id);
        if (!token) continue;

        if (style == CK_SPACE_PREFIX_ASCII) {
            int token_len_ascii = (int)strlen(token);
            for (int j = 0; j < token_len_ascii && len < max_len - 1; ) {
                if (j + 2 < token_len_ascii &&
                    (unsigned char)token[j] == 0xE2 &&
                    (unsigned char)token[j + 1] == 0x96 &&
                    (unsigned char)token[j + 2] == 0x81) {
                    text[len++] = ' ';
                    j += 3;
                    continue;
                }
                text[len++] = token[j++];
            }
            continue;
        }

        int token_len = (int)strlen(token);

        /* Check for SentencePiece space marker ▁ (U+2581) at start */
        if (token_len >= 3 &&
            (unsigned char)token[0] == 0xE2 &&
            (unsigned char)token[1] == 0x96 &&
            (unsigned char)token[2] == 0x81) {
            /* ▁ -> space */
            if (len < max_len - 1) text[len++] = ' ';
            token += 3;
            token_len -= 3;
        }

        /* Process rest of token, decoding GPT-2 byte-level encoding */
        int pos = 0;
        while (pos < token_len && len < max_len - 1) {
            int cp = 0;
            int used = 0;
            if (decode_utf8_scalar((const unsigned char *)token + pos, token_len - pos, &cp, &used) == 0) {
                if (cp == 0x2581) {
                    text[len++] = ' ';
                } else {
                    int decoded = gpt2_codepoint_to_byte(cp);
                    if (decoded >= 0) {
                        text[len++] = (char)decoded;
                    } else {
                        /* Not part of byte-level mapping: preserve original UTF-8 bytes. */
                        for (int j = 0; j < used && pos + j < token_len && len < max_len - 1; j++) {
                            text[len++] = token[pos + j];
                        }
                    }
                }
                pos += used;
            } else {
                /* Invalid UTF-8 in token string: copy one byte to avoid stalling. */
                text[len++] = token[pos];
                pos += 1;
            }
        }
    }

    text[len] = '\0';
    return len;
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * Statistics
 * ═══════════════════════════════════════════════════════════════════════════════ */

size_t ck_true_bpe_vocab_size(const CKTrueBPE *bpe) {
    return bpe ? bpe->vocab_size : 0;
}

int32_t ck_true_bpe_num_merges(const CKTrueBPE *bpe) {
    return bpe ? bpe->num_merges : 0;
}
