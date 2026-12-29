#ifndef CK_LEGACY_CHAT_V8_H
#define CK_LEGACY_CHAT_V8_H
/* Compatibility for old shared objects without a runtime descriptor.
 * Inputs are single turns. Generated model formatters own all newer prompts. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct {
    const char *name, *system_prefix, *system_suffix, *user_prefix, *user_suffix;
    const char *assistant_prefix, *stop;
    bool prepend;
} LegacyChat;
typedef struct { const char *alias; size_t index; } LegacyAlias;
#include "ck_legacy_chat_data_v8.h"

static const LegacyChat *legacy_chat_select(const char *path) {
    for (size_t i = 0; path && i < sizeof(legacy_aliases)/sizeof(*legacy_aliases); ++i) {
        const char *alias = legacy_aliases[i].alias;
        size_t n = strlen(alias);
        for (const char *p = path; *p; ++p)
            if (!strncasecmp(p, alias, n)) return &legacy_profiles[legacy_aliases[i].index];
    }
    return &legacy_profiles[LEGACY_DEFAULT];
}

static char *legacy_chat_render(const LegacyChat *t, const char *system, const char *user) {
    if (!t || !user) return NULL;
    bool sys = system && *system;
    const char *parts[] = {
        sys && !t->prepend ? t->system_prefix : "",
        t->prepend ? t->user_prefix : "",
        sys ? system : "", sys ? t->system_suffix : "",
        t->prepend ? "" : t->user_prefix, user, t->user_suffix, t->assistant_prefix
    };
    size_t total = 1;
    for (size_t i = 0; i < sizeof(parts)/sizeof(*parts); ++i) {
        size_t n = strlen(parts[i]);
        if (n > (size_t)-1 - total) return NULL;
        total += n;
    }
    char *result = malloc(total);
    if (!result) return NULL;
    char *out = result;
    for (size_t i = 0; i < sizeof(parts)/sizeof(*parts); ++i) {
        size_t n = strlen(parts[i]);
        memcpy(out, parts[i], n);
        out += n;
    }
    *out = 0;
    return result;
}

/* Only hold a suffix that could still complete the exact stop marker.
 * One state per generation. Flush an unfinished prefix on normal termination. */
typedef struct { char text[64 + 1024]; size_t length; } LegacyStop;

/* The caller decodes directly after the pending prefix, with capacity 1024. */
static bool legacy_chat_filter(LegacyStop *state, const char *marker,
                               void (*emit)(char *, size_t *, const char *), char *out, size_t *len) {
    char *match = strstr(state->text, marker);
    if (match) {
        *match = 0;
        emit(out, len, state->text);
        state->text[0] = 0;
        state->length = 0;
        return true;
    }
    size_t n = strlen(state->text);
    size_t keep = strlen(marker) - 1;
    if (keep > n) keep = n;
    while (keep && memcmp(state->text + n - keep, marker, keep)) --keep;
    char saved = state->text[n - keep];
    state->text[n - keep] = 0;
    emit(out, len, state->text);
    state->text[n - keep] = saved;
    memmove(state->text, state->text + n - keep, keep + 1);
    state->length = keep;
    return false;
}
#endif
