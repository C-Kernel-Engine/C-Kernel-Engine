/* Native text interaction. No model identifiers, template syntax or loader. */
#ifndef CK_CLI_V8_NO_MAIN
#define _POSIX_C_SOURCE 200809L
#include "ck_repl_v8.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef HAVE_READLINE
#include <readline/readline.h>
#include <readline/history.h>
#endif

#define CK_CLI_HISTORY_FILE        ".ck_cli_history"

typedef struct {
    char **turns;
    int count;
} History;

static void clear_history_pairs(History *h) {
    for (int i = 0; i < h->count; ++i) free(h->turns[i]);
    free(h->turns);
    *h = (History){0};
}

static bool repl_command_is(const char *line, const char *command) {
    size_t len = strlen(command);
    if (strncasecmp(line, command, len) != 0) return false;
    line += len;
    while (isspace((unsigned char)*line)) ++line;
    return *line == '\0';
}

static bool is_exit(const char *line) {
    return repl_command_is(line, "/exit") || repl_command_is(line, "/quit") ||
           repl_command_is(line, "exit") || repl_command_is(line, "quit");
}

static bool process_repl_command(const char *line, CKReplV8 *opt, History *history, char **owned_system) {
    if (!line) return false;

    if (is_exit(line)) {
        *opt->exit_requested = 1;
        return true;
    }
    if (line[0] != '/') return false;
    if (repl_command_is(line, "/help")) {
        printf("REPL Commands:\n");
        printf("  /exit, /quit        Exit\n");
        printf("  /reset              Clear conversation and KV cache\n");
        printf("  /timing, /stats     Toggle timing display\n");
        printf("  /temp <value>       Set temperature (0 = greedy)\n");
        printf("  /top-p <value>      Set top-p\n");
        printf("  /system <text>      Set system prompt\n");
        printf("  /clear              Clear system prompt\n");
        printf("  /verbose            Toggle verbose mode\n");
        return true;
    }
    if (repl_command_is(line, "/reset")) {
        clear_history_pairs(history);
        if (opt->memory) puts("[Conversation cleared]");
        if (opt->reset) {
            opt->reset();
            printf("[KV cache reset]\n");
        }
        return true;
    }
    if (repl_command_is(line, "/timing") || repl_command_is(line, "/stats")) {
        opt->timing = !opt->timing;
        printf("[Timing %s]\n", opt->timing ? "enabled" : "disabled");
        return true;
    }
    if (repl_command_is(line, "/verbose")) {
        opt->verbose = !opt->verbose;
        printf("[Verbose %s]\n", opt->verbose ? "enabled" : "disabled");
        return true;
    }
    if (repl_command_is(line, "/validate")) {
        puts("Kernel validation is a control-plane diagnostic. Use scripts/ck_chat.py --validate.");
        return true;
    }
    if (!strncmp(line, "/temp ", 6)) {
        if (!opt->parse_sampler(line + 6, false, &opt->temperature)) return true;
        printf("[Temperature set to %.2f]\n", opt->temperature);
        return true;
    }
    if (!strncmp(line, "/top-p ", 7)) {
        if (!opt->parse_sampler(line + 7, true, &opt->top_p)) return true;
        printf("[Top-p set to %.2f]\n", opt->top_p);
        return true;
    }
    if (!strncmp(line, "/system ", 8)) {
        char *next = strdup(line + 8);
        if (!next) {
            fprintf(stderr, "Error: unable to save system prompt\n");
            return true;
        }
        free(*owned_system);
        *owned_system = next;
        opt->system_prompt = next;
        printf("[System prompt set]\n");
        return true;
    }
    if (repl_command_is(line, "/clear")) {
        free(*owned_system);
        *owned_system = NULL;
        opt->system_prompt = NULL;
        printf("[System prompt cleared]\n");
        return true;
    }

    printf("Unknown command: %s\n", line);
    return true;
}

static char *read_repl_line(const char *prompt) {
#ifdef HAVE_READLINE
    return readline(prompt);
#else
    printf("%s", prompt);
    fflush(stdout);
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length = getline(&line, &capacity, stdin);
    if (length < 0) {
        free(line);
        return NULL;
    }
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
        line[--length] = '\0';
    }
    return line;
#endif
}

static bool is_repl_submit_line(const char *line) {
    if (!line) return false;
    while (*line && isspace((unsigned char)*line)) line++;
    size_t length = strlen(line);
    while (length > 0 && isspace((unsigned char)line[length - 1])) length--;
    return (length == 1 && line[0] == '/') ||
           (length == 5 && !strncmp(line, "/send", 5));
}

static bool append_repl_line(char **turn, size_t *length, size_t *capacity, const char *line) {
    const size_t line_length = strlen(line);
    const size_t separator = *length > 0 ? 1 : 0;
    const size_t needed = *length + separator + line_length + 1;
    if (needed > *capacity) {
        size_t next = *capacity ? *capacity : 256;
        while (next < needed) {
            if (next > SIZE_MAX / 2) return false;
            next *= 2;
        }
        char *grown = (char *)realloc(*turn, next);
        if (!grown) return false;
        *turn = grown;
        *capacity = next;
    }
    if (separator) (*turn)[(*length)++] = '\n';
    memcpy(*turn + *length, line, line_length);
    *length += line_length;
    (*turn)[*length] = '\0';
    return true;
}

static char *read_repl_turn(bool multiline_input) {
    char *turn = NULL;
    size_t length = 0;
    size_t capacity = 0;

    for (;;) {
        char *line = read_repl_line(
            length == 0 ? "\033[1;32mYou:\033[0m " : "\033[1;32m...\033[0m "
        );
        if (!line) {
            free(turn);
            return NULL;
        }

        if (!multiline_input) {
#ifdef HAVE_READLINE
            if (*line) add_history(line);
#endif
            return line;
        }

        if (length == 0 && (is_exit(line) || (line[0] == '/' && !is_repl_submit_line(line)))) {
#ifdef HAVE_READLINE
            add_history(line);
#endif
            return line;
        }
        if (is_repl_submit_line(line)) {
            free(line);
            if (!turn) turn = strdup("");
#ifdef HAVE_READLINE
            if (turn && *turn) add_history(turn);
#endif
            return turn;
        }
        if (!append_repl_line(&turn, &length, &capacity, line)) {
            fprintf(stderr, "Error: multiline input exceeds available memory\n");
            free(line);
            free(turn);
            return NULL;
        }
        free(line);
    }
}

typedef struct {
    char *text;
    size_t length, capacity;
    bool failed;
} Response;

static int collect(void *opaque, int32_t token, const char *piece, size_t bytes, int32_t index) {
    (void)token;
    (void)index;
    Response *r = opaque;
    if (r->failed || !piece || !bytes || bytes > INT_MAX - r->length ||
        memchr(piece, 0, bytes)) goto fail;
    size_t needed = r->length + bytes + 1;
    if (needed > r->capacity) {
        size_t capacity = r->capacity ? r->capacity : 256;
        while (capacity < needed) capacity *= 2;
        char *text = realloc(r->text, capacity);
        if (!text) goto fail;
        r->text = text;
        r->capacity = capacity;
    }
    memcpy(r->text + r->length, piece, bytes);
    r->length += bytes;
    r->text[r->length] = 0;
    return 0;
fail:
    r->failed = true;
    return 1;
}

/* Takes ownership of line. Keep complete pairs only. */
static int run_turn(History *history, CKReplV8 *opt, void *context, char *line) {
    if (!opt->memory) {
        const char *turn[] = {line};
        int rc = opt->generate(context, opt, turn, 1, NULL, NULL);
        free(line);
        return rc;
    }
    size_t count = (size_t)history->count + 2;
    if (count > INT_MAX || count > SIZE_MAX / sizeof(*history->turns)) {
        free(line);
        return -1;
    }
    char **turns = realloc(history->turns, count * sizeof(*turns));
    if (!turns) {
        free(line);
        return -1;
    }
    history->turns = turns;
    turns[history->count] = line;
    Response reply = {0};
    int rc = opt->generate(context, opt, (const char *const *)turns, history->count + 1,
                           collect, &reply);
    if (!rc && !reply.failed && !reply.text) reply.text = strdup("");
    if (rc || reply.failed || !reply.text) {
        free(line);
        free(reply.text);
        fprintf(stderr, "Conversation unchanged. Turn was interrupted or could not be retained.\n");
        return rc > 0 && !reply.failed ? 0 : -1;
    }
    turns[history->count + 1] = reply.text;
    history->count += 2;
    return 0;
}

int ck_repl_run_v8(CKReplV8 options, void *context) {
    History history = {0};
    char *owned_system = NULL;
    int status = 0;
#ifdef HAVE_READLINE
    const char *home = getenv("HOME");
    char path[4096];
    int n = home ? snprintf(path, sizeof(path), "%s/%s", home, CK_CLI_HISTORY_FILE) : -1;
    if (n > 0 && n < (int)sizeof(path)) read_history(path);
#endif
    if (options.memory) puts("[Conversation memory enabled. Full turns are replayed. /reset clears history.]");
    if (options.multiline_input)
        puts("[Multiline input enabled; finish each turn with /send or / on its own line]");
    while (!*options.exit_requested) {
        char *line = read_repl_turn(options.multiline_input);
        if (!line) break;
        if (!*line || process_repl_command(line, &options, &history, &owned_system)) {
            free(line);
            continue;
        }
        printf("\033[1;34mAssistant:\033[0m ");
        fflush(stdout);
        if (run_turn(&history, &options, context, line)) status = 1;
    }
    clear_history_pairs(&history);
    free(owned_system);
#ifdef HAVE_READLINE
    if (n > 0 && n < (int)sizeof(path)) write_history(path);
#endif
    return status;
}
#endif
