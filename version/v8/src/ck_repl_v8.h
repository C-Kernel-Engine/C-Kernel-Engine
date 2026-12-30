#ifndef CK_REPL_V8_H
#define CK_REPL_V8_H

#include <stdbool.h>
#include <signal.h>
#include "ck_session_v8.h"

/* Interactive policy only. The caller owns model execution and rendering.
 * Complete turns alternate user and assistant, ending with the current user.
 * A nonzero generation result discards the pending pair. */
typedef struct CKReplV8 {
    const char *system_prompt;
    float temperature, top_p;
    bool timing, verbose, memory, multiline_input;
    volatile sig_atomic_t *exit_requested;
    void (*reset)(void);
    bool (*parse_sampler)(const char *, bool, float *);
    int (*generate)(void *, const struct CKReplV8 *, const char *const *, int,
                    ck_session_token_callback_v8, void *);
} CKReplV8;

int ck_repl_run_v8(CKReplV8 options, void *context);

#endif
