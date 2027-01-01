#ifndef CK_SERVING_V8_H
#define CK_SERVING_V8_H
#include <stddef.h>

/* In-process ABI. The native host and generated library share json-c.
 * Inputs are borrowed for the call. Render returns malloc storage, finish
 * returns an owned array of normalized calls and may shorten visible text.
 * The immutable table lives until model unload. No per-request globals. */
struct json_object;
struct CKServingJsonV1;
typedef struct {
    unsigned version;
    size_t size;
    const char *protocol;
    int namespaces;
    const char *stop_after;
    char *(*render)(struct json_object *definitions, struct json_object *ordered_tools,
                    const char *system, struct json_object *turns, int *private_prefix);
    struct json_object *(*finish)(struct json_object *definitions, char *text, size_t *length,
                                  int private_prefix, int complete, int multiple);
    int (*bind_json)(const struct CKServingJsonV1 *host, size_t size);
    /* Optional tail for plain chat. Buffer streams until recipient selection. */
    void (*visible_text)(char *text, size_t *length);
} CKServingV1;
#endif
