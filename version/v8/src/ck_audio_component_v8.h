#ifndef CK_AUDIO_COMPONENT_V8_H
#define CK_AUDIO_COMPONENT_V8_H

/* The generated API is scoped to one component. Encoder and decoder may
 * export identical names and must never share a global symbol namespace. */
typedef int (*ck_init_fn)(const char *, const char *);
typedef void (*ck_free_fn)(void);
typedef struct {
    void *handle;
    ck_init_fn init;
    ck_free_fn free_model;
} CKComponent;

void *ck_symbol(void *library, const char *name);
int ck_open_component(CKComponent *component, const char *library_path,
                      const char *weights_path, const char *manifest_path);
void ck_close_component(CKComponent *component);

#endif
