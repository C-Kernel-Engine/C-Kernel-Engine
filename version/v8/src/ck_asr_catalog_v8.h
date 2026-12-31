/* Trusted deployment configuration only. Hold each distinct generated pair
 * open until the single-flight HTTP loop has stopped. */
#include <json-c/json.h>

typedef struct {
    ModelAPI decoder, encoder;
    AudioPair pair;
    CLIOptions options;
    char paths[6][4096];
} CatalogPair;

static int catalog_paths(char paths[][4096], const char *base, json_object *item, const char *key) {
    json_object *obj = json_object_object_get(item, key);
    if (!json_object_is_type(obj, json_type_string)) return 0;
    const char *dir = json_object_get_string(obj);
    if (!*dir || strlen(dir) != (size_t)json_object_get_string_len(obj)) return 0;
    const char *files[] = {"libmodel.so", "weights.bump", "weights_manifest.map"};
    for (int i=0; i<3; i++)
        if (snprintf(paths[i], 4096, "%s%s/%s", dir[0]=='/' ? "" : base, dir, files[i]) >= 4096)
            return 0;
    return 1;
}

static int catalog_load(CatalogPair *slot, const char *base, json_object *spec, size_t index, const CKASRProfile *profile) {
    if (!json_object_is_type(spec, json_type_object) || json_object_object_length(spec) != 3)
        return 0;
    json_object *declared = json_object_object_get(spec, "family");
    /* Check the entire JSON string, including any embedded NUL bytes. */
    if (!profile || !profile->family ||
        !json_object_is_type(declared, json_type_string) ||
        (size_t)json_object_get_string_len(declared) != strlen(profile->family) ||
        memcmp(json_object_get_string(declared), profile->family, strlen(profile->family))) return 0;
    if (!catalog_paths(slot->paths, base, spec, "decoder") ||
        !catalog_paths(slot->paths+3, base, spec, "encoder")) return 0;
    CLIOptions *opt = &slot->options;
    ModelAPI *dec = &slot->decoder, *enc = &slot->encoder;
    if (!parse_args(0, NULL, opt, slot->paths[0], slot->paths[1], slot->paths[2])) return 0;
    for (int j=0; j<2; j++) {
        ModelAPI *api = j ? enc : dec;
        char (*paths)[4096] = slot->paths+3*j;
        if (!load_model_api(paths[0], api)) {
            memset(api, 0, sizeof(*api));
            return 0;
        }
        /* Generated libraries have process-global model state. */
        for (size_t i=1; i<=index; ++i)
            if (api->handle == (slot-i)->decoder.handle || api->handle == (slot-i)->encoder.handle) {
                api->free_fn = NULL;
                return 0;
            }
        if (j && enc->handle == dec->handle) { enc->free_fn = NULL; return 0; }
        if (!validate_runtime_descriptor(&api->descriptor) || initialize_model_api(api, paths[1], paths[2])) return 0;
    }
    if (!(dec->descriptor.capabilities & CK_MODEL_CAP_ENCODER_MEMORY) ||
        !(enc->descriptor.capabilities & CK_MODEL_CAP_AUDIO_WAV_ENCODER) ||
        !(enc->descriptor.capabilities & CK_MODEL_CAP_ENCODER_OUTPUT) ||
        !dec->kv_reset || !dec->build_generation_prefix || !dec->apply_generation_policy ||
        enc->descriptor.primary_input_tokens != dec->descriptor.encoder_memory_tokens ||
        enc->descriptor.primary_input_dim != dec->descriptor.encoder_memory_dim ||
        !dec->get_num_stop_tokens || !dec->get_stop_tokens) return 0;
    opt->eos_count = dec->get_num_stop_tokens();
    if (opt->eos_count <= 0 || opt->eos_count > CK_CLI_EOS_MAX || !dec->get_stop_tokens()) return 0;
    memcpy(opt->eos_ids, dec->get_stop_tokens(), opt->eos_count * sizeof(int32_t));
    if (dec->kv_enable && dec->get_context) dec->kv_enable(dec->get_context());
    slot->pair = (AudioPair){ .encoder=enc, .decoder=dec, .options=opt };
    return resolve_symbol(enc->handle, "audio_wav_parse_memory", (void **)&slot->pair.parse_wav, true);
}

static int catalog_server(const char *file, int port, const CKASRProfile *profile) {
    char base[4096];
    if (!realpath(file, base)) return 1;
    strrchr(base, '/')[1] = 0;
    json_object *root = json_object_from_file(file);
    json_object *models = json_object_object_get(root, "models");
    json_object *def = json_object_object_get(root, "default");
    int rc = 1;
    if (!json_object_is_type(root, json_type_object) || json_object_object_length(root)!=2 ||
        !json_object_is_type(def, json_type_string) || !json_object_is_type(models, json_type_object) ||
        !json_object_object_get(models,json_object_get_string(def))) goto done;
    int n = json_object_object_length(models);
    if (n < 1 || n > 8) goto done;
    CatalogPair *slots = calloc(n, sizeof(*slots));
    CKASREntry entries[8];
    if (!slots) goto done;
    int index = 0;
    json_object_object_foreach(models, name, spec) {
        if (!*name || strlen(name) > 128 ||
            strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != strlen(name) ||
            !catalog_load(slots+index, base, spec, index, profile)) goto cleanup;
        entries[index] = (CKASREntry){name, &slots[index].pair, audio_supports_hints(&slots[index].decoder)};
        if (!strcmp(name,json_object_get_string(def))) {
            CKASREntry tmp = entries[0]; entries[0] = entries[index]; entries[index] = tmp;
        }
        index++;
    }
    rc = ck_http_catalog_v8(profile, entries, n, transcribe_upload, port);
cleanup:
    for (int i=n-1; i>=0; i--) {
        ModelAPI *apis[] = {&slots[i].encoder, &slots[i].decoder};
        for (int j=0; j<2; j++) {
            if (apis[j]->free_fn) apis[j]->free_fn();
            if (apis[j]->handle) dlclose(apis[j]->handle);
        }
    }
    free(slots);
done:
    json_object_put(root);
    if (rc) fprintf(stderr, "Cannot serve ASR catalog. Supply distinct compatible encoder and decoder pairs.\n");
    return rc;
}
