/* Standalone consumer of the generated vision, text, and action bundles. */
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bf16_utils.h"
#include "reki_replay_layout.h"

enum { CAMERAS = 2, IMAGE_SIDE = 256, CHANNELS = 3, VISUAL_ROWS = 64, WIDTH = 2048, ROWS = 182 };
static float image[CHANNELS * IMAGE_SIDE * IMAGE_SIDE];
static float hidden[ROWS * WIDTH];

static void require(int condition, const char *description)
{
    if (!condition) {
        fprintf(stderr, "REKI native replay: %s\n", description);
        exit(1);
    }
}

static void *open_component(const char *path)
{
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        exit(1);
    }
    return library;
}

static void *symbol(void *library, const char *name)
{
    void *address = dlsym(library, name);
    require(address != NULL, name);
    return address;
}

static void read_exact(FILE *source, void *destination, size_t bytes)
{
    require(fread(destination, 1, bytes, source) == bytes, "reading request packet");
}

typedef int (*init_fn)(const char *, const char *);
typedef void (*free_fn)(void);
typedef int (*image_fn)(const float *, int, int, int);
typedef int (*vision_output_fn)(const float **, int *, int *);
typedef int (*embed_fn)(const int32_t *, int, int);
typedef int (*write_embeddings_fn)(const float *, int, int, int);
typedef int (*positioned_fn)(int, const int32_t *, size_t, float *, size_t);
typedef int (*action_fn)(uint8_t *, size_t);

int main(int argc, char **argv)
{
    require(argc == 11, "expected vision and decoder libraries, their weights and maps, action library, arena, request, and output");
    FILE *request = fopen(argv[9], "rb");
    require(request != NULL, "opening request");
    int32_t tokens[ROWS];
    int32_t positions[4 * ROWS];
    int32_t spans[CAMERAS];
    read_exact(request, tokens, sizeof(tokens));
    read_exact(request, positions, sizeof(positions));
    read_exact(request, spans, sizeof(spans));
    require(spans[0] >= 0 && spans[0] <= ROWS - VISUAL_ROWS &&
            spans[1] >= spans[0] + VISUAL_ROWS && spans[1] <= ROWS - VISUAL_ROWS,
            "visual spans exceed or overlap decoder rows");

    void *vision = open_component(argv[1]);
    void *decoder = open_component(argv[4]);
    init_fn init_vision = (init_fn)symbol(vision, "ck_model_init_with_manifest");
    init_fn init_decoder = (init_fn)symbol(decoder, "ck_model_init_with_manifest");
    require(init_vision(argv[2], argv[3]) == 0, "initializing vision");
    require(init_decoder(argv[5], argv[6]) == 0, "initializing decoder");
    free_fn reset_vision = (free_fn)symbol(vision, "ck_model_kv_cache_reset");
    image_fn run_image = (image_fn)symbol(vision, "ck_model_run_image_tensor_f32");
    vision_output_fn get_vision = (vision_output_fn)symbol(vision, "ck_model_get_encoder_output");
    embed_fn embed = (embed_fn)symbol(decoder, "ck_model_embed_tokens_at");
    write_embeddings_fn inject = (write_embeddings_fn)symbol(decoder, "ck_model_write_embeddings_ex");
    positioned_fn prefill = (positioned_fn)symbol(decoder, "ck_model_prefill_positioned_features");

    require(embed(tokens, ROWS, 0) == ROWS, "embedding text tokens");
    for (int camera = 0; camera < CAMERAS; ++camera) {
        read_exact(request, image, sizeof(image));
        reset_vision();
        require(run_image(image, CHANNELS, IMAGE_SIDE, IMAGE_SIDE) == 0, "running camera encoder");
        const float *visual = NULL;
        int rows = 0, width = 0;
        require(get_vision(&visual, &rows, &width) == 0 && visual &&
                rows == VISUAL_ROWS && width == WIDTH, "reading camera output");
        require(inject(visual, rows, width, spans[camera]) == rows, "binding camera output");
    }
    require(fgetc(request) == EOF && !ferror(request), "unexpected bytes in request");
    fclose(request);
    require(prefill(ROWS, positions, 4 * ROWS, hidden, ROWS * WIDTH) == 0, "running positioned decoder");
    ((free_fn)symbol(decoder, "ck_model_free"))();
    ((free_fn)symbol(vision, "ck_model_free"))();

    int fd = open(argv[8], O_RDONLY);
    struct stat info;
    require(fd >= 0 && fstat(fd, &info) == 0 && info.st_size == REPLAY_ARENA_BYTES, "opening action arena");
    uint8_t *arena = mmap(NULL, REPLAY_ARENA_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    require(arena != MAP_FAILED, "mapping action arena");
    close(fd);
    uint16_t *features = (uint16_t *)(arena + REPLAY_VLM_OFFSET);
    for (size_t i = 0; i < ROWS * WIDTH; ++i) {
        require(isfinite(hidden[i]), "nonfinite decoder output");
        features[i] = float_to_bf16(hidden[i]);
    }
    void *action = open_component(argv[7]);
    action_fn schedule = (action_fn)symbol(action, "ck_reki_conditioned_schedule");
    require(schedule(arena, REPLAY_ARENA_BYTES) == 0, "running generated action schedule");
    FILE *output = fopen(argv[10], "wb");
    require(output != NULL, "opening output file");
    for (size_t step = 0; step < sizeof(replay_action_offsets) / sizeof(replay_action_offsets[0]); ++step) {
        const void *row = arena + replay_action_offsets[step];
        require(fwrite(row, 1, REPLAY_ACTION_BYTES, output) == REPLAY_ACTION_BYTES, "writing action");
    }
    require(fclose(output) == 0, "closing action output");
    munmap(arena, REPLAY_ARENA_BYTES);
    dlclose(action);
    dlclose(decoder);
    dlclose(vision);
    return 0;
}
