#if __has_include("mtmd-subcontext.h")
#define CK_MTMD_SUBCONTEXT 1
#include "mtmd-subcontext.h"
using clip_ctx = mtmd_subcontext;
using clip_image_f32 = mtmd_image_f32;
using clip_image_u8 = mtmd_image_u8;

static int clip_n_mmproj_embd(const clip_ctx *ctx) { return ctx->model.n_mmproj_embd(); }
static int clip_n_output_tokens(const clip_ctx *ctx, const clip_image_f32 *img) {
    return ctx->model.n_output_tokens(img);
}
static bool clip_image_encode(clip_ctx *ctx, int threads, clip_image_f32 *image,
                              std::vector<float> &out) {
    mtmd_image_f32_batch batch;
    batch.entries.push_back(std::move(*image));
    mtmd_subctx_encode_params params{};
    params.imgs = &batch;
    params.n_threads = threads;
    params.out_embd = &out;
    const auto expected = out.size();
    try {
        return ctx->encode(&params) && out.size() == expected;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "mtmd encode failed: %s\n", e.what());
        return false;
    }
}
#else
#include "clip.h"
#include "clip-impl.h"
#endif
#ifdef CK_MTMD_IMAGE_PREPROC_API
#include "mtmd-image.h"
#endif

#include "ggml-backend.h"
#include "ggml.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace {

constexpr char CKDUMP_MAGIC[8] = {'C', 'K', 'D', 'M', 'P', '\0', '\0', '\0'};
constexpr uint32_t CKDUMP_VERSION = 1;

struct CKDumpFileHeader {
    char magic[8];
    uint32_t version;
    int32_t layer_id;
    char op_name[32];
    uint32_t dtype;
    uint32_t rank;
    int64_t shape[4];
    uint32_t elem_count;
    int32_t token_id;
    uint8_t reserved[32];
} __attribute__((packed));

static_assert(sizeof(CKDumpFileHeader) == 128, "CKDumpFileHeader must be 128 bytes");

struct DumpState {
    FILE *file = nullptr;
    FILE *meta_file = nullptr;
    std::filesystem::path directory;
    bool dump_all = false;
    bool capture_conv_operands = false;
    bool invalid_conv_capture = false;
    int conv_index = 0;
    int conv_seen = 0;
    int im2col_seen = 0;
    int conv_layout_seen = 0;
    const ggml_tensor *selected_im2col = nullptr;
    const ggml_tensor *selected_conv_result = nullptr;
    bool has_exact_layer = false;
    int32_t exact_layer = -1;
    std::unordered_set<std::string> names;
};

struct CKMtmdClipHandle {
    clip_ctx *ctx = nullptr;
    DumpState dump;
#ifdef CK_MTMD_SUBCONTEXT
    // The subcontext borrows the model, scheduler and callback state.
    mtmd_models models;
    std::unique_ptr<mtmd_backends> backends;
    std::unique_ptr<mtmd_subcontext> vision;
#endif
};

static const std::array<const char *, 24> kDefaultDumpNames = {
    "patch_bias",
    "inp_pos_emb",
    "ln1",
    "post_ln",
    "Qcur",
    "Kcur",
    "Vcur",
    "v_attn_perm",
    "Qcur_rope",
    "Kcur_rope",
    "kq_scores",
    "kq_softmax",
    "kqv_raw",
    "kqv_out",
    "attn_out",
    "ffn_inp",
    "ffn_inp_normed",
    "ffn_up_b",
    "ffn_gelu",
    "ffn_out",
    "layer_out",
    "projector_in",
    "projector_out",
    "vision_output",
};

static bool parse_layer_suffix(const std::string &raw_name, std::string &base_name, int32_t &layer_id) {
    layer_id = -1;
    base_name = raw_name;
    const size_t dash = raw_name.rfind('-');
    if (dash == std::string::npos || dash + 1 >= raw_name.size()) {
        return false;
    }
    for (size_t i = dash + 1; i < raw_name.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(raw_name[i]))) {
            return false;
        }
    }
    base_name = raw_name.substr(0, dash);
    layer_id = std::atoi(raw_name.c_str() + dash + 1);
    return true;
}

static float get_float_value(
    const uint8_t *data,
    ggml_type type,
    const size_t *nb,
    size_t i0,
    size_t i1,
    size_t i2,
    size_t i3) {
    const size_t idx = i3 * nb[3] + i2 * nb[2] + i1 * nb[1] + i0 * nb[0];
    switch (type) {
        case GGML_TYPE_F32:
            return *(const float *) (data + idx);
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*(const ggml_fp16_t *) (data + idx));
        case GGML_TYPE_BF16:
            return ggml_bf16_to_fp32(*(const ggml_bf16_t *) (data + idx));
        case GGML_TYPE_I64:
            return (float) *(const int64_t *) (data + idx);
        case GGML_TYPE_I32:
            return (float) *(const int32_t *) (data + idx);
        case GGML_TYPE_I16:
            return (float) *(const int16_t *) (data + idx);
        case GGML_TYPE_I8:
            return (float) *(const int8_t *) (data + idx);
        default:
            return 0.0f;
    }
}

static std::vector<float> flatten_tensor(const ggml_tensor *t, const uint8_t *raw) {
    std::vector<float> out;
    if (!t || !raw) {
        return out;
    }

    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    if (ne0 <= 0 || ne1 < 0 || ne2 < 0 || ne3 < 0) {
        return out;
    }

    out.reserve((size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3);
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    out.push_back(get_float_value(raw, t->type, t->nb, (size_t) i0, (size_t) i1, (size_t) i2, (size_t) i3));
                }
            }
        }
    }
    return out;
}

static bool should_dump_tensor(const DumpState *state, const ggml_tensor *t, std::string &base_name, int32_t &layer_id) {
    if (!state || !state->file || !t) {
        return false;
    }
    const char *raw_name_c = ggml_get_name(t);
    if (!raw_name_c || !raw_name_c[0]) {
        return false;
    }
    parse_layer_suffix(raw_name_c, base_name, layer_id);
    if (state->has_exact_layer && layer_id >= 0 && layer_id != state->exact_layer) {
        return false;
    }
    if (state->dump_all) {
        return true;
    }
    return state->names.find(base_name) != state->names.end();
}

static void write_ckdump_record(FILE *file, const std::string &op_name, int32_t layer_id, const std::vector<float> &flat) {
    if (!file || flat.empty()) {
        return;
    }

    CKDumpFileHeader header{};
    std::memcpy(header.magic, CKDUMP_MAGIC, sizeof(CKDUMP_MAGIC));
    header.version = CKDUMP_VERSION;
    header.layer_id = layer_id;
    std::strncpy(header.op_name, op_name.c_str(), sizeof(header.op_name) - 1);
    header.op_name[sizeof(header.op_name) - 1] = '\0';
    header.dtype = 0;
    header.rank = 1;
    header.shape[0] = (int64_t) flat.size();
    header.elem_count = (uint32_t) flat.size();
    header.token_id = 0;

    std::fwrite(&header, sizeof(header), 1, file);
    std::fwrite(flat.data(), sizeof(float), flat.size(), file);
    std::fflush(file);
}

static bool meta_dump_enabled() {
    const char *v = std::getenv("CK_LLAMA_PARITY_META");
    return v && v[0] && std::strcmp(v, "0") != 0;
}

static void write_meta_record(FILE *file, const std::string &op_name, int32_t layer_id, const ggml_tensor *t) {
    if (!file || !t) {
        return;
    }
    std::fprintf(
        file,
        "{\"name\":\"%s\",\"layer_id\":%d,\"type\":%d,"
        "\"ne\":[%lld,%lld,%lld,%lld],"
        "\"nb\":[%zu,%zu,%zu,%zu]}\n",
        op_name.c_str(),
        layer_id,
        (int) t->type,
        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
        (size_t) t->nb[0], (size_t) t->nb[1], (size_t) t->nb[2], (size_t) t->nb[3]);
    std::fflush(file);
}

static const ggml_tensor *unwrap_conv_view(const ggml_tensor *tensor) {
    for (int depth = 0; tensor && depth < 6; ++depth) {
        if (tensor->op == GGML_OP_IM2COL) {
            return tensor;
        }
        if (tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW &&
            tensor->op != GGML_OP_CONT && tensor->op != GGML_OP_PERMUTE) {
            return nullptr;
        }
        tensor = tensor->src[0];
    }
    return nullptr;
}

static bool follows_layout_edge(const ggml_tensor *tensor, const ggml_tensor *source, int depth = 0) {
    if (tensor == source) {
        return true;
    }
    if (!tensor || depth >= 8 || (tensor->op != GGML_OP_RESHAPE &&
        tensor->op != GGML_OP_VIEW && tensor->op != GGML_OP_CONT &&
        tensor->op != GGML_OP_PERMUTE && tensor->op != GGML_OP_TRANSPOSE)) {
        return false;
    }
    return follows_layout_edge(tensor->src[0], source, depth + 1);
}

static void dump_conv_operand(DumpState *state, const ggml_tensor *tensor,
                              const char *role, const char *edge, int capture_id) {
    if (!state || !state->meta_file) {
        return;
    }
    const char *status = "unavailable";
    std::string raw_name;
    if (tensor && tensor->buffer && !ggml_is_quantized(tensor->type)) {
        const size_t nbytes = ggml_nbytes(tensor);
        if (nbytes > 0 && nbytes <= ((size_t) 256 << 20)) {
            std::vector<uint8_t> raw(nbytes);
            ggml_backend_tensor_get(tensor, raw.data(), 0, nbytes);
            raw_name = "conv_" + std::to_string(capture_id) + "_" + role + ".raw";
            const auto raw_path = state->directory / raw_name;
            if (FILE *file = std::fopen(raw_path.c_str(), "wb")) {
                const bool written = std::fwrite(raw.data(), 1, nbytes, file) == nbytes;
                std::fclose(file);
                if (written) {
                    std::error_code error;
                    std::filesystem::permissions(raw_path, std::filesystem::perms::owner_read |
                        std::filesystem::perms::owner_write, std::filesystem::perm_options::replace, error);
                    if (!error) {
                        const auto flat = flatten_tensor(tensor, raw.data());
                        write_ckdump_record(state->file, role, -1, flat);
                        status = "observed";
                    }
                }
            }
        }
    }
    std::fprintf(state->meta_file,
        "{\"capture_id\":%d,\"role\":\"%s\",\"source_edge\":\"%s\","
        "\"status\":\"%s\",\"raw_file\":\"%s\",\"op\":\"%s\","
        "\"type\":%d,\"ne\":[%lld,%lld,%lld,%lld],\"nb\":[%zu,%zu,%zu,%zu]",
        capture_id, role, edge, status, raw_name.c_str(),
        tensor ? ggml_op_name(tensor->op) : "missing",
        tensor ? (int) tensor->type : -1,
        tensor ? (long long) tensor->ne[0] : 0, tensor ? (long long) tensor->ne[1] : 0,
        tensor ? (long long) tensor->ne[2] : 0, tensor ? (long long) tensor->ne[3] : 0,
        tensor ? (size_t) tensor->nb[0] : 0, tensor ? (size_t) tensor->nb[1] : 0,
        tensor ? (size_t) tensor->nb[2] : 0, tensor ? (size_t) tensor->nb[3] : 0);
    if (tensor && tensor->op == GGML_OP_IM2COL && tensor->src[0]) {
        int32_t geometry[7]{};
        std::memcpy(geometry, tensor->op_params, sizeof(geometry));
        std::fprintf(state->meta_file,
            ",\"convolution\":{\"kernel\":[%lld,%lld],\"stride\":[%d,%d],"
            "\"padding\":[%d,%d],\"dilation\":[%d,%d],\"groups\":1,\"is_2d\":%d}",
            (long long) tensor->src[0]->ne[0], (long long) tensor->src[0]->ne[1],
            geometry[0], geometry[1], geometry[2], geometry[3],
            geometry[4], geometry[5], geometry[6]);
    }
    std::fputs("}\n", state->meta_file);
    std::fflush(state->meta_file);
}

static bool ck_mtmd_dump_eval_callback(struct ggml_tensor *t, bool ask, void *user_data) {
    auto *state = static_cast<DumpState *>(user_data);
    if (state && state->capture_conv_operands && t && t->op == GGML_OP_IM2COL &&
        t->op_params[6] == 1 && t->src[1]) {
        if (ask) {
            return true;
        }
        const int index = state->im2col_seen++;
        if (index == state->conv_index) {
            // The source image may share storage with a later matmul output.
            dump_conv_operand(state, t->src[1], "conv_image", "im2col.src[1]", index);
            dump_conv_operand(state, t, "conv_im2col", "mul_mat.src[0].im2col", index);
            state->selected_im2col = t;
        }
        return true;
    }
    if (state && state->capture_conv_operands && state->selected_conv_result &&
        t && t->op == GGML_OP_CONT && state->conv_layout_seen < 2 &&
        follows_layout_edge(t->src[0], state->selected_conv_result)) {
        if (ask) {
            return true;
        }
        const std::string role = "conv_layout_" + std::to_string(state->conv_layout_seen++);
        dump_conv_operand(state, t, role.c_str(), "layout_descendant_of_mul_mat", state->conv_index);
        return true;
    }
    if (state && state->capture_conv_operands && t && t->op == GGML_OP_MUL_MAT) {
        const ggml_tensor *im2col = unwrap_conv_view(t->src[0]);
        int32_t is_2d = 0;
        if (im2col) {
            is_2d = im2col->op_params[6];
        }
        if (im2col && is_2d == 1 && im2col->src[1]) {
            if (ask) {
                return true;
            }
            const int index = state->conv_seen;
            if (index == state->conv_index) {
                if (im2col != state->selected_im2col) {
                    state->invalid_conv_capture = true;
                } else {
                    dump_conv_operand(state, t->src[1], "conv_weight", "mul_mat.src[1]", index);
                    dump_conv_operand(state, t, "conv_result", "mul_mat.output", index);
                    state->selected_conv_result = t;
                }
            }
            ++state->conv_seen;
            return true;
        }
    }
    std::string base_name;
    int32_t layer_id = -1;
    if (!should_dump_tensor(state, t, base_name, layer_id)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (ggml_is_quantized(t->type)) {
        return true;
    }

    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0) {
        return true;
    }

    std::vector<uint8_t> raw(nbytes);
    if (ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(raw.data(), t->data, nbytes);
    } else {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    }

    std::vector<float> flat = flatten_tensor(t, raw.data());
    write_ckdump_record(state->file, base_name, layer_id, flat);
    write_meta_record(state->meta_file, base_name, layer_id, t);
    return true;
}

static void dump_state_init(DumpState &state) {
    const char *dir_env = std::getenv("CK_LLAMA_PARITY_DIR");
    if (!dir_env || !dir_env[0]) {
        return;
    }

    std::filesystem::create_directories(dir_env);
    state.directory = dir_env;
    std::filesystem::path dump_path = std::filesystem::path(dir_env) / "dump.bin";
    state.file = std::fopen(dump_path.c_str(), "wb");
    if (!state.file) {
        return;
    }
    const char *conv_env = std::getenv("CK_LLAMA_PARITY_CONV_INDEX");
    if (conv_env && conv_env[0]) {
        char *end = nullptr;
        const long requested = std::strtol(conv_env, &end, 10);
        if (end && *end == '\0' && requested >= 0 && requested <= 1000000) {
            state.capture_conv_operands = true;
            state.conv_index = (int) requested;
        } else {
            state.invalid_conv_capture = true;
        }
    }
    if (meta_dump_enabled() || state.capture_conv_operands) {
        std::filesystem::path meta_path = std::filesystem::path(dir_env) / "meta.jsonl";
        state.meta_file = std::fopen(meta_path.c_str(), "wb");
    }
    if (state.capture_conv_operands) {
        std::error_code error;
        std::filesystem::permissions(state.directory, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, error);
        if (state.file) {
            std::filesystem::permissions(dump_path, std::filesystem::perms::owner_read |
                std::filesystem::perms::owner_write, std::filesystem::perm_options::replace, error);
        }
        if (state.meta_file) {
            std::filesystem::permissions(state.directory / "meta.jsonl",
                std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                std::filesystem::perm_options::replace, error);
        }
        state.invalid_conv_capture = error || !state.file || !state.meta_file;
    }

    const char *layer_env = std::getenv("CK_LLAMA_PARITY_LAYER");
    if (layer_env && layer_env[0]) {
        state.has_exact_layer = true;
        state.exact_layer = std::atoi(layer_env);
    }

    const char *all_env = std::getenv("CK_LLAMA_PARITY_ALL");
    state.dump_all = all_env && std::atoi(all_env) != 0;
    const char *names_env = std::getenv("CK_LLAMA_PARITY_NAMES");
    if (names_env && names_env[0]) {
        std::stringstream ss(names_env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const size_t first = item.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) {
                continue;
            }
            const size_t last = item.find_last_not_of(" \t\r\n");
            const std::string trimmed = item.substr(first, last - first + 1);
            if (trimmed == "*" || trimmed == "all") {
                state.dump_all = true;
                state.names.clear();
                break;
            }
            state.names.insert(trimmed);
        }
    } else if (!state.dump_all) {
        for (const char *name : kDefaultDumpNames) {
            state.names.insert(name);
        }
    }
}

static void dump_state_close(DumpState &state) {
    if (state.file) {
        std::fclose(state.file);
        state.file = nullptr;
    }
    if (state.meta_file) {
        std::fclose(state.meta_file);
        state.meta_file = nullptr;
    }
    state.has_exact_layer = false;
    state.exact_layer = -1;
    state.names.clear();
    state.dump_all = false;
    state.capture_conv_operands = false;
    state.invalid_conv_capture = false;
    state.conv_seen = 0;
    state.im2col_seen = 0;
    state.conv_layout_seen = 0;
    state.selected_im2col = nullptr;
    state.selected_conv_result = nullptr;
}

static clip_ctx *unwrap_ctx(void *handle_ptr) {
    auto *handle = static_cast<CKMtmdClipHandle *>(handle_ptr);
    return handle ? handle->ctx : nullptr;
}

}  // namespace

extern "C" {

void *ck_mtmd_clip_init(
    const char *mmproj_path,
    int use_gpu,
    int flash_attn_type,
    int image_min_tokens,
    int image_max_tokens,
    int warmup) {
    auto *handle = new CKMtmdClipHandle();
    dump_state_init(handle->dump);
    if (handle->dump.invalid_conv_capture) {
        dump_state_close(handle->dump);
        delete handle;
        return nullptr;
    }

#ifdef CK_MTMD_SUBCONTEXT
    try {
        auto device = mtmd_select_device(use_gpu != 0, nullptr);
        // Let mtmd own device selection and allocation. Its first buffer
        // type is the selected accelerator, or CPU on a CPU-only run.
        auto make_backends = [&](int nodes) {
            return std::make_unique<mtmd_backends>(
                device, 1, nodes, handle->dump.file ? ck_mtmd_dump_eval_callback : nullptr,
                handle->dump.file ? &handle->dump : nullptr);
        };
        constexpr int initial_nodes = 8192; // mtmd_model default
        handle->backends = make_backends(initial_nodes);
        mtmd_model_params params{};
        if (image_min_tokens > 0) params.image_min_tokens = image_min_tokens;
        if (image_max_tokens > 0) params.image_max_tokens = image_max_tokens;
        handle->models = mtmd_model_load(mmproj_path, params, handle->backends->bufts.at(0));
        if (!handle->models.v) throw std::runtime_error("missing vision projector");
        auto &model = *handle->models.v;
        if (model.max_nodes > initial_nodes) handle->backends = make_backends(model.max_nodes);
        mtmd_subctx_params subparams{static_cast<mtmd_flash_attn_type>(flash_attn_type), warmup != 0};
        handle->vision = std::make_unique<mtmd_subcontext>(model, *handle->backends, subparams);
        handle->ctx = handle->vision.get();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "mtmd initialization failed: %s\n", e.what());
    }
#else
    clip_context_params params{};
    params.use_gpu = use_gpu != 0;
    params.flash_attn_type = static_cast<clip_flash_attn_type>(flash_attn_type);
    params.image_min_tokens = image_min_tokens;
    params.image_max_tokens = image_max_tokens;
    params.warmup = warmup != 0;
    params.cb_eval = handle->dump.file ? ck_mtmd_dump_eval_callback : nullptr;
    params.cb_eval_user_data = handle->dump.file ? &handle->dump : nullptr;

    clip_init_result result = clip_init(mmproj_path, params);
    handle->ctx = result.ctx_v;
#endif
    if (!handle->ctx) {
        dump_state_close(handle->dump);
        delete handle;
        return nullptr;
    }
    return handle;
}

void ck_mtmd_clip_free(void *handle_ptr) {
    auto *handle = static_cast<CKMtmdClipHandle *>(handle_ptr);
    if (!handle) {
        return;
    }
#ifdef CK_MTMD_SUBCONTEXT
    handle->vision.reset();
    handle->backends.reset();
#else
    clip_free(handle->ctx);
#endif
    dump_state_close(handle->dump);
    delete handle;
}

int ck_mtmd_clip_n_mmproj_embd(void *handle_ptr) {
    return clip_n_mmproj_embd(unwrap_ctx(handle_ptr));
}

size_t ck_mtmd_clip_embd_nbytes_by_img(void *handle_ptr, int img_w, int img_h) {
    clip_ctx *ctx = unwrap_ctx(handle_ptr);
    if (!ctx || img_w <= 0 || img_h <= 0) {
        return 0;
    }
#ifdef CK_MTMD_CLIP_OBJECT_API
#ifdef CK_MTMD_CLIP_VALUE_API
    clip_image_f32 image;
    image.set_size({img_w, img_h}, false, false);
    const int tokens = clip_n_output_tokens(ctx, &image);
#else
    clip_image_f32_ptr image(clip_image_f32_init());
    image->set_size({img_w, img_h}, false, false);
    const int tokens = clip_n_output_tokens(ctx, image.get());
#endif
    const int embed_dim = clip_n_mmproj_embd(ctx);
    return tokens > 0 && embed_dim > 0
        ? (size_t) tokens * (size_t) embed_dim * sizeof(float)
        : 0;
#else
    return clip_embd_nbytes_by_img(ctx, img_w, img_h);
#endif
}


int ck_mtmd_clip_encode_float_image(void *handle_ptr, int n_threads, float *img, int h, int w, float *vec) {
    clip_ctx *ctx = unwrap_ctx(handle_ptr);
    if (!ctx || !img || !vec || h <= 0 || w <= 0) {
        return 0;
    }
#ifdef CK_MTMD_CLIP_OBJECT_API
#ifdef CK_MTMD_CLIP_VALUE_API
    clip_image_f32 image;
    image.set_size({w, h}, false, false);
    image.cpy_buf(std::vector<float>(img, img + (size_t) h * (size_t) w * 3));
    const int tokens = clip_n_output_tokens(ctx, &image);
#else
    clip_image_f32_ptr image(clip_image_f32_init());
    image->set_size({w, h}, false, false);
    image->cpy_buf(std::vector<float>(img, img + (size_t) h * (size_t) w * 3));
    const int tokens = clip_n_output_tokens(ctx, image.get());
#endif
    const int embed_dim = clip_n_mmproj_embd(ctx);
    if (tokens <= 0 || embed_dim <= 0) {
        return 0;
    }
    std::vector<float> output((size_t) tokens * (size_t) embed_dim, 0.0f);
#ifdef CK_MTMD_CLIP_VALUE_API
    if (!clip_image_encode(ctx, n_threads, &image, output)) {
#else
    if (!clip_image_encode(ctx, n_threads, image.get(), output)) {
#endif
        return 0;
    }
    std::memcpy(vec, output.data(), output.size() * sizeof(float));
    return 1;
#else
    return clip_encode_float_image(ctx, n_threads, img, h, w, vec) ? 1 : 0;
#endif
}

int64_t ck_mtmd_clip_preprocess_rgb8(
    void *handle_ptr,
    const uint8_t *rgb,
    int width,
    int height,
    float *out,
    size_t capacity,
    int *out_width,
    int *out_height) {
#ifdef CK_MTMD_IMAGE_PREPROC_API
    clip_ctx *ctx = unwrap_ctx(handle_ptr);
    if (!ctx || !rgb || width <= 0 || height <= 0 || !out_width || !out_height ||
        (size_t) width > SIZE_MAX / ((size_t) height * 3)) {
        return -1;
    }
    try {
        const size_t rgb_size = (size_t) width * (size_t) height * 3;
        clip_image_u8 image;
        image.set_size({width, height}, false);
        image.cpy_buf(std::vector<uint8_t>(rgb, rgb + rgb_size));
#ifdef CK_MTMD_SUBCONTEXT
        mtmd_image_preprocessor_dyn_size preprocessor(&ctx->model);
#else
        mtmd_image_preprocessor_dyn_size preprocessor(ctx);
#endif
        mtmd_image_preproc_out processed = preprocessor.preprocess(image);
        if (processed.entries.size() != 1) {
            return -1;
        }
        const clip_image_f32 &entry = processed.entries.front();
        const std::vector<float> &values = entry.get_ro_buf();
        if (values.size() > (size_t) std::numeric_limits<int64_t>::max()) {
            return -1;
        }
        *out_width = entry.nx();
        *out_height = entry.ny();
        if (out && capacity >= values.size()) {
            std::memcpy(out, values.data(), values.size() * sizeof(float));
        }
        return (int64_t) values.size();
    } catch (...) {
        return -1;
    }
#else
    (void) handle_ptr;
    (void) rgb;
    (void) width;
    (void) height;
    (void) out;
    (void) capacity;
    (void) out_width;
    (void) out_height;
    return -2;
#endif
}


}
