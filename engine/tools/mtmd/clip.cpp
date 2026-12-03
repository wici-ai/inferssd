#include "clip.h"
#include "clip-impl.h"
#include "clip-model.h"
#include "clip-graph.h"
#include "models/models.h"
#include "tiny-voca.h"
#include "mtmd-llama-weights.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml/src/ggml-ssd/gpu/provider.h"
#include "ggml/src/ggml-ssd/gpu/shared-memory.h"
#include "ggml/src/ggml-ssd/host/arbiter.h"
#include "ggml/src/ggml-ssd/platform/file.h"
#include "ggml/src/ggml-ssd/runtime-services.h"
#include "ggml/src/ggml-ssd/stream/cpu-weights.h"
#include "ggml/src/ggml-ssd/stream/runtime.h"
#include "src/llama-ext.h"
#include "src/llama-gguf-shards.h"
#include "src/ssd/dense-homes.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cinttypes>
#include <limits>
#include <numeric>
#include <tuple>
#include <array>
#include <functional>
#include <float.h>

struct clip_logger_state g_logger_state = {clip_log_callback_default, NULL};

//#define CLIP_DEBUG_FUNCTIONS

#ifdef CLIP_DEBUG_FUNCTIONS
static void clip_image_write_image_to_ppm(const clip_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    // PPM header: P6 format, width, height, and max color value
    file << "P6\n" << img.nx << " " << img.ny << "\n255\n";

    // Write pixel data
    for (size_t i = 0; i < img.buf.size(); i += 3) {
        // PPM expects binary data in RGB format, which matches our image buffer
        file.write(reinterpret_cast<const char*>(&img.buf[i]), 3);
    }

    file.close();
}

static void clip_image_save_to_bmp(const clip_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    int fileSize = 54 + 3 * img.nx * img.ny; // File header + info header + pixel data
    int bytesPerPixel = 3;
    int widthInBytes = img.nx * bytesPerPixel;
    int paddingAmount = (4 - (widthInBytes % 4)) % 4;
    int stride = widthInBytes + paddingAmount;

    // Bitmap file header
    unsigned char fileHeader[14] = {
        'B','M',     // Signature
        0,0,0,0,    // Image file size in bytes
        0,0,0,0,    // Reserved
        54,0,0,0    // Start of pixel array
    };

    // Total file size
    fileSize = 54 + (stride * img.ny);
    fileHeader[2] = (unsigned char)(fileSize);
    fileHeader[3] = (unsigned char)(fileSize >> 8);
    fileHeader[4] = (unsigned char)(fileSize >> 16);
    fileHeader[5] = (unsigned char)(fileSize >> 24);

    // Bitmap information header (BITMAPINFOHEADER)
    unsigned char infoHeader[40] = {
        40,0,0,0,   // Size of this header (40 bytes)
        0,0,0,0,    // Image width
        0,0,0,0,    // Image height
        1,0,        // Number of color planes
        24,0,       // Bits per pixel
        0,0,0,0,    // No compression
        0,0,0,0,    // Image size (can be 0 for no compression)
        0,0,0,0,    // X pixels per meter (not specified)
        0,0,0,0,    // Y pixels per meter (not specified)
        0,0,0,0,    // Total colors (color table not used)
        0,0,0,0     // Important colors (all are important)
    };

    // Width and height in the information header
    infoHeader[4] = (unsigned char)(img.nx);
    infoHeader[5] = (unsigned char)(img.nx >> 8);
    infoHeader[6] = (unsigned char)(img.nx >> 16);
    infoHeader[7] = (unsigned char)(img.nx >> 24);
    infoHeader[8] = (unsigned char)(img.ny);
    infoHeader[9] = (unsigned char)(img.ny >> 8);
    infoHeader[10] = (unsigned char)(img.ny >> 16);
    infoHeader[11] = (unsigned char)(img.ny >> 24);

    // Write file headers
    file.write(reinterpret_cast<char*>(fileHeader), sizeof(fileHeader));
    file.write(reinterpret_cast<char*>(infoHeader), sizeof(infoHeader));

    // Pixel data
    std::vector<unsigned char> padding(3, 0); // Max padding size to be added to each row
    for (int y = img.ny - 1; y >= 0; --y) { // BMP files are stored bottom-to-top
        for (int x = 0; x < img.nx; ++x) {
            // Each pixel
            size_t pixelIndex = (y * img.nx + x) * 3;
            unsigned char pixel[3] = {
                img.buf[pixelIndex + 2], // BMP stores pixels in BGR format
                img.buf[pixelIndex + 1],
                img.buf[pixelIndex]
            };
            file.write(reinterpret_cast<char*>(pixel), 3);
        }
        // Write padding for the row
        file.write(reinterpret_cast<char*>(padding.data()), paddingAmount);
    }

    file.close();
}

// debug function to convert f32 to u8
static void clip_image_convert_f32_to_u8(const clip_image_f32& src, clip_image_u8& dst) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    dst.buf.resize(3 * src.nx * src.ny);
    for (size_t i = 0; i < src.buf.size(); ++i) {
        dst.buf[i] = static_cast<uint8_t>(std::min(std::max(int(src.buf[i] * 255.0f), 0), 255));
    }
}
#endif


ggml_backend_dev_t mtmd_projector_device(ggml_backend_dev_t preferred) {
    if (const auto * name = std::getenv("MTMD_BACKEND_DEVICE")) {
        if (const auto device = ggml_backend_dev_by_name(name)) {
            return device;
        }
    }
    if (preferred) {
        return preferred;
    }
    const auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return gpu ? gpu : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

// A projector scheduler owns its graph and device ring, but uses the text context's host ledger.
struct clip_weight_stream {
    explicit clip_weight_stream(const ssd::runtime_services & shared) : services(shared), runtime(services) {
        services.gpu_transport = nullptr;
        services.source = nullptr;
        runtime.set_streaming(false);
    }

    ~clip_weight_stream() {
        if (services.gpu_transport) {
            services.gpu->transport->destroy(services.gpu_transport);
        }
    }

    bool open(ggml_backend_t backend, const std::vector<llama_gguf_shard> & shards,
            const std::vector<std::shared_ptr<ggml_backend_buffer>> & buffers) {
        const auto device = ggml_backend_get_device(backend);
        services.gpu = ssd::gpu::provider_for_device(device);
        const auto * transport = ssd::gpu::dense_transport(services.gpu);
        if (!transport) {
            return false;
        }
        services.gpu_device = services.gpu->device_ordinal(backend);
        if (services.gpu_device < 0) {
            return false;
        }
        char error[512] {};
        services.gpu_transport = transport->create(&services, services.gpu_device, error, sizeof(error));
        if (!services.gpu_transport) {
            LOG_WRN("%s: could not create projector GPU transport: %s\n", __func__, error);
            return false;
        }
        std::vector<ssd::gpu::stream_file> files;
        files.reserve(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) {
            auto * buffer = buffers[i].get();
            if (!buffer) {
                continue;
            }
            const auto & path = shards[i].path;
            const int fd = ssd::platform::open_direct_matching(path.c_str(), ggml_ssd_weight_fd(buffer));
            if (fd < 0) {
                for (const auto & file : files) {
                    ssd::platform::close_fd(file.fd);
                }
                LOG_WRN("%s: could not open direct projector GPU file %s\n", __func__, path.c_str());
                return false;
            }
            files.push_back({ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer), fd});
        }
        if (!runtime.stream_files(files.data(), files.size())) {
            LOG_WRN("%s: GPU transport could not register projector shards\n", __func__);
            return false;
        }
        if (!services.gpu->attach_services(backend, &services, error, sizeof(error))) {
            LOG_WRN("%s: could not attach projector GPU transport: %s\n", __func__, error);
            return false;
        }
        return true;
    }

    ssd::runtime_services services;
    ssd::stream::runtime runtime;
    std::set<const ggml_tensor *> matrices;
};

struct clip_ctx {
    clip_model model;
    mtmd_tiny_voca tiny_voca;

    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data;

    std::vector<uint8_t> buf_compute_meta;

    std::vector<ggml_backend_t> backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    std::shared_ptr<ggml_backend_buffer> buf;
    std::vector<std::shared_ptr<ggml_backend_buffer>> ssd_buffers;
    llama_dense_homes ssd_homes;
    std::unique_ptr<clip_weight_stream> ssd_stream;
    const ssd::runtime_services * ssd_services;

    int max_nodes = 8192;
    ggml_backend_sched_ptr sched;
    clip_flash_attn_type flash_attn_type = CLIP_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;

    bool debug_output_embeddings = false;

    explicit clip_ctx(const clip_context_params & ctx_params, bool metadata_only = false, int graph_nodes = 8192)
            : ssd_services(ctx_params.ssd_services), max_nodes(graph_nodes) {
        flash_attn_type = ctx_params.flash_attn_type;
        if (ctx_params.image_min_tokens > 0) {
            model.hparams.custom_image_min_tokens = ctx_params.image_min_tokens;
        }
        if (ctx_params.image_max_tokens > 0) {
            model.hparams.custom_image_max_tokens = ctx_params.image_max_tokens;
        }
        if (metadata_only) {
            return;
        }
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        if (ssd_services) {
            const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            const auto attach = reinterpret_cast<bool (*)(ggml_backend_t, const ssd::runtime_services *) noexcept>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_ssd_runtime_services"));
            if (!attach || !attach(backend_cpu, ssd_services)) {
                ggml_backend_free(backend_cpu);
                throw std::runtime_error("cannot share the SSD budget with the projector CPU backend");
            }
        }
        if (ctx_params.use_gpu) {
            auto device = mtmd_projector_device(ctx_params.preferred_device);
            if (device == ggml_backend_get_device(backend_cpu)) {
                device = nullptr;
            }
            if (device) {
                backend = ggml_backend_dev_init(device, nullptr);
                if (!backend) {
                    LOG_WRN("%s: failed to initialize projector backend %s\n", __func__, ggml_backend_dev_name(device));
                    backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
                    backend = backend ? backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
                }
            }
        }

        if (backend) {
            LOG_INF("%s: CLIP using %s backend\n", __func__, ggml_backend_name(backend));
            backend_ptrs.push_back(backend);
            backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
        } else {
            backend = backend_cpu;
            LOG_INF("%s: CLIP using CPU backend\n", __func__);
        }

        backend_ptrs.push_back(backend_cpu);
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

        sched.reset(
            ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, true)
        );

        if (ctx_params.cb_eval != nullptr) {
            ggml_backend_sched_set_eval_callback(sched.get(), ctx_params.cb_eval, ctx_params.cb_eval_user_data);
        }

        debug_output_embeddings = std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr;
    }

    ~clip_ctx() {
        if (ssd_stream) {
            ggml_backend_sched_synchronize(sched.get());
            ssd_stream->runtime.release_ring();
        }
        sched.reset();
        ggml_backend_free(backend);
        if (backend != backend_cpu) {
            ggml_backend_free(backend_cpu);
        }
    }

    // this function is added so that we don't change too much of the existing code
    projector_type proj_type() const {
        return model.proj_type;
    }
};

//
// clip_graph
//

clip_graph::clip_graph(clip_ctx * ctx, const clip_image_f32 & img) :
        model(ctx->model),
        hparams(model.hparams),
        proj_type(ctx->proj_type()),
        img(img),
        patch_size(hparams.patch_size),
        n_patches_x(img.nx / patch_size),
        n_patches_y(img.ny / patch_size),
        n_patches(n_patches_x * n_patches_y),
        n_embd(hparams.n_embd),
        n_head(hparams.n_head),
        d_head(hparams.n_embd_head > 0 ? hparams.n_embd_head : n_embd / n_head),
        n_layer(hparams.n_layer),
        n_mmproj_embd(clip_n_mmproj_embd(ctx)),
        eps(hparams.eps),
        kq_scale(1.0f / sqrtf((float)d_head)),
        flash_attn_type(ctx->flash_attn_type) {
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx->buf_compute_meta.size(),
        /*.mem_buffer =*/ ctx->buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };
    ctx0_ptr.reset(ggml_init(params));
    ctx0 = ctx0_ptr.get();
    gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
}

ggml_tensor * clip_graph::nearest_audio_code(ggml_tensor * rows, ggml_tensor * book) const {
    // The input norm is shared by all codebook entries and drops out of argmax.
    auto * dots = build_mm(book, rows);
    auto * norms = ggml_sum_rows(ctx0, ggml_sqr(ctx0, book));
    norms = ggml_reshape_2d(ctx0, norms, norms->ne[1], 1);
    return ggml_argmax(ctx0, ggml_sub(ctx0, ggml_scale(ctx0, dots, 2.0f), norms));
}

ggml_tensor * clip_graph::sample_audio_code(ggml_tensor * logits, ggml_tensor * inp_rand, int top_k, float top_p) const {
    logits = ggml_reshape_1d(ctx0, logits, ggml_nelements(logits));
    const int64_t n_vocab = logits->ne[0];

    // sort a's rows by idx
    auto sort_by = [this](ggml_tensor * a, ggml_tensor * idx) {
        ggml_tensor * a2d = ggml_reshape_2d(ctx0, a, 1, a->ne[0]);
        return ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, a2d, idx), idx->ne[0]);
    };

    ggml_tensor * cur        = logits;
    ggml_tensor * candidates = nullptr; // maps row index back to vocab id

    if (top_k > 0 && top_k < n_vocab) {
        ggml_tensor * idx = ggml_top_k(ctx0, cur, top_k);
        candidates = idx;
        cur        = sort_by(cur, idx);
        cb(cur, "sample_top_k_logits", -1);
    }

    if (top_p < 1.0f) {
        ggml_tensor * sorted_idx    = ggml_argsort(ctx0, cur, GGML_SORT_ORDER_DESC);
        ggml_tensor * sorted_logits = sort_by(cur, sorted_idx);
        candidates = candidates ? sort_by(candidates, sorted_idx) : sorted_idx;

        ggml_tensor * probs = ggml_soft_max(ctx0, sorted_logits);
        ggml_tensor * cdf   = ggml_cumsum(ctx0, probs);

        // keep_mask[i] = 1 once cdf[i] crosses top_p
        ggml_tensor * cdf_scaled = ggml_scale_bias(ctx0, cdf, -1.0f, top_p);
        ggml_tensor * keep_mask  = ggml_step(ctx0, cdf_scaled);
        ggml_tensor * idxf       = ggml_sum(ctx0, keep_mask);
        idxf = ggml_clamp(ctx0, idxf, 0.0f, (float) keep_mask->ne[0] - 1);
        ggml_tensor * ones = ggml_scale_bias(ctx0, idxf, 0.0f, 1.0f);

        // top-p must include the crossing element, so force it to 1
        ggml_tensor * keep_mask_2d = ggml_reshape_2d(ctx0, keep_mask, 1, keep_mask->ne[0]);
        keep_mask_2d = ggml_set_rows(ctx0, keep_mask_2d, ones, ggml_cast(ctx0, idxf, GGML_TYPE_I32));
        keep_mask    = ggml_reshape_1d(ctx0, keep_mask_2d, keep_mask->ne[0]);

        // log(1) = 0 (keep), log(0) = -inf (drop)
        ggml_tensor * bias = ggml_log(ctx0, keep_mask);
        cur = ggml_add(ctx0, sorted_logits, bias);
        cb(cur, "sample_top_p_logits", -1);
    }

    // draw one token: find where the cdf crosses inp_rand
    ggml_tensor * probs  = ggml_soft_max(ctx0, cur);
    ggml_tensor * cumsum = ggml_cumsum(ctx0, probs);

    ggml_tensor * diff       = ggml_sub(ctx0, cumsum, inp_rand);
    ggml_tensor * cross_mask = ggml_step(ctx0, diff);
    ggml_tensor * idxf       = ggml_sum(ctx0, cross_mask);
    ggml_tensor * idx        = ggml_cast(ctx0, ggml_scale_bias(ctx0, idxf, -1.0f, (float) cross_mask->ne[0]), GGML_TYPE_I32);

    if (candidates) {
        ggml_tensor * cand_2d = ggml_reshape_2d(ctx0, candidates, 1, candidates->ne[0]);
        idx = ggml_get_rows(ctx0, cand_2d, idx);
    }
    cb(idx, "sample_token_id", -1);

    return idx;
}

ggml_tensor * clip_graph::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    return ggml_mul_mat(ctx0, w, x);
}

void clip_graph::cb(ggml_tensor * cur, const char * name, int il) const {
    if (il >= 0) {
        ggml_format_name(cur, "%s-%d", name, il);
    } else {
        ggml_set_name(cur, name);
    }
}

// siglip2 naflex
ggml_tensor * clip_graph::resize_position_embeddings(uint32_t interpolation_mode) {
    ggml_tensor * pos_embd = model.position_embeddings;
    const int height       = img.ny / patch_size;
    const int width        = img.nx / patch_size;
    const uint32_t mode    = interpolation_mode;
    const int n_per_side   = (int)std::sqrt(pos_embd->ne[1]);

    GGML_ASSERT(pos_embd);

    if (height == n_per_side && width == n_per_side) {
        return pos_embd;
    }

    pos_embd = ggml_reshape_3d(ctx0, pos_embd, n_embd, n_per_side, n_per_side);  // -> (n_embd, n_per_side, n_per_side)
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);                         // -> (n_per_side, n_per_side, n_embd)
    pos_embd = ggml_interpolate(ctx0, pos_embd, width, height, n_embd, 1, mode); // -> (width, height, n_embd)
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);                         // -> (n_embd, width, height)
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, width * height);             // -> (n_embd, width * height)

    return pos_embd;
}

// build vision transformer (ViT) cgraph
// this function should cover most of the models
// if your model has specific features, you should probably duplicate this function
ggml_tensor * clip_graph::build_vit(
            ggml_tensor * inp,
            int64_t n_pos,
            norm_type norm_t,
            ffn_op_type ffn_t,
            ggml_tensor * learned_pos_embd,
            std::function<ggml_tensor *(ggml_tensor *, const clip_layer &)> add_pos,
            const std::vector<ggml_tensor *> & attn_mask_layers,
            int output_skip_attention_layer
        ) {
    ggml_tensor * output_skip = nullptr;
    GGML_ASSERT(attn_mask_layers.empty() || attn_mask_layers.size() == size_t(n_layer));
    if (learned_pos_embd) {
        inp = ggml_add(ctx0, inp, learned_pos_embd);
        cb(inp, "pos_embed", -1);
    }

    ggml_tensor * inpL = inp;

    // pre-layernorm
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
        cb(inpL, "pre_ln", -1);
    }

    // loop over layers
    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];
        ggml_tensor * cur = inpL; // inpL = residual, cur = hidden_states

        // layernorm1
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "layer_inp_normed", il);

        // self-attention
        {
            ggml_tensor * Qcur = nullptr;
            ggml_tensor * Kcur = nullptr;
            ggml_tensor * Vcur = nullptr;
            if (layer.qkv_w != nullptr) {
                // fused qkv
                const int64_t qkv_width = int64_t(n_head) * d_head;
                cur = build_mm(layer.qkv_w, cur);
                if (layer.qkv_b != nullptr) {
                    cur = ggml_add(ctx0, cur, layer.qkv_b);
                }

                Qcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ 0);

                Kcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ ggml_row_size(cur->type, qkv_width));

                Vcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ ggml_row_size(cur->type, 2 * qkv_width));

                if (layer.q_norm) {
                    GGML_ASSERT(layer.q_norm->ne[0] == Qcur->ne[0]);
                    Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                    cb(Qcur, "Qcur_norm", il);
                }

                if (layer.k_norm) {
                    GGML_ASSERT(layer.k_norm->ne[0] == Kcur->ne[0]);
                    Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                    cb(Kcur, "Kcur_norm", il);
                }

            } else {
                // separate q, k, v
                Qcur = build_mm(layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                }

                Kcur = build_mm(layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                }

                Vcur = build_mm(layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                }

                // if true, norm must be applied after reshaping to (d_head, n_head, n_pos)
                bool norm_per_head = layer.q_norm && layer.q_norm->ne[0] == d_head;

                if (!norm_per_head) {
                    if (layer.q_norm) {
                        Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                        cb(Qcur, "Qcur_norm", il);
                    }
                    if (layer.k_norm) {
                        Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm", il);
                    }
                }

                Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                const int64_t n_head_kv = hparams.n_head_kv > 0 ? hparams.n_head_kv : n_head;
                Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head_kv, n_pos);
                Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head_kv, n_pos);

                if (norm_per_head) {
                    if (layer.q_norm) {
                        Qcur = build_norm(Qcur, layer.q_norm, layer.q_norm_b, norm_t, eps, il);
                        cb(Qcur, "Qcur_norm_per_head", il);
                    }
                    if (layer.k_norm) {
                        Kcur = build_norm(Kcur, layer.k_norm, layer.k_norm_b, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm_per_head", il);
                    }
                }
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (add_pos) {
                Qcur = add_pos(Qcur, layer);
                Kcur = add_pos(Kcur, layer);
                cb(Qcur, "Qcur_pos", il);
                cb(Kcur, "Kcur_pos", il);
            }

            if (proj_type == PROJECTOR_TYPE_GEMMA4V) {
                Vcur = ggml_rms_norm(ctx0, Vcur, eps);
                cb(Vcur, "Vcur_normed", il);
            }

            ggml_tensor * attn_mask = attn_mask_layers.empty() ? nullptr : attn_mask_layers[il];
            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, attn_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (layer.ls_1_w) {
            cur = ggml_mul(ctx0, cur, layer.ls_1_w);
            cb(cur, "attn_out_scaled", il);
        }

        if (layer.attn_post_norm_w) {
            cur = build_norm(cur, layer.attn_post_norm_w, nullptr, norm_t, eps, il);
            cb(cur, "attn_post_normed", il);
        }

        // re-add the layer input, e.g., residual
        cur = ggml_add(ctx0, cur, inpL);

        inpL = cur; // inpL = residual, cur = hidden_states

        if (il == output_skip_attention_layer) {
            output_skip = cur;
        }
        cb(cur, "ffn_inp", il);

        // layernorm2 (pre-ffn norm)
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // ffn
        if (layer.ff_gate_exps_w) {
            cur = build_moe_ffn(cur, layer, ffn_t, il);
        } else {
            cur = build_ffn(cur,
                layer.ff_up_w, layer.ff_up_b,
                layer.ff_gate_w, layer.ff_gate_b,
                layer.ff_down_w, layer.ff_down_b,
                ffn_t, il);
        }

        cb(cur, "ffn_out", il);

        if (layer.ff_post_norm_w) {
            cur = build_norm(cur, layer.ff_post_norm_w, nullptr, norm_t, eps, il);
            cb(cur, "ffn_post_normed", il);
        }

        if (layer.ls_2_w) {
            cur = ggml_mul(ctx0, cur, layer.ls_2_w);
            cb(cur, "ffn_out_scaled", il);
        }

        // residual 2
        cur = ggml_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        if (layer.ls_out_w) {
            cur = ggml_mul(ctx0, cur, layer.ls_out_w);
            cb(cur, "layer_out_scaled", il);
        }

        inpL = cur;
    }
    if (output_skip) {
        inpL = ggml_add(ctx0, inpL, output_skip);
    }

    if (model.audio_has_avgpool()) {
        ggml_tensor * cur = inpL;
        cur = ggml_transpose(ctx0, cur);
        cur = ggml_cont(ctx0, cur);
        cur = ggml_pool_1d(ctx0, cur, GGML_OP_POOL_AVG, 2, 2, 0);
        cur = ggml_transpose(ctx0, cur);
        cur = ggml_cont(ctx0, cur);
        inpL = cur;
    }

    // post-layernorm
    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
    }
    return inpL;
}

// Match encoders that round patches to FP16 and accumulate against FP32 weights.
ggml_tensor * clip_graph::build_conv_2d_f32(ggml_tensor * kernel, ggml_tensor * image, int stride) {
    if (kernel->type != GGML_TYPE_BF16) {
        image = ggml_cast(ctx0, ggml_cast(ctx0, image, GGML_TYPE_F16), GGML_TYPE_F32);
    }
    if (kernel->type != GGML_TYPE_F32) {
        kernel = ggml_cast(ctx0, kernel, GGML_TYPE_F32);
    }
    return ggml_conv_2d(ctx0, kernel, image, stride, stride, 0, 0, 1, 1);
}

// build the input after conv2d (inp_raw --> patches)
// returns tensor with shape [n_embd, n_patches]
ggml_tensor * clip_graph::build_inp(bool f32_conv) {
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * inp = f32_conv ? build_conv_2d_f32(model.patch_embeddings_0, inp_raw, patch_size)
                                : ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_reshape_2d(ctx0, inp, n_patches, n_embd);
    inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    if (model.patch_bias) {
        inp = ggml_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }
    return inp;
}

ggml_tensor * clip_graph::build_inp_raw(int channels) {
    ggml_tensor * inp_raw = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels);
    ggml_set_name(inp_raw, "inp_raw");
    ggml_set_input(inp_raw);
    return inp_raw;
}

ggml_tensor * clip_graph::build_norm(
        ggml_tensor * cur,
        ggml_tensor * mw,
        ggml_tensor * mb,
        norm_type type,
        float norm_eps,
        int il) const {

    cur = type == NORM_TYPE_RMS
        ? ggml_rms_norm(ctx0, cur, norm_eps)
        : ggml_norm(ctx0, cur, norm_eps);

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        cb(cur, "norm_w", il);
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
        cb(cur, "norm_b", il);
    }

    return cur;
}

// the router runs in fp32; exp_probs_b only affects expert selection, not the weights
ggml_tensor * clip_graph::build_moe_ffn(ggml_tensor * cur, const clip_layer & layer, ffn_op_type type_op, int il) const {
    const int64_t n_tokens      = cur->ne[1];
    const int64_t n_expert      = layer.ff_gate_exps_w->ne[2];
    const int64_t n_expert_used = std::min((int64_t) hparams.n_expert_used, n_expert);
    GGML_ASSERT(n_expert_used > 0);
    GGML_ASSERT(type_op == FFN_SILU);

    ggml_tensor * probs = ggml_sigmoid(ctx0, build_mm(layer.ff_gate_inp_w, cur)); // [n_expert, n_tokens]
    cb(probs, "ffn_moe_probs", il);

    ggml_tensor * sel = layer.ff_exp_probs_b
        ? ggml_add(ctx0, probs, layer.ff_exp_probs_b)
        : probs;
    ggml_tensor * selected = ggml_top_k(ctx0, sel, n_expert_used); // [n_expert_used, n_tokens]

    ggml_tensor * weights = ggml_get_rows(ctx0,
        ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), selected);
    weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
    weights = ggml_div(ctx0, weights, ggml_sum_rows(ctx0, weights));
    weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    cb(weights, "ffn_moe_weights", il);

    cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, n_tokens);
    ggml_tensor * gate = ggml_mul_mat_id(ctx0, layer.ff_gate_exps_w, cur, selected); // [n_ff, n_expert_used, n_tokens]
    ggml_tensor * up   = ggml_mul_mat_id(ctx0, layer.ff_up_exps_w,   cur, selected);
    cur = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
    cur = ggml_mul_mat_id(ctx0, layer.ff_down_exps_w, cur, selected); // [n_embd, n_expert_used, n_tokens]
    cur = ggml_mul(ctx0, cur, weights);

    // sum over the selected experts
    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < n_expert_used; i++) {
        ggml_tensor * v = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[2], i * cur->nb[1]);
        out = out ? ggml_add(ctx0, out, v) : v;
    }
    if (n_expert_used == 1) {
        out = ggml_cont(ctx0, out);
    }
    cb(out, "ffn_moe_out", il);
    return out;
}

ggml_tensor * clip_graph::build_ffn(
        ggml_tensor * cur,
        ggml_tensor * up,
        ggml_tensor * up_b,
        ggml_tensor * gate,
        ggml_tensor * gate_b,
        ggml_tensor * down,
        ggml_tensor * down_b,
        ffn_op_type type_op,
        int il) const {

    ggml_tensor * tmp = up ? build_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        cur = build_mm(gate, cur);
        cb(cur, "ffn_gate", il);

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }
    } else {
        cur = tmp;
    }

    // we only support parallel ffn for now
    switch (type_op) {
        case FFN_SILU:
            if (gate) {
                if (hparams.swiglu_clamp > 0.0f) {
                    cur = ggml_clamp(ctx0, cur, -std::numeric_limits<float>::infinity(), hparams.swiglu_clamp);
                    tmp = ggml_clamp(ctx0, tmp, -hparams.swiglu_clamp, hparams.swiglu_clamp);
                }
                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case FFN_GELU:
            if (gate) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
            } break;
        case FFN_GELU_ERF:
            if (gate) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
            } break;
        case FFN_GELU_QUICK:
            if (gate) {
                cur = ggml_geglu_quick_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_quick", il);
            } else {
                cur = ggml_gelu_quick(ctx0, cur);
                cb(cur, "ffn_gelu_quick", il);
            } break;
        case FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_relu_sqr", il);
            } break;
    }

    if (down) {
        cur = build_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * clip_graph::build_attn(
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        float kq_scale,
        int il,
        ggml_tensor * sinks) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
    //cb(q, "q", il);

    ggml_tensor * k = ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
    //cb(k, "k", il);

    ggml_tensor * cur;

    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        ggml_tensor * v = ggml_permute(ctx0, v_cur, 0, 2, 1, 3);

        k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        v = ggml_cast(ctx0, v, GGML_TYPE_F16);

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        if (sinks) {
            ggml_flash_attn_ext_add_sinks(cur, sinks);
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

    } else {
        ggml_tensor * v = ggml_permute(ctx0, v_cur, 1, 2, 0, 3);
        v = ggml_cont(ctx0, v);

        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        // F32 may not needed for vision encoders?
        // ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);
        if (sinks) {
            ggml_soft_max_add_sinks(kq, sinks);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }

    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// implementation of the 2D RoPE without adding a new op in ggml
// this is not efficient (use double the memory), but works on all backends
// TODO: there was a more efficient which relies on ggml_view and ggml_rope_ext_inplace, but the rope inplace does not work well with non-contiguous tensors ; we should fix that and revert back to the original implementation in https://github.com/ggml-org/llama.cpp/pull/13065
ggml_tensor * clip_graph::build_rope_2d(
    ggml_context * ctx0,
    ggml_tensor * cur,
    ggml_tensor * pos_a, // first half
    ggml_tensor * pos_b, // second half
    const float freq_base,
    const bool interleave_freq
) {
    const int64_t n_dim  = cur->ne[0];
    const int64_t n_head = cur->ne[1];
    const int64_t n_pos  = cur->ne[2];

    // for example, if we have cur tensor of shape (n_dim=8, n_head, n_pos)
    // we will have a list of 4 inv_freq: 1e-0, 1e-1, 1e-2, 1e-3
    // first half of cur will use 1e-0, 1e-2 (even)
    // second half of cur will use 1e-1, 1e-3 (odd)
    // the trick here is to rotate just half of n_dim, so inv_freq will automatically be even
    //  ^ don't ask me why, it's math! -2(2i) / n_dim == -2i / (n_dim/2)
    // then for the second half, we use freq_scale to shift the inv_freq
    //  ^ why? replace (2i) with (2i+1) in the above equation
    const float freq_scale_odd = interleave_freq
                                ? std::pow(freq_base, (float)-2/n_dim)
                                : 1.0;

    // first half
    ggml_tensor * first;
    {
        first = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            cur->nb[1],
            cur->nb[2],
            0);
        first = ggml_rope_ext(
            ctx0,
            first,
            pos_a,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            0, 0, freq_base,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );
    }

    // second half
    ggml_tensor * second;
    {
        second = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            cur->nb[1],
            cur->nb[2],
            n_dim/2 * ggml_element_size(cur));
        second = ggml_rope_ext(
            ctx0,
            second,
            pos_b,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            0, 0, freq_base,
            freq_scale_odd,
            0.0f, 1.0f, 0.0f, 0.0f
        );
    }

    cur = ggml_concat(ctx0, first, second, 0);
    return cur;
}

// Generic function to stack frames for audio processing
// Abstracts out the StackAudioFrames logic used by ultravox
ggml_tensor * clip_graph::build_stack(ggml_tensor * cur, int32_t stack_factor, int32_t n_embed) {
    if (stack_factor <= 1) {
        return cur;
    }

    int64_t total_elements = ggml_nelements(cur);
    int64_t stride = n_embed * stack_factor;

    // Calculate padded length
    int64_t padded_len = GGML_PAD(total_elements, stride);
    int64_t pad = padded_len - total_elements;

    if (pad > 0) {
        // Pad the tensor to make it divisible by stride
        cur = ggml_view_1d(ctx0, cur, total_elements, 0);
        cur = ggml_pad(ctx0, cur, pad, 0, 0, 0);
    }

    // Reshape to [stride, padded_len / stride]
    cur = ggml_view_2d(ctx0, cur, stride, padded_len / stride,
                        ggml_row_size(cur->type, stride), 0);
    return cur;
}

// aka pixel_shuffle / pixel_unshuffle / patch_merger (Kimi-VL)
// support dynamic resolution
ggml_tensor * clip_graph::build_patch_merge_permute(ggml_tensor * cur, int scale_factor) {
    GGML_ASSERT(scale_factor > 1);

    const int n_embd = cur->ne[0];
    int width  = img.nx / patch_size;
    int height = img.ny / patch_size;

    // pad width and height to factor
    const int64_t pad_width  = CLIP_ALIGN(width,  scale_factor) - width;
    const int64_t pad_height = CLIP_ALIGN(height, scale_factor) - height;
    cur = ggml_reshape_3d(ctx0, cur, n_embd, width, height);
    if (pad_width || pad_height) {
        cur     = ggml_pad(ctx0, cur, 0, pad_width, pad_height, 0);
        width  += pad_width;
        height += pad_height;
    }

    // unshuffle h
    cur = ggml_reshape_3d(ctx0, cur, n_embd * scale_factor, width / scale_factor, height);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);

    // unshuffle w
    cur = ggml_cont_3d(ctx0, cur, n_embd * scale_factor * scale_factor, height / scale_factor, width / scale_factor);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);

    cur = ggml_cont_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
    cb(cur, "pixel_shuffle", -1);

    return cur;
}

static ggml_cgraph * clip_image_build_graph(clip_ctx * ctx, const clip_image_f32_batch & imgs,
        const clip_transcribe_state * transcribe = nullptr,
        const clip_voxtral_rt_state * voxtral = nullptr) {
    GGML_ASSERT(imgs.entries.size() == 1 ||
        (imgs.is_video && ctx->proj_type() == PROJECTOR_TYPE_NEMOTRON_OMNI && imgs.entries.size() == 2));

    const clip_image_f32 & img = *imgs.entries[0];
    std::unique_ptr<clip_graph> builder;

    switch (ctx->proj_type()) {
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_COHERE2V:
        case PROJECTOR_TYPE_D1OMNI_V:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_PHI4:
            {
                builder = std::make_unique<clip_graph_siglip>(ctx, img);
            } break;
        case PROJECTOR_TYPE_GEMMA3NV:
            {
                builder = std::make_unique<clip_graph_mobilenetv5>(ctx, img);
            } break;
        case PROJECTOR_TYPE_GRANITE4_VISION:
            {
                builder = std::make_unique<clip_graph_granite4_vision>(ctx, img);
            } break;
        case PROJECTOR_TYPE_GEMMA4UV:
            builder = std::make_unique<clip_graph_gemma4uv>(ctx, img);
            break;
        case PROJECTOR_TYPE_GEMMA4V:
            {
                builder = std::make_unique<clip_graph_gemma4v>(ctx, img);
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                builder = std::make_unique<clip_graph_pixtral>(ctx, img);
            } break;
        case PROJECTOR_TYPE_DOTS3NOTE_A:
            builder = std::make_unique<clip_graph_dots3note_a>(ctx, img);
            break;
        case PROJECTOR_TYPE_DOTS3NOTE_V:
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                builder = std::make_unique<clip_graph_dotsocr>(ctx, img);
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
            {
                builder = std::make_unique<clip_graph_qwen2vl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_LING3VL:
            {
                builder = std::make_unique<clip_graph_qwen3vl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MIMOVL:
            builder = std::make_unique<clip_graph_mimovl>(ctx, img);
            break;
        case PROJECTOR_TYPE_MAGEVL:
            builder = std::make_unique<clip_graph_magevl>(ctx, img);
            break;
        case PROJECTOR_TYPE_MINIMAX_M3:
            {
                builder = std::make_unique<clip_graph_minimax_m3>(ctx, img);
            } break;
        case PROJECTOR_TYPE_INKLING2V:
            builder = std::make_unique<clip_graph_inkling2v>(ctx, img);
            break;
        case PROJECTOR_TYPE_LFM3VL:
            builder = std::make_unique<clip_graph_lfm3vl>(ctx, img);
            break;
        case PROJECTOR_TYPE_EXAONE4_5:
            {
                builder = std::make_unique<clip_graph_exaone4_5>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MUSE_GLIMMER:
            {
                builder = std::make_unique<clip_graph_muse_glimmer>(ctx, img);
            } break;
        case PROJECTOR_TYPE_STEP3VL:
            {
                builder = std::make_unique<clip_graph_step3vl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                builder = std::make_unique<clip_graph_minicpmv>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            {
                builder = std::make_unique<clip_graph_minicpmv4_6>(ctx, img);
            } break;
        case PROJECTOR_TYPE_INTERNVL:
            {
                builder = std::make_unique<clip_graph_internvl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
            {
                builder = std::make_unique<clip_graph_nemotron_v2_vl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_NEMOTRON_OMNI:
            builder = std::make_unique<clip_graph_nemotron_v2_vl>(ctx, img, imgs.is_video ? imgs.entries.size() : 0);
            break;
        case PROJECTOR_TYPE_LLAMA4:
            {
                builder = std::make_unique<clip_graph_llama4>(ctx, img);
            } break;
        case PROJECTOR_TYPE_VOXTRAL_RT:
            builder = std::make_unique<clip_graph_voxtral_rt>(ctx, img, voxtral);
            break;
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_HIGGS_AUDIO:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_MERALION:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                builder = std::make_unique<clip_graph_whisper_enc>(ctx, img);
            } break;
        case PROJECTOR_TYPE_KIMIVL:
            {
                builder = std::make_unique<clip_graph_kimivl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                builder = std::make_unique<clip_graph_paddleocr>(ctx, img);
            } break;
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_KIMIK31:
            {
                builder = std::make_unique<clip_graph_kimik25>(ctx, img);
            } break;
        case PROJECTOR_TYPE_COGVLM:
            {
                builder = std::make_unique<clip_graph_cogvlm>(ctx, img);
            } break;
        case PROJECTOR_TYPE_HUNYUANOCR:
        case PROJECTOR_TYPE_HUNYUANVL:
        case PROJECTOR_TYPE_HY_V4_FLASH:
            {
                builder = std::make_unique<clip_graph_hunyuanocr>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_GLM_EDGE:
            {
                builder = std::make_unique<clip_graph_llava>(ctx, img);
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR:
            {
                builder = std::make_unique<clip_graph_deepseekocr>(ctx, img);
            } break;
        case PROJECTOR_TYPE_DEEPSEEK4V:
        case PROJECTOR_TYPE_DEEPSEEK41V:
            builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);
            break;
        case PROJECTOR_TYPE_DEEPSEEKOCR2:
            {
                builder = std::make_unique<clip_graph_deepseekocr2>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MIMO_AUDIO:
            builder = std::make_unique<clip_graph_mimo_audio>(ctx, img);
            break;
        case PROJECTOR_TYPE_PARAKEET:
            builder = std::make_unique<clip_graph_parakeet>(ctx, img);
            break;
        case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
            builder = std::make_unique<clip_graph_nemotron_transcribe>(ctx, img, transcribe);
            break;
        case PROJECTOR_TYPE_D1OMNI_A:
        case PROJECTOR_TYPE_LFM2A:
            {
                builder = std::make_unique<clip_graph_conformer>(ctx, img);
            } break;
        case PROJECTOR_TYPE_LFM3A:
            {
                builder = std::make_unique<clip_graph_lfm3a>(ctx, img);
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            builder = std::make_unique<clip_graph_gemma4ua>(ctx, img);
            break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                builder = std::make_unique<clip_graph_gemma4a>(ctx, img);
            } break;
        case PROJECTOR_TYPE_SENSENOVA_U1:
            builder = std::make_unique<clip_graph_sensenova_u1>(ctx, img);
            break;
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_GLM5V:
            {
                builder = std::make_unique<clip_graph_glm4v>(ctx, img);
            } break;
        case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
            builder = std::make_unique<clip_graph_muse_spark_audio>(ctx, img);
            break;
        case PROJECTOR_TYPE_VIBEVOICE_ASR:
            {
                builder = std::make_unique<clip_graph_vibevoice_asr>(ctx, img);
            } break;
        case PROJECTOR_TYPE_GRANITE_SPEECH:
            {
                builder = std::make_unique<clip_graph_granite_speech>(ctx, img);
            } break;
        case PROJECTOR_TYPE_QWEN3A:
            {
                builder = std::make_unique<clip_graph_qwen3a>(ctx, img);
            } break;
        case PROJECTOR_TYPE_YOUTUVL:
            {
                builder = std::make_unique<clip_graph_youtuvl>(ctx, img);
            } break;
        case PROJECTOR_TYPE_YASA2:
            {
                builder = std::make_unique<clip_graph_yasa2>(ctx, img);
            } break;
        default:
            GGML_ABORT("missing cgraph builder");
    }

    return builder->build();
}

//
// clip_model_loader
//

struct clip_projector_slot {
    ggml_tensor * tensor;
    size_t device_bytes;
    uint64_t stream_bytes;
};

struct clip_projector_placement {
    std::vector<clip_projector_slot> slots;
    size_t count = 0;
    size_t device_bytes = 0;
};

static clip_projector_placement clip_plan_projector(ggml_context * tensors, ggml_backend_dev_t device,
        size_t available, bool can_stream) {
    clip_projector_placement plan;
    const auto buft = ggml_backend_dev_buffer_type(device);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_buffer_bytes = ggml_backend_buft_get_max_size(buft);
    for (auto * tensor = ggml_get_first_tensor(tensors); tensor; tensor = ggml_get_next_tensor(tensors, tensor)) {
        const size_t size = ggml_backend_buft_get_alloc_size(buft, tensor);
        if (size > SIZE_MAX - (alignment - 1)) {
            throw std::runtime_error("projector tensor allocation size exceeds the supported range");
        }
        const size_t bytes = GGML_PAD(size, alignment);
        uint64_t stream_bytes = UINT64_MAX;
        if (can_stream && ggml_n_dims(tensor) == 2) {
            const uint64_t workspace = sizeof(uint16_t) * uint64_t(ggml_nelements(tensor));
            if (workspace <= available && bytes <= (available - workspace) / ssd::stream::runtime::ring_bytes_for(1)) {
                stream_bytes = ssd::stream::runtime::ring_bytes_for(bytes) + workspace;
            }
        }
        plan.slots.push_back({tensor, bytes, stream_bytes});
    }

    // A single device buffer holds the resident subset. Pack smaller tensors first so a large spill cannot block a fit.
    std::stable_sort(plan.slots.begin(), plan.slots.end(), [](const auto & a, const auto & b) {
        return a.device_bytes < b.device_bytes;
    });
    const auto limit = std::min(available, max_buffer_bytes);
    while (plan.count < plan.slots.size() && plan.slots[plan.count].device_bytes <= limit - plan.device_bytes) {
        plan.device_bytes += plan.slots[plan.count++].device_bytes;
    }
    if (!can_stream || plan.count == plan.slots.size()) {
        return plan;
    }

    // Leave the shared transport enough capacity for an eligible spill when the device can stream one.
    uint64_t stream_bytes = UINT64_MAX;
    for (size_t i = plan.count; i < plan.slots.size(); ++i) {
        stream_bytes = std::min(stream_bytes, plan.slots[i].stream_bytes);
    }
    size_t count = plan.count;
    size_t device_bytes = plan.device_bytes;
    while (stream_bytes > available - device_bytes && count > 0) {
        const auto & slot = plan.slots[--count];
        device_bytes -= slot.device_bytes;
        stream_bytes = std::min(stream_bytes, slot.stream_bytes);
    }
    if (stream_bytes <= available - device_bytes) {
        plan.count = count;
        plan.device_bytes = device_bytes;
    }
    return plan;
}

struct clip_model_loader {
    struct tensor_location {
        ggml_tensor * meta;
        size_t shard;
        size_t offset;
    };

    std::vector<llama_gguf_shard> shards;
    const gguf_context * ctx_gguf;
    std::vector<tensor_location> tensors;
    std::unordered_map<std::string, size_t> tensor_index;
    std::vector<size_t> shard_tensor_ends;
    std::vector<std::shared_ptr<ggml_backend_buffer>> ssd_buffers;

    std::string fname;

    size_t model_size = 0; // in bytes
    size_t metadata_size = 0;

    bool has_vision = false;
    bool has_audio  = false;

    // TODO @ngxson : we should not pass clip_ctx here, it should be clip_model
    clip_model_loader(const char * fname, ggml_ssd_weights * ssd_weights)
        : shards(llama_gguf_open_shards(fname, true)), ctx_gguf(shards.front().header.get()), fname(fname) {
        shard_tensor_ends.reserve(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & shard = shards[i];
            const size_t data_offset = gguf_get_data_offset(shard.header.get());
            const int fd = ssd::platform::stream_fd(shard.file.get());
            uint64_t file_size = 0;
            if (!ssd::platform::file_size(fd, file_size) || file_size < data_offset) {
                throw std::runtime_error("invalid projector shard extent: " + shard.path);
            }
            size_t data_end = data_offset;
            auto * cur = ggml_get_first_tensor(shard.tensors.get());
            for (int64_t j = 0; j < gguf_get_n_tensors(shard.header.get()); ++j) {
                const size_t offset = gguf_get_tensor_offset(shard.header.get(), j);
                const size_t bytes = ggml_nbytes(cur);
                if (offset > file_size - data_offset || bytes > file_size - data_offset - offset ||
                        offset > SIZE_MAX - data_offset || bytes > SIZE_MAX - data_offset - offset ||
                        bytes > SIZE_MAX - model_size) {
                    throw std::runtime_error("invalid projector tensor extent: " + shard.path + ": " + cur->name);
                }
                if (!tensor_index.emplace(cur->name, tensors.size()).second) {
                    throw std::runtime_error(std::string("duplicate projector tensor: ") + cur->name);
                }
                tensors.push_back({cur, i, data_offset + offset});
                model_size += bytes;
                data_end = std::max(data_end, data_offset + offset + bytes);
                LOG_DBG("%s: projector shard %zu, tensor %s, file offset %zu, bytes %zu, type %s\n",
                        __func__, i + 1, cur->name, data_offset + offset, bytes, ggml_type_name(cur->type));
                cur = ggml_get_next_tensor(shard.tensors.get(), cur);
            }
            metadata_size += ggml_get_mem_size(shard.tensors.get());
            shard_tensor_ends.push_back(data_end > data_offset ? data_end : 0);
        }
        if (ssd_weights) {
            open_ssd_buffers(ssd_weights);
        }

        // print gguf info
        {
            std::string name;
            get_string(KEY_NAME, name, false);
            std::string description;
            get_string(KEY_DESCRIPTION, description, false);
            LOG_INF("%s: model name:   %s\n",  __func__, name.c_str());
            LOG_INF("%s: description:  %s\n",  __func__, description.c_str());
            LOG_INF("%s: GGUF version: %d\n",  __func__, gguf_get_version(ctx_gguf));
            LOG_INF("%s: alignment:    %zu\n", __func__, gguf_get_alignment(ctx_gguf));
            LOG_INF("%s: n_tensors:    %zu across %zu file(s)\n", __func__, tensors.size(), shards.size());
            LOG_INF("%s: n_kv:         %d\n",  __func__, (int)gguf_get_n_kv(ctx_gguf));
            LOG_INF("\n");
        }

        // modalities
        {
            get_bool(KEY_HAS_VISION_ENC, has_vision, false);
            get_bool(KEY_HAS_AUDIO_ENC,  has_audio,  false);

            if (has_vision) {
                LOG_INF("%s: has vision encoder\n", __func__);
            }
            if (has_audio) {
                LOG_INF("%s: has audio encoder\n", __func__);
            }
        }

        if (ssd_weights) {
            LOG_INF("%s: InferSSD direct projector weights, %zu bytes\n", __func__, model_size);
        }
    }

    const tensor_location * find_tensor(const char * name) const {
        const auto it = tensor_index.find(name);
        return it == tensor_index.end() ? nullptr : &tensors[it->second];
    }

    const ggml_tensor * tensor_meta(const char * name) const {
        const auto * location = find_tensor(name);
        return location ? location->meta : nullptr;
    }

    void read_tensor(const tensor_location & location, void * dst, size_t bytes) const {
        if (!ssd_buffers.empty()) {
            auto source = *location.meta;
            source.buffer = ssd_buffers[location.shard].get();
            source.data = static_cast<char *>(ggml_backend_buffer_get_base(source.buffer)) + location.offset;
            ggml_backend_tensor_get(&source, dst, 0, bytes);
            return;
        }
        const auto & shard = shards[location.shard];
#ifdef _WIN32
        const int seek = _fseeki64(shard.file.get(), location.offset, SEEK_SET);
#else
        const int seek = fseeko(shard.file.get(), location.offset, SEEK_SET);
#endif
        if (seek != 0 || std::fread(dst, 1, bytes, shard.file.get()) != bytes) {
            throw std::runtime_error(std::string("failed to read projector tensor ") + location.meta->name + ": " + shard.path);
        }
    }

    void load_hparams(clip_model & model, clip_modality modality) {
        auto & hparams = model.hparams;
        std::string log_ffn_op; // for logging

        // sanity check
        if (modality == CLIP_MODALITY_VISION) {
            GGML_ASSERT(has_vision);
        } else if (modality == CLIP_MODALITY_AUDIO) {
            GGML_ASSERT(has_audio);
        }
        model.modality = modality;


        // projector type
        std::string proj_type;
        {
            // default key
            get_string(KEY_PROJ_TYPE, proj_type, false);

            // for models with mixed modalities
            if (proj_type.empty()) {
                if (modality == CLIP_MODALITY_VISION) {
                    get_string(KEY_VISION_PROJ_TYPE, proj_type, false);
                } else if (modality == CLIP_MODALITY_AUDIO) {
                    get_string(KEY_AUDIO_PROJ_TYPE, proj_type, false);
                } else {
                    GGML_ABORT("unknown modality");
                }
            }

            model.proj_type = clip_projector_type_from_string(proj_type);

            if (model.proj_type == PROJECTOR_TYPE_UNKNOWN) {
                throw std::runtime_error(string_format("%s: unknown projector type: %s\n", __func__, proj_type.c_str()));
            }

            // correct arch for multimodal models (legacy method)
            if (model.proj_type == PROJECTOR_TYPE_QWEN25O) {
                model.proj_type = modality == CLIP_MODALITY_VISION
                                    ? PROJECTOR_TYPE_QWEN25VL
                                    : PROJECTOR_TYPE_QWEN2A;
            }
        }

        const bool is_vision = model.modality == CLIP_MODALITY_VISION;
        const bool is_audio  = model.modality == CLIP_MODALITY_AUDIO;

        // other hparams
        {
            const char * prefix = is_vision ? "vision" : "audio";
            get_u32(string_format(KEY_N_EMBD,         prefix), hparams.n_embd);
            get_u32(string_format(KEY_N_HEAD,         prefix), hparams.n_head);
            get_u32(string_format(KEY_N_FF,           prefix), hparams.n_ff);
            get_u32(string_format(KEY_N_BLOCK,        prefix), hparams.n_layer);
            get_u32(string_format(KEY_PROJ_DIM,       prefix), hparams.projection_dim);
            get_f32(string_format(KEY_LAYER_NORM_EPS, prefix), hparams.eps);

            if (is_vision) {
                get_u32(KEY_IMAGE_SIZE, hparams.image_size);
                get_u32(KEY_PATCH_SIZE, hparams.patch_size);
                get_i32(KEY_MINICPMV_VERSION, hparams.minicpmv_version, false); // legacy
                get_u32(KEY_MINICPMV_QUERY_NUM, hparams.minicpmv_query_num, false);
                if (hparams.minicpmv_query_num == 0) {
                    // Fallback to hardcoded values for legacy models
                    if (hparams.minicpmv_version == 3) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 4) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 5) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 6) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 100045) {
                        hparams.minicpmv_query_num = 64;
                    } else {
                        hparams.minicpmv_query_num = 96;
                    }
                }
            } else if (is_audio) {
                get_u32(KEY_A_NUM_MEL_BINS, hparams.n_mel_bins);
                // some hparams are unused, but still need to set to avoid issues
                hparams.image_size = 0;
                hparams.patch_size = 1;

            } else {
                GGML_ASSERT(false && "unknown modality");
            }

            // for pinpoints, we need to convert it into a list of resolution candidates
            {
                std::vector<int> pinpoints;
                get_arr_int(KEY_IMAGE_GRID_PINPOINTS, pinpoints, false);
                if (!pinpoints.empty()) {
                    for (size_t i = 0; i < pinpoints.size(); i += 2) {
                        hparams.image_res_candidates.push_back({
                            pinpoints[i],
                            pinpoints[i+1],
                        });
                    }
                }
            }

            // default warmup value
            hparams.warmup_image_size = hparams.image_size;

            {
                bool use_gelu = false;
                bool use_silu = false;
                get_bool(KEY_USE_GELU, use_gelu, false);
                get_bool(KEY_USE_SILU, use_silu, false);
                if (use_gelu && use_silu) {
                    throw std::runtime_error(string_format("%s: both use_gelu and use_silu are set to true\n", __func__));
                }
                if (use_gelu) {
                    hparams.ffn_op = FFN_GELU;
                    log_ffn_op = "gelu";
                } else if (use_silu) {
                    hparams.ffn_op = FFN_SILU;
                    log_ffn_op = "silu";
                } else {
                    hparams.ffn_op = FFN_GELU_QUICK;
                    log_ffn_op = "gelu_quick";
                }
            }

            {
                std::string mm_patch_merge_type;
                get_string(KEY_MM_PATCH_MERGE_TYPE, mm_patch_merge_type, false);
                if (mm_patch_merge_type == "spatial_unpad") {
                    hparams.mm_patch_merge_type = PATCH_MERGE_SPATIAL_UNPAD;
                }
            }

            if (is_vision) {
                int idx_mean = gguf_find_key(ctx_gguf, KEY_IMAGE_MEAN);
                int idx_std  = gguf_find_key(ctx_gguf, KEY_IMAGE_STD);
                GGML_ASSERT(idx_mean >= 0 && "image_mean not found");
                GGML_ASSERT(idx_std >= 0  && "image_std not found");
                const float * mean_data = (const float *) gguf_get_arr_data(ctx_gguf, idx_mean);
                const float * std_data  = (const float *) gguf_get_arr_data(ctx_gguf, idx_std);
                for (int i = 0; i < 3; ++i) {
                    hparams.image_mean[i] = mean_data[i];
                    hparams.image_std[i]  = std_data[i];
                }
            }

            // Load the vision feature layer indices if they are explicitly provided;
            // if multiple vision feature layers are present, the values will be concatenated
            // to form the final visual features.
            // NOTE: gguf conversions should standardize the values of the vision feature layer to
            // be non-negative, since we use -1 to mark values as unset here.
            std::vector<int> vision_feature_layer;
            get_arr_int(KEY_FEATURE_LAYER, vision_feature_layer, false);
            // convert std::vector to std::unordered_set
            for (auto & layer : vision_feature_layer) {
                hparams.vision_feature_layer.insert(layer);
            }

            // model-specific params
            switch (model.proj_type) {
                case PROJECTOR_TYPE_GRANITE4_VISION:
                    {
                        hparams.image_resize_algo_ov = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_algo_rf = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.granite4_vision_layers = vision_feature_layer;
                        get_arr_int(KEY_PROJ_SPATIAL_OFFSETS, hparams.proj_spatial_offsets);
                        get_u32(KEY_PROJ_SAMPLE_QUERY_SIDE, hparams.downsample_query_side);
                        get_u32(KEY_PROJ_SAMPLE_WINDOW_SIDE, hparams.downsample_window_side);
                        const int query = hparams.downsample_query_side;
                        const int window = hparams.downsample_window_side;
                        const int patch = hparams.patch_size;
                        const int tile = hparams.image_size;
                        if (tile <= 0 || tile > 8192 || patch <= 0 || tile % patch ||
                                query <= 0 || window <= 0 || window % query || (tile / patch) % window ||
                                hparams.n_embd <= 0 || hparams.n_embd % 64 || hparams.projection_dim <= 0 ||
                                vision_feature_layer.empty() || vision_feature_layer.size() != hparams.proj_spatial_offsets.size() ||
                                hparams.image_res_candidates.empty()) {
                            throw std::runtime_error("Granite4 Vision has invalid projector geometry");
                        }
                        for (size_t i = 0; i < vision_feature_layer.size(); ++i) {
                            const int layer = vision_feature_layer[i];
                            const int offset = hparams.proj_spatial_offsets[i];
                            if (layer < 0 || layer >= hparams.n_layer || offset < -1 || offset > 3 ||
                                    (offset >= 0 && window != 2 * query)) {
                                throw std::runtime_error("Granite4 Vision has an invalid feature layer or spatial projection");
                            }
                        }
                        hparams.warmup_image_size = tile;
                    } break;
                case PROJECTOR_TYPE_MLP:
                case PROJECTOR_TYPE_MLP_NORM:
                case PROJECTOR_TYPE_LDP:
                case PROJECTOR_TYPE_LDPV2:
                case PROJECTOR_TYPE_COGVLM:
                    {
                        hparams.has_llava_projector = model.proj_type != PROJECTOR_TYPE_COGVLM;
                        hparams.image_pad_color     = {122, 116, 104};
                        if (!hparams.image_res_candidates.empty()) {
                            hparams.image_resize_pad  = true;
                            hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        } else {
                            // llava-1.6 default params
                            hparams.image_pad_ov         = false;
                            hparams.image_pad_rf         = true;
                            hparams.image_pad_color_rf   = {122, 116, 104};
                            hparams.image_resize_algo_rf = RESIZE_ALGO_BICUBIC;
                            hparams.image_resize_algo_ov = RESIZE_ALGO_BILINEAR;
                        }
                    } break;
                case PROJECTOR_TYPE_GLM_EDGE:
                    {
                        hparams.image_resize_pad  = true;
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                    } break;
                case PROJECTOR_TYPE_MINICPMV:
                    {
                        // use default llava-uhd preprocessing params
                        if (hparams.minicpmv_version == 0) {
                            hparams.minicpmv_version = 2; // default to 2 if not set
                        }
                    } break;
                case PROJECTOR_TYPE_MINICPMV4_6:
                case PROJECTOR_TYPE_MINICPMV4_7:
                case PROJECTOR_TYPE_MINICPM_OCR_1_0:
                    {
                        hparams.n_merge = 4;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        get_u32(KEY_MAX_SLICE_NUMS, hparams.max_slice_nums, false);
                        if ((hparams.n_merge != 2 && hparams.n_merge != 4) || hparams.patch_size <= 0 ||
                                hparams.image_size <= 0 || hparams.n_layer <= 0 ||
                                hparams.max_slice_nums < 1 || hparams.max_slice_nums > 256) {
                            throw std::runtime_error("invalid MiniCPM projector geometry");
                        }

                        hparams.image_pad_ov = false;
                        hparams.image_pad_rf = false;
                        hparams.image_resize_algo_ov = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_algo_rf = RESIZE_ALGO_BICUBIC_PILLOW;

                        std::vector<int> merger_layers;
                        get_arr_int(KEY_WIN_ATTN_LAYER_INDEXES, merger_layers, false);
                        if (!merger_layers.empty()) {
                            hparams.minicpmv_merger_layer = merger_layers.front();
                            if (hparams.minicpmv_merger_layer < 0 || hparams.minicpmv_merger_layer >= hparams.n_layer) {
                                throw std::runtime_error("MiniCPM projector merger layer is out of range");
                            }
                        }
                    } break;
                case PROJECTOR_TYPE_INTERNVL:
                    {
                        // use default llava-uhd preprocessing params
                        // older version of internvl doesn't have min/max tiles, we need to provide default values for them to avoid issues
                        hparams.preproc_min_tiles = 1;
                        hparams.preproc_max_tiles = 12;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        get_u32(KEY_PREPROC_MIN_TILES, hparams.preproc_min_tiles, false);
                        get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles, false);
                        GGML_ASSERT(hparams.preproc_min_tiles <= hparams.preproc_max_tiles && hparams.preproc_max_tiles < INT32_MAX);
                        set_internvl_dhr_res_candidates(model);
                    } break;
                case PROJECTOR_TYPE_NEMOTRON_OMNI:
                    {
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf";
                        hparams.image_resize_pad = false;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        if (hparams.patch_size <= 0 || hparams.n_merge <= 0 ||
                                int64_t(hparams.patch_size) * hparams.n_merge > hparams.image_size ||
                                hparams.image_min_pixels <= 0 || hparams.image_max_pixels < hparams.image_min_pixels) {
                            throw std::runtime_error("invalid Nemotron Omni vision geometry");
                        }
                        hparams.warmup_image_size = hparams.image_size;
                    } break;
                case PROJECTOR_TYPE_NEMOTRON_V2_VL:
                    {
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;
                case PROJECTOR_TYPE_IDEFICS3:
                    {
                        // use default llava-uhd preprocessing params
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_longest_edge, false);
                    } break;
                case PROJECTOR_TYPE_COHERE2V:
                    {
                        hparams.image_resize_algo_rf = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_algo_ov = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_pad_rf = false;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles);
                        if (hparams.n_merge <= 0 || hparams.preproc_max_tiles <= 0 || hparams.preproc_max_tiles > 256) {
                            throw std::runtime_error("invalid Cohere2 vision merge factor or tile count");
                        }
                    } break;
                case PROJECTOR_TYPE_D1OMNI_V:
                case PROJECTOR_TYPE_LFM2:
                    {
                        // default for older GGUFs
                        std::string resize_algo = "bilinear";
                        get_string(KEY_IMAGE_RESIZE_ALGO, resize_algo, false);
                        // Lfm2VlImageProcessor and d1-omni vision.py resize bilinear and bicubic with torchvision
                        if (resize_algo == "bilinear") {
                            hparams.image_resize_algo = RESIZE_ALGO_BILINEAR_TORCH;
                        } else if (resize_algo == "bicubic") {
                            hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_TORCH;
                        } else if (resize_algo == "lanczos") {
                            hparams.image_resize_algo = RESIZE_ALGO_LANCZOS;
                        } else {
                            throw std::runtime_error(string_format("%s: unsupported image resize algo: %s\n", __func__, resize_algo.c_str()));
                        }
                        hparams.image_resize_algo_rf = hparams.image_resize_algo;
                        hparams.image_resize_algo_ov = hparams.image_resize_algo;
                        // the tiles stretch the image to the grid (Lfm2VlImageProcessor, d1-omni vision.py)
                        hparams.image_pad_rf = false;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        // defaults for GGUFs converted before tiling params were written
                        // ref: https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/blob/main/processor_config.json
                        hparams.preproc_min_tiles            = 2;
                        hparams.preproc_max_tiles            = 10;
                        hparams.preproc_tile_size            = 512;
                        hparams.preproc_max_pixels_tolerance = 2.0f;
                        get_u32(KEY_PREPROC_MIN_TILES, hparams.preproc_min_tiles, false);
                        get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles, false);
                        get_u32(KEY_PREPROC_TILE_SIZE, hparams.preproc_tile_size, false);
                        get_f32(KEY_PREPROC_MAX_PIXELS_TOLERANCE, hparams.preproc_max_pixels_tolerance, false);
                        if (hparams.preproc_min_tiles < 1 || hparams.preproc_max_tiles < hparams.preproc_min_tiles ||
                                hparams.preproc_max_tiles > 256 || hparams.preproc_tile_size < 1 ||
                                !(hparams.preproc_max_pixels_tolerance > 0)) {
                            throw std::runtime_error("invalid LFM image tiling parameters");
                        }
                        hparams.set_limit_image_tokens(64, 256);
                    } break;
                case PROJECTOR_TYPE_PHI4:
                    {
                        hparams.n_merge = 1;
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        hparams.set_warmup_n_tokens(16*16);
                    } break;
                case PROJECTOR_TYPE_PIXTRAL:
                    {
                        // ref: https://huggingface.co/mistral-community/pixtral-12b/blob/main/preprocessor_config.json
                        // TODO: verify the image_min_tokens
                        hparams.n_merge = 1; // the original pixtral does not use patch merging
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(8, 1024);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_LIGHTONOCR:
                    {
                        hparams.n_merge = 1;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.image_longest_edge = hparams.image_size;
                        get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_longest_edge, false);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_DOTS3NOTE_V:
                    {
                        hparams.rope_theta = 10000.0f;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        get_u32(KEY_VISION_N_EXPERT_USED, hparams.n_expert_used);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_DOTS3NOTE_A:
                    {
                        hparams.rope_theta = 10000.0f;
                        hparams.audio_chunk_len   = 60; // in seconds
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft       = 400;
                        hparams.audio_window_len  = 400;
                        hparams.audio_hop_len     = 160;
                    } break;
                case PROJECTOR_TYPE_DOTS_OCR:
                    {
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_KIMIVL:
                    {
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        // TODO: check kimivl preprocessor for exact values
                        hparams.set_limit_image_tokens(8, 1024);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_KIMIK25:
                case PROJECTOR_TYPE_KIMIK31:
                    {
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);

                        int min_pixels = 0, max_pixels = 0;
                        get_u32(KEY_IMAGE_MIN_PIXELS, min_pixels, false);
                        get_u32(KEY_IMAGE_MAX_PIXELS, max_pixels, false);
                        if (min_pixels > 0 && max_pixels > 0) {
                            hparams.image_min_pixels = min_pixels;
                            hparams.image_max_pixels = max_pixels;
                            hparams.warmup_image_size = static_cast<int>(std::sqrt(max_pixels));
                        } else {
                            hparams.set_limit_image_tokens(2, 4096);
                        }
                        if (model.proj_type == PROJECTOR_TYPE_KIMIK31) {
                            get_u32("clip.vision.attention.head_dim", hparams.n_embd_head);
                            if (hparams.n_embd_head <= 0 || hparams.n_embd_head % 4 != 0) {
                                throw std::runtime_error("kimik31 vision head dimension must be a positive multiple of four");
                            }
                            hparams.set_warmup_n_tokens(46*46);
                        }
                    } break;
                case PROJECTOR_TYPE_GEMMA3:
                    {
                        // default value (used by all model sizes in gemma 3 family)
                        // number of patches for each **side** is reduced by a factor of 4
                        hparams.n_merge = 4;
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        // test model (tinygemma3) has a different value, we optionally read it
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;

                case PROJECTOR_TYPE_GEMMA4UV:
                    {
                        int scale = 3;
                        get_u32(KEY_PROJ_SCALE_FACTOR, scale, false);
                        if (scale < 1 || hparams.patch_size < 1 || hparams.patch_size > INT32_MAX / scale ||
                                hparams.n_layer != 0 || hparams.n_embd <= 0) {
                            throw std::runtime_error("invalid Gemma 4 Unified vision projector geometry");
                        }
                        hparams.patch_size *= scale;
                        hparams.n_merge = 1;
                        hparams.n_embd_head = hparams.n_embd; // no attention heads
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        hparams.set_limit_image_tokens(70, 1120);
                        hparams.set_warmup_n_tokens(256);
                    } break;

                case PROJECTOR_TYPE_GEMMA4V:
                    {
                        get_u32("clip.vision.attention.head_dim", hparams.n_embd_head, false);
                        get_u32("clip.vision.attention.head_count_kv", hparams.n_head_kv, false);
                        if (hparams.n_head_kv > 0 && hparams.n_head % hparams.n_head_kv != 0) {
                            throw std::runtime_error("Gemma 4 vision head count must be divisible by its KV head count");
                        }
                        hparams.rope_theta = 100.0f;
                        hparams.ffn_op = FFN_GELU;
                        log_ffn_op = "gelu";
                        hparams.n_merge = 3; // pooling_kernel_size
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(70, 1120);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;

                case PROJECTOR_TYPE_GEMMA3NV:
                    {
                        // Gemma3n uses MobileNetV5 which produces 256 tokens (16x16)
                        // Similar configuration to Gemma3
                        hparams.n_merge = 1;  // MobileNetV5 handles resizing internally
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;
                case PROJECTOR_TYPE_LING3VL:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        if (hparams.n_merge != 2 || hparams.n_head <= 0 || hparams.n_embd <= 0 ||
                                hparams.n_embd % (int64_t(4) * hparams.n_head) != 0) {
                            throw std::runtime_error("invalid Ling3-VL vision dimensions");
                        }
                        hparams.set_limit_image_tokens(8, 4096);
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_QWEN2VL:
                case PROJECTOR_TYPE_QWEN25VL:
                case PROJECTOR_TYPE_QWEN3VL:
                    {
                        hparams.n_merge = 2; // default value for Qwen 2 and 2.5
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_WIN_ATTN_PATTERN, hparams.n_wa_pattern, model.proj_type == PROJECTOR_TYPE_QWEN25VL); // only 2.5 requires it
                        // ref: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/preprocessor_config.json
                        hparams.set_limit_image_tokens(8, 4096);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                        if (model.proj_type == PROJECTOR_TYPE_QWEN3VL) {
                            if (hparams.n_merge != 2) {
                                throw std::runtime_error("Qwen3-VL requires a 2x2 spatial patch merger");
                            }
                            hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                            hparams.image_resize_pad = false;
                            hparams.image_round_half_even = true;
                            if (hparams.custom_image_min_tokens <= 0) {
                                get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels, false);
                            }
                            if (hparams.custom_image_max_tokens <= 0) {
                                get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels, false);
                            }
                        }
                        const int warn_min_pixels = 1024 * hparams.n_merge * hparams.n_merge * hparams.patch_size * hparams.patch_size;
                        if (hparams.image_min_pixels < warn_min_pixels) {
                            LOG_WRN("%s: Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks\n", __func__);
                            LOG_WRN("%s: if you encounter problems with accuracy, try adding --image-min-tokens 1024\n", __func__);
                            LOG_WRN("%s: more info: https://github.com/ggml-org/llama.cpp/issues/16842\n\n", __func__);
                        }
                    } break;
                case PROJECTOR_TYPE_MIMOVL:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32("clip.vision.attention.head_count_kv", hparams.n_head_kv);
                        get_u32(KEY_ATTN_WINDOW_SIZE, hparams.attn_window_size);
                        get_arr_int("clip.vision.wa_pattern_mode", hparams.wa_pattern_mode, true);
                        if (hparams.n_merge != 2 || hparams.patch_size < 1 || hparams.n_layer < 1 ||
                                hparams.n_head < 1 || hparams.n_head_kv < 1 || hparams.n_head % hparams.n_head_kv ||
                                hparams.attn_window_size <= 0 || hparams.wa_pattern_mode.size() != size_t(hparams.n_layer) ||
                                std::any_of(hparams.wa_pattern_mode.begin(), hparams.wa_pattern_mode.end(),
                                    [](int mode) { return mode < -1 || mode > 1; })) {
                            throw std::runtime_error("invalid MiMoVL vision geometry or window pattern");
                        }
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_MAGEVL:
                    {
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf";
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge);
                        if (hparams.n_merge != 2) {
                            throw std::runtime_error("Mage-VL requires a 2x2 spatial patch merger");
                        }
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        if (hparams.image_min_pixels < 1 || hparams.image_max_pixels < hparams.image_min_pixels) {
                            throw std::runtime_error("invalid Mage-VL image pixel bounds");
                        }
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_MINIMAX_M3:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        if (hparams.n_merge <= 0 || hparams.n_head <= 0 ||
                                hparams.n_embd % hparams.n_head != 0 || hparams.n_embd / hparams.n_head < 6) {
                            throw std::runtime_error("invalid MiniMax M3 vision dimensions");
                        }
                        hparams.set_limit_image_tokens(8, 576);
                        hparams.set_warmup_n_tokens(16 * 16);
                    } break;
                case PROJECTOR_TYPE_INKLING2V:
                    {
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge);
                        const int64_t grid = int64_t(hparams.n_merge) * hparams.patch_size;
                        const int64_t max_tokens = std::max({4096, hparams.custom_image_min_tokens, hparams.custom_image_max_tokens});
                        if (hparams.n_merge <= 0 || hparams.patch_size <= 0 ||
                                grid > std::numeric_limits<int>::max() / max_tokens / grid) {
                            throw std::runtime_error("invalid Inkling2 vision patch geometry");
                        }
                        hparams.ffn_op = FFN_GELU_ERF;
                        hparams.rope_theta = 10000.0f;
                        hparams.set_limit_image_tokens(1, 4096);
                        hparams.set_warmup_n_tokens(32 * 32);
                    } break;
                case PROJECTOR_TYPE_LFM3VL:
                    {
                        std::string resize;
                        get_string("clip.vision.image_resize_algo", resize);
                        if (resize == "bilinear") { hparams.image_resize_algo = RESIZE_ALGO_BILINEAR_TORCH; }
                        else if (resize == "bicubic") { hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_TORCH; }
                        else { throw std::runtime_error("unsupported LFM3-VL image resize algorithm: " + resize); }
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge);
                        get_u32("clip.vision.attention.head_count_kv", hparams.n_head_kv);
                        int lo = 0, hi = 0;
                        get_u32(KEY_IMAGE_MIN_PIXELS, lo);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hi);
                        if (hparams.n_merge != 2 || hparams.patch_size <= 0 || hparams.patch_size > 16384 ||
                                hparams.n_head <= 0 || hparams.n_head_kv <= 0 || hparams.n_head % hparams.n_head_kv ||
                                hparams.n_embd % hparams.n_head || (hparams.n_embd / hparams.n_head) % 4 ||
                                lo <= 0 || hi < lo) {
                            throw std::runtime_error("invalid LFM3-VL vision geometry");
                        }
                        hparams.rope_theta = 1000000.0f;
                        const int area = 4 * hparams.patch_size * hparams.patch_size;
                        hparams.set_limit_image_tokens(lo / area, std::min(4096, hi / area));
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_EXAONE4_5:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_WIN_ATTN_PATTERN, hparams.n_wa_pattern, false);
                        get_u32(KEY_ATTN_WINDOW_SIZE, hparams.attn_window_size, false);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        get_u32("clip.vision.attention.head_count_kv", hparams.n_head_kv);
                        if (hparams.n_merge != 2 || hparams.n_head_kv <= 0 || hparams.n_head % hparams.n_head_kv != 0) {
                            throw std::runtime_error("invalid EXAONE 4.5 vision merge or attention dimensions");
                        }
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_MUSE_GLIMMER:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_LANCZOS;
                        hparams.image_resize_pad = false;
                        hparams.rope_theta = 10000.0f;
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf";
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        if (hparams.n_merge <= 0) {
                            throw std::runtime_error("invalid Muse Glimmer vision merge factor");
                        }
                        hparams.set_limit_image_tokens(1, 4096);
                        hparams.set_warmup_n_tokens(32*32);
                    } break;
                case PROJECTOR_TYPE_STEP3VL:
                    {
                        hparams.n_merge = 4; // two stride-2 downsamplers after patching
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_longest_edge, false);
                        if (hparams.image_longest_edge == 0) {
                            hparams.image_longest_edge = 3024;
                        }
                        hparams.warmup_image_size = hparams.image_size;
                    } break;
                case PROJECTOR_TYPE_YOUTUVL:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        hparams.image_resize_pad  = false;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_ATTN_WINDOW_SIZE, hparams.attn_window_size, true);
                        std::vector<int> wa_layer_indexes_vec;
                        get_arr_int(KEY_WIN_ATTN_LAYER_INDEXES, wa_layer_indexes_vec, true);
                        for (auto & layer : wa_layer_indexes_vec) {
                            hparams.wa_layer_indexes.insert(layer);
                        }
                        // support max_height * max_width = 8000 * 8000. 8000/16/2 = 250 image tokens
                        hparams.set_limit_image_tokens(1, 62500);
                        hparams.set_warmup_n_tokens(16*16); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_YASA2:
                    {
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf";
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;

                        // reka model performs better when using resize_bicubic, which stretches
                        // the image to fit fixed square size
                        hparams.image_resize_pad = false;
                    } break;
                case PROJECTOR_TYPE_SENSENOVA_U1:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        hparams.rope_theta = 10000.0f;
                        hparams.set_limit_image_tokens(16, 4096);
                        if (hparams.n_merge != 2) {
                            throw std::runtime_error(string_format("%s: SenseNova U1 requires spatial_merge_size=2, got %u", __func__, hparams.n_merge));
                        }
                        hparams.set_warmup_n_tokens(16*16);
                    } break;
                case PROJECTOR_TYPE_GLM5V:
                    {
                        hparams.rope_theta = 10000.0f;
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_f32("clip.vision.swiglu_clamp", hparams.swiglu_clamp);
                        int min_pixels = 0, max_pixels = 0;
                        get_u32(KEY_IMAGE_MIN_PIXELS, min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, max_pixels);
                        if (hparams.patch_size <= 0 || hparams.patch_size > 16384 || hparams.n_merge != 2 ||
                                min_pixels <= 0 || max_pixels < min_pixels || !std::isfinite(hparams.swiglu_clamp)) {
                            throw std::runtime_error("invalid GLM-5V vision geometry or clamp");
                        }
                        const int area = hparams.patch_size * hparams.patch_size * 4;
                        const int max_custom_tokens = std::max(hparams.custom_image_min_tokens, hparams.custom_image_max_tokens);
                        if (max_custom_tokens > std::numeric_limits<int>::max() / area) {
                            throw std::runtime_error("GLM-5V image token limit exceeds the supported pixel range");
                        }
                        hparams.image_min_pixels = hparams.custom_image_min_tokens > 0 ? hparams.custom_image_min_tokens * area : min_pixels;
                        hparams.image_max_pixels = hparams.custom_image_max_tokens > 0 ? hparams.custom_image_max_tokens * area : max_pixels;
                        if (hparams.image_max_pixels < area || hparams.image_max_pixels < hparams.image_min_pixels) {
                            throw std::runtime_error("GLM-5V image budget has no valid patch grid");
                        }
                        const int warmup_side = std::min(46, int(std::sqrt(hparams.image_max_pixels / area)));
                        hparams.set_warmup_n_tokens(warmup_side * warmup_side);
                    } break;
                case PROJECTOR_TYPE_GLM4V:
                    {
                        hparams.rope_theta = 10000.0f;
                        hparams.n_merge = 2; // default value for GLM4-V
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(8, 4096);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_LLAMA4:
                    {
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        set_llava_uhd_res_candidates(model, 3);
                    } break;
                case PROJECTOR_TYPE_VOXTRAL_RT:
                    {
                        get_u32(KEY_A_PROJ_STACK_FACTOR, hparams.proj_stack_factor);
                        get_u32("clip.audio.window_size", hparams.attn_window_size);
                        get_u32("clip.audio.attention.head_dim", hparams.n_embd_head, false);
                        hparams.n_head_kv = hparams.n_head;
                        get_u32("clip.audio.attention.head_count_kv", hparams.n_head_kv, false);
                        if (hparams.n_layer <= 0 || hparams.n_head <= 0 || hparams.n_head_kv <= 0 ||
                            hparams.n_head % hparams.n_head_kv != 0 || hparams.attn_window_size <= 0 ||
                            hparams.attn_window_size > INT32_MAX - 400 || hparams.n_mel_bins <= 0 ||
                            hparams.proj_stack_factor <= 0 || 400 % hparams.proj_stack_factor != 0) {
                            throw std::runtime_error("invalid Voxtral Realtime encoder geometry");
                        }
                        hparams.rope_theta = 1000000.0f;
                        hparams.ffn_op = FFN_SILU;
                        log_ffn_op = "silu";
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft = 400;
                        hparams.audio_window_len = 400;
                        hparams.audio_hop_len = 160;
                        hparams.warmup_audio_size = 2 + 2 * 400;
                    } break;
                case PROJECTOR_TYPE_ULTRAVOX:
                case PROJECTOR_TYPE_QWEN2A:
                case PROJECTOR_TYPE_HIGGS_AUDIO:
                case PROJECTOR_TYPE_QWEN3A:
                case PROJECTOR_TYPE_GLMA:
                case PROJECTOR_TYPE_VOXTRAL:
                case PROJECTOR_TYPE_MERALION:
                case PROJECTOR_TYPE_MUSIC_FLAMINGO:
                    {
                        bool require_stack = model.proj_type == PROJECTOR_TYPE_ULTRAVOX ||
                                             model.proj_type == PROJECTOR_TYPE_VOXTRAL ||
                                             model.proj_type == PROJECTOR_TYPE_MERALION ||
                                             model.proj_type == PROJECTOR_TYPE_GLMA;
                        get_u32(KEY_A_PROJ_STACK_FACTOR, hparams.proj_stack_factor, require_stack);
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf"; // temporary solution for logging

                        // audio preprocessing params
                        hparams.audio_chunk_len    = 30; // in seconds
                        hparams.audio_sample_rate  = 16000;
                        hparams.audio_n_fft        = 400;
                        hparams.audio_window_len   = 400;
                        hparams.audio_hop_len      = 160;
                        if (model.proj_type == PROJECTOR_TYPE_QWEN3A) {
                            hparams.warmup_audio_size = clip_graph_qwen3a::inference_window;
                        } else if (model.proj_type == PROJECTOR_TYPE_HIGGS_AUDIO) {
                            hparams.audio_chunk_len = 4;
                            hparams.warmup_audio_size = 400;
                        }
                    } break;
                case PROJECTOR_TYPE_PADDLEOCR:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);

                        hparams.set_warmup_n_tokens(28*28); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_DEEPSEEK4V:
                case PROJECTOR_TYPE_DEEPSEEK41V:
                    {
                        const bool v41 = model.proj_type == PROJECTOR_TYPE_DEEPSEEK41V;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_pad_color = {127, 127, 127};
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        if (hparams.patch_size <= 0 || hparams.patch_size > 512 || hparams.n_merge != 3) {
                            throw std::runtime_error("invalid DeepSeek vision patch geometry");
                        }
                        const int cell = hparams.patch_size * hparams.n_merge;
                        const int area = cell * cell;
                        const int budget = hparams.custom_image_max_tokens;
                        hparams.dsv4_max_n_token = budget > 0 ? std::max(budget, 16) : (v41 ? 1024 : 384);
                        hparams.dsv4_max_wh_ratio = v41 ? 0 : 8;
                        if (hparams.dsv4_max_n_token > INT32_MAX / area) {
                            throw std::runtime_error("DeepSeek vision token budget exceeds pixel limit");
                        }
                        hparams.image_max_pixels = hparams.dsv4_max_n_token * area;
                        if (hparams.custom_image_min_tokens > 0) {
                            hparams.image_min_pixels = std::min(hparams.custom_image_min_tokens, hparams.dsv4_max_n_token) * area;
                        }
                        hparams.image_min_pixels = std::min(hparams.image_min_pixels, hparams.image_max_pixels);
                        const int side = int(std::sqrt(std::min(256, hparams.dsv4_max_n_token)));
                        hparams.set_warmup_n_tokens(side * side);
                    } break;
                case PROJECTOR_TYPE_DEEPSEEKOCR:
                case PROJECTOR_TYPE_DEEPSEEKOCR2:
                    {
                        hparams.patch_size = 16;
                        hparams.image_size = 1024;
                        hparams.warmup_image_size = 1024;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_pad_color[0] = hparams.image_mean[0];
                        hparams.image_pad_color[1] = hparams.image_mean[1];
                        hparams.image_pad_color[2] = hparams.image_mean[2];

                        get_u32(KEY_SAM_N_BLOCK, hparams.sam_n_layer, true);
                        get_u32(KEY_SAM_N_HEAD, hparams.sam_n_head, true);
                        get_u32(KEY_SAM_N_EMBD, hparams.sam_n_embd, true);
                        get_u32(KEY_ATTN_WINDOW_SIZE, hparams.attn_window_size, true);
                        if (model.proj_type == PROJECTOR_TYPE_DEEPSEEKOCR2) {
                            hparams.image_pad_color = {127, 127, 127};
                            hparams.preproc_min_tiles = 2;
                            hparams.preproc_max_tiles = 6;
                            get_u32(KEY_PREPROC_MIN_TILES, hparams.preproc_min_tiles, false);
                            get_u32(KEY_PREPROC_MAX_TILES, hparams.preproc_max_tiles, false);
                            get_u32("clip.vision.attention.head_count_kv", hparams.n_head_kv);
                            if (hparams.preproc_min_tiles < 0 || hparams.preproc_max_tiles > 256 ||
                                    hparams.preproc_min_tiles > hparams.preproc_max_tiles ||
                                    hparams.n_head <= 0 || hparams.n_head_kv <= 0 ||
                                    hparams.n_head % hparams.n_head_kv != 0 ||
                                    hparams.n_embd % hparams.n_head != 0) {
                                throw std::runtime_error("invalid DeepSeek-OCR-2 tile or attention metadata");
                            }
                            model.n_sam_layers = hparams.sam_n_layer;
                        }
                     } break;
                case PROJECTOR_TYPE_HUNYUANOCR:
                    {
                        hparams.n_merge = 2;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);
                        hparams.set_warmup_n_tokens(28*28);
                    } break;
                case PROJECTOR_TYPE_HUNYUANVL:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
                        hparams.image_resize_pad = false;
                        hparams.ffn_op = FFN_GELU;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(256, 16384);
                        hparams.set_warmup_n_tokens(32*32);
                    } break;
                case PROJECTOR_TYPE_HY_V4_FLASH:
                    {
                        hparams.n_merge = 2;
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_TORCH;
                        hparams.image_resize_pad = false;
                        hparams.image_round_half_even = true;
                        hparams.ffn_op = FFN_GELU;
                        log_ffn_op = "gelu";
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        if (hparams.n_merge <= 0) {
                            throw std::runtime_error("invalid HY V4 Flash vision merge factor");
                        }
                        hparams.set_limit_image_tokens(4, 4096);
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels, false);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels, false);
                        hparams.set_warmup_n_tokens(46 * 46);
                    } break;
                case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
                    {
                        get_u32(KEY_AUDIO_SUBSMPL_FACTOR, hparams.audio_subsampling_factor);
                        get_u32(KEY_A_ROPE_DIMS, hparams.audio_rope_dims);
                        get_u32(KEY_A_SPK_N_BLOCK, hparams.spk_n_layer);
                        get_u32(KEY_A_SPK_N_HEAD, hparams.spk_n_head);
                        if (hparams.audio_subsampling_factor != 8 || hparams.spk_n_layer <= 0 ||
                                size_t(hparams.spk_n_layer) > tensors.size() || hparams.n_layer <= 0 ||
                                size_t(hparams.n_layer) > tensors.size() || hparams.n_mel_bins <= 0 || hparams.n_mel_bins > 512) {
                            throw std::runtime_error("invalid Nemotron Transcribe encoder geometry");
                        }
                        hparams.audio_chunk_len = 0;
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft = 512;
                        hparams.audio_window_len = 400;
                        hparams.audio_hop_len = 160;
                        using transcribe = clip_graph_nemotron_transcribe;
                        hparams.warmup_audio_size = (transcribe::window_left + transcribe::window_core +
                            transcribe::window_right) * hparams.audio_subsampling_factor;
                    } break;
                case PROJECTOR_TYPE_MIMO_AUDIO:
                    {
                        get_u32(KEY_A_RVQ_NUM_QUANTIZERS, hparams.rvq_num_quantizers, false);
                        get_arr_int(KEY_A_RVQ_CODEBOOK_SIZE, hparams.rvq_codebook_size, false);
                        if (hparams.rvq_num_quantizers <= 0) {
                            throw std::runtime_error(string_format("%s: mimo_audio: missing %s\n", __func__, KEY_A_RVQ_NUM_QUANTIZERS));
                        }
                        if ((int) hparams.rvq_codebook_size.size() != hparams.rvq_num_quantizers) {
                            throw std::runtime_error(string_format(
                                "%s: mimo_audio: %s length (%zu) must equal %s (%d)\n", __func__,
                                KEY_A_RVQ_CODEBOOK_SIZE, hparams.rvq_codebook_size.size(),
                                KEY_A_RVQ_NUM_QUANTIZERS, hparams.rvq_num_quantizers));
                        }
                        hparams.ffn_op = FFN_GELU_ERF; // PyTorch F.gelu default (approximate="none")
                        hparams.rope_theta = 10000.0f;

                        // audio preprocessing params (mel spectrogram)
                        hparams.audio_sample_rate = 24000;
                        hparams.audio_n_fft       = 960;
                        hparams.audio_window_len  = 960;
                        hparams.audio_hop_len     = 240;

                        get_u32(KEY_A_ATTN_WINDOW_SIZE, hparams.attn_window_size);
                        std::vector<int> wa_pattern;
                        get_arr_int(KEY_A_WA_PATTERN_MODE, wa_pattern, true);
                        if ((int) wa_pattern.size() != hparams.n_layer) {
                            throw std::runtime_error(string_format(
                                "%s: mimo_audio: %s length (%zu) must equal n_layer (%d)\n", __func__,
                                KEY_A_WA_PATTERN_MODE, wa_pattern.size(), hparams.n_layer));
                        }
                        hparams.wa_pattern_mode.assign(wa_pattern.begin(), wa_pattern.end());

                        get_u32(KEY_A_LOCAL_BLOCK_COUNT, hparams.audio_local_n_layer);
                        get_u32(KEY_A_LOCAL_GROUP_SIZE, hparams.audio_local_group_size);
                        if (hparams.n_layer < 3 || size_t(hparams.n_layer) > tensors.size() ||
                                hparams.n_head <= 0 || hparams.n_embd <= 0 || hparams.n_embd % hparams.n_head ||
                                hparams.audio_local_n_layer < 0 || size_t(hparams.audio_local_n_layer) > tensors.size() ||
                                hparams.attn_window_size <= 0 || hparams.audio_local_group_size <= 0) {
                            throw std::runtime_error(string_format(
                                "%s: invalid MiMo audio transformer geometry\n", __func__));
                        }
                    } break;
                case PROJECTOR_TYPE_PARAKEET:
                    {
                        get_u32(KEY_AUDIO_SUBSMPL_FACTOR, hparams.audio_subsampling_factor);
                        get_u32(KEY_A_CONV_KERNEL_SIZE, hparams.audio_conv_kernel_size);
                        if (hparams.audio_subsampling_factor != 8 || hparams.audio_conv_kernel_size <= 0 ||
                                hparams.audio_conv_kernel_size % 2 != 1 || hparams.n_layer < 1 ||
                                size_t(hparams.n_layer) > tensors.size() || hparams.n_head < 1 ||
                                hparams.n_embd < 2 || hparams.n_embd % 2 || hparams.n_embd % hparams.n_head ||
                                hparams.n_mel_bins <= 0 || hparams.n_mel_bins > 512) {
                            throw std::runtime_error("invalid Parakeet encoder geometry");
                        }
                        hparams.audio_chunk_len = 0;
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft = 512;
                        hparams.audio_window_len = 400;
                        hparams.audio_hop_len = 160;
                    } break;
                case PROJECTOR_TYPE_D1OMNI_A:
                case PROJECTOR_TYPE_LFM2A:
                    {
                        // audio preprocessing params
                        hparams.audio_chunk_len        = 1; // in seconds
                        hparams.audio_sample_rate      = 16000;
                        hparams.audio_n_fft            = 512;
                        hparams.audio_window_len       = 400;
                        hparams.audio_hop_len          = 160;
                    } break;
                case PROJECTOR_TYPE_LFM3A:
                    {
                        get_u32(KEY_A_ATTN_WINDOW_SIZE, hparams.attn_window_size);
                        get_u32("clip.audio.attention.head_count_kv", hparams.n_head_kv);
                        if (hparams.n_layer < 1 || size_t(hparams.n_layer) > tensors.size() || hparams.attn_window_size < 1 ||
                                hparams.n_head < 1 || hparams.n_head_kv < 1 || hparams.n_head % hparams.n_head_kv ||
                                hparams.n_embd < 1 || hparams.n_embd % hparams.n_head ||
                                hparams.n_mel_bins < 8 || hparams.n_mel_bins % 8) {
                            throw std::runtime_error("invalid LFM3 audio encoder geometry");
                        }
                        hparams.rope_theta = 1000000.0f;
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft = 400;
                        hparams.audio_window_len = 400;
                        hparams.audio_hop_len = 160;
                    } break;
                case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
                    {
                        hparams.audio_sample_rate = 24000;
                        get_u32(KEY_A_CONV_KERNEL_SIZE, hparams.audio_conv_kernel_size);
                        get_arr_int(KEY_A_HIDDEN_SIZES, hparams.audio_hidden_sizes, true);
                        get_arr_int(KEY_A_PATCH_SIZES, hparams.audio_patch_sizes, true);
                        get_arr_int(KEY_A_DEPTHS, hparams.audio_depths, true);

                        const size_t stages = hparams.audio_patch_sizes.size();
                        if (stages == 0 || hparams.audio_hidden_sizes.size() != stages ||
                                hparams.audio_depths.size() != stages || hparams.n_mel_bins != 1 ||
                                hparams.audio_conv_kernel_size < 1 || hparams.n_head < 1 ||
                                hparams.n_layer < 0 || size_t(hparams.n_layer) > tensors.size()) {
                            throw std::runtime_error("invalid Muse Spark audio geometry");
                        }
                        int32_t hop = 1;
                        int64_t blocks = 0;
                        for (size_t i = 0; i < stages; ++i) {
                            const int patch = hparams.audio_patch_sizes[i];
                            if (patch < 1 || hop > INT32_MAX / patch || hparams.audio_hidden_sizes[i] < 1 ||
                                    hparams.audio_depths[i] < 0) {
                                throw std::runtime_error("invalid Muse Spark audio stage");
                            }
                            hop *= patch;
                            blocks += hparams.audio_depths[i];
                        }
                        if (blocks != hparams.n_layer) {
                            throw std::runtime_error("Muse Spark audio depths do not match the block count");
                        }
                        hparams.audio_samples_per_token = hop;
                        hparams.warmup_audio_size = hop;
                    } break;
                case PROJECTOR_TYPE_VIBEVOICE_ASR:
                    {
                        hparams.audio_sample_rate = 24000; // mono waveform, no frontend
                        hparams.audio_chunk_len   = 30;    // in seconds, any length works as the convs are causal
                        get_u32(KEY_A_CONV_KERNEL_SIZE, hparams.audio_conv_kernel_size, true);
                        get_arr_int(KEY_A_PATCH_SIZES,  hparams.audio_patch_sizes,  true);
                        get_arr_int(KEY_A_DEPTHS,       hparams.audio_depths,       true);

                        // bounds keep the receptive field below from overflowing
                        const size_t n_stage = hparams.audio_patch_sizes.size();
                        if (n_stage == 0 || n_stage > 16 || hparams.audio_depths.size() != n_stage || hparams.n_mel_bins != 1 ||
                                hparams.audio_patch_sizes.front() != 1 ||
                                hparams.audio_conv_kernel_size < 1 || hparams.audio_conv_kernel_size > 64) {
                            throw std::runtime_error(string_format("%s: invalid vibevoice audio hparams\n", __func__));
                        }

                        // receptive field: stem conv (kernel), downsample convs (2 * stride), blocks (kernel), head conv (kernel)
                        const int64_t k   = hparams.audio_conv_kernel_size;
                        int64_t       hop = 1;
                        int64_t       rf  = 0;
                        int64_t n_blocks  = 0;
                        for (size_t i = 0; i < n_stage; ++i) {
                            const int64_t stride = hparams.audio_patch_sizes[i];
                            if (stride < 1 || stride > 64 || hop * stride > hparams.audio_chunk_len * hparams.audio_sample_rate ||
                                    hparams.audio_depths[i] < 0 || hparams.audio_depths[i] > 64) {
                                throw std::runtime_error(string_format("%s: invalid vibevoice audio hparams\n", __func__));
                            }
                            rf  += ((i == 0 ? k : 2 * stride) - 1) * hop;
                            hop *= stride;
                            rf  += hparams.audio_depths[i] * (k - 1) * hop;
                            n_blocks += hparams.audio_depths[i];
                        }
                        rf += (k - 1) * hop;
                        if (rf > 60 * hparams.audio_sample_rate) {
                            throw std::runtime_error(string_format("%s: vibevoice receptive field of %" PRId64 " samples is too long\n", __func__, rf));
                        }
                        if (n_blocks != hparams.n_layer) {
                            throw std::runtime_error(string_format("%s: sum of audio depths (%" PRId64 ") does not match n_layer (%d)\n", __func__, n_blocks, hparams.n_layer));
                        }
                        hparams.audio_n_ctx             = (int32_t) ((rf + hop - 1) / hop * hop);
                        hparams.audio_samples_per_token = (int32_t) hop;
                        hparams.warmup_audio_size       = (int32_t) hop;
                    } break;
                case PROJECTOR_TYPE_GRANITE_SPEECH:
                    {
                        hparams.audio_chunk_len   = 0;
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft       = 512;
                        hparams.audio_window_len  = 400;
                        hparams.audio_hop_len     = 160;
                        get_u32(KEY_A_CHUNK_SIZE, hparams.audio_chunk_size);
                        get_u32(KEY_A_CONV_KERNEL_SIZE, hparams.audio_conv_kernel_size);
                        get_u32(KEY_A_MAX_POS_EMB, hparams.audio_max_pos_emb);
                        get_u32(KEY_A_PROJ_WINDOW_SIZE, hparams.audio_proj_window_size);
                        get_u32(KEY_A_PROJ_DOWNSAMPLE_RATE, hparams.audio_proj_downsample_rate);
                        get_u32(KEY_A_PROJ_HEAD_COUNT, hparams.audio_proj_head_count);
                        get_arr_int(KEY_A_FEATURE_LAYERS, hparams.granite_speech_feature_layers, false);

                        const int n_window = hparams.audio_proj_window_size;
                        const int rate = hparams.audio_proj_downsample_rate;
                        if (hparams.audio_chunk_size < 1 || hparams.audio_chunk_size > 8192 ||
                                hparams.audio_max_pos_emb < hparams.audio_chunk_size - 1 ||
                                hparams.audio_conv_kernel_size < 1 || hparams.audio_conv_kernel_size % 2 == 0 ||
                                n_window < 1 || rate < 1 || n_window % rate != 0 ||
                                hparams.audio_proj_head_count < 1 || hparams.n_layer < 1 ||
                                hparams.n_mel_bins < 2 || hparams.n_mel_bins % 2 != 0) {
                            throw std::runtime_error("invalid Granite Speech projector geometry");
                        }
                        auto & features = hparams.granite_speech_feature_layers;
                        std::sort(features.begin(), features.end());
                        if ((!features.empty() && (features.front() < 0 || features.back() > hparams.n_layer)) ||
                                std::adjacent_find(features.begin(), features.end()) != features.end()) {
                            throw std::runtime_error("invalid Granite Speech feature layers");
                        }
                    } break;
                case PROJECTOR_TYPE_GEMMA4UA:
                    {
                        if (hparams.n_layer != 0 || hparams.n_embd != 640) {
                            throw std::runtime_error("invalid Gemma 4 Unified audio projector geometry");
                        }
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_chunk_len = 0;
                        hparams.eps = 1e-6f;
                        // Published GGUFs may declare the mel-bin count of the older Gemma audio tower.
                        hparams.n_mel_bins = 640;
                        hparams.n_embd_head = hparams.n_embd; // no attention heads
                    } break;
                case PROJECTOR_TYPE_GEMMA4A:
                    {
                        // Gemma4 feature_extraction_gemma4.py:
                        // frame_length_ms=20 -> 320 samples, n_fft=512, hop=10ms -> 160
                        hparams.audio_chunk_len        = 0;  // no fixed-length padding
                        hparams.audio_sample_rate      = 16000;
                        hparams.audio_n_fft            = 512;
                        hparams.audio_window_len       = 320;  // 20ms frame (NOT 25ms/400)
                        hparams.audio_hop_len          = 160;
                    } break;
                case PROJECTOR_TYPE_JANUS_PRO:
                    {
                        hparams.image_pad_color   = {127, 127, 127};
                        hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;
                    } break;
                default:
                    throw std::runtime_error(string_format("%s: unknown vision projector type %s\n", __func__, proj_type.c_str()));
            }

            // sanity check
            {
                if (hparams.image_size < 0) {
                    // note: some models having hparams.image_size == 0, which means the image size is dynamic
                    throw std::runtime_error(string_format("%s: image_size (%d) cannot be negative\n", __func__, hparams.image_size));
                }
                if (hparams.patch_size <= 0) {
                    throw std::runtime_error(string_format("%s: patch_size (%d) must be greater than 0\n", __func__, hparams.patch_size));
                }
                if (hparams.n_embd <= 0) {
                    throw std::runtime_error(string_format("%s: n_embd (%d) must be greater than 0\n", __func__, hparams.n_embd));
                }
                if (hparams.image_max_pixels < hparams.image_min_pixels) {
                    throw std::runtime_error(string_format("%s: image_max_pixels (%d) is less than image_min_pixels (%d)\n", __func__, hparams.image_max_pixels, hparams.image_min_pixels));
                }
            }

            LOG_INF("%s: projector:          %s\n", __func__, proj_type.c_str());
            LOG_INF("%s: n_embd:             %d\n", __func__, hparams.n_embd);
            LOG_INF("%s: n_head:             %d\n", __func__, hparams.n_head);
            LOG_INF("%s: n_ff:               %d\n", __func__, hparams.n_ff);
            LOG_INF("%s: n_layer:            %d\n", __func__, hparams.n_layer);
            LOG_INF("%s: ffn_op:             %s\n", __func__, log_ffn_op.c_str());
            LOG_INF("%s: projection_dim:     %d\n", __func__, hparams.projection_dim);
            if (is_vision) {
                LOG_INF("\n--- vision hparams ---\n");
                LOG_INF("%s: image_size:         %d\n", __func__, hparams.image_size);
                LOG_INF("%s: patch_size:         %d\n", __func__, hparams.patch_size);
                LOG_INF("%s: has_llava_proj:     %d\n", __func__, hparams.has_llava_projector);
                LOG_INF("%s: minicpmv_version:   %d\n", __func__, hparams.minicpmv_version);
                LOG_INF("%s: n_merge:            %d\n", __func__, hparams.n_merge);
                LOG_INF("%s: n_wa_pattern: %d\n", __func__, hparams.n_wa_pattern);
                if (!hparams.wa_layer_indexes.empty()) {
                    LOG_INF("%s: wa_layer_indexes:  ", __func__);
                    for (auto & layer : hparams.wa_layer_indexes) {
                        LOG_INF("%d ", layer);
                    }
                    LOG_INF("\n");
                }
                if (hparams.image_min_pixels > 0) {
                    LOG_INF("%s: image_min_pixels:   %d%s\n", __func__, hparams.image_min_pixels, hparams.custom_image_min_tokens > 0 ? " (custom value)" : "");
                }
                if (hparams.image_max_pixels > 0) {
                    LOG_INF("%s: image_max_pixels:   %d%s\n", __func__, hparams.image_max_pixels, hparams.custom_image_max_tokens > 0 ? " (custom value)" : "");
                }
            } else if (is_audio) {
                LOG_INF("\n--- audio hparams ---\n");
                LOG_INF("%s: n_mel_bins:         %d\n", __func__, hparams.n_mel_bins);
                LOG_INF("%s: proj_stack_factor:  %d\n", __func__, hparams.proj_stack_factor);
                LOG_INF("%s: audio_chunk_len:    %d\n", __func__, hparams.audio_chunk_len);
                LOG_INF("%s: audio_sample_rate:  %d\n", __func__, hparams.audio_sample_rate);
                LOG_INF("%s: audio_n_fft:        %d\n", __func__, hparams.audio_n_fft);
                LOG_INF("%s: audio_window_len:   %d\n", __func__, hparams.audio_window_len);
                LOG_INF("%s: audio_hop_len:      %d\n", __func__, hparams.audio_hop_len);
            }
            LOG_INF("\n");
            LOG_INF("%s: model size:         %.2f MiB\n", __func__, model_size / 1024.0 / 1024.0);
            LOG_INF("%s: metadata size:      %.2f MiB\n", __func__, metadata_size / 1024.0 / 1024.0);
        }
    }

    void place_ssd_weights(clip_ctx & clip) {
        const auto * services = clip.ssd_services;
        if (!services || !services->host || clip.backend == clip.backend_cpu) {
            return;
        }
        const auto device = ggml_backend_get_device(clip.backend);
        const bool shared = ssd::gpu::shares_host_memory(device);
        if (!shared && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            ggml_backend_dev_props props {};
            ggml_backend_dev_get_props(device, &props);
            const auto used = services->host->use_gpu(props.device_id);
            if (!used) {
                throw std::runtime_error(used.error);
            }
        }

        size_t free = 0, total = 0;
        ggml_backend_dev_memory(device, &free, &total);
        size_t available = free > services->gpu_reserve_bytes ? free - services->gpu_reserve_bytes : 0;
        if (shared) {
            const auto room = services->host->measure(0);
            if (room) {
                available = static_cast<size_t>(std::min<uint64_t>(available, room.value.surplus()));
            }
        }
        const bool can_stream = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            ssd::gpu::dense_transport(ssd::gpu::provider_for_device(device));
        auto plan = clip_plan_projector(clip.ctx_data.get(), device, available, can_stream);
        size_t held = 0;
        if (plan.count > 0) {
            auto admitted = services->host->take(shared ? plan.device_bytes : 0);
            if (admitted) {
                for (size_t i = 0; i < plan.count; ++i) {
                    clip.ssd_homes.add(0, device, plan.slots[i].tensor);
                }
                clip.ssd_homes.finish();
                uint64_t ring_bytes = 0, work_bytes = 0;
                for (size_t i = plan.count; i < plan.slots.size(); ++i) {
                    const auto & slot = plan.slots[i];
                    if (slot.stream_bytes != UINT64_MAX) {
                        ring_bytes = std::max<uint64_t>(ring_bytes, ssd::stream::runtime::ring_bytes_for(slot.device_bytes));
                        work_bytes = std::max<uint64_t>(work_bytes, uint64_t(ggml_nelements(slot.tensor)) * sizeof(uint16_t));
                    }
                }
                const auto commit = clip.ssd_homes.commit_request(services->host,
                        ssd::host::add(services->gpu_reserve_bytes, work_bytes), ring_bytes, 0);
                held = clip.ssd_homes.hold(plan.device_bytes, services->host, commit);
                if (held) {
                    admitted.value.commit();
                }
            }
        }

        size_t spilled = 0;
        for (const auto & slot : plan.slots) {
            if (ggml_ssd_tensor_is_weight(slot.tensor)) {
                spilled += ggml_nbytes(slot.tensor);
            }
        }
        LOG_INF("%s: %zu SSD projector bytes resident on %s, %zu bytes file-backed\n",
            __func__, held, ggml_backend_name(clip.backend), spilled);
        if (!spilled || !can_stream) {
            return;
        }
        auto stream = std::make_unique<clip_weight_stream>(*services);
        for (const auto & slot : plan.slots) {
            if (ggml_n_dims(slot.tensor) == 2 && ggml_ssd_tensor_is_weight(slot.tensor)) {
                stream->matrices.insert(slot.tensor);
            }
        }
        if (!stream->matrices.empty() && stream->open(clip.backend, shards, ssd_buffers)) {
            stream->runtime.use_spilled_matrices(device, stream->matrices);
            stream->runtime.attach(clip.sched.get());
            clip.ssd_stream = std::move(stream);
        }
    }

    void load_tensors(clip_ctx & ctx_clip, bool metadata_only = false) {
        auto & model = ctx_clip.model;
        auto & hparams = model.hparams;
        std::vector<const tensor_location *> tensors_to_load;

        // TODO @ngxson : support both audio and video in the future
        const char * prefix = model.modality == CLIP_MODALITY_AUDIO ? "a" : "v";

        // create data context
        struct ggml_init_params params = {
            /*.mem_size =*/ (tensors.size() + 1) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc =*/ true,
        };
        ctx_clip.ctx_data.reset(ggml_init(params));
        if (!ctx_clip.ctx_data) {
            throw std::runtime_error(string_format("%s: failed to init ggml context\n", __func__));
        }

        // helper function
        std::unordered_set<std::string> loaded_tensor_names;
        auto get_tensor = [&](const std::string & name, bool required = true) -> ggml_tensor * {
            // Each tensor should only be loaded once; duplicates indicate a bug
            if (loaded_tensor_names.count(name)) {
                throw std::runtime_error(string_format("%s: tensor already loaded: %s\n", __func__, name.c_str()));
            }
            const auto * location = find_tensor(name.c_str());
            if (!location && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (!location) {
                return nullptr;
            }
            tensors_to_load.push_back(location);
            ggml_tensor * cur = ggml_dup_tensor(ctx_clip.ctx_data.get(), location->meta);
            ggml_set_name(cur, location->meta->name);
            loaded_tensor_names.insert(name);
            return cur;
        };

        auto get_scalar = [&](const std::string & name, float default_val) {
            const auto * location = find_tensor(name.c_str());
            if (!location || metadata_only) {
                return default_val;
            }
            if (location->meta->type != GGML_TYPE_F32 || ggml_nelements(location->meta) != 1) {
                throw std::runtime_error("invalid projector scalar: " + name);
            }
            float value;
            read_tensor(*location, &value, sizeof(value));
            return value;
        };

        const auto load_frontend_vector = [&](const char * name, size_t count) {
            const auto * location = find_tensor(name);
            if (!location || location->meta->type != GGML_TYPE_F32 ||
                    ggml_nelements(location->meta) != int64_t(count)) {
                throw std::runtime_error(string_format("invalid audio frontend tensor %s", name));
            }
            if (metadata_only) {
                return std::vector<float>{};
            }
            std::vector<float> result(count);
            read_tensor(*location, result.data(), count * sizeof(float));
            return result;
        };

        model.class_embedding = get_tensor(TN_CLASS_EMBD, false);

        model.pre_ln_w = get_tensor(string_format(TN_LN_PRE, prefix, "weight"), false);
        model.pre_ln_b = get_tensor(string_format(TN_LN_PRE, prefix, "bias"),   false);

        model.post_ln_w = get_tensor(string_format(TN_LN_POST, prefix, "weight"), false);
        model.post_ln_b = get_tensor(string_format(TN_LN_POST, prefix, "bias"),   false);

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings_0 = get_tensor(TN_PATCH_EMBD,   false);
        model.patch_embeddings_1 = get_tensor(TN_PATCH_EMBD_1, false);

        model.norm_embd_w = get_tensor(string_format(TN_NORM_EMBD, "weight"), false);
        model.norm_embd_b = get_tensor(string_format(TN_NORM_EMBD, "bias"),   false);

        model.position_embeddings = get_tensor(string_format(TN_POS_EMBD, prefix), false);

        if (model.proj_type == PROJECTOR_TYPE_GEMMA3NV) {
            hparams.n_layer = 0; // gemma3n does not use normal layer structure
        }

        // Waveform convolution towers load their own stage weights below.
        const bool waveform_layers = model.proj_type == PROJECTOR_TYPE_VIBEVOICE_ASR ||
                                     model.proj_type == PROJECTOR_TYPE_MUSE_SPARK_AUDIO;
        const int n_standard_layers = waveform_layers ? 0 : hparams.n_layer;
        model.layers.resize(n_standard_layers);
        for (int il = 0; il < n_standard_layers; ++il) {
            auto & layer = model.layers[il];
            layer.k_w    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "weight"), false);
            layer.q_w    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "weight"), false);
            layer.v_w    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "weight"), false);
            const bool lfm3vl = model.proj_type == PROJECTOR_TYPE_LFM3VL;
            if (lfm3vl) {
                layer.conv2d_in_proj_w = get_tensor(string_format("v.blk.%d.conv2d_in_proj.weight", il), false);
                layer.conv2d_spatial_w = get_tensor(string_format("v.blk.%d.conv2d_spatial.weight", il), false);
                layer.conv2d_out_proj_w = get_tensor(string_format("v.blk.%d.conv2d_out_proj.weight", il), false);
            }
            layer.o_w    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "weight"),
                                       !lfm3vl && model.proj_type != PROJECTOR_TYPE_LFM3A);
            if (lfm3vl && ((layer.conv2d_in_proj_w != nullptr) != (layer.conv2d_out_proj_w != nullptr) ||
                    (layer.conv2d_in_proj_w != nullptr) == bool(layer.q_w && layer.k_w && layer.v_w && layer.o_w))) {
                throw std::runtime_error("invalid LFM3-VL convolution or attention weights in layer " + std::to_string(il));
            }
            layer.qkv_w  = get_tensor(string_format(TN_ATTN_QKV,    prefix, il, "weight"), false);
            layer.k_norm = get_tensor(string_format(TN_ATTN_K_NORM, prefix, il, "weight"), false);
            layer.q_norm = get_tensor(string_format(TN_ATTN_Q_NORM, prefix, il, "weight"), false);
            layer.ln_1_w = get_tensor(string_format(TN_LN_1,        prefix, il, "weight"), false);
            layer.ln_2_w = get_tensor(string_format(TN_LN_2,        prefix, il, "weight"), false);
            layer.ls_1_w        = get_tensor(string_format(TN_LS_1,         prefix, il, "weight"), false); // no bias
            layer.ls_2_w        = get_tensor(string_format(TN_LS_2,         prefix, il, "weight"), false); // no bias
            layer.ls_out_w      = get_tensor(string_format(TN_LS_OUT,        prefix, il, "weight"), false); // no bias
            if (model.proj_type == PROJECTOR_TYPE_MIMOVL && hparams.wa_pattern_mode[il] != -1) {
                layer.attn_sinks = get_tensor(string_format("v.blk.%d.attn_sinks", il));
                if (ggml_nelements(layer.attn_sinks) != hparams.n_head) {
                    throw std::runtime_error("MiMoVL attention sink count must match query heads");
                }
            }
            layer.attn_post_norm_w = get_tensor(string_format(TN_ATTN_POST_NORM, prefix, il, "weight"), false); // no bias
            layer.ff_post_norm_w   = get_tensor(string_format(TN_FFN_POST_NORM,  prefix, il, "weight"), false); // no bias

            layer.k_b    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "bias"), false);
            layer.q_b    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "bias"), false);
            layer.v_b    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "bias"), false);
            layer.o_b    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "bias"), false);
            layer.qkv_b  = get_tensor(string_format(TN_ATTN_QKV,    prefix, il, "bias"), false);
            layer.ln_1_b = get_tensor(string_format(TN_LN_1,        prefix, il, "bias"), false);
            layer.ln_2_b = get_tensor(string_format(TN_LN_2,        prefix, il, "bias"), false);

            if (model.proj_type == PROJECTOR_TYPE_DOTS3NOTE_V) {
                layer.ff_gate_inp_w = get_tensor(string_format(TN_FFN_GATE_INP, prefix, il, "weight"), false);
                if (layer.ff_gate_inp_w) {
                    layer.ff_gate_exps_w = get_tensor(string_format(TN_FFN_GATE_EXPS, prefix, il, "weight"));
                    layer.ff_up_exps_w   = get_tensor(string_format(TN_FFN_UP_EXPS, prefix, il, "weight"));
                    layer.ff_down_exps_w = get_tensor(string_format(TN_FFN_DOWN_EXPS, prefix, il, "weight"));
                    layer.ff_exp_probs_b = get_tensor(string_format(TN_FFN_EXP_PROBS_B, prefix, il, "weight"), false);
                }
            }
            // ffn
            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "weight"), !layer.ff_gate_inp_w);
            layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "bias"),   false);
            layer.ff_gate_w = get_tensor(string_format(TN_FFN_GATE, prefix, il, "weight"), false);
            layer.ff_gate_b = get_tensor(string_format(TN_FFN_GATE, prefix, il, "bias"),   false);
            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "weight"), !layer.ff_gate_inp_w);
            layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "bias"),   false);


            // qwen3vl deepstack layer
            layer.deepstack_norm_w = get_tensor(string_format(TN_DEEPSTACK_NORM, il, "weight"), false);
            layer.deepstack_norm_b = get_tensor(string_format(TN_DEEPSTACK_NORM, il, "bias"), false);
            layer.deepstack_fc1_w  = get_tensor(string_format(TN_DEEPSTACK_FC1,  il, "weight"), false);
            layer.deepstack_fc1_b  = get_tensor(string_format(TN_DEEPSTACK_FC1,  il, "bias"), false);
            layer.deepstack_fc2_w  = get_tensor(string_format(TN_DEEPSTACK_FC2,  il, "weight"), false);
            layer.deepstack_fc2_b  = get_tensor(string_format(TN_DEEPSTACK_FC2,  il, "bias"), false);
            if (layer.has_deepstack()) {
                model.n_deepstack_layers++;
            }

            // some models already exported with legacy (incorrect) naming which is quite messy, let's fix it here
            // note: Qwen model converted from the old surgery script has n_ff = 0, so we cannot use n_ff to check!
            bool is_ffn_swapped = (
                    // only old models need this fix
                    model.proj_type == PROJECTOR_TYPE_MLP
                    || model.proj_type == PROJECTOR_TYPE_MLP_NORM
                    || model.proj_type == PROJECTOR_TYPE_LDP
                    || model.proj_type == PROJECTOR_TYPE_LDPV2
                    || model.proj_type == PROJECTOR_TYPE_QWEN2VL
                    || model.proj_type == PROJECTOR_TYPE_QWEN25VL
                    || model.proj_type == PROJECTOR_TYPE_EXAONE4_5
                    || model.proj_type == PROJECTOR_TYPE_GLM_EDGE
                    || model.proj_type == PROJECTOR_TYPE_GEMMA3
                    || model.proj_type == PROJECTOR_TYPE_IDEFICS3
                    || model.proj_type == PROJECTOR_TYPE_MINICPMV
                    || model.proj_type == PROJECTOR_TYPE_MINICPMV4_6
                    || model.proj_type == PROJECTOR_TYPE_MINICPMV4_7
                    || model.proj_type == PROJECTOR_TYPE_MINICPM_OCR_1_0
                ) && layer.ff_up_w && layer.ff_down_w && layer.ff_down_w->ne[0] == hparams.n_embd;
            if (is_ffn_swapped) {
                // swap up and down weights
                ggml_tensor * tmp = layer.ff_up_w;
                layer.ff_up_w = layer.ff_down_w;
                layer.ff_down_w = tmp;
                // swap up and down biases
                tmp = layer.ff_up_b;
                layer.ff_up_b = layer.ff_down_b;
                layer.ff_down_b = tmp;
                if (il == 0) {
                    LOG_WRN("%s: ffn up/down are swapped\n", __func__);
                }
            }
        }


        switch (model.proj_type) {
            case PROJECTOR_TYPE_MLP:
            case PROJECTOR_TYPE_MLP_NORM:
                {
                    // LLaVA projection
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"), false);
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"), false);
                    // Yi-type llava
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"), false);
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    // missing in Yi-type llava
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"), false);
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    // Yi-type llava
                    model.mm_3_w = get_tensor(string_format(TN_LLAVA_PROJ, 3, "weight"), false);
                    model.mm_3_b = get_tensor(string_format(TN_LLAVA_PROJ, 3, "bias"), false);
                    model.mm_4_w = get_tensor(string_format(TN_LLAVA_PROJ, 4, "weight"), false);
                    model.mm_4_b = get_tensor(string_format(TN_LLAVA_PROJ, 4, "bias"), false);
                    if (model.mm_3_w) {
                        // TODO: this is a hack to support Yi-type llava
                        model.proj_type = PROJECTOR_TYPE_MLP_NORM;
                    }
                    model.image_newline = get_tensor(TN_IMAGE_NEWLINE, false);
                } break;
            case PROJECTOR_TYPE_LDP:
                {
                    // MobileVLM projection
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_model_mlp_1_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "bias"));
                    model.mm_model_mlp_3_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "weight"));
                    model.mm_model_mlp_3_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "bias"));
                    model.mm_model_block_1_block_0_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "0.weight"));
                    model.mm_model_block_1_block_0_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "1.weight"));
                    model.mm_model_block_1_block_0_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "1.bias"));
                    model.mm_model_block_1_block_1_fc1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc1.weight"));
                    model.mm_model_block_1_block_1_fc1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc1.bias"));
                    model.mm_model_block_1_block_1_fc2_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc2.weight"));
                    model.mm_model_block_1_block_1_fc2_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc2.bias"));
                    model.mm_model_block_1_block_2_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "0.weight"));
                    model.mm_model_block_1_block_2_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "1.weight"));
                    model.mm_model_block_1_block_2_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "1.bias"));
                    model.mm_model_block_2_block_0_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "0.weight"));
                    model.mm_model_block_2_block_0_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "1.weight"));
                    model.mm_model_block_2_block_0_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "1.bias"));
                    model.mm_model_block_2_block_1_fc1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc1.weight"));
                    model.mm_model_block_2_block_1_fc1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc1.bias"));
                    model.mm_model_block_2_block_1_fc2_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc2.weight"));
                    model.mm_model_block_2_block_1_fc2_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc2.bias"));
                    model.mm_model_block_2_block_2_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "0.weight"));
                    model.mm_model_block_2_block_2_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "1.weight"));
                    model.mm_model_block_2_block_2_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "1.bias"));
                } break;
            case PROJECTOR_TYPE_LDPV2:
                {
                    // MobilVLM_V2 projection
                    model.mm_model_mlp_0_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "weight"));
                    model.mm_model_mlp_0_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "bias"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "weight"));
                    model.mm_model_mlp_2_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "bias"));
                    model.mm_model_peg_0_w = get_tensor(string_format(TN_MVLM_PROJ_PEG, 0, "weight"));
                    model.mm_model_peg_0_b = get_tensor(string_format(TN_MVLM_PROJ_PEG, 0, "bias"));
                } break;
            case PROJECTOR_TYPE_MINICPMV4_6:
            case PROJECTOR_TYPE_MINICPMV4_7:
            case PROJECTOR_TYPE_MINICPM_OCR_1_0:
                {
                    const bool merger_required = hparams.n_merge == 4;
                    auto get_merger_tensor = [&](const std::string & name, bool required = true) {
                        return get_tensor(name, merger_required && required);
                    };

                    // ViT merger: window self-attention
                    model.vit_merger_ln1_w     = get_merger_tensor(string_format(TN_VIT_MERGER_LN1, "weight"));
                    model.vit_merger_ln1_b     = get_merger_tensor(string_format(TN_VIT_MERGER_LN1, "bias"));
                    model.vit_merger_attn_q_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "weight"));
                    model.vit_merger_attn_q_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "bias"), false);
                    model.vit_merger_attn_k_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_K, "weight"));
                    model.vit_merger_attn_k_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_K, "bias"), false);
                    model.vit_merger_attn_v_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_V, "weight"));
                    model.vit_merger_attn_v_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_V, "bias"), false);
                    model.vit_merger_attn_o_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_O, "weight"));
                    model.vit_merger_attn_o_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_O, "bias"), false);
                    // ViT merger: MLP downsample
                    model.vit_merger_ds_ln_w   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_LN, "weight"));
                    model.vit_merger_ds_ln_b   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_LN, "bias"));
                    model.vit_merger_ds_up_w   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_UP, "weight"));
                    model.vit_merger_ds_up_b   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_UP, "bias"), false);
                    model.vit_merger_ds_down_w = get_merger_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "weight"));
                    model.vit_merger_ds_down_b = get_merger_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "bias"), false);
                    // Final Merger (DownsampleMLP)
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B, false);
                    model.mm_ffn_up_w     = get_tensor(string_format(TN_MM_UP,   "weight"));
                    model.mm_ffn_up_b     = get_tensor(string_format(TN_MM_UP,   "bias"), false);
                    model.mm_ffn_down_w   = get_tensor(string_format(TN_MM_DOWN, "weight"));
                    model.mm_ffn_down_b   = get_tensor(string_format(TN_MM_DOWN, "bias"), false);
                    if (model.proj_type == PROJECTOR_TYPE_MINICPMV4_7) {
                        model.minicpm_sep_embd = get_tensor(TN_MINICPM_TOK_EMBD_SEP);
                        if (model.minicpm_sep_embd->ne[0] != model.mm_ffn_down_w->ne[1] ||
                                model.minicpm_sep_embd->ne[1] != 4) {
                            throw std::runtime_error("invalid MiniCPM-V 4.7 separator embeddings");
                        }
                    }
                } break;
            case PROJECTOR_TYPE_MINICPMV:
                {
                    // model.mm_model_pos_embed = get_tensor(new_clip->ctx_data, TN_MINICPMV_POS_EMBD);
                    model.mm_model_pos_embed_k = get_tensor(TN_MINICPMV_POS_EMBD_K);
                    model.mm_model_query = get_tensor(TN_MINICPMV_QUERY);
                    model.mm_model_proj = get_tensor(TN_MINICPMV_PROJ);
                    model.mm_model_kv_proj = get_tensor(TN_MINICPMV_KV_PROJ);
                    model.mm_model_attn_q_w = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "weight"));
                    model.mm_model_attn_k_w = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "weight"));
                    model.mm_model_attn_v_w = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "weight"));
                    model.mm_model_attn_q_b = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "bias"));
                    model.mm_model_attn_k_b = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "bias"));
                    model.mm_model_attn_v_b = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "bias"));
                    model.mm_model_attn_o_w = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "weight"));
                    model.mm_model_attn_o_b = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "bias"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_MINICPMV_LN, "q", "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_MINICPMV_LN, "q", "bias"));
                    model.mm_model_ln_kv_w = get_tensor(string_format(TN_MINICPMV_LN, "kv", "weight"));
                    model.mm_model_ln_kv_b = get_tensor(string_format(TN_MINICPMV_LN, "kv", "bias"));
                    model.mm_model_ln_post_w = get_tensor(string_format(TN_MINICPMV_LN, "post", "weight"));
                    model.mm_model_ln_post_b = get_tensor(string_format(TN_MINICPMV_LN, "post", "bias"));
                } break;
            case PROJECTOR_TYPE_GLM_EDGE:
                {
                    model.mm_model_adapter_conv_w = get_tensor(string_format(TN_GLM_ADAPER_CONV, "weight"));
                    model.mm_model_adapter_conv_b = get_tensor(string_format(TN_GLM_ADAPER_CONV, "bias"));
                    model.mm_model_mlp_0_w = get_tensor(string_format(TN_GLM_ADAPTER_LINEAR, "weight"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_GLM_ADAPTER_NORM_1, "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_GLM_ADAPTER_NORM_1, "bias"));
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_GLM_ADAPTER_D_H_2_4H, "weight"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_GLM_ADAPTER_GATE, "weight"));
                    model.mm_model_mlp_3_w = get_tensor(string_format(TN_GLM_ADAPTER_D_4H_2_H, "weight"));
                    model.mm_boi = get_tensor(string_format(TN_TOK_GLM_BOI));
                    model.mm_eoi = get_tensor(string_format(TN_TOK_GLM_EOI));
                } break;
            case PROJECTOR_TYPE_QWEN2VL:
            case PROJECTOR_TYPE_MINIMAX_M3:
                {
                    if (!model.patch_embeddings_0 || !model.patch_embeddings_1 || model.patch_bias || model.class_embedding) {
                        throw std::runtime_error("MiniMax M3 requires two temporal patch embedding slices");
                    }
                    // Per-patch MLP: mm.1 -> GELU -> mm.2.
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                    // 2x2 merge MLP: mm.merger.fc1 -> GELU -> mm.merger.fc2
                    model.mm_merger_fc1_w = get_tensor(string_format(TN_MM_MERGER_FC1, "weight"));
                    model.mm_merger_fc1_b = get_tensor(string_format(TN_MM_MERGER_FC1, "bias"));
                    model.mm_merger_fc2_w = get_tensor(string_format(TN_MM_MERGER_FC2, "weight"));
                    model.mm_merger_fc2_b = get_tensor(string_format(TN_MM_MERGER_FC2, "bias"));
                } break;
            case PROJECTOR_TYPE_INKLING2V:
                {
                    if (!model.class_embedding || !model.position_embeddings || !model.pre_ln_w || !model.pre_ln_b) {
                        throw std::runtime_error("missing Inkling2 vision embedding or pre-layernorm tensors");
                    }
                    model.class_position_embedding = get_tensor("v.class_position_embd.weight");
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                } break;
            case PROJECTOR_TYPE_MIMOVL:
                model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                break;
            case PROJECTOR_TYPE_MAGEVL:
                {
                    model.magevl_rope_freqs = get_tensor("v.rope_freqs.weight");
                    const int head_size = hparams.n_head > 0 ? hparams.n_embd / hparams.n_head : 0;
                    if (head_size <= 0 || hparams.n_embd % hparams.n_head != 0 || head_size % 32 != 0 ||
                            model.magevl_rope_freqs->type != GGML_TYPE_F32 ||
                            ggml_nelements(model.magevl_rope_freqs) != head_size) {
                        throw std::runtime_error("Mage-VL head size does not match its RoPE frequencies");
                    }
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_LFM3VL:
                model.lfm3vl_embedding_norm_w = get_tensor("v.embedding_norm.weight");
                model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                // fall through to the common two-layer projector
                [[fallthrough]];
            case PROJECTOR_TYPE_QWEN25VL:
            case PROJECTOR_TYPE_EXAONE4_5:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_LING3VL:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                    const auto * pos = model.position_embeddings;
                    const int64_t side = pos ? int64_t(std::sqrt(double(pos->ne[1]))) : 0;
                    if (!model.patch_embeddings_0 || !model.patch_embeddings_1 || model.class_embedding ||
                            side <= 0 || side * side != pos->ne[1] || pos->ne[0] != hparams.n_embd ||
                            ggml_nelements(model.mm_input_norm_w) != hparams.n_embd ||
                            ggml_nelements(model.mm_input_norm_b) != hparams.n_embd) {
                        throw std::runtime_error("invalid Ling3-VL patch or per-patch merger tensors");
                    }
                }
                [[fallthrough]];
            case PROJECTOR_TYPE_QWEN3VL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_MUSE_GLIMMER:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    const auto * pos = model.position_embeddings;
                    const int64_t side = pos ? int64_t(std::sqrt(double(pos->ne[1]))) : 0;
                    if (side <= 0 || side * side != pos->ne[1] || pos->ne[0] != model.hparams.n_embd) {
                        throw std::runtime_error("Muse Glimmer requires square learned vision positions");
                    }
                } break;
            case PROJECTOR_TYPE_STEP3VL:
                {
                    model.mm_0_w     = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b     = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"), false);
                    model.mm_1_w     = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b     = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_model_proj = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                } break;
            case PROJECTOR_TYPE_YOUTUVL:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);        // merger.ln_q (RMS norm)
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));  // merger.mlp.0
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));  // merger.mlp.2
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_YASA2:
                {
                    // reuse tensors already loaded by the common section
                    // (TN_PATCH_EMBD and TN_PATCH_BIAS have the same tensor names)
                    GGML_ASSERT(model.patch_embeddings_0 && "yasa2 requires v.patch_embd.weight");
                    model.yasa_patch_w = model.patch_embeddings_0;
                    model.yasa_patch_b = model.patch_bias;
                    model.yasa_patch_ln_w = get_tensor(TN_YASA_PATCH_LN_W, false);
                    model.yasa_patch_ln_b = get_tensor(TN_YASA_PATCH_LN_B, false);
                    model.yasa_backbone_ln_w = get_tensor(TN_YASA_BACKBONE_LN_W, false);
                    model.yasa_backbone_ln_b = get_tensor(TN_YASA_BACKBONE_LN_B, false);
                    model.yasa_vision_pos_embed = get_tensor(TN_YASA_POS_EMBD, false);
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);

                    model.yasa_stages.clear();
                    for (int s = 0; ; ++s) {
                        yasa2_stage stage;
                        stage.down_ln_w   = get_tensor(string_format(TN_YASA_STAGE_DOWN_LN, s, "weight"), false);
                        stage.down_ln_b   = get_tensor(string_format(TN_YASA_STAGE_DOWN_LN, s, "bias"), false);
                        stage.down_conv_w = get_tensor(string_format(TN_YASA_STAGE_DOWN_CONV, s, "weight"), false);
                        stage.down_conv_b = get_tensor(string_format(TN_YASA_STAGE_DOWN_CONV, s, "bias"), false);

                        for (int bi = 0; ; ++bi) {
                            yasa2_block blk;
                            blk.dw_w = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "dw", "weight"), false);
                            if (!blk.dw_w) {
                                break;
                            }
                            blk.dw_b  = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "dw", "bias"), false);
                            blk.ln_w  = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "ln", "weight"), false);
                            blk.ln_b  = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "ln", "bias"), false);
                            blk.pw1_w = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "pw1", "weight"), false);
                            blk.pw1_b = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "pw1", "bias"), false);
                            blk.grn_w = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "grn", "weight"), false);
                            blk.grn_b = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "grn", "bias"), false);
                            blk.pw2_w = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "pw2", "weight"), false);
                            blk.pw2_b = get_tensor(string_format(TN_YASA_STAGE_BLK, s, bi, "pw2", "bias"), false);
                            stage.blocks.push_back(blk);
                        }

                        if (!stage.down_conv_w && stage.blocks.empty()) {
                            break;
                        }
                        model.yasa_stages.push_back(std::move(stage));
                    }
                } break;
            case PROJECTOR_TYPE_SENSENOVA_U1:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                } break;
            case PROJECTOR_TYPE_GLM4V:
            case PROJECTOR_TYPE_GLM5V:
                {
                    model.mm_fc_w        = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                    model.mm_ffn_up_w    = get_tensor(string_format(TN_MM_UP,        "weight"));
                    model.mm_ffn_up_b    = get_tensor(string_format(TN_MM_UP,        "bias"), false);
                    model.mm_ffn_gate_w  = get_tensor(string_format(TN_MM_GATE,      "weight"));
                    model.mm_ffn_gate_b  = get_tensor(string_format(TN_MM_GATE,      "bias"), false);
                    model.mm_ffn_down_w  = get_tensor(string_format(TN_MM_DOWN,      "weight"));
                    model.mm_ffn_down_b  = get_tensor(string_format(TN_MM_DOWN,      "bias"), false);
                    model.mm_post_norm_w = get_tensor(string_format(TN_MM_POST_NORM, "weight"));
                    model.mm_post_norm_b = get_tensor(string_format(TN_MM_POST_NORM, "bias"), false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"));
                    model.mm_patch_merger_b = get_tensor(string_format(TN_MM_PATCH_MERGER, "bias"));
                } break;
            case PROJECTOR_TYPE_GEMMA3:
                {
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.mm_soft_emb_norm_w = get_tensor(TN_MM_SOFT_EMB_N);
                } break;
            case PROJECTOR_TYPE_GEMMA4UV:
                {
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.patch_norm_1_w = get_tensor(string_format(TN_PATCH_NORM, 1, "weight"));
                    model.patch_norm_1_b = get_tensor(string_format(TN_PATCH_NORM, 1, "bias"));
                    model.patch_norm_2_w = get_tensor(string_format(TN_PATCH_NORM, 2, "weight"));
                    model.patch_norm_2_b = get_tensor(string_format(TN_PATCH_NORM, 2, "bias"));
                    model.patch_norm_3_w = get_tensor(string_format(TN_PATCH_NORM, 3, "weight"));
                    model.patch_norm_3_b = get_tensor(string_format(TN_PATCH_NORM, 3, "bias"));
                    const int64_t patch = hparams.patch_size;
                    if (!model.patch_embeddings_0 || !model.patch_bias || !model.position_embeddings ||
                            model.patch_embeddings_0->ne[1] != hparams.n_embd ||
                            model.patch_embeddings_0->ne[0] % 3 != 0 ||
                            model.patch_embeddings_0->ne[0] / 3 != patch * patch ||
                            model.position_embeddings->ne[0] != hparams.n_embd || model.position_embeddings->ne[2] != 2 ||
                            model.mm_input_proj_w->ne[0] != hparams.n_embd) {
                        throw std::runtime_error("invalid Gemma 4 Unified vision projector tensor shapes");
                    }
                } break;
            case PROJECTOR_TYPE_GEMMA4V:
                {
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.std_bias  = get_tensor(TN_STD_BIAS,  false);
                    model.std_scale = get_tensor(TN_STD_SCALE, false);
                    // load scalar for Gemma4ClippableLinear
                    for (auto * tensor : tensors_to_load) {
                        std::string name = tensor->meta->name;
                        if (string_ends_with(name, ".weight")) {
                            std::string name_inp_max = name;
                            std::string name_inp_min = name;
                            std::string name_out_max = name;
                            std::string name_out_min = name;
                            string_replace_all(name_inp_max, ".weight", ".input_max");
                            string_replace_all(name_inp_min, ".weight", ".input_min");
                            string_replace_all(name_out_max, ".weight", ".output_max");
                            string_replace_all(name_out_min, ".weight", ".output_min");
                            model.clamp_info_map[name] = {
                                get_scalar(name_inp_max, FLT_MAX),
                                get_scalar(name_inp_min, -FLT_MAX),
                                get_scalar(name_out_max, FLT_MAX),
                                get_scalar(name_out_min, -FLT_MAX)
                            };
                        }
                    }
                } break;
            case PROJECTOR_TYPE_GEMMA3NV:
                {
                    model.mobilenet_stem_conv_w = get_tensor(TN_MNV5_STEM_CONV, false);
                    model.mobilenet_stem_conv_b = get_tensor(TN_MNV5_STEM_BIAS, false);
                    model.mobilenet_stem_norm_w = get_tensor(TN_MNV5_STEM_BN, false);

                    model.msfa_ffn_expand_w  = get_tensor(TN_MNV5_MSFA_FFN_EXP_W, false);
                    model.msfa_ffn_expand_bn = get_tensor(TN_MNV5_MSFA_FFN_EXP_BN, false); // Consume BN if present but likely folded
                    model.msfa_ffn_project_w = get_tensor(TN_MNV5_MSFA_FFN_PROJ_W, false);
                    model.msfa_ffn_project_bn = get_tensor(TN_MNV5_MSFA_FFN_PROJ_BN, false);

                    model.msfa_concat_norm_w = get_tensor(TN_MNV5_MSFA_NORM, false);

                    // Dynamically load blocks stage by stage
                    for (int stage = 0; stage < 4; ++stage) {
                        int blocks_found_in_stage = 0;

                        for (int blk_idx = 0; ; ++blk_idx) {
                            bool found_block = false;
                            mobilenetv5_block block;

                            // 1. Check for Edge Residual (S0)
                            block.s0_conv_exp_w = get_tensor(string_format(TN_MNV5_BLK_S0_EXP_W, stage, blk_idx), false);
                            if (block.s0_conv_exp_w) {
                                found_block = true;
                                block.s0_bn1_w      = get_tensor(string_format(TN_MNV5_BLK_S0_BN1_W, stage, blk_idx), false);
                                block.s0_conv_pwl_w = get_tensor(string_format(TN_MNV5_BLK_S0_PWL_W, stage, blk_idx), false);
                                block.s0_bn2_w      = get_tensor(string_format(TN_MNV5_BLK_S0_BN2_W, stage, blk_idx), false);
                            }
                            // 2. Check for UIR (Universal Inverted Residual)
                            else {
                                // Check for dw_start OR pw_exp (some UIR blocks skip dw_start)
                                block.dw_start_w = get_tensor(string_format(TN_MNV5_BLK_DW_START_W, stage, blk_idx), false);
                                block.pw_exp_w   = get_tensor(string_format(TN_MNV5_BLK_PW_EXP_W, stage, blk_idx), false);

                                if (block.dw_start_w || block.pw_exp_w) {
                                    found_block = true;
                                    if (block.dw_start_w) {
                                        block.dw_start_bn_w = get_tensor(string_format(TN_MNV5_BLK_DW_START_BN, stage, blk_idx), false);
                                    }
                                    if (block.pw_exp_w) {
                                        block.pw_exp_bn_w   = get_tensor(string_format(TN_MNV5_BLK_PW_EXP_BN, stage, blk_idx), false);
                                    }
                                    block.dw_mid_w      = get_tensor(string_format(TN_MNV5_BLK_DW_MID_W, stage, blk_idx), false);
                                    if (block.dw_mid_w) {
                                        block.dw_mid_bn_w   = get_tensor(string_format(TN_MNV5_BLK_DW_MID_BN, stage, blk_idx), false);
                                    }
                                    block.pw_proj_w     = get_tensor(string_format(TN_MNV5_BLK_PW_PROJ_W, stage, blk_idx), false);
                                    if (block.pw_proj_w) {
                                        block.pw_proj_bn_w  = get_tensor(string_format(TN_MNV5_BLK_PW_PROJ_BN, stage, blk_idx), false);
                                    }
                                    block.layer_scale_w = get_tensor(string_format(TN_MNV5_BLK_LAYER_SCALE, stage, blk_idx), false);
                                }
                            }

                            // 3. Check for Attention (MQA)
                            // Even if UIR/Edge check failed, this might be a pure attention block
                            ggml_tensor* attn_q_check = get_tensor(string_format(TN_MNV5_ATTN_Q_W, stage, blk_idx), false);
                            if (attn_q_check) {
                                found_block = true;
                                block.attn_q_w = attn_q_check;
                                block.attn_k_w = get_tensor(string_format(TN_MNV5_ATTN_K_W, stage, blk_idx), false);
                                block.attn_v_w = get_tensor(string_format(TN_MNV5_ATTN_V_W, stage, blk_idx), false);
                                block.attn_o_w = get_tensor(string_format(TN_MNV5_ATTN_O_W, stage, blk_idx), false);
                                block.attn_k_dw_w   = get_tensor(string_format(TN_MNV5_ATTN_K_DW, stage, blk_idx), false);
                                block.attn_k_norm_w = get_tensor(string_format(TN_MNV5_ATTN_K_NORM, stage, blk_idx), false);
                                block.attn_v_dw_w   = get_tensor(string_format(TN_MNV5_ATTN_V_DW, stage, blk_idx), false);
                                block.attn_v_norm_w = get_tensor(string_format(TN_MNV5_ATTN_V_NORM, stage, blk_idx), false);
                                block.attn_norm_w   = get_tensor(string_format(TN_MNV5_ATTN_NORM, stage, blk_idx), false);
                                // Note: Attention blocks also have layer_scale, load it if not already loaded by UIR check
                                if (!block.layer_scale_w) {
                                    block.layer_scale_w = get_tensor(string_format(TN_MNV5_BLK_LAYER_SCALE, stage, blk_idx), false);
                                }
                            }

                            if (found_block) {
                                model.mobilenet_blocks.push_back(block);
                                blocks_found_in_stage++;
                            } else {
                                // End of blocks for this stage
                                break;
                            }
                        }

                        // Track where this stage ends in the flat vector
                        if (blocks_found_in_stage > 0) {
                            model.mobilenet_stage_ends.push_back(model.mobilenet_blocks.size() - 1);
                            LOG_INF("%s: Stage %d ended at global block index %zu\n", __func__, stage, model.mobilenet_blocks.size() - 1);
                        }
                    }
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.mm_soft_emb_norm_w = get_tensor(TN_MM_SOFT_EMB_N);
                } break;
            case PROJECTOR_TYPE_IDEFICS3:
                {
                    model.mm_fc_w = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                } break;
            case PROJECTOR_TYPE_COHERE2V:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_D1OMNI_V:
            case PROJECTOR_TYPE_LFM2:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B, false);
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_KIMIVL:
            case PROJECTOR_TYPE_PADDLEOCR:
            case PROJECTOR_TYPE_KIMIK25:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_KIMIK31:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_post_norm_w = get_tensor(string_format(TN_MM_POST_NORM, "weight"));
                } break;
            case PROJECTOR_TYPE_PIXTRAL:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    // [IMG_BREAK] token embedding
                    model.token_embd_img_break = get_tensor(TN_TOK_IMG_BREAK);
                    // for mistral small 3.1
                    model.mm_input_norm_w   = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"), false);
                } break;
            case PROJECTOR_TYPE_LIGHTONOCR:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    model.mm_input_norm_w   = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"), false);
                } break;
            case PROJECTOR_TYPE_DOTS3NOTE_V:
            case PROJECTOR_TYPE_DOTS_OCR:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                    // post_trunk_norm: applied after all ViT blocks, before the merger
                    model.post_ln_w = get_tensor(string_format(TN_MM_POST_NORM, "weight"));
                } break;
            case PROJECTOR_TYPE_DOTS3NOTE_A:
                {
                    model.conv2d_1_w = get_tensor(string_format(TN_CONV2D, 1, "weight"));
                    model.conv2d_1_b = get_tensor(string_format(TN_CONV2D, 1, "bias"));
                    model.conv2d_2_w = get_tensor(string_format(TN_CONV2D, 2, "weight"));
                    model.conv2d_2_b = get_tensor(string_format(TN_CONV2D, 2, "bias"));
                    model.conv2d_3_w = get_tensor(string_format(TN_CONV2D, 3, "weight"));
                    model.conv2d_3_b = get_tensor(string_format(TN_CONV2D, 3, "bias"));
                    model.conv_out_w = get_tensor(string_format(TN_CONV_OUT, "weight")); // no bias
                    // adapter: LayerNorm -> Linear -> GELU -> Linear
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_pre_b = get_tensor(string_format(TN_MM_NORM_PRE, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "bias"));
                } break;
            case PROJECTOR_TYPE_HIGGS_AUDIO:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.downsample_conv_w = get_tensor(string_format(TN_A_DOWNSAMPLE_CONV, "weight"));
                    model.downsample_conv_b = get_tensor(string_format(TN_A_DOWNSAMPLE_CONV, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_ULTRAVOX:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_mid_w = get_tensor(string_format(TN_MM_NORM_MID, "weight"));
                } break;
            case PROJECTOR_TYPE_MERALION:
                {
                    // Whisper encoder conv layers
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    // MERaLiON adaptor: 4 linear layers + ln_pre
                    // linear_0 = frame compression (19200->6400) + SiLU
                    // linear_1 = gate_proj (6400->6400) for GLU
                    // linear_2 = pool_proj (6400->6400) for GLU
                    // linear_3 = out_proj  (6400->3584)
                    model.mm_0_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                    model.mm_3_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "weight"));
                    model.mm_3_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "bias"));
                    // ln_speech (LayerNorm before adaptor)
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_pre_b = get_tensor(string_format(TN_MM_NORM_PRE, "bias"));
                } break;
            case PROJECTOR_TYPE_QWEN2A:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_fc_w = get_tensor(string_format(TN_MM_AUDIO_FC, "weight"));
                    model.mm_fc_b = get_tensor(string_format(TN_MM_AUDIO_FC, "bias"));
                } break;
            case PROJECTOR_TYPE_QWEN3A:
                {
                    model.conv2d_1_w = get_tensor(string_format(TN_CONV2D, 1, "weight"));
                    model.conv2d_1_b = get_tensor(string_format(TN_CONV2D, 1, "bias"));
                    model.conv2d_2_w = get_tensor(string_format(TN_CONV2D, 2, "weight"));
                    model.conv2d_2_b = get_tensor(string_format(TN_CONV2D, 2, "bias"));
                    model.conv2d_3_w = get_tensor(string_format(TN_CONV2D, 3, "weight"));
                    model.conv2d_3_b = get_tensor(string_format(TN_CONV2D, 3, "bias"));
                    model.conv_out_w = get_tensor(string_format(TN_CONV_OUT, "weight")); // no bias
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_VOXTRAL:
            case PROJECTOR_TYPE_VOXTRAL_RT:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                } break;
            case PROJECTOR_TYPE_MUSIC_FLAMINGO:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_INTERNVL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "bias"));
                    model.mm_3_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "weight"));
                    model.mm_3_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "bias"));
                } break;
            case PROJECTOR_TYPE_NEMOTRON_OMNI:
                {
                    const auto kernel_matches = [&](const ggml_tensor * kernel, int channels) {
                        return kernel && kernel->ne[0] == hparams.patch_size && kernel->ne[1] == hparams.patch_size &&
                               kernel->ne[2] == channels && kernel->ne[3] == hparams.n_embd;
                    };
                    const auto * positions = model.position_embeddings;
                    const int64_t side = positions ? std::sqrt(positions->ne[1]) : 0;
                    if (!positions || positions->type != GGML_TYPE_F32 || positions->ne[2] != 1 ||
                            positions->ne[3] != 1 || positions->ne[0] != hparams.n_embd ||
                            side <= 0 || side * side != positions->ne[1] || positions->ne[1] > INT32_MAX ||
                            !model.class_embedding || model.class_embedding->ne[0] != hparams.n_embd ||
                            !kernel_matches(model.patch_embeddings_0, 3) ||
                            (model.patch_embeddings_1 && !kernel_matches(model.patch_embeddings_1, 6))) {
                        throw std::runtime_error("invalid Nemotron Omni position or patch tensors");
                    }
                }
                [[fallthrough]];
            case PROJECTOR_TYPE_NEMOTRON_V2_VL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "weight"));
                    model.mm_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_3_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "weight"));
                } break;
            case PROJECTOR_TYPE_GLMA:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_pre_b = get_tensor(string_format(TN_MM_NORM_PRE, "bias"));
                    model.mm_boi = get_tensor(string_format(TN_TOK_BOI));
                    model.mm_eoi = get_tensor(string_format(TN_TOK_EOI));
                } break;
            case PROJECTOR_TYPE_LLAMA4:
                {
                    model.mm_model_proj    = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "weight"));
                } break;
            case PROJECTOR_TYPE_COGVLM:
                {
                    model.mm_model_proj     = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                    model.mm_post_fc_norm_w = get_tensor(string_format(TN_MM_POST_FC_NORM, "weight"));
                    model.mm_post_fc_norm_b = get_tensor(string_format(TN_MM_POST_FC_NORM, "bias"));
                    model.mm_h_to_4h_w      = get_tensor(string_format(TN_MM_H_TO_4H,      "weight"));
                    model.mm_gate_w         = get_tensor(string_format(TN_MM_GATE,         "weight"));
                    model.mm_4h_to_h_w      = get_tensor(string_format(TN_MM_4H_TO_H,      "weight"));
                    model.mm_boi            = get_tensor(TN_TOK_BOI);
                    model.mm_eoi            = get_tensor(TN_TOK_EOI);
                } break;
            case PROJECTOR_TYPE_HUNYUANOCR:
            case PROJECTOR_TYPE_HUNYUANVL:
            case PROJECTOR_TYPE_HY_V4_FLASH:
                {
                    // proj.0 -> mm.0 (conv1), proj.2 -> mm.2 (conv2), mlp -> mm.model.fc (linear)
                    model.mm_0_w            = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b            = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w            = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b            = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                    model.mm_pre_norm_w = get_tensor(string_format(TN_MM_PRE_NORM, "weight"));
                    model.image_newline = get_tensor(TN_IMAGE_NEWLINE);
                    if (model.proj_type == PROJECTOR_TYPE_HY_V4_FLASH) {
                        const ggml_tensor * pos = model.position_embeddings;
                        const int64_t grid = pos ? std::lround(std::sqrt(double(pos->ne[1]))) : 0;
                        if (!pos || pos->type != GGML_TYPE_F32 || !ggml_is_matrix(pos) ||
                                pos->ne[0] != hparams.n_embd || grid * grid != pos->ne[1]) {
                            throw std::runtime_error("HY V4 Flash requires a square F32 vision position grid");
                        }
                    } else {
                        model.mm_model_proj   = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                        model.mm_model_proj_b = get_tensor(string_format(TN_MM_PROJECTOR, "bias"));
                        model.mm_post_norm_w  = get_tensor(string_format(TN_MM_POST_NORM, "weight"));
                        model.mm_img_begin    = get_tensor(TN_TOK_IMG_BEGIN);
                        model.mm_img_end      = get_tensor(TN_TOK_IMG_END);
                        model.view_seperator  = get_tensor(TN_IMAGE_SEPERATOR, false);
                    }
                } break;
            case PROJECTOR_TYPE_JANUS_PRO:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                } break;
            case PROJECTOR_TYPE_PHI4:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
                {
                    model.layers.resize(hparams.n_layer);
                    model.a_patches.resize(hparams.audio_patch_sizes.size());
                    for (size_t i = 0; i < model.a_patches.size(); ++i) {
                        auto & pe = model.a_patches[i];
                        pe.proj_w = get_tensor(string_format(TN_A_PATCH,      (int) i, "weight"));
                        pe.proj_b = get_tensor(string_format(TN_A_PATCH,      (int) i, "bias"));
                        pe.norm_w = get_tensor(string_format(TN_A_PATCH_NORM, (int) i, "weight"));
                        const int64_t in = i == 0 ? 1 : hparams.audio_hidden_sizes[i - 1];
                        if (pe.proj_w->ne[0] != in * hparams.audio_patch_sizes[i] ||
                                pe.proj_w->ne[1] != hparams.audio_hidden_sizes[i] ||
                                ggml_nelements(pe.proj_b) != pe.proj_w->ne[1] ||
                                ggml_nelements(pe.norm_w) != pe.proj_w->ne[1]) {
                            throw std::runtime_error("Muse Spark audio patch tensor dimensions do not match its stage");
                        }
                    }

                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];
                        layer.conv_dw_w      = get_tensor(string_format(TN_CONV1D, il, "weight"));
                        layer.conv_dw_b      = get_tensor(string_format(TN_CONV1D, il, "bias"));
                        layer.conv_norm_w = get_tensor(string_format(TN_A_CONV1D_NORM, il, "weight"));
                        layer.ff_up_w     = get_tensor(string_format(TN_FFN_UP,   "a", il, "weight"));
                        layer.ff_up_b     = get_tensor(string_format(TN_FFN_UP,   "a", il, "bias"));
                        layer.ff_down_w   = get_tensor(string_format(TN_FFN_DOWN, "a", il, "weight"));
                        layer.ff_down_b   = get_tensor(string_format(TN_FFN_DOWN, "a", il, "bias"));
                    }

                    // pre_ln and post_ln come from the generic path above, where they are optional
                    if (!model.pre_ln_w || !model.post_ln_w) {
                        throw std::runtime_error(string_format("%s: missing pre_ln or post_ln weight\n", __func__));
                    }
                    model.mm_fc_w   = get_tensor(string_format(TN_MM_AUDIO_FC, "weight"));
                    model.mm_fc_b   = get_tensor(string_format(TN_MM_AUDIO_FC, "bias"));
                } break;
            case PROJECTOR_TYPE_VIBEVOICE_ASR:
                {
                    const int n_stage = (int) hparams.audio_patch_sizes.size();
                    for (int e = 0; e < 2; ++e) {
                        auto & enc = model.cnx_enc[e];
                        enc.conv_w.resize(n_stage + 1);
                        enc.conv_b.resize(n_stage + 1);
                        for (int i = 0; i <= n_stage; ++i) {
                            enc.conv_w[i] = get_tensor(string_format(TN_A_CNX_CONV, e, i, "weight"));
                            enc.conv_b[i] = get_tensor(string_format(TN_A_CNX_CONV, e, i, "bias"));
                            // the receptive field in load_hparams assumes these kernel sizes
                            const int64_t k_expected = (i == 0 || i == n_stage) ? hparams.audio_conv_kernel_size : 2 * hparams.audio_patch_sizes[i];
                            if (enc.conv_w[i]->ne[0] != k_expected) {
                                throw std::runtime_error(string_format("%s: %s has kernel %" PRId64 ", expected %" PRId64 "\n", __func__, ggml_get_name(enc.conv_w[i]), enc.conv_w[i]->ne[0], k_expected));
                            }
                        }
                        enc.blocks.resize(hparams.n_layer);
                        for (int il = 0; il < hparams.n_layer; ++il) {
                            auto & layer = enc.blocks[il];
                            layer.ln_1_w    = get_tensor(string_format(TN_A_CNX_NORM,     e, il, "weight"));
                            layer.conv_w    = get_tensor(string_format(TN_A_CNX_DW,       e, il, "weight"));
                            layer.conv_b    = get_tensor(string_format(TN_A_CNX_DW,       e, il, "bias"));
                            layer.ls_1_w    = get_tensor(string_format(TN_A_CNX_LS1,      e, il, "weight"));
                            layer.ln_2_w    = get_tensor(string_format(TN_A_CNX_FFN_NORM, e, il, "weight"));
                            layer.ff_up_w   = get_tensor(string_format(TN_A_CNX_FFN_UP,   e, il, "weight"));
                            layer.ff_up_b   = get_tensor(string_format(TN_A_CNX_FFN_UP,   e, il, "bias"));
                            layer.ff_down_w = get_tensor(string_format(TN_A_CNX_FFN_DOWN, e, il, "weight"));
                            layer.ff_down_b = get_tensor(string_format(TN_A_CNX_FFN_DOWN, e, il, "bias"));
                            layer.ls_2_w    = get_tensor(string_format(TN_A_CNX_LS2,      e, il, "weight"));
                            if (layer.conv_w->ne[0] != hparams.audio_conv_kernel_size || layer.conv_w->type != GGML_TYPE_F32) {
                                throw std::runtime_error(string_format("%s: %s must be F32 with kernel %d\n", __func__, ggml_get_name(layer.conv_w), hparams.audio_conv_kernel_size));
                            }
                        }
                    }
                    // acoustic connector: mlp 0 -> norm -> mlp 1, semantic connector: mlp 2 -> norm -> mlp 3
                    model.mm_0_w        = get_tensor(string_format(TN_MM_AUDIO_MLP,      0, "weight"));
                    model.mm_0_b        = get_tensor(string_format(TN_MM_AUDIO_MLP,      0, "bias"));
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_AUDIO_MLP_NORM, 0, "weight"));
                    model.mm_1_w        = get_tensor(string_format(TN_MM_AUDIO_MLP,      1, "weight"));
                    model.mm_1_b        = get_tensor(string_format(TN_MM_AUDIO_MLP,      1, "bias"));
                    model.mm_2_w        = get_tensor(string_format(TN_MM_AUDIO_MLP,      2, "weight"));
                    model.mm_2_b        = get_tensor(string_format(TN_MM_AUDIO_MLP,      2, "bias"));
                    model.mm_norm_mid_w = get_tensor(string_format(TN_MM_AUDIO_MLP_NORM, 2, "weight"));
                    model.mm_3_w        = get_tensor(string_format(TN_MM_AUDIO_MLP,      3, "weight"));
                    model.mm_3_b        = get_tensor(string_format(TN_MM_AUDIO_MLP,      3, "bias"));
                } break;
            case PROJECTOR_TYPE_GRANITE_SPEECH:
                {
                    model.inp_proj_w     = get_tensor(string_format(TN_INP_PROJ,    "weight"));
                    model.inp_proj_b     = get_tensor(string_format(TN_INP_PROJ,    "bias"));
                    model.ctc_out_w      = get_tensor(string_format(TN_CTC_OUT,     "weight"));
                    model.ctc_out_b      = get_tensor(string_format(TN_CTC_OUT,     "bias"));
                    model.ctc_out_mid_w  = get_tensor(string_format(TN_CTC_OUT_MID, "weight"));
                    model.ctc_out_mid_b  = get_tensor(string_format(TN_CTC_OUT_MID, "bias"));

                    // per-layer tensors not loaded by the generic loop above
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];

                        layer.attn_rel_pos_emb = get_tensor(string_format(TN_ATTN_REL_POS_EMB, prefix, il));

                        layer.ff_norm_w   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "weight"));
                        layer.ff_norm_b   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "bias"));

                        layer.ff_norm_1_w = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "weight"));
                        layer.ff_norm_1_b = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "bias"));
                        layer.ff_up_1_w   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "weight"));
                        layer.ff_up_1_b   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "bias"));
                        layer.ff_down_1_w = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "weight"));
                        layer.ff_down_1_b = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "bias"));

                        layer.norm_conv_w = get_tensor(string_format(TN_NORM_CONV, prefix, il, "weight"));
                        layer.norm_conv_b = get_tensor(string_format(TN_NORM_CONV, prefix, il, "bias"));
                        layer.conv_norm_w = get_tensor(string_format(TN_CONV_NORM, prefix, il, "weight"));
                        layer.conv_norm_b = get_tensor(string_format(TN_CONV_NORM, prefix, il, "bias"));
                        layer.conv_dw_w   = get_tensor(string_format(TN_CONV_DW,   prefix, il, "weight"));
                        layer.conv_pw1_w  = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "weight"));
                        layer.conv_pw1_b  = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "bias"));
                        layer.conv_pw2_w  = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "weight"));
                        layer.conv_pw2_b  = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "bias"));
                    }

                    model.qf_proj_blocks.resize(1);
                    auto & qf = model.qf_proj_blocks[0];
                    qf.qf_proj_query    = get_tensor(string_format(TN_QF_PROJ_QUERY, prefix));
                    qf.qf_proj_norm_w   = get_tensor(string_format(TN_QF_PROJ_NORM, prefix, "weight"));
                    qf.qf_proj_norm_b   = get_tensor(string_format(TN_QF_PROJ_NORM, prefix, "bias"));
                    qf.qf_proj_linear_w = get_tensor(string_format(TN_QF_PROJ_LINEAR, prefix, "weight"));
                    qf.qf_proj_linear_b = get_tensor(string_format(TN_QF_PROJ_LINEAR, prefix, "bias"));

                    const int n_proj_layers = model.granite_speech_qformer.size();
                    for (int il = 0; il < n_proj_layers; ++il) {
                        auto & pl = model.granite_speech_qformer[il];

                        pl.q_w    = get_tensor(string_format(TN_QF_SELF_ATTN_Q, prefix, il, "weight"));
                        pl.q_b    = get_tensor(string_format(TN_QF_SELF_ATTN_Q, prefix, il, "bias"));
                        pl.k_w    = get_tensor(string_format(TN_QF_SELF_ATTN_K, prefix, il, "weight"));
                        pl.k_b    = get_tensor(string_format(TN_QF_SELF_ATTN_K, prefix, il, "bias"));
                        pl.v_w    = get_tensor(string_format(TN_QF_SELF_ATTN_V, prefix, il, "weight"));
                        pl.v_b    = get_tensor(string_format(TN_QF_SELF_ATTN_V, prefix, il, "bias"));
                        pl.o_w    = get_tensor(string_format(TN_QF_SELF_ATTN_O, prefix, il, "weight"));
                        pl.o_b    = get_tensor(string_format(TN_QF_SELF_ATTN_O, prefix, il, "bias"));
                        pl.ln_1_w = get_tensor(string_format(TN_QF_SELF_ATTN_N, prefix, il, "weight"));
                        pl.ln_1_b = get_tensor(string_format(TN_QF_SELF_ATTN_N, prefix, il, "bias"));

                        pl.cross_attn_q_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_Q, prefix, il, "weight"));
                        pl.cross_attn_q_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_Q, prefix, il, "bias"));
                        pl.cross_attn_k_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_K, prefix, il, "weight"));
                        pl.cross_attn_k_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_K, prefix, il, "bias"));
                        pl.cross_attn_v_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_V, prefix, il, "weight"));
                        pl.cross_attn_v_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_V, prefix, il, "bias"));
                        pl.cross_attn_o_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_O, prefix, il, "weight"));
                        pl.cross_attn_o_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_O, prefix, il, "bias"));
                        pl.cross_attn_norm_w = get_tensor(string_format(TN_QF_CROSS_ATTN_N, prefix, il, "weight"));
                        pl.cross_attn_norm_b = get_tensor(string_format(TN_QF_CROSS_ATTN_N, prefix, il, "bias"));

                        pl.ff_up_w   = get_tensor(string_format(TN_QF_FFN_UP,   prefix, il, "weight"));
                        pl.ff_up_b   = get_tensor(string_format(TN_QF_FFN_UP,   prefix, il, "bias"));
                        pl.ff_down_w = get_tensor(string_format(TN_QF_FFN_DOWN, prefix, il, "weight"));
                        pl.ff_down_b = get_tensor(string_format(TN_QF_FFN_DOWN, prefix, il, "bias"));
                        pl.ln_2_w    = get_tensor(string_format(TN_QF_FFN_NORM, prefix, il, "weight"));
                        pl.ln_2_b    = get_tensor(string_format(TN_QF_FFN_NORM, prefix, il, "bias"));
                    }
                } break;
            case PROJECTOR_TYPE_GRANITE4_VISION:
                {
                    // image_newline lives at the top-level.
                    model.image_newline = get_tensor("v.image_newline");

                    // Load separate layerwise and spatial projector tensors
                    const int projector_count = hparams.granite4_vision_layers.size();
                    model.qf_proj_blocks.resize(projector_count);
                    for (int bid = 0; bid < projector_count; ++bid) {
                        auto & b = model.qf_proj_blocks[bid];

                        // non-layerwise tensors
                        b.qf_proj_img_pos     = get_tensor(string_format(TN_MULTI_PROJ_IMG_POS,           bid));
                        b.qf_proj_query       = get_tensor(string_format(TN_MULTI_PROJ_QUERY,     prefix, bid));
                        b.qf_proj_linear_w    = get_tensor(string_format(TN_MULTI_PROJ_LINEAR,    prefix, bid, "weight"));
                        b.qf_proj_linear_b    = get_tensor(string_format(TN_MULTI_PROJ_LINEAR,    prefix, bid, "bias"));
                        b.qf_proj_norm_w      = get_tensor(string_format(TN_MULTI_PROJ_NORM,      prefix, bid, "weight"));
                        b.qf_proj_norm_b      = get_tensor(string_format(TN_MULTI_PROJ_NORM,      prefix, bid, "bias"));
                        b.qf_proj_post_norm_w = get_tensor(string_format(TN_MULTI_PROJ_POST_NORM, prefix, bid, "weight"));
                        b.qf_proj_post_norm_b = get_tensor(string_format(TN_MULTI_PROJ_POST_NORM, prefix, bid, "bias"));

                        auto & pl = b.qformer;

                        pl.q_w    = get_tensor(string_format(TN_QF_SELF_ATTN_Q, prefix, bid, "weight"));
                        pl.q_b    = get_tensor(string_format(TN_QF_SELF_ATTN_Q, prefix, bid, "bias"));
                        pl.k_w    = get_tensor(string_format(TN_QF_SELF_ATTN_K, prefix, bid, "weight"));
                        pl.k_b    = get_tensor(string_format(TN_QF_SELF_ATTN_K, prefix, bid, "bias"));
                        pl.v_w    = get_tensor(string_format(TN_QF_SELF_ATTN_V, prefix, bid, "weight"));
                        pl.v_b    = get_tensor(string_format(TN_QF_SELF_ATTN_V, prefix, bid, "bias"));
                        pl.o_w    = get_tensor(string_format(TN_QF_SELF_ATTN_O, prefix, bid, "weight"));
                        pl.o_b    = get_tensor(string_format(TN_QF_SELF_ATTN_O, prefix, bid, "bias"));
                        pl.ln_1_w = get_tensor(string_format(TN_QF_SELF_ATTN_N, prefix, bid, "weight"));
                        pl.ln_1_b = get_tensor(string_format(TN_QF_SELF_ATTN_N, prefix, bid, "bias"));

                        pl.cross_attn_q_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_Q, prefix, bid, "weight"));
                        pl.cross_attn_q_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_Q, prefix, bid, "bias"));
                        pl.cross_attn_k_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_K, prefix, bid, "weight"));
                        pl.cross_attn_k_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_K, prefix, bid, "bias"));
                        pl.cross_attn_v_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_V, prefix, bid, "weight"));
                        pl.cross_attn_v_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_V, prefix, bid, "bias"));
                        pl.cross_attn_o_w    = get_tensor(string_format(TN_QF_CROSS_ATTN_O, prefix, bid, "weight"));
                        pl.cross_attn_o_b    = get_tensor(string_format(TN_QF_CROSS_ATTN_O, prefix, bid, "bias"));
                        pl.cross_attn_norm_w = get_tensor(string_format(TN_QF_CROSS_ATTN_N, prefix, bid, "weight"));
                        pl.cross_attn_norm_b = get_tensor(string_format(TN_QF_CROSS_ATTN_N, prefix, bid, "bias"));

                        pl.ff_up_w   = get_tensor(string_format(TN_QF_FFN_UP,   prefix, bid, "weight"));
                        pl.ff_up_b   = get_tensor(string_format(TN_QF_FFN_UP,   prefix, bid, "bias"));
                        pl.ff_down_w = get_tensor(string_format(TN_QF_FFN_DOWN, prefix, bid, "weight"));
                        pl.ff_down_b = get_tensor(string_format(TN_QF_FFN_DOWN, prefix, bid, "bias"));
                        pl.ln_2_w    = get_tensor(string_format(TN_QF_FFN_NORM, prefix, bid, "weight"));
                        pl.ln_2_b    = get_tensor(string_format(TN_QF_FFN_NORM, prefix, bid, "bias"));
                    }

                } break;
            case PROJECTOR_TYPE_DEEPSEEK4V:
            case PROJECTOR_TYPE_DEEPSEEK41V:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                    model.image_newline = get_tensor(TN_IMAGE_NEWLINE);
                    model.token_embd_img_start = get_tensor(TN_DSV_IMG_START);
                    model.token_embd_img_end = get_tensor(TN_DSV_IMG_END);
                    if (model.proj_type == PROJECTOR_TYPE_DEEPSEEK4V) {
                        model.token_embd_img_pad = get_tensor(TN_DSV_IMG_PAD);
                    }
                } break;
            case PROJECTOR_TYPE_DEEPSEEKOCR:
            case PROJECTOR_TYPE_DEEPSEEKOCR2:
                {
                    model.pos_embed          = get_tensor(string_format(TN_SAM_POS_EMBD,   "weight"));
                    model.patch_embed_proj_w = get_tensor(string_format(TN_SAM_PATCH_EMBD, "weight"));
                    model.patch_embed_proj_b = get_tensor(string_format(TN_SAM_PATCH_EMBD, "bias"));
                    model.sam_layers.resize(model.n_sam_layers);
                    for (int il = 0; il < model.n_sam_layers; ++il) {
                        auto & layer    = model.sam_layers[il];
                        layer.qkv_w     = get_tensor(string_format(TN_SAM_ATTN_QKV, il, "weight"));
                        layer.qkv_b     = get_tensor(string_format(TN_SAM_ATTN_QKV, il, "bias"));
                        layer.o_w       = get_tensor(string_format(TN_SAM_ATTN_OUT, il, "weight"));
                        layer.o_b       = get_tensor(string_format(TN_SAM_ATTN_OUT, il, "bias"));
                        layer.ln_1_w    = get_tensor(string_format(TN_SAM_PRE_NORM, il, "weight"));
                        layer.ln_1_b    = get_tensor(string_format(TN_SAM_PRE_NORM, il, "bias"));
                        layer.ln_2_w    = get_tensor(string_format(TN_SAM_POST_NORM, il, "weight"));
                        layer.ln_2_b    = get_tensor(string_format(TN_SAM_POST_NORM, il, "bias"));
                        layer.rel_pos_h = get_tensor(string_format(TN_SAM_ATTN_POS_H, il, "weight"));
                        layer.rel_pos_w = get_tensor(string_format(TN_SAM_ATTN_POS_W, il, "weight"));
                        layer.ff_up_w   = get_tensor(string_format(TN_SAM_FFN_UP, il, "weight"));
                        layer.ff_up_b   = get_tensor(string_format(TN_SAM_FFN_UP, il, "bias"));
                        layer.ff_down_w = get_tensor(string_format(TN_SAM_FFN_DOWN, il, "weight"));
                        layer.ff_down_b = get_tensor(string_format(TN_SAM_FFN_DOWN, il, "bias"));
                    }
                    model.neck_0_w       = get_tensor(string_format(TN_SAM_NECK, 0, "weight"));
                    model.neck_1_b       = get_tensor(string_format(TN_SAM_NECK, 1, "bias"));
                    model.neck_1_w       = get_tensor(string_format(TN_SAM_NECK, 1, "weight"));
                    model.neck_2_w       = get_tensor(string_format(TN_SAM_NECK, 2, "weight"));
                    model.neck_3_b       = get_tensor(string_format(TN_SAM_NECK, 3, "bias"));
                    model.neck_3_w       = get_tensor(string_format(TN_SAM_NECK, 3, "weight"));
                    model.net_2          = get_tensor(string_format(TN_SAM_NET, 2, "weight"));
                    model.net_3          = get_tensor(string_format(TN_SAM_NET, 3, "weight"));
                    model.image_newline  = get_tensor(TN_IMAGE_NEWLINE, model.proj_type == PROJECTOR_TYPE_DEEPSEEKOCR);
                    model.view_seperator = get_tensor(TN_IMAGE_SEPERATOR);
                    model.mm_fc_w        = get_tensor(string_format(TN_MM_PROJECTOR, "weight"));
                    model.mm_fc_b        = get_tensor(string_format(TN_MM_PROJECTOR, "bias"));
                    if (model.proj_type == PROJECTOR_TYPE_DEEPSEEKOCR2) {
                        model.resample_query_768  = get_tensor(string_format(TN_DEEPSEEK_RESAMPLE_QUERY, 768));
                        model.resample_query_1024 = get_tensor(string_format(TN_DEEPSEEK_RESAMPLE_QUERY, 1024));
                        const auto valid_queries = [&](const ggml_tensor * tensor, int rows) {
                            return tensor->ne[0] == hparams.n_embd && tensor->ne[1] == rows &&
                                tensor->ne[2] == 1 && tensor->ne[3] == 1;
                        };
                        if (!valid_queries(model.resample_query_768, 144) ||
                                !valid_queries(model.resample_query_1024, 256) ||
                                model.mm_fc_w->ne[0] != hparams.n_embd ||
                                ggml_nelements(model.mm_fc_b) != model.mm_fc_w->ne[1] ||
                                ggml_nelements(model.view_seperator) != model.mm_fc_w->ne[1]) {
                            throw std::runtime_error("invalid DeepSeek-OCR-2 query or projection tensor shape");
                        }
                    }
                 } break;
            case PROJECTOR_TYPE_GEMMA4UA:
                {
                    model.mm_input_proj_w = get_tensor(string_format(TN_A_MM_INP_PROJ, "weight"));
                    if (model.mm_input_proj_w->ne[0] != hparams.n_mel_bins) {
                        throw std::runtime_error("invalid Gemma 4 Unified audio input projection shape");
                    }
                } break;
            case PROJECTOR_TYPE_GEMMA4A:
                {
                    for (int i = 0; i < 2; i++) {
                        model.sscp_conv_w[i] = get_tensor(string_format(TN_A_CONV1D, i, "weight"));
                        model.sscp_conv_b[i] = get_tensor(string_format(TN_A_CONV1D, i, "bias"), false);
                        model.sscp_norm_w[i] = get_tensor(string_format(TN_A_CONV1D_NORM, i, "weight"), false);
                    }
                    model.sscp_inp_proj_w = get_tensor(string_format(TN_A_INP_PROJ, "weight"));
                    model.sscp_inp_proj_b = get_tensor(string_format(TN_A_INP_PROJ, "bias"), false);
                    model.audio_out_proj_w = get_tensor(string_format(TN_A_OUT_PROJ, "weight"), false);
                    model.audio_out_proj_b = get_tensor(string_format(TN_A_OUT_PROJ, "bias"), false);
                    // audio multimodal embedder (mm.a.* namespace, not mm.*)
                    model.mm_soft_emb_norm_w = get_tensor(string_format(TN_A_MM_SOFT_EMB_N, "weight"), false);
                    model.mm_input_proj_w    = get_tensor(string_format(TN_A_MM_INP_PROJ, "weight"), false);

                    // Per-layer tensors NOT loaded by the generic loop above
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];

                        // Gemma4 audio conformer-specific tensors
                        layer.ff_norm_w        = get_tensor(string_format(TN_FFN_NORM, prefix, il, "weight"));
                        layer.attn_pre_norm_w  = get_tensor(string_format(TN_A_ATTN_PRE_NORM, prefix, il, "weight"), false);
                        layer.per_dim_scale_w  = get_tensor(string_format(TN_A_PER_DIM_SCALE, prefix, il, "weight"), false);
                        layer.per_dim_k_scale_w = get_tensor(string_format(TN_A_PER_DIM_K_SCALE, prefix, il, "weight"), false);
                        layer.attn_k_rel_w     = get_tensor(string_format(TN_A_ATTN_K_REL, prefix, il, "weight"), false);

                        // Convolution module
                        // Note: conv_norm / norm_conv are swapped in GGUF due to
                        // upstream tensor_mapping.py, so we load them in reverse order
                        layer.norm_conv_w  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "weight"), false);
                        layer.norm_conv_b  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "bias"), false);
                        layer.conv_pw1_w   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "weight"));
                        layer.conv_pw1_b   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "bias"), false);
                        layer.conv_dw_w    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "weight"));
                        layer.conv_dw_b    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "bias"), false);
                        layer.conv_norm_w  = get_tensor(string_format(TN_NORM_CONV, prefix, il, "weight"), false);
                        layer.conv_norm_b  = get_tensor(string_format(TN_NORM_CONV, prefix, il, "bias"), false);
                        layer.conv_pw2_w   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "weight"));
                        layer.conv_pw2_b   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "bias"), false);

                        // FFN2 (second half-step)
                        layer.ff_norm_1_w      = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "weight"));
                        layer.ff_up_1_w        = get_tensor(string_format(TN_FFN_UP_1, prefix, il, "weight"));
                        layer.ff_up_1_b        = get_tensor(string_format(TN_FFN_UP_1, prefix, il, "bias"), false);
                        layer.ff_down_1_w      = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "weight"));
                        layer.ff_down_1_b      = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "bias"), false);
                        layer.ff_post_norm_1_w = get_tensor(string_format(TN_A_FFN_POST_NORM_1, prefix, il, "weight"), false);
                    }

                    // Load clamp info for ClippableLinear AFTER all tensors are loaded
                    for (auto * tensor : tensors_to_load) {
                        std::string name = tensor->meta->name;
                        if (string_ends_with(name, ".weight")) {
                            std::string name_inp_max = name;
                            std::string name_inp_min = name;
                            std::string name_out_max = name;
                            std::string name_out_min = name;
                            string_replace_all(name_inp_max, ".weight", ".input_max");
                            string_replace_all(name_inp_min, ".weight", ".input_min");
                            string_replace_all(name_out_max, ".weight", ".output_max");
                            string_replace_all(name_out_min, ".weight", ".output_min");
                            model.clamp_info_map[name] = {
                                get_scalar(name_inp_max, FLT_MAX),
                                get_scalar(name_inp_min, -FLT_MAX),
                                get_scalar(name_out_max, FLT_MAX),
                                get_scalar(name_out_min, -FLT_MAX)
                            };
                        }
                    }
                } break;
            case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
                {
                    hparams.audio_mel_filters = load_frontend_vector(TN_PARAKEET_MEL_FILTERS,
                        size_t(hparams.n_mel_bins) * (hparams.audio_n_fft / 2 + 1));
                    hparams.audio_window = load_frontend_vector(TN_PARAKEET_WINDOW, hparams.audio_window_len);

                    // ASR expert: blocks, pre_ln and post_ln come from the generic loader
                    model.inp_proj_w = get_tensor(string_format(TN_INP_PROJ, "weight"));
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];
                        layer.q_norm_b = get_tensor(string_format(TN_ATTN_Q_NORM, prefix, il, "bias"));
                        layer.k_norm_b = get_tensor(string_format(TN_ATTN_K_NORM, prefix, il, "bias"));
                    }

                    // speaker expert
                    const char * sp = "a.spk";
                    model.spk_inp_proj_w   = get_tensor(string_format(TN_A_SPK_INP_PROJ, "weight"));
                    model.spk_pre_ln_w     = get_tensor(string_format(TN_LN_PRE,  sp, "weight"));
                    model.spk_pre_ln_b     = get_tensor(string_format(TN_LN_PRE,  sp, "bias"));
                    model.spk_post_ln_w    = get_tensor(string_format(TN_LN_POST, sp, "weight"));
                    model.spk_post_ln_b    = get_tensor(string_format(TN_LN_POST, sp, "bias"));
                    model.spk_layers.resize(hparams.spk_n_layer);
                    for (int il = 0; il < hparams.spk_n_layer; ++il) {
                        auto & layer = model.spk_layers[il];
                        layer.ln_1_w    = get_tensor(string_format(TN_LN_1,        sp, il, "weight"));
                        layer.ln_1_b    = get_tensor(string_format(TN_LN_1,        sp, il, "bias"));
                        layer.qkv_w     = get_tensor(string_format(TN_ATTN_QKV,    sp, il, "weight"));
                        layer.o_w       = get_tensor(string_format(TN_ATTN_OUTPUT, sp, il, "weight"));
                        layer.o_b       = get_tensor(string_format(TN_ATTN_OUTPUT, sp, il, "bias"));
                        layer.ln_2_w    = get_tensor(string_format(TN_LN_2,        sp, il, "weight"));
                        layer.ln_2_b    = get_tensor(string_format(TN_LN_2,        sp, il, "bias"));
                        layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,      sp, il, "weight"));
                        layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,      sp, il, "bias"));
                        layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN,    sp, il, "weight"));
                        layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN,    sp, il, "bias"));
                    }

                    // Sortformer head, fusion
                    model.spk_head_proj_w   = get_tensor(string_format(TN_A_SPK_HEAD, "proj",     "weight"));
                    model.spk_head_proj_b   = get_tensor(string_format(TN_A_SPK_HEAD, "proj",     "bias"));
                    model.spk_head_up_w     = get_tensor(string_format(TN_A_SPK_HEAD, "upsample", "weight"));
                    model.spk_head_up_b     = get_tensor(string_format(TN_A_SPK_HEAD, "upsample", "bias"));
                    model.spk_head_fc1_w    = get_tensor(string_format(TN_A_SPK_HEAD, "fc1",      "weight"));
                    model.spk_head_fc1_b    = get_tensor(string_format(TN_A_SPK_HEAD, "fc1",      "bias"));
                    model.spk_head_fc2_w    = get_tensor(string_format(TN_A_SPK_HEAD, "fc2",      "weight"));
                    model.spk_head_fc2_b    = get_tensor(string_format(TN_A_SPK_HEAD, "fc2",      "bias"));
                    model.fusion_asr_norm_w = get_tensor(string_format(TN_A_FUSION_NORM, "asr_norm", "weight"));
                    model.fusion_asr_norm_b = get_tensor(string_format(TN_A_FUSION_NORM, "asr_norm", "bias"));
                    model.fusion_spk_norm_w = get_tensor(string_format(TN_A_FUSION_NORM, "spk_norm", "weight"));
                    model.fusion_spk_norm_b = get_tensor(string_format(TN_A_FUSION_NORM, "spk_norm", "bias"));
                    model.fusion_spk_kernel = get_tensor(TN_A_FUSION_KERNEL);

                    // the head layouts and the widths the graph and the speaker state use must match the tensors
                    if (model.spk_inp_proj_w->ne[1] <= 0 || model.spk_inp_proj_w->ne[1] > INT32_MAX ||
                            model.spk_inp_proj_w->ne[0] != hparams.n_mel_bins * hparams.audio_subsampling_factor ||
                            model.inp_proj_w->ne[0] != hparams.n_mel_bins * hparams.audio_subsampling_factor) {
                        throw std::runtime_error("invalid Nemotron Transcribe input projection shapes");
                    }
                    hparams.spk_n_embd = model.spk_inp_proj_w->ne[1];
                    model.spk_sil_emb = load_frontend_vector(TN_A_SPK_SIL_EMB, hparams.spk_n_embd);
                    const int64_t d_head     = hparams.n_head     > 0 ? hparams.n_embd     / hparams.n_head     : 0;
                    const int64_t d_head_spk = hparams.spk_n_head > 0 ? hparams.spk_n_embd / hparams.spk_n_head : 0;
                    const int64_t n_spk      = model.spk_head_fc2_w->ne[1];
                    // the graph splits each fused QKV into three views of the layer width
                    bool qkv_ok = true;
                    for (const auto & layer : model.layers) {
                        qkv_ok = qkv_ok && layer.qkv_w && layer.qkv_w->ne[0] == hparams.n_embd && layer.qkv_w->ne[1] == 3 * hparams.n_embd;
                    }
                    for (const auto & layer : model.spk_layers) {
                        qkv_ok = qkv_ok && layer.qkv_w->ne[0] == hparams.spk_n_embd && layer.qkv_w->ne[1] == 3 * hparams.spk_n_embd;
                    }
                    if (!qkv_ok || model.inp_proj_w->ne[1] != hparams.n_embd || d_head <= 0 || d_head * hparams.n_head != hparams.n_embd ||
                            (hparams.n_embd_head > 0 && hparams.n_embd_head != d_head) ||
                            hparams.audio_rope_dims <= 0 || hparams.audio_rope_dims % 2 != 0 || hparams.audio_rope_dims > d_head ||
                            d_head_spk <= 0 || d_head_spk % 2 != 0 || d_head_spk * hparams.spk_n_head != hparams.spk_n_embd ||
                            n_spk <= 0 || model.fusion_spk_kernel->ne[0] != n_spk || model.fusion_spk_kernel->ne[1] != hparams.n_embd) {
                        throw std::runtime_error(string_format("%s: hparams do not match the tensor shapes\n", __func__));
                    }

                    // projection to the text model
                    model.mm_fc_w = get_tensor(string_format(TN_MM_AUDIO_FC, "weight"));
                    model.mm_fc_b = get_tensor(string_format(TN_MM_AUDIO_FC, "bias"));
                } break;
            case PROJECTOR_TYPE_MIMO_AUDIO:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.downsample_conv_w = get_tensor(string_format(TN_A_DOWNSAMPLE_CONV, "weight"));
                    model.downsample_norm_w = get_tensor(string_format(TN_A_DOWNSAMPLE_NORM, "weight"));
                    model.downsample_norm_b = get_tensor(string_format(TN_A_DOWNSAMPLE_NORM, "bias"));
                    model.rvq_codebook   = get_tensor(string_format(TN_A_RVQ_CODEBOOK, "weight"), false);
                    model.mm_a_code_embd = get_tensor(string_format(TN_MM_A_CODE_EMBD, "weight"), false);
                    if (!model.rvq_codebook || !model.mm_a_code_embd) {
                        throw std::runtime_error(string_format("%s: mimo_audio: missing %s or %s\n", __func__,
                            TN_A_RVQ_CODEBOOK, TN_MM_A_CODE_EMBD));
                    }
                    // hparams.rvq_codebook_size comes from GGUF metadata and is independent of the
                    // tensors' actual shapes - bound it so codebook/code_embd views built from it
                    // (mimo-audio.cpp) can never read past either tensor's allocated bins/vocab.
                    if (model.rvq_codebook->ne[0] != hparams.n_embd || model.mm_a_code_embd->ne[0] != hparams.n_embd ||
                            model.rvq_codebook->ne[2] != hparams.rvq_num_quantizers || model.mm_a_code_embd->ne[2] != hparams.rvq_num_quantizers) {
                        throw std::runtime_error("invalid MiMo audio codebook shape");
                    }
                    for (int32_t bins : hparams.rvq_codebook_size) {
                        if (bins <= 0 || bins > model.rvq_codebook->ne[1] || bins > model.mm_a_code_embd->ne[1]) {
                            throw std::runtime_error(string_format(
                                "%s: mimo_audio: %s entry (%d) out of range for codebook/code_embd tensors\n",
                                __func__, KEY_A_RVQ_CODEBOOK_SIZE, bins));
                        }
                    }

                    // LLM-side connector: input_local_transformer + projection
                    model.mm_a_local_layers.resize(hparams.audio_local_n_layer);
                    for (int il = 0; il < hparams.audio_local_n_layer; il++) {
                        auto & layer = model.mm_a_local_layers[il];
                        layer.q_w    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_Q,   il, "weight"));
                        layer.q_b    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_Q,   il, "bias"));
                        layer.k_w    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_K,   il, "weight"));
                        layer.k_b    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_K,   il, "bias"));
                        layer.v_w    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_V,   il, "weight"));
                        layer.v_b    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_V,   il, "bias"));
                        layer.o_w    = get_tensor(string_format(TN_MM_A_LOCAL_ATTN_OUT, il, "weight"));
                        layer.ff_gate_w = get_tensor(string_format(TN_MM_A_LOCAL_FFN_GATE, il, "weight"));
                        layer.ff_up_w   = get_tensor(string_format(TN_MM_A_LOCAL_FFN_UP,   il, "weight"));
                        layer.ff_down_w = get_tensor(string_format(TN_MM_A_LOCAL_FFN_DOWN, il, "weight"));
                        layer.ln_1_w = get_tensor(string_format(TN_MM_A_LOCAL_LN1, il, "weight"));
                        layer.ln_2_w = get_tensor(string_format(TN_MM_A_LOCAL_LN2, il, "weight"));
                    }
                    model.mm_a_local_norm_w = get_tensor(string_format(TN_MM_A_LOCAL_NORM, "weight"));

                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                } break;
            case PROJECTOR_TYPE_PARAKEET:
                {

                    hparams.audio_mel_filters = load_frontend_vector(TN_PARAKEET_MEL_FILTERS,
                        size_t(hparams.n_mel_bins) * (hparams.audio_n_fft / 2 + 1));
                    hparams.audio_window = load_frontend_vector(TN_PARAKEET_WINDOW, hparams.audio_window_len);

                    // Subsampling convolutions.
                    for (int i : {0, 2, 3, 5, 6}) {
                        model.pre_encode_conv_X_w[i] = get_tensor(string_format(TN_CONV1D, i, "weight"));
                        model.pre_encode_conv_X_b[i] = get_tensor(string_format(TN_CONV1D, i, "bias"));
                    }
                    model.pre_encode_out_w = get_tensor(string_format(TN_PRE_ENCODE_OUT, "weight"));
                    model.pre_encode_out_b = get_tensor(string_format(TN_PRE_ENCODE_OUT, "bias"));

                    // Projection layers
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_0_w        = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_w        = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));

                    // Encoder layers
                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];

                        if (!layer.q_w || !layer.k_w || !layer.v_w || !layer.o_w || !layer.ln_1_w || !layer.ln_1_b ||
                                !layer.ln_2_w || !layer.ln_2_b || !layer.ff_up_w || !layer.ff_down_w) {
                            throw std::runtime_error("missing Parakeet attention or FFN weights in layer " + std::to_string(il));
                        }

                        // Relative position encoding
                        layer.linear_pos_w = get_tensor(string_format(TN_LINEAR_POS, prefix, il, "weight"));
                        layer.pos_bias_u   = get_tensor(string_format(TN_POS_BIAS_U, prefix, il));
                        layer.pos_bias_v   = get_tensor(string_format(TN_POS_BIAS_V, prefix, il));

                        // Convolution module
                        layer.conv_pw1_w     = get_tensor(string_format(TN_CONV_PW1,       prefix, il, "weight"));
                        layer.conv_pw1_b     = get_tensor(string_format(TN_CONV_PW1,       prefix, il, "bias"), false);
                        layer.conv_dw_w      = get_tensor(string_format(TN_CONV_DW,        prefix, il, "weight"));
                        layer.conv_dw_b      = get_tensor(string_format(TN_CONV_DW,        prefix, il, "bias"), false);
                        layer.conv_norm_w    = get_tensor(string_format(TN_CONV_NORM,      prefix, il, "weight"));
                        layer.conv_norm_b    = get_tensor(string_format(TN_CONV_NORM,      prefix, il, "bias"));
                        layer.conv_norm_mean = get_tensor(string_format(TN_CONV_NORM_MEAN, prefix, il));
                        layer.conv_norm_var  = get_tensor(string_format(TN_CONV_NORM_VAR,  prefix, il));
                        if (layer.conv_dw_w->type != GGML_TYPE_F32 || layer.conv_dw_w->ne[0] != hparams.audio_conv_kernel_size) {
                            throw std::runtime_error("invalid Parakeet depthwise convolution in layer " + std::to_string(il));
                        }
                        layer.conv_pw2_w     = get_tensor(string_format(TN_CONV_PW2,       prefix, il, "weight"));
                        layer.conv_pw2_b     = get_tensor(string_format(TN_CONV_PW2,       prefix, il, "bias"), false);

                        // Feed-forward networks
                        layer.ff_norm_w   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "weight"));
                        layer.ff_norm_b   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "bias"));

                        layer.ff_norm_1_w = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "weight"));
                        layer.ff_norm_1_b = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "bias"));
                        layer.ff_up_1_w   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "weight"));
                        layer.ff_up_1_b   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "bias"), false);
                        layer.ff_down_1_w = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "weight"));
                        layer.ff_down_1_b = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "bias"), false);

                        // Layer norms
                        layer.norm_conv_w = get_tensor(string_format(TN_NORM_CONV, prefix, il, "weight"));
                        layer.norm_conv_b = get_tensor(string_format(TN_NORM_CONV, prefix, il, "bias"));
                    }

                } break;
            case PROJECTOR_TYPE_D1OMNI_A:
            case PROJECTOR_TYPE_LFM2A:
            case PROJECTOR_TYPE_LFM3A:
                {
                    for (int i : {0, 2, 3, 5, 6}) {
                        model.pre_encode_conv_X_w[i] = get_tensor(string_format(TN_CONV1D, i, "weight"));
                        model.pre_encode_conv_X_b[i] = get_tensor(string_format(TN_CONV1D, i, "bias"));
                    }
                    model.pre_encode_out_w    = get_tensor(string_format(TN_PRE_ENCODE_OUT, "weight"));
                    model.pre_encode_out_b    = get_tensor(string_format(TN_PRE_ENCODE_OUT, "bias"));

                    model.mm_0_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_3_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "weight"));
                    model.mm_3_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "bias"));

                    if (model.proj_type == PROJECTOR_TYPE_LFM3A) {
                        if (!model.post_ln_w) {
                            throw std::runtime_error("missing LFM3 audio final RMS normalization");
                        }
                        for (int il = 0; il < hparams.n_layer; ++il) {
                            auto & layer = model.layers[il];
                            layer.conv_pw1_w = get_tensor(string_format(TN_CONV_PW1, prefix, il, "weight"), false);
                            layer.conv_dw_w  = get_tensor(string_format(TN_CONV_DW, prefix, il, "weight"), false);
                            layer.conv_pw2_w = get_tensor(string_format(TN_CONV_PW2, prefix, il, "weight"), false);
                            const bool is_conv = layer.conv_pw1_w && layer.conv_dw_w && layer.conv_pw2_w;
                            const bool is_attn = layer.q_w && layer.k_w && layer.v_w && layer.o_w && layer.q_norm && layer.k_norm;
                            const bool partial_conv = !is_conv && (layer.conv_pw1_w || layer.conv_dw_w || layer.conv_pw2_w);
                            if (partial_conv || is_conv == is_attn || !layer.ln_1_w || !layer.ln_2_w ||
                                    !layer.ff_up_w || !layer.ff_gate_w || !layer.ff_down_w) {
                                throw std::runtime_error("incomplete LFM3 audio weights in layer " + std::to_string(il));
                            }
                        }
                        break;
                    }

                    // residual block after the projector: norm, down, up
                    if (model.proj_type == PROJECTOR_TYPE_D1OMNI_A) {
                        model.mm_4_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 4, "weight"));
                        model.mm_4_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 4, "bias"));
                        model.mm_5_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 5, "weight"));
                        model.mm_5_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 5, "bias"));
                        model.mm_6_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 6, "weight"));
                        model.mm_6_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 6, "bias"));
                    }

                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];

                        layer.ff_norm_w   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "weight"));
                        layer.ff_norm_b   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "bias"));
                        layer.ff_norm_1_w = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "weight"));
                        layer.ff_norm_1_b = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "bias"));
                        layer.ff_up_1_w   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "weight"));
                        layer.ff_up_1_b   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "bias"));
                        layer.ff_down_1_w = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "weight"));
                        layer.ff_down_1_b = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "bias"));

                        layer.pos_bias_u = get_tensor(string_format(TN_POS_BIAS_U, prefix, il));
                        layer.pos_bias_v = get_tensor(string_format(TN_POS_BIAS_V, prefix, il));

                        layer.norm_conv_w = get_tensor(string_format(TN_NORM_CONV, prefix, il, "weight"));
                        layer.norm_conv_b = get_tensor(string_format(TN_NORM_CONV, prefix, il, "bias"));

                        layer.linear_pos_w = get_tensor(string_format(TN_LINEAR_POS, prefix, il, "weight"));

                        layer.conv_norm_w  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "weight"));
                        layer.conv_norm_b  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "bias"));
                        layer.conv_dw_w    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "weight"));
                        layer.conv_dw_b    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "bias"));
                        layer.conv_pw1_w   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "weight"));
                        layer.conv_pw1_b   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "bias"));
                        layer.conv_pw2_w   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "weight"));
                        layer.conv_pw2_b   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "bias"));
                    }
                } break;
            default:
                GGML_ASSERT(false && "unknown projector type");
        }

        if (!metadata_only) {
            load_tensor_data(ctx_clip, tensors_to_load);
        }
    }

    size_t load_audio_generator_tensors(clip_ctx & clip, bool speaker_requested = false, bool metadata_only = false) {
        std::string generator, encoder;
        get_string("clip.gen.audio.projector_type", generator);
        get_string("clip.audio.projector_type", encoder, false);
        bool include_speaker = (speaker_requested && (generator == "fish_s2_gen" || generator == "drama3_gen" || generator == "voxcpm2_gen"))
            || generator == "moshi_gen" || generator == "chatterbox";
        if (generator == "pockettts_gen") { include_speaker = encoder == "pockettts_spkenc"; }
        if (generator == "zonos3_gen") { include_speaker = encoder == "zonos3_spkenc"; }
        if (generator == "qwen3tts_gen") {
            include_speaker = (encoder == "qwen3tts_spkenc" && tensor_meta("a.conv1d.0.weight"))
                || tensor_meta("a.gen.enc.quant.rest.codebook.weight");
        }
        clip.ctx_data.reset(ggml_init({tensors.size() * ggml_tensor_overhead(), nullptr, true}));
        if (!clip.ctx_data) {
            throw std::runtime_error("failed to initialize audio generator tensor metadata");
        }
        std::vector<const tensor_location *> generator_tensors;
        size_t companion_bytes = 0;
        for (const auto & location : tensors) {
            const std::string name = location.meta->name;
            if (generator == "tiny_voca" && (name.rfind("a.gen.prosody.", 0) == 0 || name.rfind("a.gen.acoustic.", 0) == 0)) {
                const auto prefix = name.rfind("a.gen.prosody.", 0) == 0 ? "a.gen.prosody." : "a.gen.acoustic.";
                if (mtmd_llama_weights::is_stack_tensor(name.substr(std::strlen(prefix)))) {
                    companion_bytes += ggml_nbytes(location.meta);
                }
                continue;
            }
            if (generator == "yue2_gen" &&
                    (name.rfind("a.gen.nar.blk.", 0) == 0 || name.rfind("a.gen.nar.output_norm.", 0) == 0)) {
                // The Qwen3 NAR context registers these tensors separately.
                companion_bytes += ggml_nbytes(location.meta);
                continue;
            }
            if (generator == "voxcpm2_gen" && name.rfind("a.gen.res.", 0) == 0) {
                if (mtmd_llama_weights::is_stack_tensor(name.substr(sizeof("a.gen.res.") - 1))) {
                    companion_bytes += ggml_nbytes(location.meta);
                }
                continue;
            }
            const bool moshi_table = generator == "moshi_gen" && name == "mm.a.code_embd.weight";
            if (!moshi_table && name.rfind(include_speaker ? "a." : "a.gen.", 0) != 0 && name.rfind("voice.", 0) != 0 &&
                    !(include_speaker && generator == "qwen3tts_gen" && name.rfind("mm.a.fc.", 0) == 0)) {
                continue;
            }
            auto * tensor = ggml_dup_tensor(clip.ctx_data.get(), location.meta);
            ggml_set_name(tensor, name.c_str());
            generator_tensors.push_back(&location);
        }
        if (!metadata_only) { load_tensor_data(clip, generator_tensors); }
        return companion_bytes;
    }

    void load_moshi(clip_ctx & clip, int expected_width) {
        std::string encoder, generator, variant;
        get_string("clip.audio.projector_type", encoder, true);
        get_string("clip.gen.audio.projector_type", generator, true);
        get_string("clip.gen.audio.model_variant", variant, true);
        if (encoder != "moshi" || generator != "moshi_gen" || variant != "hibiki") {
            throw std::runtime_error("Hibiki requires its matching Mimi encoder and audio generator");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_MOSHI_GEN;
        hp.patch_size = 1;
        hp.rope_theta = 10000.0f;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        int input_width = 0, input_heads = 0, input_layers = 0;
        get_u32("clip.audio.projection_dim", input_width, true);
        get_u32("clip.audio.attention.head_count", input_heads, true);
        get_u32("clip.audio.block_count", input_layers, true);
        if (hp.projection_dim != expected_width || input_width != expected_width || hp.n_head <= 0 ||
                hp.n_embd <= 0 || hp.n_embd % hp.n_head != 0 || hp.n_layer <= 0 || hp.n_layer > 128 ||
                !(hp.eps > 0) || input_heads != 8 || input_layers != 8) {
            throw std::runtime_error("incompatible Hibiki projector geometry");
        }
        load_audio_generator_tensors(clip);
    }

    void load_code_predictor_geometry(clip_ctx & clip, int expected_width) {
        auto & hp = clip.model.hparams;
        hp.patch_size = 1;
        hp.rope_theta = 1000000.0f;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.attention.head_count_kv", hp.n_head_kv, true);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        if (hp.projection_dim != expected_width || hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 ||
                hp.n_head % hp.n_head_kv != 0 || hp.n_embd % hp.n_head != 0 || hp.n_layer <= 0 || hp.n_layer > 64 ||
                !std::isfinite(hp.eps) || hp.eps <= 0.0f) {
            throw std::runtime_error("invalid audio code predictor geometry");
        }
    }

    void load_qwen3tts(clip_ctx & clip, int expected_width, bool & has_speaker) {
        std::string proj;
        get_string("clip.gen.audio.projector_type", proj);
        if (proj != "qwen3tts_gen") {
            throw std::runtime_error("Qwen3-TTS requires the matching audio generator GGUF");
        }
        clip.model.proj_type = PROJECTOR_TYPE_QWEN3TTS_GEN;
        load_code_predictor_geometry(clip, expected_width);
        proj.clear();
        get_string("clip.audio.projector_type", proj, false);
        has_speaker = proj == "qwen3tts_spkenc" && tensor_meta("a.conv1d.0.weight");
        load_audio_generator_tensors(clip);
    }

    void load_fish_tts(clip_ctx & clip, int expected_width, bool drama, bool speaker) {
        std::string projector;
        get_string("clip.gen.audio.projector_type", projector);
        if (projector != (drama ? "drama3_gen" : "fish_s2_gen")) {
            throw std::runtime_error("Fish Audio speech requires the matching GGUF sidecar");
        }
        clip.model.proj_type = drama ? PROJECTOR_TYPE_DRAMA3_GEN : PROJECTOR_TYPE_FISH_S2_GEN;
        load_code_predictor_geometry(clip, expected_width);
        auto & hp = clip.model.hparams;
        hp.audio_sample_rate = 44100;
        if (hp.n_embd != expected_width) {
            throw std::runtime_error("Fish Audio sidecar and backbone have different embedding widths");
        }
        if (speaker) {
            std::string encoder;
            get_string("clip.audio.projector_type", encoder, true);
            if (drama || encoder != "fish_s2_spkenc") {
                throw std::runtime_error("the Fish Audio sidecar has no matching reference speaker encoder");
            }
        }
        load_audio_generator_tensors(clip, speaker);
    }

    void load_voxcpm2(clip_ctx & clip, int expected_width, bool speaker) {
        std::string projector;
        get_string("clip.gen.audio.projector_type", projector, true);
        if (projector != "voxcpm2_gen") {
            throw std::runtime_error("VoxCPM2 speech requires its matching audio generator GGUF");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_VOXCPM2_GEN;
        hp.patch_size = 1;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.attention.head_count_kv", hp.n_head_kv, true);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        if (hp.projection_dim != expected_width || hp.n_embd < 4 || hp.n_embd % 2 ||
                hp.n_head <= 0 || hp.n_head_kv <= 0 || hp.n_head % hp.n_head_kv ||
                hp.n_layer <= 0 || hp.n_layer > 64 || !std::isfinite(hp.eps) || hp.eps <= 0.0f) {
            throw std::runtime_error("invalid VoxCPM2 generator geometry");
        }
        if (speaker) {
            get_string("clip.audio.projector_type", projector, true);
            if (projector != "voxcpm2_spkenc") {
                throw std::runtime_error("VoxCPM2 voice cloning requires the AudioVAE encoder");
            }
        }
        load_audio_generator_tensors(clip, speaker);
    }

    void load_zonos3(clip_ctx & clip, int expected_width, std::vector<std::string> & voices) {
        std::string projector;
        get_string("clip.gen.audio.projector_type", projector);
        if (projector != "zonos3_gen") {
            throw std::runtime_error("Zonos3 requires the matching audio generator GGUF");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_ZONOS3_GEN;
        hp.patch_size = 1;
        hp.n_head = 1;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd);
        if (expected_width <= 0 || hp.projection_dim != expected_width || hp.n_embd != expected_width) {
            throw std::runtime_error("Zonos3 projector and talker have different embedding widths");
        }

        for (const auto & location : tensors) {
            const auto * voice = location.meta;
            const std::string name = voice->name;
            if (name.rfind("voice.", 0) != 0) {
                continue;
            }
            if (name.size() == 6 || voice->type != GGML_TYPE_F32 ||
                    !ggml_is_matrix(voice) || voice->ne[0] != expected_width) {
                throw std::runtime_error("invalid Zonos3 voice tensor " + name);
            }
            voices.push_back(name.substr(6));
        }
        std::sort(voices.begin(), voices.end());
        std::string preferred;
        get_string("clip.gen.audio.default_voice", preferred, false);
        const auto it = std::find(voices.begin(), voices.end(), preferred);
        if (it != voices.end()) {
            std::rotate(voices.begin(), it, it + 1);
        }
        std::string speaker_projector;
        get_string("clip.audio.projector_type", speaker_projector, false);
        const bool has_speaker = speaker_projector == "zonos3_spkenc";
        if (has_speaker) {
            const auto * projection = tensor_meta("a.spk.proj.weight");
            const auto * embedding = tensor_meta("a.spk.linear.weight");
            if (!projection || !embedding || projection->ne[1] != expected_width ||
                    projection->ne[0] != embedding->ne[1]) {
                throw std::runtime_error("invalid Zonos3 speaker projection geometry");
            }
        }
        load_audio_generator_tensors(clip);
    }

    void load_lfm3a_generator(clip_ctx & clip, int expected_width, clip_lfm3a_generation & sampling) {
        std::string projector;
        get_string("clip.gen.audio.projector_type", projector);
        if (projector != "lfm3a_gen") {
            throw std::runtime_error("LFM3 Audio speech requires its matching audio generator GGUF");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_LFM3A_GEN;
        hp.patch_size = 1;
        hp.rope_theta = 1000000.0f;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head);
        get_u32("clip.gen.audio.attention.head_count_kv", hp.n_head_kv);
        get_u32("clip.gen.audio.block_count", hp.n_layer);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps);
        get_f32("clip.gen.audio.sampling.temp", sampling.temperature, false);
        get_i32("clip.gen.audio.sampling.top_k", sampling.top_k, false);
        get_f32("clip.gen.audio.sampling.penalty_repeat", sampling.penalty_repeat, false);
        get_i32("clip.gen.audio.sampling.penalty_last_n", sampling.penalty_last_n, false);
        if (hp.projection_dim != expected_width || hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 ||
                hp.n_embd % hp.n_head || hp.n_head % hp.n_head_kv || hp.n_layer <= 0 ||
                size_t(hp.n_layer) > tensors.size() || !std::isfinite(hp.eps) || hp.eps <= 0.0f ||
                !std::isfinite(sampling.temperature) || sampling.temperature < 0.0f ||
                !std::isfinite(sampling.penalty_repeat) || sampling.penalty_repeat <= 0.0f ||
                sampling.top_k < 0 || sampling.penalty_last_n < 0) {
            throw std::runtime_error("invalid LFM3 Audio generator geometry or sampling parameters");
        }
        load_audio_generator_tensors(clip);
    }

    void load_pockettts(clip_ctx & clip, int expected_width, clip_pockettts_info & info) {
        std::string proj;
        get_string("clip.gen.audio.projector_type", proj, true);
        if (proj != "pockettts_gen") {
            throw std::runtime_error("Pocket TTS requires the matching audio generator GGUF");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_POCKETTTS_GEN;
        hp.patch_size = 1;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        if (hp.projection_dim != expected_width || hp.n_embd <= 0 || hp.n_head <= 0 ||
                hp.n_embd % hp.n_head != 0 || hp.n_layer <= 0 || !(hp.eps > 0.0f)) {
            throw std::runtime_error("invalid Pocket TTS projector geometry");
        }
        get_string("clip.gen.audio.model_variant", info.variant, false);
        get_string("clip.gen.audio.default_voice", info.default_voice, false);
        get_string("clip.audio.projector_type", proj, false);
        info.has_speaker_encoder = proj == "pockettts_spkenc";
        if (info.has_speaker_encoder) {
            get_u32("clip.audio.attention.head_count", info.speaker_heads, true);
            get_u32("clip.audio.block_count", info.speaker_layers, true);
            get_f32("clip.audio.attention.layer_norm_epsilon", info.speaker_eps, true);
            if (info.speaker_heads <= 0 || info.speaker_layers <= 0 || !(info.speaker_eps > 0.0f)) {
                throw std::runtime_error("invalid Pocket TTS speaker encoder geometry");
            }
        }
        load_audio_generator_tensors(clip);
        if (info.default_voice.empty()) {
            for (auto * tensor = ggml_get_first_tensor(clip.ctx_data.get()); tensor;
                    tensor = ggml_get_next_tensor(clip.ctx_data.get(), tensor)) {
                const std::string name(tensor->name);
                if (name.rfind("voice.", 0) == 0) {
                    info.default_voice = name.substr(6);
                    break;
                }
            }
        }
    }

    void load_chatterbox(clip_ctx & clip, int expected_width) {
        std::string encoder, generator;
        get_string("clip.audio.projector_type", encoder, true);
        get_string("clip.gen.audio.projector_type", generator, true);
        if (encoder != "chatterbox_spkenc" || generator != "chatterbox") {
            throw std::runtime_error("Chatterbox requires its matching speech projector");
        }
        auto & hp = clip.model.hparams;
        clip.model.proj_type = PROJECTOR_TYPE_CHATTERBOX;
        hp.patch_size = 1;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        if (hp.projection_dim != 80 || hp.n_embd != 512 || hp.n_head != 8 || hp.eps <= 0.0f) {
            throw std::runtime_error("invalid Chatterbox projector geometry");
        }
        load_audio_generator_tensors(clip);

        auto get_tensor = [&](const std::string & name, bool required = true) {
            auto * tensor = ggml_get_tensor(clip.ctx_data.get(), name.c_str());
            if (!tensor && required) {
                throw std::runtime_error("missing Chatterbox tensor: " + name);
            }
            return tensor;
        };

        auto & c = clip.model.cbx;
        auto has = [&](const std::string & name) {
            return ggml_get_tensor(clip.ctx_data.get(), name.c_str()) != nullptr;
        };
        auto load_enc_layer = [&](const std::string & p, clip_chatterbox::enc_layer & l) {
            l.norm_mha_w      = get_tensor(p + ".norm_mha.weight");
            l.norm_mha_b      = get_tensor(p + ".norm_mha.bias");
            l.attn_q_w        = get_tensor(p + ".self_attn.linear_q.weight");
            l.attn_q_b        = get_tensor(p + ".self_attn.linear_q.bias");
            l.attn_k_w        = get_tensor(p + ".self_attn.linear_k.weight");
            l.attn_k_b        = get_tensor(p + ".self_attn.linear_k.bias");
            l.attn_v_w        = get_tensor(p + ".self_attn.linear_v.weight");
            l.attn_v_b        = get_tensor(p + ".self_attn.linear_v.bias");
            l.attn_pos_w      = get_tensor(p + ".self_attn.linear_pos.weight");
            l.attn_pos_bias_u = get_tensor(p + ".self_attn.pos_bias_u");
            l.attn_pos_bias_v = get_tensor(p + ".self_attn.pos_bias_v");
            l.attn_out_w      = get_tensor(p + ".self_attn.linear_out.weight");
            l.attn_out_b      = get_tensor(p + ".self_attn.linear_out.bias");
            l.norm_ff_w       = get_tensor(p + ".norm_ff.weight");
            l.norm_ff_b       = get_tensor(p + ".norm_ff.bias");
            l.ffn_1_w         = get_tensor(p + ".feed_forward.w_1.weight");
            l.ffn_1_b         = get_tensor(p + ".feed_forward.w_1.bias");
            l.ffn_2_w         = get_tensor(p + ".feed_forward.w_2.weight");
            l.ffn_2_b         = get_tensor(p + ".feed_forward.w_2.bias");
        };
        auto load_causal = [&](const std::string & p, clip_chatterbox::causal_block & b) {
            b.conv_w = get_tensor(p + ".block.0.weight");
            b.conv_b = get_tensor(p + ".block.0.bias");
            b.norm_w = get_tensor(p + ".block.2.weight");
            b.norm_b = get_tensor(p + ".block.2.bias");
        };
        auto load_resnet = [&](const std::string & p, clip_chatterbox::resnet & r) {
            load_causal(p + ".block1", r.block1);
            load_causal(p + ".block2", r.block2);
            r.mlp_w      = get_tensor(p + ".mlp.1.weight");
            r.mlp_b      = get_tensor(p + ".mlp.1.bias");
            r.res_conv_w = get_tensor(p + ".res_conv.weight");
            r.res_conv_b = get_tensor(p + ".res_conv.bias");
        };
        auto load_tfm = [&](const std::string & p, clip_chatterbox::tfm_block & b) {
            b.norm1_w    = get_tensor(p + ".norm1.weight");
            b.norm1_b    = get_tensor(p + ".norm1.bias");
            b.attn_q_w   = get_tensor(p + ".attn1.to_q.weight");
            b.attn_k_w   = get_tensor(p + ".attn1.to_k.weight");
            b.attn_v_w   = get_tensor(p + ".attn1.to_v.weight");
            b.attn_out_w = get_tensor(p + ".attn1.to_out.0.weight");
            b.attn_out_b = get_tensor(p + ".attn1.to_out.0.bias");
            b.norm3_w    = get_tensor(p + ".norm3.weight");
            b.norm3_b    = get_tensor(p + ".norm3.bias");
            b.ff_in_w    = get_tensor(p + ".ff.net.0.proj.weight");
            b.ff_in_b    = get_tensor(p + ".ff.net.0.proj.bias");
            b.ff_out_w   = get_tensor(p + ".ff.net.2.weight");
            b.ff_out_b   = get_tensor(p + ".ff.net.2.bias");
        };
        auto load_stage = [&](const std::string & p, clip_chatterbox::est_stage & s, bool boundary) {
            load_resnet(p + ".0", s.res);
            for (int j = 0; has(p + ".1." + std::to_string(j) + ".norm1.weight"); j++) {
                clip_chatterbox::tfm_block b;
                load_tfm(p + ".1." + std::to_string(j), b);
                s.tfm.push_back(b);
            }
            if (boundary) {
                s.conv_w = get_tensor(p + ".2.weight");
                s.conv_b = get_tensor(p + ".2.bias");
            }
        };
        auto load_hres = [&](const std::string & p, clip_chatterbox::hift_res & r) {
            for (int j = 0; has(p + ".convs1." + std::to_string(j) + ".weight"); j++) {
                const std::string js = std::to_string(j);
                clip_chatterbox::hift_res_unit u;
                u.act1_alpha = get_tensor(p + ".activations1." + js + ".alpha");
                u.act2_alpha = get_tensor(p + ".activations2." + js + ".alpha");
                u.conv1_w    = get_tensor(p + ".convs1." + js + ".weight");
                u.conv1_b    = get_tensor(p + ".convs1." + js + ".bias");
                u.conv2_w    = get_tensor(p + ".convs2." + js + ".weight");
                u.conv2_b    = get_tensor(p + ".convs2." + js + ".bias");
                r.units.push_back(u);
            }
        };

        // flow encoder
        c.input_embedding_w = get_tensor("a.gen.flow.input_embedding.weight");
        c.spk_affine_w      = get_tensor("a.gen.flow.spk_embed_affine_layer.weight");
        c.spk_affine_b      = get_tensor("a.gen.flow.spk_embed_affine_layer.bias");
        c.embed_linear_w    = get_tensor("a.gen.fenc.embed.out.0.weight");
        c.embed_linear_b    = get_tensor("a.gen.fenc.embed.out.0.bias");
        c.embed_norm_w      = get_tensor("a.gen.fenc.embed.out.1.weight");
        c.embed_norm_b      = get_tensor("a.gen.fenc.embed.out.1.bias");
        c.pre_conv1_w       = get_tensor("a.gen.fenc.pre_lookahead_layer.conv1.weight");
        c.pre_conv1_b       = get_tensor("a.gen.fenc.pre_lookahead_layer.conv1.bias");
        c.pre_conv2_w       = get_tensor("a.gen.fenc.pre_lookahead_layer.conv2.weight");
        c.pre_conv2_b       = get_tensor("a.gen.fenc.pre_lookahead_layer.conv2.bias");
        for (int i = 0; has("a.gen.fenc.encoders." + std::to_string(i) + ".norm_mha.weight"); i++) {
            clip_chatterbox::enc_layer l;
            load_enc_layer("a.gen.fenc.encoders." + std::to_string(i), l);
            c.enc.push_back(l);
        }
        c.up_conv_w         = get_tensor("a.gen.fenc.up_layer.conv.weight");
        c.up_conv_b         = get_tensor("a.gen.fenc.up_layer.conv.bias");
        c.up_embed_linear_w = get_tensor("a.gen.fenc.up_embed.out.0.weight");
        c.up_embed_linear_b = get_tensor("a.gen.fenc.up_embed.out.0.bias");
        c.up_embed_norm_w   = get_tensor("a.gen.fenc.up_embed.out.1.weight");
        c.up_embed_norm_b   = get_tensor("a.gen.fenc.up_embed.out.1.bias");
        for (int i = 0; has("a.gen.fenc.up_encoders." + std::to_string(i) + ".norm_mha.weight"); i++) {
            clip_chatterbox::enc_layer l;
            load_enc_layer("a.gen.fenc.up_encoders." + std::to_string(i), l);
            c.up_enc.push_back(l);
        }
        c.after_norm_w      = get_tensor("a.gen.fenc.after_norm.weight");
        c.after_norm_b      = get_tensor("a.gen.fenc.after_norm.bias");
        c.encoder_proj_w    = get_tensor("a.gen.flow.encoder_proj.weight");
        c.encoder_proj_b    = get_tensor("a.gen.flow.encoder_proj.bias");

        // cfm estimator
        c.time_mlp_1_w        = get_tensor("a.gen.est.time_mlp.linear_1.weight");
        c.time_mlp_1_b        = get_tensor("a.gen.est.time_mlp.linear_1.bias");
        c.time_mlp_2_w        = get_tensor("a.gen.est.time_mlp.linear_2.weight");
        c.time_mlp_2_b        = get_tensor("a.gen.est.time_mlp.linear_2.bias");
        c.time_embed_mixer_w  = get_tensor("a.gen.est.time_embed_mixer.weight", false);
        load_stage("a.gen.est.down_blocks.0", c.est_down, true);
        for (int i = 0; has("a.gen.est.mid_blocks." + std::to_string(i) + ".0.block1.block.0.weight"); i++) {
            clip_chatterbox::est_stage s;
            load_stage("a.gen.est.mid_blocks." + std::to_string(i), s, false);
            c.est_mid.push_back(std::move(s));
        }
        load_stage("a.gen.est.up_blocks.0", c.est_up, true);
        load_causal("a.gen.est.final_block", c.est_final_block);
        c.est_final_proj_w    = get_tensor("a.gen.est.final_proj.weight");
        c.est_final_proj_b    = get_tensor("a.gen.est.final_proj.bias");

        // hift vocoder
        c.hift_pre_w  = get_tensor("a.gen.hift.conv_pre.weight");
        c.hift_pre_b  = get_tensor("a.gen.hift.conv_pre.bias");
        c.hift_post_w = get_tensor("a.gen.hift.conv_post.weight");
        c.hift_post_b = get_tensor("a.gen.hift.conv_post.bias");
        for (int i = 0; has("a.gen.hift.ups." + std::to_string(i) + ".weight"); i++) {
            const std::string is = std::to_string(i);
            clip_chatterbox::hift_up up;
            up.up_w          = get_tensor("a.gen.hift.ups." + is + ".weight");
            up.up_b          = get_tensor("a.gen.hift.ups." + is + ".bias");
            up.source_down_w = get_tensor("a.gen.hift.source_downs." + is + ".weight");
            up.source_down_b = get_tensor("a.gen.hift.source_downs." + is + ".bias");
            load_hres("a.gen.hift.source_resblocks." + is, up.source_res);
            load_hres("a.gen.hift.resblocks." + std::to_string(3 * i),     up.res_0);
            load_hres("a.gen.hift.resblocks." + std::to_string(3 * i + 1), up.res_1);
            load_hres("a.gen.hift.resblocks." + std::to_string(3 * i + 2), up.res_2);
            c.hift_ups.push_back(std::move(up));
        }
        for (int i = 0; has("a.gen.hift.f0_predictor.condnet." + std::to_string(i) + ".weight"); i += 2) {
            const std::string is = std::to_string(i);
            clip_chatterbox::f0_conv fc;
            fc.w = get_tensor("a.gen.hift.f0_predictor.condnet." + is + ".weight");
            fc.b = get_tensor("a.gen.hift.f0_predictor.condnet." + is + ".bias");
            c.f0_condnet.push_back(fc);
        }
        c.f0_classifier_w = get_tensor("a.gen.hift.f0_predictor.classifier.weight");
        c.f0_classifier_b = get_tensor("a.gen.hift.f0_predictor.classifier.bias");

        // s3 tokenizer
        c.s3tok_conv1_w = get_tensor("a.s3tok.encoder.conv1.weight");
        c.s3tok_conv1_b = get_tensor("a.s3tok.encoder.conv1.bias");
        c.s3tok_conv2_w = get_tensor("a.s3tok.encoder.conv2.weight");
        c.s3tok_conv2_b = get_tensor("a.s3tok.encoder.conv2.bias");
        for (int i = 0; has("a.s3tok.encoder.blocks." + std::to_string(i) + ".attn_ln.weight"); i++) {
            const std::string p = "a.s3tok.encoder.blocks." + std::to_string(i);
            clip_chatterbox::s3tok_block b;
            b.attn_ln_w  = get_tensor(p + ".attn_ln.weight");
            b.attn_ln_b  = get_tensor(p + ".attn_ln.bias");
            b.attn_q_w   = get_tensor(p + ".attn.query.weight");
            b.attn_q_b   = get_tensor(p + ".attn.query.bias");
            b.attn_k_w   = get_tensor(p + ".attn.key.weight");
            b.attn_v_w   = get_tensor(p + ".attn.value.weight");
            b.attn_v_b   = get_tensor(p + ".attn.value.bias");
            b.fsmn_w     = get_tensor(p + ".attn.fsmn_block.weight");
            b.attn_out_w = get_tensor(p + ".attn.out.weight");
            b.attn_out_b = get_tensor(p + ".attn.out.bias");
            b.mlp_ln_w   = get_tensor(p + ".mlp_ln.weight");
            b.mlp_ln_b   = get_tensor(p + ".mlp_ln.bias");
            b.mlp_in_w   = get_tensor(p + ".mlp.0.weight");
            b.mlp_in_b   = get_tensor(p + ".mlp.0.bias");
            b.mlp_out_w  = get_tensor(p + ".mlp.2.weight");
            b.mlp_out_b  = get_tensor(p + ".mlp.2.bias");
            c.s3tok_blocks.push_back(b);
        }
        c.s3tok_down_w = get_tensor("a.s3tok.quantizer._codebook.project_down.weight");
        c.s3tok_down_b = get_tensor("a.s3tok.quantizer._codebook.project_down.bias");
        auto load_bn = [&](const std::string & p, clip_chatterbox::bn & n) {
            n.mean = get_tensor(p + ".running_mean");
            n.var  = get_tensor(p + ".running_var");
            n.w    = get_tensor(p + ".weight", false);
            n.b    = get_tensor(p + ".bias",   false);
        };
        auto load_res2d = [&](const std::string & p, clip_chatterbox::spk_res2d & r) {
            r.conv1_w = get_tensor(p + ".conv1.weight");
            load_bn(p + ".bn1", r.bn1);
            r.conv2_w = get_tensor(p + ".conv2.weight");
            load_bn(p + ".bn2", r.bn2);
            r.shortcut_w = get_tensor(p + ".shortcut.0.weight", false);
            if (r.shortcut_w) {
                load_bn(p + ".shortcut.1", r.shortcut_bn);
            }
        };
        auto load_cam_block = [&](const std::string & bp, const std::string & tp, clip_chatterbox::spk_cam_block & blk) {
            for (int li = 1; has(bp + ".tdnnd" + std::to_string(li) + ".linear1.weight"); li++) {
                const std::string p = bp + ".tdnnd" + std::to_string(li);
                clip_chatterbox::spk_cam_layer l;
                load_bn(p + ".nonlinear1.batchnorm", l.nl1_bn);
                l.linear1_w = get_tensor(p + ".linear1.weight");
                load_bn(p + ".nonlinear2.batchnorm", l.nl2_bn);
                l.local_w = get_tensor(p + ".cam_layer.linear_local.weight");
                l.ctx1_w  = get_tensor(p + ".cam_layer.linear1.weight");
                l.ctx1_b  = get_tensor(p + ".cam_layer.linear1.bias");
                l.ctx2_w  = get_tensor(p + ".cam_layer.linear2.weight");
                l.ctx2_b  = get_tensor(p + ".cam_layer.linear2.bias");
                blk.layers.push_back(l);
            }
            load_bn(tp + ".nonlinear.batchnorm", blk.transit_bn);
            blk.transit_w = get_tensor(tp + ".linear.weight");
        };

        c.spk_conv1_w = get_tensor("a.spk.head.conv1.weight");
        load_bn("a.spk.head.bn1", c.spk_bn1);
        load_res2d("a.spk.head.layer1.0", c.spk_layer1_0);
        load_res2d("a.spk.head.layer1.1", c.spk_layer1_1);
        load_res2d("a.spk.head.layer2.0", c.spk_layer2_0);
        load_res2d("a.spk.head.layer2.1", c.spk_layer2_1);
        c.spk_conv2_w = get_tensor("a.spk.head.conv2.weight");
        load_bn("a.spk.head.bn2", c.spk_bn2);
        c.spk_tdnn_w = get_tensor("a.spk.xvector.tdnn.linear.weight");
        load_bn("a.spk.xvector.tdnn.nonlinear.batchnorm", c.spk_tdnn_bn);
        load_cam_block("a.spk.xvector.block1", "a.spk.xvector.transit1", c.spk_block1);
        load_cam_block("a.spk.xvector.block2", "a.spk.xvector.transit2", c.spk_block2);
        load_cam_block("a.spk.xvector.block3", "a.spk.xvector.transit3", c.spk_block3);
        load_bn("a.spk.xvector.out_nonlinear.batchnorm", c.spk_out_bn);
        c.spk_dense_w = get_tensor("a.spk.xvector.dense.linear.weight");
        load_bn("a.spk.xvector.dense.nonlinear.batchnorm", c.spk_dense_bn);

        if (get_tensor("a.gen.code.out_embd.weight")->ne[0] != expected_width || c.enc.empty() ||
                c.up_enc.empty() || c.est_mid.empty() || c.hift_ups.empty() || c.f0_condnet.empty()) {
            throw std::runtime_error("incompatible or incomplete Chatterbox projector");
        }
    }

    void load_soprano(clip_ctx & clip, int expected_width) {
        auto & model = clip.model;
        auto & hp = model.hparams;
        std::string projector;
        get_string("clip.gen.audio.projector_type", projector);
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd);
        get_u32("clip.gen.audio.block_count", hp.n_layer);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps);
        if (projector != "soprano" || hp.projection_dim != expected_width || hp.n_embd <= 0 ||
                hp.n_layer <= 0 || hp.n_layer > 64 || !std::isfinite(hp.eps) || hp.eps <= 0) {
            throw std::runtime_error("invalid Soprano Vocos projector");
        }
        model.proj_type = PROJECTOR_TYPE_SOPRANO;
        load_audio_generator_tensors(clip);
    }

    void load_music_generator(clip_ctx & clip, const std::string & expected_type, int expected_width) {
        std::string type;
        get_string("clip.gen.audio.projector_type", type, true);
        if (type != expected_type || (type != "yue2_gen" && type != "minimax_music3_gen")) {
            throw std::runtime_error("the music backbone and audio generator have different types");
        }
        if (type == "yue2_gen") {
            clip.model.proj_type = PROJECTOR_TYPE_YUE2_GEN;
        }
        auto & hp = clip.model.hparams;
        get_u32("clip.gen.audio.projection_dim", hp.projection_dim, true);
        get_u32("clip.gen.audio.embedding_length", hp.n_embd, true);
        get_u32("clip.gen.audio.feed_forward_length", hp.n_ff, true);
        get_u32("clip.gen.audio.attention.head_count", hp.n_head, true);
        get_u32("clip.gen.audio.attention.head_count_kv", hp.n_head_kv, false);
        get_u32("clip.gen.audio.block_count", hp.n_layer, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", hp.eps, true);
        if (expected_width != hp.projection_dim || hp.n_head <= 0 || hp.n_layer <= 0) {
            throw std::runtime_error("invalid music generator dimensions for this backbone");
        }
        if (type == "minimax_music3_gen") {
            if (hp.n_embd != hp.projection_dim || hp.n_embd % hp.n_head != 0) {
                throw std::runtime_error("invalid MiniMax Music3 depth decoder geometry");
            }
            clip.model.proj_type = PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN;
            hp.patch_size = 1;
            hp.audio_sample_rate = 44100;
        }
        load_audio_generator_tensors(clip);
    }

    void load_kokoro(clip_ctx & clip, int expected_width, std::string & default_voice) {
        std::string proj;
        get_string("clip.gen.audio.projector_type", proj, true);
        if (proj != "kokoro") {
            throw std::runtime_error("Kokoro requires the matching audio generator GGUF");
        }
        get_u32("clip.gen.audio.projection_dim", clip.model.hparams.projection_dim, true);
        if (clip.model.hparams.projection_dim != expected_width) {
            throw std::runtime_error("Kokoro projector and phoneme encoder have different embedding widths");
        }
        get_string("clip.gen.audio.default_voice", default_voice, false);
        load_audio_generator_tensors(clip);
        if (default_voice.empty()) {
            for (auto * tensor = ggml_get_first_tensor(clip.ctx_data.get()); tensor;
                    tensor = ggml_get_next_tensor(clip.ctx_data.get(), tensor)) {
                const std::string name(tensor->name);
                if (name.rfind("voice.", 0) == 0) {
                    default_voice = name.substr(6);
                    break;
                }
            }
        }
        if (default_voice.empty()) {
            throw std::runtime_error("Kokoro projector is missing a voice table");
        }
    }

    void load_tiny_voca(clip_ctx & clip) {
        std::string proj;
        get_string("clip.gen.audio.projector_type", proj, true);
        if (proj != "tiny_voca") {
            throw std::runtime_error("Tiny-Voca requires the matching audio generator GGUF");
        }
        get_u32("clip.gen.audio.embedding_length", clip.model.hparams.n_embd, true);
        get_f32("clip.gen.audio.attention.layer_norm_epsilon", clip.model.hparams.eps, true);
        if (clip.model.hparams.n_embd != 192 || !(clip.model.hparams.eps > 0.0f)) {
            throw std::runtime_error("unsupported Tiny-Voca projector dimensions");
        }

        load_audio_generator_tensors(clip);

        auto tensor = [&](const char * name, std::initializer_list<int64_t> dims) {
            auto * t = ggml_get_tensor(clip.ctx_data.get(), name);
            if (!t || ggml_n_dims(t) != int(dims.size()) || !std::equal(dims.begin(), dims.end(), t->ne)) {
                throw std::runtime_error(string_format("invalid Tiny-Voca tensor %s", name));
            }
            return t;
        };
        auto & v = clip.tiny_voca;
        v.dur_conv1_w = tensor("a.gen.dur.conv1.weight",   {3, 192, 128});
        v.dur_conv1_b = tensor("a.gen.dur.conv1.bias",     {128});
        v.dur_norm1_w = tensor("a.gen.dur.norm1.weight",   {128});
        v.dur_norm1_b = tensor("a.gen.dur.norm1.bias",     {128});
        v.dur_conv2_w = tensor("a.gen.dur.conv2.weight",   {3, 128, 128});
        v.dur_conv2_b = tensor("a.gen.dur.conv2.bias",     {128});
        v.dur_norm2_w = tensor("a.gen.dur.norm2.weight",   {128});
        v.dur_norm2_b = tensor("a.gen.dur.norm2.bias",     {128});
        v.dur_out_w   = tensor("a.gen.dur.out.weight",     {128, 2});
        v.dur_out_b   = tensor("a.gen.dur.out.bias",       {2});
        v.harm_w      = tensor("a.gen.voc.harmonic.weight", {192, 98});
        v.harm_b      = tensor("a.gen.voc.harmonic.bias",   {98});
        v.noise_w     = tensor("a.gen.voc.noise.weight",     {192, 36});
        v.noise_b     = tensor("a.gen.voc.noise.bias",       {36});
    }

    void open_ssd_buffers(ggml_ssd_weights * weights) {
        ssd_buffers.resize(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) {
            if (shard_tensor_ends[i] == 0) {
                continue;
            }
            const auto & shard = shards[i];
            const int fd = ssd::platform::stream_fd(shard.file.get());
            auto * buffer = ggml_ssd_buffer_open(weights, shard.path.c_str(), fd, 0, shard_tensor_ends[i]);
            if (!buffer) {
                throw std::runtime_error("failed to open SSD projector weights: " + shard.path);
            }
            ssd_buffers[i].reset(buffer, ggml_backend_buffer_free);
        }
    }

    void load_tensor_data(clip_ctx & ctx_clip, const std::vector<const tensor_location *> & tensors_to_load) {
        if (ssd_buffers.empty()) {
            const auto * services = ctx_clip.ssd_services;
            auto * host = services ? services->host : nullptr;
            const auto device = ggml_backend_get_device(ctx_clip.backend);
            auto * buft = ggml_backend_get_default_buffer_type(ctx_clip.backend);
            bool resident_admitted = true;
            if (host && llama_ssd_device_charges_host_commit(device)) {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(device, &props);
                const auto registered = host->use_gpu(props.device_id);
                if (!registered) {
                    throw std::runtime_error(registered.error);
                }
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(device, &free, &total);
                const auto available = free - std::min(free, services->gpu_reserve_bytes);
                const auto plan = clip_plan_projector(ctx_clip.ctx_data.get(), device, available, false);
                resident_admitted = plan.count == plan.slots.size() &&
                    llama_dense_homes::commit_fits({host, services->gpu_reserve_bytes, 0, 0}, plan.device_bytes);
            }
            if (resident_admitted && load_resident_tensor_data(ctx_clip, tensors_to_load, buft)) {
                return;
            }
            if (!host || ctx_clip.backend == ctx_clip.backend_cpu) {
                throw std::runtime_error("failed to allocate resident projector weights");
            }

            const auto room = host->measure(0);
            if (!room) {
                throw std::runtime_error("could not measure native SSD projector staging room: " + room.error);
            }
            size_t selected_bytes = 0;
            for (const auto * location : tensors_to_load) {
                selected_bytes += ggml_nbytes(location->meta);
            }
            const uint64_t budget = std::min<uint64_t>(room.value.surplus(), std::max<size_t>(2 << 20, selected_bytes));
            const std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> weights(
                    ggml_ssd_weights_create(size_t(budget)), ggml_ssd_weights_free);
            if (!weights) {
                throw std::runtime_error("insufficient host memory for native SSD projector staging");
            }
            open_ssd_buffers(weights.get());
            LOG_INF("%s: accelerator residency unavailable, using native SSD projector staging with %" PRIu64 " bytes\n",
                    __func__, budget);
        }
        for (const auto * location : tensors_to_load) {
            auto * const buffer = ssd_buffers[location->shard].get();
            auto * const base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
            auto * cur = ggml_get_tensor(ctx_clip.ctx_data.get(), location->meta->name);
            cur->buffer = nullptr;
            cur->data = nullptr;
            if (ggml_backend_tensor_alloc(buffer, cur, base + location->offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(string_format("failed to bind SSD projector tensor %s", cur->name));
            }
        }
        ctx_clip.ssd_buffers = ssd_buffers;
        place_ssd_weights(ctx_clip);
    }

    bool load_resident_tensor_data(clip_ctx & ctx_clip, const std::vector<const tensor_location *> & tensors_to_load,
            ggml_backend_buffer_type_t buft) {
        auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx_clip.ctx_data.get(), buft);
        if (!buffer) {
            return false;
        }
        ctx_clip.buf.reset(buffer, ggml_backend_buffer_free);
        ggml_backend_buffer_set_usage(ctx_clip.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        const bool host_buffer = ggml_backend_buft_is_host(buft);
        std::vector<uint8_t> read_buf;
        for (const auto * location : tensors_to_load) {
            ggml_tensor * cur = ggml_get_tensor(ctx_clip.ctx_data.get(), location->meta->name);
            GGML_ASSERT(cur && "tensor not found in ctx_data");
            const size_t num_bytes = ggml_nbytes(cur);
            if (!host_buffer) {
                read_buf.resize(num_bytes);
            }
            auto * dst = host_buffer ? static_cast<char *>(cur->data) : reinterpret_cast<char *>(read_buf.data());
            read_tensor(*location, dst, num_bytes);
            if (!host_buffer) {
                ggml_backend_tensor_set(cur, dst, 0, num_bytes);
            }
        }
        LOG_DBG("%s: loaded %zu tensors from %s\n", __func__, tensors_to_load.size(), fname.c_str());
        return true;
    }

    struct support_info_op {
        ggml_tensor * op;

        // true if the op runs on the accelerated ctx_clip.backend
        bool is_accel = true;
    };

    struct support_info_graph {
        // whether the clip_ctx.backend supports flash attention
        bool fattn = true;
        ggml_tensor * fattn_op = nullptr; // for debugging

        std::vector<support_info_op> ops;
    };

    static void warmup(clip_ctx & ctx_clip) {
        // create a fake batch
        const auto & hparams = ctx_clip.model.hparams;
        clip_image_f32_batch batch;
        clip_image_f32_ptr img(clip_image_f32_init());
        if (ctx_clip.model.modality == CLIP_MODALITY_VISION) {
            img->nx = hparams.warmup_image_size;
            img->ny = hparams.warmup_image_size;
            LOG_INF("%s: warmup with image size = %d x %d\n", __func__, img->nx, img->ny);
        } else {
            img->nx = hparams.warmup_audio_size;
            img->ny = hparams.n_mel_bins;
            LOG_INF("%s: warmup with audio size = %d\n", __func__, img->nx);
        }
        batch.entries.push_back(std::move(img));
        warmup(ctx_clip, batch);
    }

    static void warmup(clip_ctx & ctx_clip, const clip_image_f32_batch & batch) {
        support_info_graph info;

        if (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_AUTO) {
            // try to enable flash attention to see if it's supported
            ctx_clip.flash_attn_type = CLIP_FLASH_ATTN_TYPE_ENABLED;
            info = alloc_compute_meta(ctx_clip, batch);
            if (!info.fattn && info.fattn_op) {
                auto op = info.fattn_op;
                LOG_WRN("%s: *****************************************************************\n", __func__);
                LOG_WRN("%s: WARNING: flash attention not supported by %s, memory usage will increase\n", __func__, ggml_backend_name(ctx_clip.backend));
                LOG_WRN("%s: op params: \n", __func__);
                static auto print_shape = [](const char * fn, const char * name, ggml_tensor * t) {
                    LOG_WRN("%s:   %s: type = %s, ne = [%d %d %d %d], nb = [%d %d %d %d]\n", fn,
                            name, ggml_type_name(t->type),
                            t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                            t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
                };
                print_shape(__func__, " dst", op);
                print_shape(__func__, "src0", op->src[0]);
                print_shape(__func__, "src1", op->src[1]);
                print_shape(__func__, "src2", op->src[2]);
                LOG_WRN("%s: please report this on github as an issue\n", __func__);
                LOG_WRN("%s: *****************************************************************\n", __func__);
                ctx_clip.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
                alloc_compute_meta(ctx_clip, batch);
            }
        } else {
            info = alloc_compute_meta(ctx_clip, batch);
            if (!info.fattn && ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
                LOG_WRN("%s: flash attention is not supported by the current backend; falling back to CPU (performance will be degraded)\n", __func__);
            }
        }

        ctx_clip.is_allocated = true; // mark buffers as allocated

        LOG_INF("%s: flash attention is %s\n", __func__,
            (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");

        // print ops that are not supported by the GPU backend (if there is one)
        if (ctx_clip.backend && ctx_clip.backend != ctx_clip.backend_cpu) {
            std::vector<support_info_op> unsupported_ops;
            for (const auto & op : info.ops) {
                if (!op.is_accel) {
                    unsupported_ops.push_back(op);
                }
            }
            if (!unsupported_ops.empty()) {
                LOG_WRN("%s: *****************************************************************\n", __func__);
                LOG_WRN("%s: WARNING: the CLIP graph uses unsupported operators by the backend\n", __func__);
                LOG_WRN("%s:          the performance will be suboptimal                      \n", __func__);
                LOG_WRN("%s:          list of unsupported ops (backend=%s):\n", __func__, ggml_backend_name(ctx_clip.backend));
                for (const auto & op : unsupported_ops) {
                    LOG_WRN("%s: %16s: type = %s, ne = [%d %d %d %d]\n", __func__,
                            ggml_op_name(op.op->op),
                            ggml_type_name(op.op->type),
                            op.op->ne[0], op.op->ne[1], op.op->ne[2], op.op->ne[3]);
                }
                LOG_WRN("%s: flash attention is %s\n", __func__,
                    (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");
                LOG_WRN("%s: please report this on github as an issue\n", __func__);
                LOG_WRN("%s: ref: https://github.com/ggml-org/llama.cpp/pull/16837#issuecomment-3461676118\n", __func__);
                LOG_WRN("%s: *****************************************************************\n", __func__);
            }
        }
    }

    static support_info_graph alloc_compute_meta(clip_ctx & ctx_clip, const clip_image_f32_batch & batch) {
        ctx_clip.buf_compute_meta.resize(ctx_clip.max_nodes * ggml_tensor_overhead() + ggml_graph_overhead());

        ggml_cgraph * gf = clip_image_build_graph(&ctx_clip, batch);
        ggml_backend_sched_reserve(ctx_clip.sched.get(), gf);

        for (size_t i = 0; i < ctx_clip.backend_ptrs.size(); ++i) {
            ggml_backend_t backend = ctx_clip.backend_ptrs[i];
            ggml_backend_buffer_type_t buft = ctx_clip.backend_buft[i];
            size_t size = ggml_backend_sched_get_buffer_size(ctx_clip.sched.get(), backend);
            if (size > 1) {
                LOG_INF("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(buft),
                        size / 1024.0 / 1024.0);
            }
        }

        const int n_splits = ggml_backend_sched_get_n_splits(ctx_clip.sched.get());
        const int n_nodes  = ggml_graph_n_nodes(gf);

        LOG_INF("%s: graph splits = %d, nodes = %d\n", __func__,  n_splits, n_nodes);

        support_info_graph res {
            /*.fattn    = */ true,
            /*.fattn_op = */ nullptr,
            /*.ops      = */ {},
        };

        // check op support
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            res.ops.push_back({node, true});
            if (!ggml_backend_supports_op(ctx_clip.backend, node)) {
                res.ops.back().is_accel = false;
                if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    res.fattn    = false;
                    res.fattn_op = node;
                }
            }
        }

        return res;
    }

    void get_bool(const std::string & key, bool & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_bool(ctx_gguf, i);
    }

    void get_i32(const std::string & key, int & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_i32(ctx_gguf, i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_u32(ctx_gguf, i);
    }

    void get_f32(const std::string & key, float & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_f32(ctx_gguf, i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = std::string(gguf_get_val_str(ctx_gguf, i));
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf, key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        int n = gguf_get_arr_n(ctx_gguf, i);
        output.resize(n);
        const int32_t * values = (const int32_t *)gguf_get_arr_data(ctx_gguf, i);
        for (int i = 0; i < n; ++i) {
            output[i] = values[i];
        }
    }

    static void set_llava_uhd_res_candidates(clip_model & model, const int max_patches_per_side) {
        auto & hparams = model.hparams;
        for (int x = 1; x <= max_patches_per_side; x++) {
            for (int y = 1; y <= max_patches_per_side; y++) {
                if (x == 1 && y == 1) {
                    continue; // skip the first point
                }
                hparams.image_res_candidates.push_back(clip_image_size{
                    x*hparams.image_size,
                    y*hparams.image_size,
                });
            }
        }
    }

    static void set_internvl_dhr_res_candidates(clip_model & model) {
        auto & hparams = model.hparams;
        int min_num = hparams.preproc_min_tiles;
        int max_num = hparams.preproc_max_tiles;
        if (min_num < 1) {
           return; // avoid  divide by 0
        }
        for (int a = min_num; a <= max_num; ++a) {
            int b_lo = (min_num + a - 1) / a;
            int b_hi = max_num / a;
            b_lo = std::max(b_lo, min_num);
            b_hi = std::min(b_hi, max_num);
            for (int b = b_lo; b <= b_hi; ++b) {
                hparams.image_res_candidates.push_back(clip_image_size {
                    a*hparams.image_size,
                    b*hparams.image_size,
                });
            }
        }
    }
};

bool mtmd_projector_fit(const char * fname, ggml_backend_dev_t device, size_t available,
        bool generation, bool speaker_requested, mtmd_projector_placement * result) {
    if (!fname || !result) {
        return false;
    }
    const bool discrete = device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        !ssd::gpu::shares_host_memory(device);
    try {
        clip_model_loader loader(fname, nullptr);
        const clip_context_params params {};
        const bool can_stream = discrete && ssd::gpu::dense_transport(ssd::gpu::provider_for_device(device));
        mtmd_projector_placement placement {};
        const auto count = [&](clip_ctx & clip) {
            auto * tensors = clip.ctx_data.get();
            for (auto * tensor = ggml_get_first_tensor(tensors); tensor; tensor = ggml_get_next_tensor(tensors, tensor)) {
                placement.tensor_bytes += ggml_nbytes(tensor);
            }
            if (!discrete) {
                return;
            }
            const auto plan = clip_plan_projector(tensors, device, available, can_stream);
            for (size_t i = 0; i < plan.count; ++i) {
                placement.resident_bytes += ggml_nbytes(plan.slots[i].tensor);
            }
            placement.allocation_bytes += plan.device_bytes;
            available -= plan.device_bytes;
        };
        if (generation) {
            clip_ctx clip(params, true);
            placement.companion_bytes = loader.load_audio_generator_tensors(clip, speaker_requested, true);
            count(clip);
        } else {
            const auto encoder = [&](clip_modality modality) {
                clip_ctx clip(params, true);
                loader.load_hparams(clip.model, modality);
                loader.load_tensors(clip, true);
                count(clip);
                return clip.proj_type();
            };
            const bool combined = loader.has_vision && encoder(CLIP_MODALITY_VISION) == PROJECTOR_TYPE_GEMMA3NV;
            if (loader.has_audio && !combined) { encoder(CLIP_MODALITY_AUDIO); }
        }
        *result = placement;
        return true;
    } catch (const std::exception & e) {
        LOG_DBG("%s: could not size projector weights: %s\n", __func__, e.what());
        return false;
    }
}

size_t mtmd_projector_gpu_bytes(const char * fname, ggml_backend_dev_t device, size_t available) {
    mtmd_projector_placement result {};
    return mtmd_projector_fit(fname, device, available, false, false, &result) ? result.resident_bytes : 0;
}

clip_ctx * clip_init_tiny_voca(const char * fname, clip_context_params params, ggml_ssd_weights * weights) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_tiny_voca(*ctx);
    return ctx.release();
}

ggml_tensor * clip_audio_generator_tensor(const clip_ctx * ctx, const char * name) {
    return ggml_get_tensor(ctx->ctx_data.get(), name);
}

clip_ctx * clip_init_pockettts(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, clip_pockettts_info & info) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_pockettts(*ctx, expected_width, info);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_moshi(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_moshi(*ctx, expected_width);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_qwen3tts(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, bool & has_speaker) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_qwen3tts(*ctx, expected_width, has_speaker);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_fish_tts(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, bool drama, bool speaker) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_fish_tts(*ctx, expected_width, drama, speaker);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_zonos3(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, std::vector<std::string> & voices) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_zonos3(*ctx, expected_width, voices);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_voxcpm2(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, bool speaker, int & layers) {
    auto ctx = std::make_unique<clip_ctx>(params, false, 65536);
    clip_model_loader loader(fname, weights);
    loader.load_voxcpm2(*ctx, expected_width, speaker);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    layers = ctx->model.hparams.n_layer;
    return ctx.release();
}

clip_ctx * clip_init_lfm3a_generator(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, clip_lfm3a_generation & sampling) {
    if (params.flash_attn_type == CLIP_FLASH_ATTN_TYPE_AUTO) {
        params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED; // the depthformer uses 32-wide heads
    }
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_lfm3a_generator(*ctx, expected_width, sampling);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    return ctx.release();
}

clip_ctx * clip_init_music_generator(const char * path, clip_context_params params, ggml_ssd_weights * weights,
        const std::string & generator, int expected_width) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(path, weights);
    loader.load_music_generator(*ctx, generator, expected_width);
    if (generator == "minimax_music3_gen") {
        ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
                ggml_graph_overhead_custom(ctx->max_nodes, false));
    }
    return ctx.release();
}

clip_ctx * clip_init_kokoro(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, std::string & default_voice) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_kokoro(*ctx, expected_width, default_voice);
    return ctx.release();
}

clip_ctx * clip_init_chatterbox(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width) {
    auto ctx = std::make_unique<clip_ctx>(params, false, 65536);
    ctx->buf_compute_meta.resize(ctx->max_nodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(ctx->max_nodes, false));
    clip_model_loader loader(fname, weights);
    loader.load_chatterbox(*ctx, expected_width);
    return ctx.release();
}

clip_ctx * clip_init_soprano(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, int & layers, float & eps) {
    auto ctx = std::make_unique<clip_ctx>(params);
    clip_model_loader loader(fname, weights);
    loader.load_soprano(*ctx, expected_width);
    layers = ctx->model.hparams.n_layer;
    eps = ctx->model.hparams.eps;
    return ctx.release();
}

void clip_audio_generator_eval(clip_ctx * ctx, int n_threads, ggml_cgraph * graph,
        const std::vector<clip_audio_input> & inputs, const std::vector<clip_audio_output> & outputs) {
    ggml_backend_sched_reset(ctx->sched.get());
    try {
        if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), graph)) {
            throw std::runtime_error("could not allocate the audio generator graph");
        }
        for (const auto & input : inputs) {
            auto * tensor = ggml_graph_get_tensor(graph, input.name);
            if (!tensor || ggml_nbytes(tensor) != input.bytes) {
                throw std::runtime_error(std::string("invalid audio generator input ") + input.name);
            }
            ggml_backend_tensor_set(tensor, input.data, 0, input.bytes);
        }
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->backend_cpu));
        const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_threads) {
            set_threads(ctx->backend_cpu, n_threads);
        }
        if (ggml_backend_sched_graph_compute(ctx->sched.get(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("could not compute the audio generator graph");
        }
        for (const auto & output : outputs) {
            auto * tensor = ggml_graph_get_tensor(graph, output.name);
            if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
                throw std::runtime_error(std::string("invalid audio generator output ") + output.name);
            }
            output.rows.resize(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, output.rows.data(), 0, ggml_nbytes(tensor));
        }
    } catch (...) {
        ggml_backend_sched_reset(ctx->sched.get());
        throw;
    }
    ggml_backend_sched_reset(ctx->sched.get());
}

ggml_backend_buffer_t clip_audio_generator_alloc_state(clip_ctx * ctx, ggml_context * tensors) {
    for (auto backend : ctx->backend_ptrs) {
        const auto buft = ggml_backend_get_default_buffer_type(backend);
        const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(tensors, buft);
        if (!bytes || bytes > ggml_backend_buft_get_max_size(buft)) {
            continue;
        }
        ssd::host::allocation_ticket ticket;
        if (ctx->ssd_services && ctx->ssd_services->host) {
            const auto dev = ggml_backend_get_device(backend);
            const bool accelerator = backend != ctx->backend_cpu && !ssd::gpu::shares_host_memory(dev);
            if (accelerator) {
                size_t available = 0, total = 0;
                ggml_backend_dev_memory(dev, &available, &total);
                const size_t reserve = ctx->ssd_services->gpu_reserve_bytes;
                if (available < reserve || bytes > available - reserve) {
                    continue;
                }
            }
            auto room = ctx->ssd_services->host->take(accelerator ? 0 : bytes, accelerator ? bytes : 0);
            if (!room) {
                continue;
            }
            ticket = std::move(room.value);
        }
        if (auto buffer = ggml_backend_alloc_ctx_tensors_from_buft(tensors, buft)) {
            ggml_backend_buffer_clear(buffer, 0);
            ticket.commit();
            return buffer;
        }
    }
    throw std::runtime_error("could not admit persistent audio generator state");
}

bool clip_tiny_voca_compute(clip_ctx * ctx, int n_threads, bool duration,
        const std::vector<float> & rows, std::vector<float> & out) {
    const int n_embd = ctx->model.hparams.n_embd;
    if (rows.empty() || rows.size() % n_embd != 0 || rows.size() / n_embd > mtmd_tiny_voca_graph::n_max_frames) {
        return false;
    }
    constexpr size_t max_nodes = 128;
    ggml_context_ptr graph_ctx(ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true}));
    if (!graph_ctx) {
        return false;
    }
    auto * gc = graph_ctx.get();
    auto * gf = ggml_new_graph_custom(gc, max_nodes, false);
    auto * input = ggml_new_tensor_2d(gc, GGML_TYPE_F32, n_embd, rows.size() / n_embd);
    ggml_set_input(input);
    auto * output = mtmd_tiny_voca_graph::run(gc, ctx->tiny_voca, input, duration, ctx->model.hparams.eps);
    ggml_set_output(output);
    ggml_build_forward_expand(gf, output);

    ggml_backend_sched_reset(ctx->sched.get());
    if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), gf)) {
        return false;
    }
    auto dev = ggml_backend_get_device(ctx->backend_cpu);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto set_threads = (ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(ctx->backend_cpu, n_threads);
    }
    ggml_backend_tensor_set(input, rows.data(), 0, rows.size() * sizeof(float));
    const bool ok = ggml_backend_sched_graph_compute(ctx->sched.get(), gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(ggml_nelements(output));
        ggml_backend_tensor_get(output, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_sched_reset(ctx->sched.get());
    return ok;
}

struct clip_init_result clip_init(const char * fname, struct clip_context_params ctx_params, ggml_ssd_weights * ssd_weights) {
    clip_ctx * ctx_vision = nullptr;
    clip_ctx * ctx_audio = nullptr;

    try {
        clip_model_loader loader(fname, ssd_weights);
        if (ssd_weights && !ctx_params.ssd_services) { ctx_params.use_gpu = false; }
        bool skip_audio = false;

        if (loader.has_vision) {
            ctx_vision = new clip_ctx(ctx_params);
            loader.load_hparams(ctx_vision->model, CLIP_MODALITY_VISION);
            loader.load_tensors(*ctx_vision);
            if (ctx_params.warmup) {
                loader.warmup(*ctx_vision);
            }

            // TODO: we don't support audio for Gemma 3N, but GGUF contains audio tensors
            // we can remove this check when we implement audio support for Gemma 3N
            skip_audio = ctx_vision->model.proj_type == PROJECTOR_TYPE_GEMMA3NV;
        }

        if (loader.has_audio && !skip_audio) {
            ctx_audio = new clip_ctx(ctx_params);
            loader.load_hparams(ctx_audio->model, CLIP_MODALITY_AUDIO);
            loader.load_tensors(*ctx_audio);
            if (ctx_params.warmup) {
                loader.warmup(*ctx_audio);
            }
        }

    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to load model '%s': %s\n", __func__, fname, e.what());

        delete ctx_vision;
        delete ctx_audio;

        return {nullptr, nullptr};
    }

    return {ctx_vision, ctx_audio};
}

struct clip_image_size * clip_image_size_init() {
    struct clip_image_size * load_image_size = new struct clip_image_size();
    load_image_size->width = 448;
    load_image_size->height = 448;
    return load_image_size;
}

struct clip_image_u8 * clip_image_u8_init() {
    return new clip_image_u8();
}

struct clip_image_f32 * clip_image_f32_init() {
    return new clip_image_f32();
}

struct clip_image_f32_batch * clip_image_f32_batch_init() {
    return new clip_image_f32_batch();
}

unsigned char * clip_image_u8_get_data(struct clip_image_u8 * img, uint32_t * nx, uint32_t * ny) {
    if (nx) *nx = img->nx;
    if (ny) *ny = img->ny;
    return img->buf.data();
}

void clip_image_size_free(struct clip_image_size * load_image_size) {
    if (load_image_size == nullptr) {
        return;
    }
    delete load_image_size;
}
void clip_image_u8_free(struct clip_image_u8  * img) { delete img; }
void clip_image_f32_free(struct clip_image_f32 * img) { delete img; }
void clip_image_u8_batch_free(struct clip_image_u8_batch * batch) { delete batch; }
void clip_image_f32_batch_free(struct clip_image_f32_batch * batch) { delete batch; }

size_t clip_image_f32_batch_n_images(const struct clip_image_f32_batch * batch) {
    return batch->entries.size();
}

size_t clip_image_f32_batch_nx(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return 0;
    }
    return batch->entries[idx]->nx;
}

size_t clip_image_f32_batch_ny(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return 0;
    }
    return batch->entries[idx]->ny;
}

clip_image_f32 * clip_image_f32_get_img(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return nullptr;
    }
    return batch->entries[idx].get();
}

void clip_build_img_from_pixels(const unsigned char * rgb_pixels, int nx, int ny, clip_image_u8 * img) {
    img->nx = nx;
    img->ny = ny;
    img->buf.resize(3 * nx * ny);
    memcpy(img->buf.data(), rgb_pixels, img->buf.size());
}

ggml_tensor * clip_get_newline_tensor(const struct clip_ctx * ctx) {
    return ctx->model.image_newline;
}

void clip_free(clip_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }
    delete ctx;
}

// deprecated
size_t clip_embd_nbytes(const struct clip_ctx * ctx) {
    const int32_t nx = ctx->model.hparams.image_size;
    const int32_t ny = ctx->model.hparams.image_size;
    return clip_embd_nbytes_by_img(ctx, nx, ny);
}

size_t clip_embd_nbytes_by_img(const struct clip_ctx * ctx, int img_w, int img_h) {
    clip_image_f32 img;
    img.nx = img_w;
    img.ny = img_h;
    return clip_n_output_tokens(ctx, &img) * clip_n_mmproj_embd(ctx) * sizeof(float);
}

int32_t clip_get_image_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.image_size;
}

int32_t clip_get_patch_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.patch_size;
}

int32_t clip_get_hidden_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.n_embd;
}

const char * clip_patch_merge_type(const struct clip_ctx * ctx) {
    return ctx->model.hparams.mm_patch_merge_type == PATCH_MERGE_SPATIAL_UNPAD ? "spatial_unpad" : "flat";
}

int clip_n_output_tokens_x(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;
    const int n_total = clip_n_output_tokens(ctx, img);
    const auto & proj = ctx->proj_type();
    switch (proj) {
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_MIMOVL:
        case PROJECTOR_TYPE_MAGEVL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_LFM3VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_LING3VL:
        case PROJECTOR_TYPE_EXAONE4_5:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_SENSENOVA_U1:
        case PROJECTOR_TYPE_GLM5V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_HUNYUANOCR:
        case PROJECTOR_TYPE_HUNYUANVL:
        case PROJECTOR_TYPE_YOUTUVL:
            return (img->nx / params.patch_size) / 2;
        case PROJECTOR_TYPE_HY_V4_FLASH:
            return img->nx / (params.patch_size * params.n_merge) + 1;
        case PROJECTOR_TYPE_INKLING2V:
        case PROJECTOR_TYPE_MINIMAX_M3:
        case PROJECTOR_TYPE_MUSE_GLIMMER:
        case PROJECTOR_TYPE_STEP3VL:
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            return img->nx / (params.patch_size * params.n_merge);
        default:
            break;
    }
    return n_total;
}

int clip_n_output_tokens_y(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;
    const auto & proj = ctx->proj_type();
    switch (proj) {
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_MIMOVL:
        case PROJECTOR_TYPE_MAGEVL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_LFM3VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_LING3VL:
        case PROJECTOR_TYPE_EXAONE4_5:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_SENSENOVA_U1:
        case PROJECTOR_TYPE_GLM5V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_HUNYUANVL:
        case PROJECTOR_TYPE_YOUTUVL:
            return (img->ny / params.patch_size) / 2;
        case PROJECTOR_TYPE_HY_V4_FLASH:
            return img->ny / (params.patch_size * params.n_merge);
        case PROJECTOR_TYPE_INKLING2V:
        case PROJECTOR_TYPE_MINIMAX_M3:
        case PROJECTOR_TYPE_MUSE_GLIMMER:
        case PROJECTOR_TYPE_STEP3VL:
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            return img->ny / (params.patch_size * params.n_merge);
        default:
            break;
    }
    return 1;
}

int clip_n_output_tokens(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;

    // for models with fixed size image, the input image is already pre-processed and resized to square
    int patch_size = params.patch_size;
    int n_patches = (img->nx / patch_size) * (img->ny / patch_size);

    projector_type proj = ctx->proj_type();

    switch (proj) {
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_PHI4:
            {
                // do nothing
            } break;
        case PROJECTOR_TYPE_YASA2:
            {
                n_patches = 64; // adaptive average pooling to 8x8 tokens
            } break;
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_GLM_EDGE:
            {
                n_patches /= 4;
                if (ctx->model.mm_boi) {
                    n_patches += 2; // for BOI and EOI token embeddings
                }
            } break;
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            {
                n_patches /= params.n_merge * params.n_merge;
                n_patches += clip_minicpm_suffix_rows(img->minicpm_suffix).size();
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                // Use actual config value if available, otherwise fall back to hardcoded values
                if (params.minicpmv_query_num > 0) {
                    n_patches = params.minicpmv_query_num;
                } else {
                    // Fallback to hardcoded values for legacy models
                    if (params.minicpmv_version == 2) {
                        n_patches = 96;
                    } else if (params.minicpmv_version == 3) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 4) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 5) {
                        // MiniCPM-V 4.0
                        n_patches = 64;
                    } else if (params.minicpmv_version == 6) {
                        // MiniCPM-V 4.5
                        n_patches = 64;
                    } else if (params.minicpmv_version == 100045) {
                        // MiniCPM-o 4.5
                        n_patches = 64;
                    } else {
                        GGML_ABORT("Unknown minicpmv version");
                    }
                }
            } break;
        case PROJECTOR_TYPE_GRANITE4_VISION:
            {
                // Per-tile output token count: each projector block outputs
                // query_side^2 tokens per window x n^2 windows.
                // For 384x384 input: n = 24/8 = 3, query_side = 4 -> 144.
                const int window_side = params.downsample_window_side;
                const int query_side  = params.downsample_query_side;
                const int side        = img->nx / params.patch_size;
                const int n           = side / window_side;
                const int out_side    = query_side * n;
                n_patches             = out_side * out_side;
                if (img->anyres.is_tiled()) {
                    // overview tile, then the unpadded tile grid with one newline per row
                    int off_x, off_y, w, h;
                    clip_anyres_unpad(img->anyres.grid_x * out_side, img->anyres.grid_y * out_side,
                                      img->anyres.orig_nx, img->anyres.orig_ny, off_x, off_y, w, h);
                    n_patches += h * (w + 1);
                }
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_MIMOVL:
        case PROJECTOR_TYPE_MAGEVL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_LFM3VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_LING3VL:
        case PROJECTOR_TYPE_EXAONE4_5:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_SENSENOVA_U1:
        case PROJECTOR_TYPE_GLM5V:
        case PROJECTOR_TYPE_YOUTUVL:
            {
                // dynamic size (2 conv, so double patch size)
                int x_patch = img->nx / (params.patch_size * 2);
                int y_patch = img->ny / (params.patch_size * 2);
                n_patches = x_patch * y_patch;
            } break;
        case PROJECTOR_TYPE_INKLING2V:
        case PROJECTOR_TYPE_MINIMAX_M3:
        case PROJECTOR_TYPE_MUSE_GLIMMER:
        case PROJECTOR_TYPE_STEP3VL:
            {
                int x_patch = img->nx / (params.patch_size * params.n_merge);
                int y_patch = img->ny / (params.patch_size * params.n_merge);
                n_patches = x_patch * y_patch;
            } break;
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_GEMMA4V:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_COHERE2V:
        case PROJECTOR_TYPE_INTERNVL:
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
        case PROJECTOR_TYPE_NEMOTRON_OMNI:
        case PROJECTOR_TYPE_LLAMA4:
            {
                // both X and Y are downscaled by the scale factor
                int scale_factor = ctx->model.hparams.n_merge;
                n_patches /= (scale_factor * scale_factor);
            } break;
        case PROJECTOR_TYPE_GEMMA3NV:
            {
                // MobileNetV5 MSFA adapter always outputs fixed 16x16 resolution
                // regardless of input size (see architecture description)
                n_patches = ctx->model.hparams.image_size / ctx->model.hparams.patch_size;
            } break;
        case PROJECTOR_TYPE_D1OMNI_V:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_KIMIK31:
            {
                // dynamic size
                int out_patch_size = params.patch_size * ctx->model.hparams.n_merge;
                int x_patch = CLIP_ALIGN(img->nx, out_patch_size) / out_patch_size;
                int y_patch = CLIP_ALIGN(img->ny, out_patch_size) / out_patch_size;
                n_patches = x_patch * y_patch;
            } break;
        case PROJECTOR_TYPE_DOTS3NOTE_A:
            n_patches = (img->nx + 7) / 8;
            break;
        case PROJECTOR_TYPE_HIGGS_AUDIO:
            {
                // Stride-2 Whisper stem, stride-2 average pool, stride-2 depthwise projector.
                const int stem = (img->nx + 1) / 2;
                n_patches = (stem / 2 + 1) / 2;
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_DOTS3NOTE_V:
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                // dynamic size
                int n_merge = ctx->model.hparams.n_merge;
                int stride = n_merge * n_merge;
                n_patches = CLIP_ALIGN(n_patches, stride) / stride;
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                // dynamic size
                int n_merge = ctx->model.hparams.n_merge;
                int n_patches_x = img->nx / patch_size / (n_merge > 0 ? n_merge : 1);
                int n_patches_y = img->ny / patch_size / (n_merge > 0 ? n_merge : 1);
                if (ctx->model.token_embd_img_break) {
                    n_patches = n_patches_y * n_patches_x + n_patches_y - 1; // + one [IMG_BREAK] per row, except the last row
                } else {
                    n_patches = n_patches_y * n_patches_x;
                }
            } break;
        case PROJECTOR_TYPE_VOXTRAL_RT:
            n_patches = (img->nx - 2) / 2 / ctx->model.hparams.proj_stack_factor;
            break;
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_MERALION:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                n_patches = img->nx;

                const int proj_stack_factor = ctx->model.hparams.proj_stack_factor;
                if (ctx->model.audio_has_stack_frames()) {
                    GGML_ASSERT(proj_stack_factor > 0);
                    const int n_len = CLIP_ALIGN(n_patches, proj_stack_factor);
                    n_patches = n_len / proj_stack_factor;
                }

                // whisper downscales input token by half after conv1d
                n_patches /= 2;

                if (ctx->model.audio_has_avgpool()) {
                    // divide by 2 because of nn.AvgPool1d(2, stride=2)
                    n_patches /= 2;
                }
            } break;
        case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
            n_patches = img->nx / params.audio_samples_per_token;
            break;
        case PROJECTOR_TYPE_VIBEVOICE_ASR:
            {
                n_patches = (img->nx - img->audio_n_ctx) / params.audio_samples_per_token;
            } break;
        case PROJECTOR_TYPE_GRANITE_SPEECH:
            {
                const int window = params.audio_proj_window_size;
                const int downsample = params.audio_proj_downsample_rate;
                n_patches = ((img->nx + window - 1) / window) * (window / downsample);
            } break;
        case PROJECTOR_TYPE_QWEN3A:
            n_patches = clip_graph_qwen3a::qwen3a_tokens_for_frames(img->nx);
            break;
        case PROJECTOR_TYPE_GLMA:
            {
                n_patches = img->nx;
                // whisper downscales input token by half after conv1d
                n_patches /= 2;
                // reshape by merge_factor
                n_patches /= ctx->model.hparams.proj_stack_factor;
                // for BOI and EOI token embeddings
                n_patches += 2;
            } break;
        case PROJECTOR_TYPE_COGVLM:
            {
                n_patches += 2; // for BOI and EOI token embeddings
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR:
        {
            // SAM encoder applies two stride-2 convolutions (net_2 and net_3)
            // which reduces spatial dimensions by 4x in each direction (16x total)
            // E.g., 64x64 -> 16x16 patches
            n_patches /= 16;

            // build_global_local_features adds image newlines and view separator
            // Formula: h*(w+1) + 1 where h = w = sqrt(n_patches)
            int h = static_cast<int>(std::sqrt(static_cast<float>(n_patches)));
            n_patches = h * (h + 1) + 1;
        } break;
        case PROJECTOR_TYPE_DEEPSEEK4V:
        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                const int cell = params.patch_size * params.n_merge;
                const int w = CLIP_ALIGN(img->nx, cell) / cell;
                const int h = CLIP_ALIGN(img->ny, cell) / cell;
                n_patches = ctx->model.proj_type == PROJECTOR_TYPE_DEEPSEEK41V
                    ? dsv41_n_block_tokens(w, h) : dsv4_get_block_layout(w, h, img->lead_pad).n_out;
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR2:
            n_patches = n_patches / 16 + int(img->add_viewsep);
            break;
        case PROJECTOR_TYPE_HUNYUANOCR:
        case PROJECTOR_TYPE_HUNYUANVL:
            {
                int merge = ctx->model.hparams.n_merge;
                int ow = (img->nx / patch_size) / merge;
                int oh = (img->ny / patch_size) / merge;
                n_patches = (ow + 1) * oh + 2;
            } break;
        case PROJECTOR_TYPE_HY_V4_FLASH:
            {
                const int step = patch_size * params.n_merge;
                n_patches = (img->nx / step + 1) * (img->ny / step);
            } break;
        case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
        case PROJECTOR_TYPE_MIMO_AUDIO: {
            const int encoded = (img->nx + int64_t(1)) / 2;
            const int64_t group = params.audio_local_group_size;
            n_patches = (encoded / 2 + group - 1) / group;
        } break;
        case PROJECTOR_TYPE_PARAKEET:
            n_patches = (img->nx + params.audio_subsampling_factor - 1) / params.audio_subsampling_factor;
            break;
        case PROJECTOR_TYPE_D1OMNI_A:
        case PROJECTOR_TYPE_LFM2A:
        case PROJECTOR_TYPE_LFM3A:
            {
                n_patches = ((((img->nx + 1) / 2) + 1) / 2 + 1) / 2;
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            n_patches = img->nx;
            break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                // Two Conv2D stride-2: O = floor((I + 2p - k) / s) + 1, p=1, k=3, s=2
                // O = floor((I - 1) / 2) + 1
                int n = img->nx;
                for (int i = 0; i < 2; i++) {
                    n = (n - 1) / 2 + 1;
                }
                n_patches = n;
            } break;
        default:
            GGML_ABORT("unsupported projector type");
    }

    return n_patches;
}

bool clip_image_encode(struct clip_ctx * ctx, const int n_threads, clip_image_f32 * img, float * vec) {
    clip_image_f32_batch imgs;
    clip_image_f32_ptr img_copy(clip_image_f32_init());
    *img_copy = *img;
    imgs.entries.push_back(std::move(img_copy));

    return clip_image_batch_encode(ctx, n_threads, &imgs, vec);
}

static bool clip_encode_graph(clip_ctx * ctx, int n_threads, const clip_image_f32_batch & imgs, float * vec,
        clip_transcribe_state * transcribe, clip_voxtral_rt_state * voxtral = nullptr) {
    int batch_size = imgs.entries.size();

    if (imgs.is_video) {
        if (ctx->proj_type() != PROJECTOR_TYPE_NEMOTRON_OMNI || imgs.is_audio || batch_size < 1 || batch_size > 2 ||
                !ctx->model.patch_embeddings_1) {
            return false;
        }
    } else if (batch_size != 1) {
        return false;
    }

    // if buffers are not allocated, we need to do a warmup run to allocate them
    if (!ctx->is_allocated) {
        clip_model_loader::warmup(*ctx, imgs);
    }

    // build the inference graph
    ggml_backend_sched_reset(ctx->sched.get());
    ggml_cgraph * gf = clip_image_build_graph(ctx, imgs, transcribe, voxtral);
    if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), gf)) {
        LOG_ERR("%s: failed to allocate projector graph\n", __func__);
        return false;
    }

    // set inputs
    const auto & model   = ctx->model;
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0]->nx;
    const int image_size_height = imgs.entries[0]->ny;

    const int patch_size    = hparams.patch_size;
    const int num_patches   = ((image_size_width / patch_size) * (image_size_height / patch_size));
    const int n_pos = num_patches + (model.class_embedding ? 1 : 0);
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;


    auto get_inp_tensor = [&gf](const char * name) {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (inp == nullptr) {
            GGML_ABORT("Failed to get tensor %s", name);
        }
        if (!(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
            GGML_ABORT("Tensor %s is not an input tensor", name);
        }
        return inp;
    };

    auto set_input_f32 = [&get_inp_tensor](const char * name, std::vector<float> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    // set input pixel values
    if (!imgs.is_audio) {
        size_t nelem = 0;
        for (const auto & img : imgs.entries) {
            nelem += img->nx * img->ny * 3;
        }
        std::vector<float> inp_raw(nelem);

        // layout of data (note: the channel dim is unrolled to better visualize the layout):
        //
        // ┌──W──┐
        // │     H │  channel = R
        // ├─────┤ │
        // │     H │  channel = G
        // ├─────┤ │
        // │     H │  channel = B
        // └─────┘ │
        //   ──────┘ x B

        const size_t pixels = size_t(image_size_width) * image_size_height;
        for (int b = 0; b < batch_size; ++b) {
            const auto & frame = *imgs.entries[b];
            if (frame.nx != image_size_width || frame.ny != image_size_height || frame.buf.size() != 3 * pixels) {
                return false;
            }
            float * planar = inp_raw.data() + b * (3 * pixels);
            for (size_t pixel = 0; pixel < pixels; ++pixel) {
                planar[pixel] = frame.buf[3 * pixel];
                planar[pixels + pixel] = frame.buf[3 * pixel + 1];
                planar[2 * pixels + pixel] = frame.buf[3 * pixel + 2];
            }
        }
        set_input_f32("inp_raw", inp_raw);

    } else {
        // audio input
        GGML_ASSERT(imgs.entries.size() == 1);
        const auto & mel_inp = imgs.entries[0];
        const int n_step = mel_inp->nx;
        const int n_mel  = mel_inp->ny;
        std::vector<float> inp_raw(n_step * n_mel);
        std::memcpy(inp_raw.data(), mel_inp->buf.data(), n_step * n_mel * sizeof(float));
        set_input_f32("inp_raw", inp_raw);
    }

    // set input per projector
    switch (ctx->model.proj_type) {
        case PROJECTOR_TYPE_VOXTRAL_RT:
            {
                const int n_window = hparams.attn_window_size;
                const int n_new = (image_size_width - 2) / 2;
                const int n_ctx = voxtral->n_ctx;
                std::vector<int32_t> pos(n_new);
                std::vector<int64_t> idx(n_new);
                auto slot_pos = voxtral->slot_pos;
                for (int i = 0; i < n_new; ++i) {
                    pos[i] = voxtral->n_past + i;
                    idx[i] = pos[i] % n_ctx;
                    slot_pos[idx[i]] = pos[i];
                }
                set_input_i32("inp_pos", pos);
                ggml_backend_tensor_set(get_inp_tensor("inp_kv_idx"), idx.data(), 0, idx.size() * sizeof(idx[0]));
                set_input_f32("inp_stem_tail", voxtral->stem_tail);

                // A frame sees itself and the preceding window, including previous encoder calls.
                std::vector<float> mask(size_t(n_ctx) * n_new, -INFINITY);
                for (int i = 0; i < n_new; ++i) {
                    for (int j = 0; j < n_ctx; ++j) {
                        if (slot_pos[j] >= 0 && slot_pos[j] <= pos[i] && slot_pos[j] > pos[i] - n_window) {
                            mask[size_t(i) * n_ctx + j] = 0.0f;
                        }
                    }
                }
                ggml_tensor * dst = get_inp_tensor("inp_kq_mask");
                if (dst->type == GGML_TYPE_F16) {
                    std::vector<ggml_fp16_t> mask_f16(mask.size());
                    ggml_fp32_to_fp16_row(mask.data(), mask_f16.data(), mask.size());
                    ggml_backend_tensor_set(dst, mask_f16.data(), 0, ggml_nbytes(dst));
                } else {
                    set_input_f32("inp_kq_mask", mask);
                }
            } break;
        case PROJECTOR_TYPE_INKLING2V:
            {
                // CLS is at position 0, the patches are 1-indexed
                std::vector<int32_t> positions_w{0}, positions_h{0};
                for (int y = 0; y < pos_h; ++y) {
                    for (int x = 0; x < pos_w; ++x) {
                        positions_w.push_back(x + 1);
                        positions_h.push_back(y + 1);
                    }
                }
                set_input_i32("pos_w", positions_w);
                set_input_i32("pos_h", positions_h);
            } break;
        case PROJECTOR_TYPE_MUSE_GLIMMER:
            {
                const int grid_w = pos_w;            // image_size_width  / patch_size
                const int grid_h = pos_h;            // image_size_height / patch_size
                const int n_tok  = grid_w * grid_h;
                const int pgrid  = (int) std::sqrt((double) model.position_embeddings->ne[1]); // 32
                const int f      = hparams.n_merge;  // downsample 2

                // pixel patchify runs inside the graph via build_inp() (ggml_conv_2d);

                // --- sparse window grouping (pgrid x pgrid windows) ---
                const int win = pgrid;
                const int nwin_h = (grid_h + win - 1) / win;
                const int nwin_w = (grid_w + win - 1) / win;
                std::vector<int32_t> sp_perm; sp_perm.reserve(n_tok);
                std::vector<int>     sp_slens;
                for (int wy = 0; wy < nwin_h; wy++) {
                    for (int wx = 0; wx < nwin_w; wx++) {
                        int cnt = 0;
                        for (int hh = 0; hh < win; hh++) {
                            for (int ww = 0; ww < win; ww++) {
                                const int gy = wy * win + hh;
                                const int gx = wx * win + ww;
                                if (gy < grid_h && gx < grid_w) {
                                    sp_perm.push_back(gy * grid_w + gx);
                                    cnt++;
                                }
                            }
                        }
                        if (cnt > 0) sp_slens.push_back(cnt);
                    }
                }
                std::vector<int32_t> rpos_w(n_tok), rpos_h(n_tok), inv_perm(n_tok);
                for (int i = 0; i < n_tok; i++) {
                    const int orig = sp_perm[i];
                    rpos_w[i] = (orig % grid_w) + 1; // 1-indexed
                    rpos_h[i] = (orig / grid_w) + 1;
                    inv_perm[orig] = i;
                }
                set_input_i32("muse_glimmer_sp_perm",  sp_perm);
                set_input_i32("muse_glimmer_inv_perm", inv_perm);
                set_input_i32("muse_glimmer_pos_w",    rpos_w);
                set_input_i32("muse_glimmer_pos_h",    rpos_h);

                // block-diagonal window mask (permuted order)
                if (hparams.n_layer > 1) {
                    auto * mask = get_inp_tensor("muse_glimmer_attn_mask");
                    auto set_window_mask = [&](auto negative_infinity, auto zero) {
                        std::vector<decltype(zero)> values(size_t(n_tok) * n_tok, negative_infinity);
                        int offset = 0;
                        for (int size : sp_slens) {
                            for (int row = 0; row < size; ++row) {
                                std::fill_n(values.data() + size_t(offset + row) * n_tok + offset, size, zero);
                            }
                            offset += size;
                        }
                        ggml_backend_tensor_set(mask, values.data(), 0, ggml_nbytes(mask));
                    };
                    const float negative_infinity = -std::numeric_limits<float>::infinity();
                    if (mask->type == GGML_TYPE_F16) {
                        set_window_mask(ggml_fp32_to_fp16(negative_infinity), ggml_fp32_to_fp16(0.0f));
                    } else {
                        set_window_mask(negative_infinity, 0.0f);
                    }
                }

                // pixel-shuffle gather (original order): f*f spatial neighbours grouped
                std::vector<int32_t> dsp; dsp.reserve(n_tok);
                for (int oy = 0; oy < grid_h / f; oy++)
                    for (int ox = 0; ox < grid_w / f; ox++)
                        for (int ry = 0; ry < f; ry++)
                            for (int rx = 0; rx < f; rx++)
                                dsp.push_back((oy * f + ry) * grid_w + (ox * f + rx));
                set_input_i32("muse_glimmer_ds_perm", dsp);
            } break;
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            {
                const bool is_4x = hparams.n_merge == 2;

                // SigLIP position buckets (same as resampler path)
                std::vector<int32_t> positions(pos_h * pos_w);
                std::vector<int> bucket_coords_h(pos_h);
                std::vector<int> bucket_coords_w(pos_w);
                for (int i = 0; i < pos_h; i++){
                    bucket_coords_h[i] = std::floor(70.0*i/pos_h);
                }
                for (int i = 0; i < pos_w; i++){
                    bucket_coords_w[i] = std::floor(70.0*i/pos_w);
                }
                for (int i = 0, id = 0; i < pos_h; i++){
                    for (int j = 0; j < pos_w; j++){
                        positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
                    }
                }
                set_input_i32("positions", positions);

                const int half_h = pos_h / 2;
                const int half_w = pos_w / 2;

                auto make_ds_idx = [](int off_r, int off_c, int ds_h, int ds_w, int stride_w) {
                    std::vector<int32_t> idx(ds_h * ds_w);
                    for (int i = 0; i < ds_h; i++) {
                        for (int j = 0; j < ds_w; j++) {
                            idx[i * ds_w + j] = (2*i + off_r) * stride_w + (2*j + off_c);
                        }
                    }
                    return idx;
                };

                if (!is_4x) {
                    // window reorder indices for 2x2 windows
                    std::vector<int32_t> window_idx(n_pos);
                    std::vector<int32_t> inv_window_idx(n_pos);
                    {
                        int k = 0;
                        for (int wi = 0; wi < half_h; wi++) {
                            for (int wj = 0; wj < half_w; wj++) {
                                window_idx[k++] = (2*wi    ) * pos_w + (2*wj    );
                                window_idx[k++] = (2*wi    ) * pos_w + (2*wj + 1);
                                window_idx[k++] = (2*wi + 1) * pos_w + (2*wj    );
                                window_idx[k++] = (2*wi + 1) * pos_w + (2*wj + 1);
                            }
                        }
                        for (int i = 0; i < n_pos; i++) {
                            inv_window_idx[window_idx[i]] = i;
                        }
                    }
                    set_input_i32("vit_merger_window_idx",     window_idx);
                    set_input_i32("vit_merger_inv_window_idx", inv_window_idx);

                    // block-diagonal attention mask: tokens in the same 4-token
                    // window attend to each other (mask = 0), all other positions
                    // are masked out (-inf). matches the window-major reorder above.
                    std::vector<float> window_mask_data(size_t(n_pos) * n_pos, std::numeric_limits<float>::lowest());
                    for (int wi = 0; wi < n_pos / 4; wi++) {
                        for (int i = 0; i < 4; i++) {
                            for (int j = 0; j < 4; j++) {
                                window_mask_data[(wi*4 + i) * n_pos + (wi*4 + j)] = 0.0f;
                            }
                        }
                    }
                    ggml_tensor * mask = get_inp_tensor("vit_merger_window_mask");
                    if (mask->type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> mask_fp16(window_mask_data.size());
                        ggml_fp32_to_fp16_row(window_mask_data.data(), mask_fp16.data(), window_mask_data.size());
                        ggml_backend_tensor_set(mask, mask_fp16.data(), 0, ggml_nbytes(mask));
                    } else {
                        set_input_f32("vit_merger_window_mask", window_mask_data);
                    }

                    // ViT merger 2x2 downsample indices
                    auto vit_merger_ds_0 = make_ds_idx(0, 0, half_h, half_w, pos_w);
                    auto vit_merger_ds_1 = make_ds_idx(0, 1, half_h, half_w, pos_w);
                    auto vit_merger_ds_2 = make_ds_idx(1, 0, half_h, half_w, pos_w);
                    auto vit_merger_ds_3 = make_ds_idx(1, 1, half_h, half_w, pos_w);
                    set_input_i32("vit_merger_ds_idx_0", vit_merger_ds_0);
                    set_input_i32("vit_merger_ds_idx_1", vit_merger_ds_1);
                    set_input_i32("vit_merger_ds_idx_2", vit_merger_ds_2);
                    set_input_i32("vit_merger_ds_idx_3", vit_merger_ds_3);
                }

                const int merger_h = is_4x ? pos_h : half_h;
                const int merger_w = is_4x ? pos_w : half_w;
                auto m_ds_0 = make_ds_idx(0, 0, merger_h / 2, merger_w / 2, merger_w);
                auto m_ds_1 = make_ds_idx(0, 1, merger_h / 2, merger_w / 2, merger_w);
                auto m_ds_2 = make_ds_idx(1, 0, merger_h / 2, merger_w / 2, merger_w);
                auto m_ds_3 = make_ds_idx(1, 1, merger_h / 2, merger_w / 2, merger_w);
                set_input_i32("merger_ds_idx_0", m_ds_0);
                set_input_i32("merger_ds_idx_1", m_ds_1);
                set_input_i32("merger_ds_idx_2", m_ds_2);
                set_input_i32("merger_ds_idx_3", m_ds_3);
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                // inspired from siglip:
                //    -> https://huggingface.co/HuggingFaceM4/siglip-so400m-14-980-flash-attn2-navit
                //    -> https://huggingface.co/HuggingFaceM4/siglip-so400m-14-980-flash-attn2-navit/blob/d66538faeba44480d0bfaa42145eef26f9423199/modeling_siglip.py#L316
                std::vector<int32_t> positions(pos_h * pos_w);
                int bucket_coords_h[1024];
                int bucket_coords_w[1024];
                for (int i = 0; i < pos_h; i++){
                    bucket_coords_h[i] = std::floor(70.0*i/pos_h);
                }
                for (int i = 0; i < pos_w; i++){
                    bucket_coords_w[i] = std::floor(70.0*i/pos_w);
                }
                for (int i = 0, id = 0; i < pos_h; i++){
                    for (int j = 0; j < pos_w; j++){
                        positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
                    }
                }
                set_input_i32("positions", positions);

                // inputs for resampler projector
                // set the 2D positions (using float for sinusoidal embedding)
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<float> pos_data(n_pos);
                // dimension H
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = static_cast<float>(i / n_patches_per_col);
                }
                set_input_f32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = static_cast<float>(i % n_patches_per_col);
                }
                set_input_f32("pos_w", pos_data);
                // base frequency omega
                const float base_freq   = 10000.0f;
                const int   n_embd_proj = clip_n_mmproj_embd(ctx);
                std::vector<float> omega(n_embd_proj / 4);
                for (int i = 0; i < n_embd_proj / 4; ++i) {
                    omega[i] = 1.0f / std::pow(base_freq, static_cast<float>(i) / (n_embd_proj / 4));
                }
                set_input_f32("omega", omega);
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_LING3VL:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_GLM5V:
            {
                const int merge_ratio = hparams.n_merge;
                const int pw = image_size_width  / patch_size;
                const int ph = image_size_height / patch_size;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                for (int y = 0; y < ph; y += merge_ratio) {
                    for (int x = 0; x < pw; x += merge_ratio) {
                        for (int dy = 0; dy < 2; dy++) {
                            for (int dx = 0; dx < 2; dx++) {
                                positions[                  ptr] = y + dy;
                                positions[    num_patches + ptr] = x + dx;
                                positions[2 * num_patches + ptr] = y + dy;
                                positions[3 * num_patches + ptr] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_SENSENOVA_U1:
            {
                const int n_patches_per_row = image_size_width / patch_size;
                std::vector<int> pos_data(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i / n_patches_per_row;
                }
                set_input_i32("pos_y", pos_data);
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i % n_patches_per_row;
                }
                set_input_i32("pos_x", pos_data);
            } break;
        case PROJECTOR_TYPE_STEP3VL:
            {
                std::vector<int32_t> pos_data(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i / pos_w;
                }
                set_input_i32("pos_h", pos_data);
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i % pos_w;
                }
                set_input_i32("pos_w", pos_data);
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                const int merge_ratio = hparams.n_merge;
                const int pw = image_size_width  / patch_size;
                const int ph = image_size_height / patch_size;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                // NOTE: same as Qwen-VL, but x and y are swapped
                for (int y = 0; y < ph; y += merge_ratio) {
                    for (int dy = 0; dy < 2; dy++) {
                        for (int x = 0; x < pw; x += merge_ratio) {
                            for (int dx = 0; dx < 2; dx++) {
                                positions[                  ptr] = y + dy;
                                positions[    num_patches + ptr] = x + dx;
                                positions[2 * num_patches + ptr] = y + dy;
                                positions[3 * num_patches + ptr] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_MINIMAX_M3:
            {
                const int n_merge = hparams.n_merge;
                const int gh = image_size_height / patch_size;
                const int gw = image_size_width  / patch_size;
                std::vector<int32_t> pos_h, pos_w;
                pos_h.reserve(gh * gw);
                pos_w.reserve(gh * gw);
                const int blocks_y = gh / n_merge;
                const int blocks_x = gw / n_merge;
                // Patches are consecutive within each spatial merger block.
                for (int block = 0; block < blocks_y * blocks_x; ++block) {
                    const int y0 = (block / blocks_x) * n_merge;
                    const int x0 = (block % blocks_x) * n_merge;
                    for (int patch = 0; patch < n_merge * n_merge; ++patch) {
                        pos_h.push_back(y0 + patch / n_merge);
                        pos_w.push_back(x0 + patch % n_merge);
                    }
                }
                set_input_i32("minimax_pos_h", pos_h);
                set_input_i32("minimax_pos_w", pos_w);
            } break;
        case PROJECTOR_TYPE_DOTS3NOTE_A:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const int n_pos = (imgs.entries.front()->nx + 7) / 8; // 3x stride-2 conv2d
                std::vector<int32_t> positions(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    positions[i] = i;
                }
                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_DOTS3NOTE_V:
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                const int pw = image_size_width / patch_size;
                const int ph = image_size_height / patch_size;
                const int n_pos = ph * pw;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;

                // flat layout: [h, w, h, w] for each patch
                // patches are in raster order (matching conv2d output)
                for (int y = 0; y < ph; y++) {
                    for (int x = 0; x < pw; x++) {
                        positions[          ptr] = y;
                        positions[  n_pos + ptr] = x;
                        positions[2*n_pos + ptr] = y;
                        positions[3*n_pos + ptr] = x;
                        ptr++;
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_MIMOVL:
            {
                const int merge      = hparams.n_merge;        // 2
                const int merge_unit = merge * merge;          // 4
                const int patch      = hparams.patch_size;     // 16
                const int H          = image_size_height / patch;
                const int W          = image_size_width  / patch;
                const int n_pos_full = H * W;
                const int llm_h      = H / merge;
                const int llm_w      = W / merge;
                const int n_units    = llm_h * llm_w;          // n_pos / merge_unit

                // Row-major merge-tile-ordered (h, w) positions
                std::vector<int32_t> pos_h_row(n_pos_full);
                std::vector<int32_t> pos_w_row(n_pos_full);
                {
                    int idx = 0;
                    for (int ty = 0; ty < llm_h; ty++) {
                        for (int tx = 0; tx < llm_w; tx++) {
                            for (int dy = 0; dy < merge; dy++) {
                                for (int dx = 0; dx < merge; dx++) {
                                    pos_h_row[idx] = ty * merge + dy;
                                    pos_w_row[idx] = tx * merge + dx;
                                    idx++;
                                }
                            }
                        }
                    }
                }

                // Col-major merge-unit permutation
                std::vector<float> idx_col(n_units);
                for (int r = 0; r < llm_h; r++) {
                    for (int c = 0; c < llm_w; c++) {
                        int u_row = r * llm_w + c;
                        int u_col = c * llm_h + r;
                        idx_col[u_col] = (float) u_row;
                    }
                }

                // Col-mode positions: permute pos_*_row by idx_col
                std::vector<int32_t> pos_h_col(n_pos_full);
                std::vector<int32_t> pos_w_col(n_pos_full);
                for (int u = 0; u < n_units; u++) {
                    int src = (int) idx_col[u];
                    for (int k = 0; k < merge_unit; k++) {
                        pos_h_col[u * merge_unit + k] = pos_h_row[src * merge_unit + k];
                        pos_w_col[u * merge_unit + k] = pos_w_row[src * merge_unit + k];
                    }
                }

                // Pack into ggml_rope_multi VISION-mode layout. The non-CPU kernels
                // only read slots 0 and 1, so pack h in slot 0, w in slot 1:
                //   positions[0..n_pos)         = h
                //   positions[n_pos..2*n_pos)   = w
                //   positions[2*n_pos..3*n_pos) = 0
                //   positions[3*n_pos..4*n_pos) = 0
                std::vector<int32_t> positions_row(static_cast<size_t>(n_pos_full) * 4, 0);
                std::vector<int32_t> positions_col(static_cast<size_t>(n_pos_full) * 4, 0);
                for (int i = 0; i < n_pos_full; i++) {
                    positions_row[0 * n_pos_full + i] = pos_h_row[i];
                    positions_row[1 * n_pos_full + i] = pos_w_row[i];
                    positions_col[0 * n_pos_full + i] = pos_h_col[i];
                    positions_col[1 * n_pos_full + i] = pos_w_col[i];
                }

                // Banded 1D sliding-window mask
                const int window = hparams.attn_window_size;
                GGML_ASSERT(window > 0);
                std::vector<float> mask(static_cast<size_t>(n_pos_full) * n_pos_full, std::numeric_limits<float>::lowest());
                for (int q = 0; q < n_pos_full; q++) {
                    int lo = std::max(0, q - window);
                    int hi = std::min(n_pos_full - 1, q + window);
                    for (int k = lo; k <= hi; k++) {
                        mask[static_cast<size_t>(q) * n_pos_full + k] = 0.0f;
                    }
                }

                set_input_i32("mimovl_positions_row", positions_row);
                set_input_i32("mimovl_positions_col", positions_col);
                set_input_f32("mimovl_idx_col",       idx_col);
                set_input_f32("mimovl_window_mask", mask);
            } break;
        case PROJECTOR_TYPE_MAGEVL:
            {
                const int cols = image_size_width  / (patch_size * 2);
                const int rows = image_size_height / (patch_size * 2);
                std::vector<int> positions(num_patches * 4, 0);
                int i = 0;
                for (int y = 0; y < rows; ++y) {
                    for (int x = 0; x < cols; ++x) {
                        for (int dy = 0; dy < 2; ++dy) {
                            for (int dx = 0; dx < 2; ++dx, ++i) {
                                positions[    num_patches + i] = y * 2 + dy;
                                positions[2 * num_patches + i] = x * 2 + dx;
                            }
                        }
                    }
                }
                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_LFM3VL:
            {
                // patches in raster-scan order (no interleave before encoder layers)
                const int pw = image_size_width  / patch_size;
                const int ph = image_size_height / patch_size;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                for (int y = 0; y < ph; y++) {
                    for (int x = 0; x < pw; x++) {
                        positions[                  ptr] = y;
                        positions[    num_patches + ptr] = x;
                        positions[2 * num_patches + ptr] = y;
                        positions[3 * num_patches + ptr] = x;
                        ptr++;
                    }
                }
                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_EXAONE4_5:
        case PROJECTOR_TYPE_YOUTUVL:
            {
                // pw * ph = number of tokens output by ViT after apply patch merger
                // ipw * ipw = number of vision token been processed inside ViT
                const bool use_window_attn = ctx->model.proj_type == PROJECTOR_TYPE_YOUTUVL
                    ? !hparams.wa_layer_indexes.empty() : hparams.n_wa_pattern > 0;
                const int merge_ratio = 2;
                const int pw  = image_size_width  / patch_size / merge_ratio;
                const int ph  = image_size_height / patch_size / merge_ratio;
                const int ipw = image_size_width  / patch_size;
                const int iph = image_size_height / patch_size;

                std::vector<int> idx    (ph * pw);
                std::vector<int> inv_idx(ph * pw);

                if (use_window_attn) {
                    const int attn_window_size = hparams.attn_window_size > 0 ? hparams.attn_window_size : 112;
                    const int grid_window = attn_window_size / patch_size / merge_ratio;
                    int dst = 0;
                    // [num_vision_tokens, num_vision_tokens] attention mask tensor
                    std::vector<float> mask(pow(ipw * iph, 2), std::numeric_limits<float>::lowest());
                    int mask_row = 0;

                    for (int y = 0; y < ph; y += grid_window) {
                        for (int x = 0; x < pw; x += grid_window) {
                            const int win_h = std::min(grid_window, ph - y);
                            const int win_w = std::min(grid_window, pw - x);
                            const int dst_0 = dst;
                            // group all tokens belong to the same window togather (to a continue range)
                            for (int dy = 0; dy < win_h; dy++) {
                                for (int dx = 0; dx < win_w; dx++) {
                                    const int src = (y + dy) * pw + (x + dx);
                                    GGML_ASSERT(src < (int)idx.size());
                                    GGML_ASSERT(dst < (int)inv_idx.size());
                                    idx    [src] = dst;
                                    inv_idx[dst] = src;
                                    dst++;
                                }
                            }

                            for (int r=0; r < win_h * win_w * merge_ratio * merge_ratio; r++) {
                                int row_offset = mask_row * (ipw * iph);
                                std::fill(
                                    mask.begin() + row_offset + (dst_0 * merge_ratio * merge_ratio),
                                    mask.begin() + row_offset + (dst   * merge_ratio * merge_ratio),
                                    0.0);
                                mask_row++;
                            }
                        }
                    }

                    set_input_i32("window_idx",     idx);
                    set_input_i32("inv_window_idx", inv_idx);
                    set_input_f32("window_mask",    mask);
                } else {
                    for (int i = 0; i < ph * pw; i++) {
                        idx[i] = i;
                    }
                }

                const int mpow = merge_ratio * merge_ratio;
                std::vector<int> positions(n_pos * 4);

                int ptr = 0;
                for (int y = 0; y < iph; y += merge_ratio) {
                    for (int x = 0; x < ipw; x += merge_ratio) {
                        for (int dy = 0; dy < 2; dy++) {
                            for (int dx = 0; dx < 2; dx++) {
                                auto remap = idx[ptr / mpow];
                                remap = (remap * mpow) + (ptr % mpow);

                                positions[                  remap] = y + dy;
                                positions[    num_patches + remap] = x + dx;
                                positions[2 * num_patches + remap] = y + dy;
                                positions[3 * num_patches + remap] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_KIMIK31:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                // set the 2D positions
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<int> pos_data(n_pos);
                // dimension H
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i / n_patches_per_col;
                }
                set_input_i32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i % n_patches_per_col;
                }
                set_input_i32("pos_w", pos_data);
            } break;
        case PROJECTOR_TYPE_GLM_EDGE:
        {
            // llava and other models
            std::vector<int32_t> positions(n_pos);
            for (int i = 0; i < n_pos; i++) {
                positions[i] = i;
            }
            set_input_i32("positions", positions);
        } break;
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
            {
                // llava and other models
                std::vector<int32_t> positions(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    positions[i] = i;
                }
                set_input_i32("positions", positions);

                // The patches vector is used to get rows to index into the embeds with;
                // we should skip dim 0 only if we have CLS to avoid going out of bounds
                // when retrieving the rows.
                int patch_offset = model.class_embedding ? 1 : 0;
                std::vector<int32_t> patches(num_patches);
                for (int i = 0; i < num_patches; i++) {
                    patches[i] = i + patch_offset;
                }
                set_input_i32("patches", patches);
            } break;
        case PROJECTOR_TYPE_GRANITE_SPEECH:
            {
                const int context_size = model.hparams.audio_chunk_size;
                const int max_pos_emb  = model.hparams.audio_max_pos_emb;

                std::vector<int32_t> dists((size_t) context_size * (size_t) context_size);
                for (int i = 0; i < context_size; i++) {
                    for (int j = 0; j < context_size; j++) {
                        int d = i - j;
                        if (d < -context_size) d = -context_size;
                        if (d >  context_size) d =  context_size;
                        dists[(size_t) i * (size_t) context_size + (size_t) j] = d + max_pos_emb;
                    }
                }
                set_input_i32("attn_dists", dists);

                const int n_frames   = image_size_width;
                const int remainder  = n_frames % context_size;
                if (remainder > 0) {
                    const int num_blocks = (n_frames + context_size - 1) / context_size;
                    std::vector<float> mask((size_t) context_size * (size_t) context_size * (size_t) num_blocks, 0.0f);
                    const float neg_inf = -INFINITY;
                    const size_t last_block_offset = (size_t) (num_blocks - 1) * (size_t) context_size * (size_t) context_size;
                    for (int q = 0; q < context_size; q++) {
                        for (int k = 0; k < context_size; k++) {
                            if (q >= remainder || k >= remainder) {
                                mask[last_block_offset + (size_t) q * (size_t) context_size + (size_t) k] = neg_inf;
                            }
                        }
                    }
                    set_input_f32("attn_mask", mask);
                }
            } break;
        case PROJECTOR_TYPE_GRANITE4_VISION:
            {
                // Granite Vision 4.1 uses precomputed permutation index
                // tensors to express the _win / _unwin / spatial sampling
                // reshapes as ggml_get_rows gathers. The names are set
                // by gather() in models/granite4-vision.cpp.
                const int patch_size  = model.hparams.patch_size;
                const int image_side  = image_size_width / patch_size;
                const int window_side = hparams.downsample_window_side;
                const int query_side  = hparams.downsample_query_side;
                const int n           = image_side / window_side;
                const int new_side    = n * query_side;

                // Builds the raster→window permutation indices for a
                // (side, side) grid split into (n × n) windows of (win × win)
                // tokens each.  dst[w * win*win + p] = source raster index.
                auto make_win_idx = [](int side, int win) {
                    const int nn = side / win;
                    std::vector<int32_t> idx(static_cast<size_t>(side) * side);
                    for (int wy = 0; wy < nn; ++wy) {
                        for (int wx = 0; wx < nn; ++wx) {
                            for (int iy = 0; iy < win; ++iy) {
                                for (int ix = 0; ix < win; ++ix) {
                                    const int w  = wy * nn + wx;
                                    const int p  = iy * win + ix;
                                    const int y  = wy * win + iy;
                                    const int x  = wx * win + ix;
                                    idx[static_cast<size_t>(w) * (win*win) + p] = y * side + x;
                                }
                            }
                        }
                    }
                    return idx;
                };

                auto make_unwin_idx = [&](int side, int win) {
                    const std::vector<int32_t> fwd = make_win_idx(side, win);
                    std::vector<int32_t> inv(fwd.size());
                    for (size_t i = 0; i < fwd.size(); ++i) {
                        inv[fwd[i]] = static_cast<int32_t>(i);
                    }
                    return inv;
                };

                auto make_spatial_idx = [](int side, int offset) {
                    const int off_y = (offset >> 1) & 1;
                    const int off_x = offset & 1;
                    const int new_s = side / 2;
                    std::vector<int32_t> idx(static_cast<size_t>(new_s) * new_s);
                    for (int y = 0; y < new_s; ++y) {
                        for (int x = 0; x < new_s; ++x) {
                            idx[y * new_s + x] = (y * 2 + off_y) * side + (x * 2 + off_x);
                        }
                    }
                    return idx;
                };

                // the same permutation is applied to every tile of the stacked image
                auto upload = [&](const std::string & name, const std::vector<int32_t> & idx) {
                    ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
                    GGML_ASSERT(t);
                    GGML_ASSERT(ggml_nelements(t) % (int64_t) idx.size() == 0);
                    const int n_rep = ggml_nelements(t) / idx.size();
                    std::vector<int32_t> buf;
                    buf.reserve(idx.size() * n_rep);
                    for (int i = 0; i < n_rep; ++i) {
                        buf.insert(buf.end(), idx.begin(), idx.end());
                    }
                    ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
                };

                for (size_t bid = 0; bid < hparams.granite4_vision_layers.size(); ++bid) {
                    const std::string prefix = "g4v_blk" + std::to_string(bid) + "_";
                    upload(prefix + "win_idx",     make_win_idx(image_side, window_side));
                    upload(prefix + "qwin_idx",    make_win_idx(new_side, query_side));
                    upload(prefix + "unwin_idx",   make_unwin_idx(new_side, query_side));
                    const auto spatial_offset = hparams.proj_spatial_offsets[bid];
                    if (spatial_offset >= 0) {
                        upload(prefix + "spatial_idx", make_spatial_idx(image_side,spatial_offset));
                    }
                }
            } break;
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_GEMMA4V:
            {
                // set (col, row) patch positions for learned positional embedding
                const int n_cols = image_size_width / patch_size;
                if (ctx->proj_type() == PROJECTOR_TYPE_GEMMA4UV &&
                        (n_cols > ctx->model.position_embeddings->ne[1] ||
                         image_size_height / patch_size > ctx->model.position_embeddings->ne[1])) {
                    LOG_ERR("%s: image patch grid exceeds the Gemma 4 Unified position table\n", __func__);
                    return false;
                }
                std::vector<int> pos_x(num_patches), pos_y(num_patches);
                for (int i = 0; i < num_patches; i++) {
                    pos_x[i] = i % n_cols;
                    pos_y[i] = i / n_cols;
                }
                set_input_i32("pos_x", pos_x);
                set_input_i32("pos_y", pos_y);
            } break;
        case PROJECTOR_TYPE_DEEPSEEK4V:
        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                std::vector<int32_t> positions(4 * n_pos, 0);
                for (int i = 0; i < n_pos; ++i) {
                    positions[i] = i / pos_w;
                    positions[n_pos + i] = i % pos_w;
                }
                set_input_i32("positions", positions);

                const int merge = hparams.n_merge;
                const int w = CLIP_ALIGN(pos_w, merge) / merge;
                const int h = CLIP_ALIGN(pos_h, merge) / merge;
                // The graph appends START, END, NEWLINE and (on V4) PAD after the image rows.
                const int start = w * h, end = start + 1, newline = start + 2, pad = start + 3;
                std::vector<int32_t> idx;
                if (model.proj_type == PROJECTOR_TYPE_DEEPSEEK41V) {
                    idx.reserve(dsv41_n_block_tokens(w, h));
                    idx.push_back(start);
                    for (int row = 0; row < h; ++row) {
                        for (int col = 0; col < w; ++col) {
                            idx.push_back(row * w + col);
                        }
                        idx.push_back(newline);
                    }
                } else {
                    const int lead_pad = imgs.entries.front()->lead_pad;
                    const auto layout = dsv4_get_block_layout(w, h, lead_pad);
                    idx.reserve(layout.n_out);
                    idx.insert(idx.end(), lead_pad, pad);
                    idx.push_back(start);
                    // V4 interleaves each pair of rows column by column, including their newline.
                    for (int row = 0; row < h; row += 2) {
                        for (int col = 0; col < w; ++col) {
                            idx.push_back(row * w + col);
                            idx.push_back(row + 1 < h ? (row + 1) * w + col : pad);
                        }
                        idx.push_back(newline);
                        idx.push_back(row + 1 < h ? newline : pad);
                    }
                    idx.insert(idx.end(), layout.pad_last, pad);
                }
                idx.push_back(end);
                set_input_i32("layout_idx", idx);
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR:
        case PROJECTOR_TYPE_DEEPSEEKOCR2:
            {
                GGML_ASSERT(pos_w == pos_h);

                const int window = hparams.attn_window_size;
                const int pos = pos_w;
                std::vector<int32_t> rel_pos_indices_local(window * window);
                std::vector<int32_t> rel_pos_indices_global(pos * pos);

                for (int q = 0; q < window; q++) {
                    for (int k = 0; k < window; k++) {
                        rel_pos_indices_local[q * window + k] = q - k + window - 1;
                    }
                }

                for (int q = 0; q < pos; q++) {
                    for (int k = 0; k < pos; k++) {
                        rel_pos_indices_global[q * pos + k] = q - k + pos - 1;
                    }
                }

                set_input_i32("rel_pos_indices_local", rel_pos_indices_local);
                set_input_i32("rel_pos_indices_global", rel_pos_indices_global);
                if (model.proj_type == PROJECTOR_TYPE_DEEPSEEKOCR2) {
                    const int n_image_tokens = num_patches / 16;
                    const int sequence_length = 2 * n_image_tokens;
                    std::vector<float> mask(size_t(sequence_length) * sequence_length);
                    for (int query = 0; query < sequence_length; ++query) {
                        for (int key = 0; key < sequence_length; ++key) {
                            const bool attends = key < n_image_tokens ||
                                (query >= n_image_tokens && key <= query);
                            mask[size_t(query) * sequence_length + key] = attends ? 0.0f : -1e9f;
                        }
                    }
                    set_input_f32("deepseekocr2_mask", mask);
                }
            } break;
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA3NV:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_COHERE2V:
        case PROJECTOR_TYPE_INTERNVL:
        case PROJECTOR_TYPE_NEMOTRON_OMNI:
            {
                const int side = std::sqrt(model.position_embeddings->ne[1]);
                const auto coordinate = [side](int pos, int extent) {
                    const float scale = float(extent) / side;
                    const float x = (pos + 0.5f) / scale - 0.5f;
                    const int floor = std::floor(x);
                    const int first = std::clamp(floor, 0, side - 1);
                    const int second = std::clamp(floor + 1, 0, side - 1);
                    const float frac = std::clamp(x - first, 0.0f, 1.0f);
                    return std::make_tuple(first, second, frac);
                };
                std::vector<int32_t> rows(4 * size_t(num_patches));
                std::array<std::vector<float>, 4> weights;
                for (auto & corner : weights) {
                    corner.resize(num_patches);
                }
                for (int y = 0; y < pos_h; ++y) {
                    const auto [y0, y1, dy] = coordinate(y, pos_h);
                    for (int x = 0; x < pos_w; ++x) {
                        const auto [x0, x1, dx] = coordinate(x, pos_w);
                        const int i = y * pos_w + x;
                        rows[i] = y0 * side + x0;
                        rows[num_patches + i] = y0 * side + x1;
                        rows[2 * num_patches + i] = y1 * side + x0;
                        rows[3 * num_patches + i] = y1 * side + x1;
                        weights[0][i] = (1 - dx) * (1 - dy);
                        weights[1][i] = dx * (1 - dy);
                        weights[2][i] = (1 - dx) * dy;
                        weights[3][i] = dx * dy;
                    }
                }
                set_input_i32("nemotron_omni_positions", rows);
                for (int i = 0; i < 4; ++i) {
                    set_input_f32(string_format("nemotron_omni_weights_%d", i).c_str(), weights[i]);
                }
            } break;
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_HIGGS_AUDIO:
        case PROJECTOR_TYPE_QWEN3A:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_VIBEVOICE_ASR:
        case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_D1OMNI_V:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_MERALION:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_PHI4:
        case PROJECTOR_TYPE_COGVLM:
        case PROJECTOR_TYPE_HUNYUANOCR:
        case PROJECTOR_TYPE_YASA2:
            {
                // do nothing
            } break;
        case PROJECTOR_TYPE_HUNYUANVL:
        case PROJECTOR_TYPE_HY_V4_FLASH:
            {
                // Interpolate the learned 2D position embedding on CPU (with the
                // custom sf=(target+0.1)/n_grid bilinear sampling that the
                // reference implementation uses) and upload it to the graph
                // input declared in clip_graph_hunyuanocr::build().
                GGML_ASSERT(model.position_embeddings != nullptr);
                ggml_tensor * src_t   = model.position_embeddings;
                const int64_t n_embd  = src_t->ne[0];
                const int64_t n_pos   = src_t->ne[1];            // = n_grid * n_grid
                const int     n_grid  = (int)std::lround(std::sqrt((double)n_pos));
                GGML_ASSERT((int64_t)n_grid * n_grid == n_pos);
                const int     out_w   = pos_w;                    // pw
                const int     out_h   = pos_h;                    // ph

                // Keep only the two source rows needed by the current interpolation stripe.
                // The published Flash position table is much larger than the direct weight budget.
                const size_t stripe_elements = size_t(n_grid) * n_embd;
                const size_t stripe_bytes = stripe_elements * sizeof(float);
                std::vector<float> row0(stripe_elements), row1(stripe_elements);
                int cached0 = -1, cached1 = -1;
                const auto fill_row = [&](std::vector<float> & row, int & cached, int y) {
                    if (cached != y) {
                        ggml_backend_tensor_get(src_t, row.data(), size_t(y) * stripe_bytes, stripe_bytes);
                        cached = y;
                    }
                };

                // Output layout matches ggml_new_tensor_2d(F32, n_embd, out_h*out_w):
                //   ne[0] = n_embd (fastest), ne[1] = out_h*out_w
                //   dst[(y*out_w + x) * n_embd + c]
                std::vector<float> dst((size_t)n_embd * out_h * out_w);

                const float sx = (float)(out_w + 0.1f) / (float)n_grid;
                const float sy = (float)(out_h + 0.1f) / (float)n_grid;

                for (int y = 0; y < out_h; ++y) {
                    // Match ggml_compute_forward_upscale_f32 pixel-center
                    // convention (align_corners=False): src_y = (y+0.5)/sy - 0.5.
                    const float fy = ((float)y + 0.5f) / sy - 0.5f;
                    int y0 = (int)std::floor(fy);
                    int y1 = y0 + 1;
                    y0 = std::clamp(y0, 0, n_grid - 1);
                    y1 = std::clamp(y1, 0, n_grid - 1);
                    if (cached1 == y0) {
                        std::swap(cached0, cached1);
                        row0.swap(row1);
                    }
                    fill_row(row0, cached0, y0);
                    if (y1 != y0) {
                        fill_row(row1, cached1, y1);
                    }
                    const float * src0 = row0.data();
                    const float * src1 = y0 == y1 ? src0 : row1.data();
                    float wy1 = std::clamp(fy - (float)y0, 0.0f, 1.0f);
                    const float wy0 = 1.0f - wy1;
                    for (int x = 0; x < out_w; ++x) {
                        const float fx = ((float)x + 0.5f) / sx - 0.5f;
                        int x0 = (int)std::floor(fx);
                        int x1 = x0 + 1;
                        x0 = std::clamp(x0, 0, n_grid - 1);
                        x1 = std::clamp(x1, 0, n_grid - 1);
                        float wx1 = std::clamp(fx - (float)x0, 0.0f, 1.0f);
                        const float wx0 = 1.0f - wx1;

                        const float w00 = wy0 * wx0;
                        const float w01 = wy0 * wx1;
                        const float w10 = wy1 * wx0;
                        const float w11 = wy1 * wx1;

                        const float * s00 = src0 + size_t(x0) * n_embd;
                        const float * s01 = src0 + size_t(x1) * n_embd;
                        const float * s10 = src1 + size_t(x0) * n_embd;
                        const float * s11 = src1 + size_t(x1) * n_embd;
                        float * d         = &dst[((size_t)y * out_w + x) * n_embd];
                        for (int c = 0; c < n_embd; ++c) {
                            d[c] = w00 * s00[c] + w01 * s01[c] + w10 * s10[c] + w11 * s11[c];
                        }
                    }
                }

                set_input_f32("hunyuanvl_pos_embd", dst);
            } break;
        case PROJECTOR_TYPE_LLAMA4:
            {
                // set the 2D positions
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<int> pos_data(num_patches + 1, 0); // +1 for the [CLS] token
                // last pos is always kept 0, it's for CLS
                // dimension H
                for (int i = 0; i < num_patches; i++) {
                    pos_data[i] = (i / n_patches_per_col) + 1;
                }
                set_input_i32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < num_patches; i++) {
                    pos_data[i] = (i % n_patches_per_col) + 1;
                }
                set_input_i32("pos_w", pos_data);
            } break;
        case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
            {
                GGML_ASSERT(transcribe != nullptr);
                std::vector<int32_t> positions(ggml_nelements(get_inp_tensor("positions")));
                std::iota(positions.begin(), positions.end(), 0);
                set_input_i32("positions", positions);
                set_input_f32("inp_norm", transcribe->mel_norm);
                if (ggml_graph_get_tensor(gf, "spk_prev")) {
                    set_input_f32("spk_prev", transcribe->spk_prev);
                }
            } break;
        case PROJECTOR_TYPE_MIMO_AUDIO:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const int n_frames = imgs.entries.front()->nx;
                const int n_pos    = (n_frames - 1) / 2 + 1; // matches conv1(s=1)+conv2(s=2) output length

                std::vector<int32_t> positions(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    positions[i] = i;
                }
                set_input_i32("mimo_audio_positions", positions);

                const int window = hparams.attn_window_size;
                GGML_ASSERT(window > 0);

                const float neg_inf = std::numeric_limits<float>::lowest();
                std::vector<float> full_mask((size_t) n_pos * n_pos);
                std::vector<float> window_mask((size_t) n_pos * n_pos);
                for (int q = 0; q < n_pos; q++) {
                    for (int k = 0; k < n_pos; k++) {
                        const bool causal_ok = k <= q;
                        full_mask[(size_t) q * n_pos + k]   = causal_ok ? 0.0f : neg_inf;
                        window_mask[(size_t) q * n_pos + k] = (causal_ok && (q - k) <= window) ? 0.0f : neg_inf;
                    }
                }
                set_input_f32("mimo_audio_full_mask", full_mask);
                set_input_f32("mimo_audio_window_mask", window_mask);

                // input_local_transformer: block-diagonal mask + in-group positions
                {
                    const int n_pos_ds   = (n_pos - 2) / 2 + 1; // matches downsample conv (k=2,s=2,p=0)
                    const int group_size = hparams.audio_local_group_size;
                    GGML_ASSERT(group_size > 0);
                    const int n_groups = (n_pos_ds + group_size - 1) / group_size;
                    const int n_padded = n_groups * group_size;

                    std::vector<int32_t> local_positions(n_padded);
                    for (int i = 0; i < n_padded; i++) {
                        local_positions[i] = i % group_size;
                    }
                    set_input_i32("mimo_audio_local_positions", local_positions);

                    std::vector<float> local_mask((size_t) n_padded * n_padded);
                    for (int q = 0; q < n_padded; q++) {
                        for (int k = 0; k < n_padded; k++) {
                            const bool same_group = (q / group_size) == (k / group_size);
                            local_mask[(size_t) q * n_padded + k] = same_group ? 0.0f : neg_inf;
                        }
                    }
                    set_input_f32("mimo_audio_local_mask", local_mask);
                }
            } break;
        case PROJECTOR_TYPE_PARAKEET:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                struct ggml_tensor * attn_mask = ggml_graph_get_tensor(gf, "attn_mask");
                const int n_q = attn_mask->ne[1];
                const int n_k = attn_mask->ne[0];
                const int n_frames = imgs.entries.front()->nx;
                const int n_tokens_real = (n_frames + hparams.audio_subsampling_factor-1) / hparams.audio_subsampling_factor;
                const float mask_value  = -1e30f;

                std::vector<float> mask_data(n_q * n_k);
                if (n_k == n_q) {
                    // full attention: mask keys that are padding
                    for (int q = 0; q < n_q; ++q) {
                        for (int k = 0; k < n_k; ++k) {
                            mask_data[q * n_k + k] = (k >= n_tokens_real) ? mask_value : 0.0f;
                        }
                    }
                } else {
                    // local attention: mask keys outside the valid window
                    const int att_left = n_k / 2;
                    for (int q = 0; q < n_q; ++q) {
                        for (int k = 0; k < n_k; ++k) {
                            const int key = q - att_left + k;
                            mask_data[q * n_k + k] = (key >= 0 && key < n_tokens_real) ? 0.0f : mask_value;
                        }
                    }
                }
                set_input_f32(attn_mask->name, mask_data);

                // local attention skew mask: zeroes out the probs that were
                // computed for keys outside the valid sliding window.
                if (struct ggml_tensor * local_mask = ggml_graph_get_tensor(gf, "local_mask")) {
                    const int lm_k = local_mask->ne[0];
                    const int lm_q = local_mask->ne[1];
                    const int window_size = lm_k - lm_q + 1;
                    std::vector<float> lm_data(lm_q * lm_k);
                    for (int q = 0; q < lm_q; ++q) {
                        for (int k = 0; k < lm_k; ++k) {
                            const int rel = k - q;
                            lm_data[q * lm_k + k] = (rel >= 0 && rel < window_size) ? 1.0f : 0.0f;
                        }
                    }
                    set_input_f32(local_mask->name, lm_data);
                }

                // Generate rotation frequencies for relative positional encoding.
                {
                    const int n_state     = hparams.n_embd;
                    const int d_half      = n_state / 2;
                    const float log_10000 = logf(10000.0f);
                    std::vector<float> freqs(d_half);
                    for (int k = 0; k < d_half; ++k) {
                        freqs[k] = expf(-(float(k * 2) * log_10000 / float(n_state)));
                    }
                    set_input_f32("pos_freqs", freqs);
                }

                // Generate relative positional distance values which scaled by
                // the frequency to produce the angles for sin/cos.
                {
                    // window_size is only known after graph construction since it depends on
                    // n_time from the conv output, so we read it back from the graph tensor.
                    struct ggml_tensor * rel_pos = ggml_graph_get_tensor(gf, "rel_positions");
                    const int window_size = rel_pos->ne[1];
                    std::vector<float> pos(window_size);
                    // local attention: window is fixed at [att_left, att_right]
                    // full attention: window covers the full sequence, centered
                    if (ggml_graph_get_tensor(gf, "local_mask")) {
                        const int att_left = window_size / 2;
                        for (int t = 0; t < window_size; ++t) {
                            pos[t] = float(att_left - t);
                        }
                    } else {
                        const int n_time = (window_size + 1) / 2;
                        for (int t = 0; t < window_size; ++t) {
                            pos[t] = float(n_time - 1 - t);
                        }
                    }
                    set_input_f32(rel_pos->name, pos);
                }
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const auto & img0 = imgs.entries.front();
                // Compute n_pos matching SSCP output: two stride-2 convs
                int n_pos = img0->nx;
                for (int i = 0; i < 2; i++) { n_pos = (n_pos - 1) / 2 + 1; }

                // Chunked local attention: blocked causal mask and RPE
                const int chunk_size   = 12;
                const int max_past     = 12;
                const int context_size = chunk_size + max_past;
                const int num_blocks   = (n_pos + chunk_size - 1) / chunk_size;

                // Blocked causal attention mask: [context_size, chunk_size, num_blocks]
                {
                    std::vector<float> mask(context_size * chunk_size * num_blocks, -1e9f);
                    for (int b = 0; b < num_blocks; b++) {
                        for (int q = 0; q < chunk_size; q++) {
                            int gq = b * chunk_size + q;
                            for (int k = 0; k < context_size; k++) {
                                int gk = b * chunk_size - max_past + k;
                                if (gq < n_pos && gk >= 0 && gk < n_pos && gk <= gq && (gq - gk) < max_past) {
                                    mask[k + q * context_size + b * context_size * chunk_size] = 0.0f;
                                }
                            }
                        }
                    }
                    set_input_f32("kq_mask", mask);
                }

                // Sinusoidal RPE: 13 positions [12, 11, ..., 0]
                {
                    const int n_embd = ctx->model.hparams.n_embd;
                    const int num_timescales = n_embd / 2;
                    const float log_timescale_increment = logf(10000.0f) / std::max(num_timescales - 1, 1);
                    const int rpe_len = max_past + 1;
                    std::vector<float> pos_emb(n_embd * rpe_len, 0.0f);
                    for (int p = 0; p < rpe_len; p++) {
                        float position = (float)(max_past - p);
                        for (int i = 0; i < num_timescales; i++) {
                            float inv_ts = expf(-(float)i * log_timescale_increment);
                            float scaled = position * inv_ts;
                            pos_emb[p * n_embd + i]                 = sinf(scaled);
                            pos_emb[p * n_embd + i + num_timescales] = cosf(scaled);
                        }
                    }
                    set_input_f32("pos_emb", pos_emb);
                }
            } break;
        case PROJECTOR_TYPE_LFM3A:
            {
                if (!ggml_graph_get_tensor(gf, "lfm3a_mask")) {
                    break;
                }
                const int n_audio = clip_n_output_tokens(ctx, imgs.entries.front().get());
                const int prefix = hparams.attn_window_size - 1;
                const int n_kv = prefix + n_audio;
                std::vector<int32_t> positions(n_audio);
                std::vector<float> mask(size_t(n_kv) * n_audio, -INFINITY);
                for (int q = 0; q < n_audio; ++q) {
                    positions[q] = q;
                    auto * row = mask.data() + size_t(q) * n_kv;
                    std::fill(row + std::max(q, prefix), row + q + prefix + 1, 0.0f);
                }
                set_input_i32("positions", positions);
                set_input_f32("lfm3a_mask", mask);
            } break;
        case PROJECTOR_TYPE_D1OMNI_A:
        case PROJECTOR_TYPE_LFM2A:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const auto n_frames = clip_n_output_tokens(ctx, imgs.entries.front().get());

                auto d_model = 512;
                auto seq_len = n_frames * 2 - 1;
                std::vector<float> pos_emb(d_model*seq_len);
                std::vector<double> inv_freq(d_model / 2);
                for (size_t i = 0; i < inv_freq.size(); ++i) {
                    inv_freq[i] = std::exp(-(std::log(10000.0) / (float)d_model) * (2.0f * (float)(i)));
                }
                for (int64_t pos = 0; pos < seq_len; ++pos) {
                    for (size_t i = 0; i < inv_freq.size(); ++i) {
                        const float ang = (n_frames - pos - 1) * inv_freq[i];
                        pos_emb[pos*d_model + 2*i + 0] = sinf(ang);  // even
                        pos_emb[pos*d_model + 2*i + 1] = cosf(ang);  // odd
                    }
                }
                set_input_f32("pos_emb", pos_emb);
            } break;
        default:
            GGML_ABORT("Unknown projector type");
    }

    // ggml_backend_cpu_set_n_threads(ctx->backend_cpu, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
        }
    }

    auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    if (ctx->ssd_stream) {
        ggml_backend_sched_ssd_copy_stats copies {};
        ggml_backend_sched_ssd_copy_stats_get(ctx->sched.get(), &copies);
        LOG_DBG("%s: SSD projector GPU copies=%" PRIu64 ", bytes=%" PRIu64 ", readahead=%" PRIu64 "\n",
            __func__, copies.dense_tensors, copies.dense_bytes, copies.dense_readahead);
    }

    if (transcribe) {
        auto * chunk = ggml_graph_get_tensor(gf, "spk_chunk");
        auto * preds = ggml_graph_get_tensor(gf, "spk_preds");
        GGML_ASSERT(chunk && preds);
        transcribe->spk_chunk.resize(ggml_nelements(chunk));
        transcribe->spk_preds.resize(ggml_nelements(preds));
        ggml_backend_tensor_get(chunk, transcribe->spk_chunk.data(), 0, ggml_nbytes(chunk));
        ggml_backend_tensor_get(preds, transcribe->spk_preds.data(), 0, ggml_nbytes(preds));
    }

    if (voxtral) {
        auto * tail = ggml_graph_get_tensor(gf, "out_stem_tail");
        GGML_ASSERT(tail && ggml_nelements(tail) == int64_t(voxtral->stem_tail.size()));
        ggml_backend_tensor_get(tail, voxtral->stem_tail.data(), 0, ggml_nbytes(tail));
        const int n_new = (image_size_width - 2) / 2;
        for (int i = 0; i < n_new; ++i) {
            const int32_t pos = voxtral->n_past + i;
            voxtral->slot_pos[pos % voxtral->n_ctx] = pos;
        }
        voxtral->n_past += n_new;
    }

    // the last node is the embedding tensor
    ggml_tensor * embeddings = ggml_graph_node(gf, -1);

    // sanity check (only support batch size of 1 for now)
    const int n_tokens_out = embeddings->ne[1];
    const int expected_n_tokens_out = clip_n_output_tokens(ctx, imgs.entries[0].get());
    if (n_tokens_out != expected_n_tokens_out) {
        LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
        GGML_ABORT("Invalid number of output tokens");
    }

    // copy the embeddings to the location passed by the user
    if (vec != nullptr) {
        ggml_backend_tensor_get(embeddings, vec, 0, ggml_nbytes(embeddings));
    }

    // Debug: dump final embeddings if MTMD_DEBUG_EMBEDDINGS is set
    if (ctx->debug_output_embeddings) {
        const int64_t n_embd = embeddings->ne[0];
        const int64_t n_tokens = embeddings->ne[1];
        std::vector<float> emb_data(n_embd * n_tokens);
        ggml_backend_tensor_get(embeddings, emb_data.data(), 0, ggml_nbytes(embeddings));

        LOG_INF("\n=== MTMD_DEBUG_EMBEDDINGS ===\n");
        LOG_INF("Shape: [%lld, %lld]\n", (long long)n_embd, (long long)n_tokens);

        // Print first few values of first token
        LOG_INF("Token 0 (first 16 values): ");
        for (int i = 0; i < std::min((int64_t)16, n_embd); i++) {
            LOG_INF("%.6f ", emb_data[i]);
        }
        LOG_INF("\n");

        // Print last few values of first token
        if (n_embd > 16) {
            LOG_INF("Token 0 (last 16 values):  ");
            for (int64_t i = n_embd - 16; i < n_embd; i++) {
                LOG_INF("%.6f ", emb_data[i]);
            }
            LOG_INF("\n");
        }

        // Compute and print statistics
        float sum = 0.0f, sum_sq = 0.0f, min_val = emb_data[0], max_val = emb_data[0];
        for (size_t i = 0; i < emb_data.size(); i++) {
            sum += emb_data[i];
            sum_sq += emb_data[i] * emb_data[i];
            min_val = std::min(min_val, emb_data[i]);
            max_val = std::max(max_val, emb_data[i]);
        }
        float mean = sum / emb_data.size();
        float variance = (sum_sq / emb_data.size()) - (mean * mean);
        LOG_INF("Stats: mean=%.6f, std=%.6f, min=%.6f, max=%.6f, sum=%.6f\n",
                mean, sqrtf(variance), min_val, max_val, sum);
        LOG_INF("=== END MTMD_DEBUG_EMBEDDINGS ===\n\n");
    }

    return true;
}

clip_voxtral_rt_state * clip_voxtral_rt_state_init(clip_ctx * ctx, int max_frames) {
    if (ctx->proj_type() != PROJECTOR_TYPE_VOXTRAL_RT || max_frames <= 0 ||
        max_frames > (ctx->model.hparams.warmup_audio_size - 2) / 2) {
        return nullptr;
    }
    const auto & hp = ctx->model.hparams;
    const int64_t d_head = hp.n_embd_head > 0 ? hp.n_embd_head : hp.n_embd / hp.n_head;
    const int64_t n_embd_kv = d_head * hp.n_head_kv;

    auto state = std::make_unique<clip_voxtral_rt_state>();
    state->n_ctx = hp.attn_window_size + max_frames;
    state->slot_pos.assign(state->n_ctx, -1);
    state->stem_tail.assign(hp.n_embd, 0.0f);
    state->ctx_data.reset(ggml_init({ggml_tensor_overhead() * 2 * size_t(hp.n_layer), nullptr, true}));
    if (!state->ctx_data) {
        return nullptr;
    }
    for (int il = 0; il < hp.n_layer; ++il) {
        auto * k = ggml_new_tensor_2d(state->ctx_data.get(), GGML_TYPE_F16, n_embd_kv, state->n_ctx);
        auto * v = ggml_new_tensor_2d(state->ctx_data.get(), GGML_TYPE_F16, n_embd_kv, state->n_ctx);
        ggml_format_name(k, "enc_state_k_%d", il);
        ggml_format_name(v, "enc_state_v_%d", il);
        state->k.push_back(k);
        state->v.push_back(v);
    }
    state->buffer.reset(ggml_backend_alloc_ctx_tensors(state->ctx_data.get(), ctx->backend));
    if (!state->buffer) {
        LOG_ERR("%s: failed to allocate the audio encoder cache\n", __func__);
        return nullptr;
    }
    ggml_backend_buffer_clear(state->buffer.get(), 0);
    return state.release();
}

void clip_voxtral_rt_state_free(clip_voxtral_rt_state * state) {
    delete state;
}

bool clip_voxtral_rt_encode(clip_ctx * ctx, int n_threads, const clip_image_f32_batch & batch,
                            clip_voxtral_rt_state & state, float * output) {
    if (ctx->proj_type() != PROJECTOR_TYPE_VOXTRAL_RT || !batch.is_audio || batch.entries.size() != 1) {
        return false;
    }
    const auto & img = *batch.entries.front();
    const auto & hp = ctx->model.hparams;
    const int n_new = (img.nx - 2) / 2;
    if (img.nx < 4 || img.nx % 2 != 0 || img.ny != hp.n_mel_bins ||
        img.buf.size() != size_t(img.nx) * img.ny || n_new % hp.proj_stack_factor != 0 ||
        n_new > state.n_ctx - hp.attn_window_size || state.n_past > INT32_MAX - n_new) {
        return false;
    }
    return clip_encode_graph(ctx, n_threads, batch, output, nullptr, &state);
}

bool clip_image_batch_encode(clip_ctx * ctx, int n_threads, const clip_image_f32_batch * imgs, float * vec) {
    if (ctx->proj_type() == PROJECTOR_TYPE_VOXTRAL_RT) {
        LOG_ERR("%s: Voxtral Realtime requires an audio stream\n", __func__);
        return false;
    }
    if (ctx->proj_type() != PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE) {
        return clip_encode_graph(ctx, n_threads, *imgs, vec, nullptr);
    }
    if (imgs->entries.size() != 1 || !imgs->is_audio) {
        return false;
    }
    return clip_graph_nemotron_transcribe::encode_windows(ctx->model, *imgs->entries.front(), clip_n_mmproj_embd(ctx), vec,
        [&](const clip_image_f32_batch & window, clip_transcribe_state & state, float * output) {
            return clip_encode_graph(ctx, n_threads, window, output, &state);
        });
}

int clip_n_mmproj_embd(const struct clip_ctx * ctx) {
    switch (ctx->model.proj_type) {
        case PROJECTOR_TYPE_CHATTERBOX:
        case PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN:
            return ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_LDP:
            return ctx->model.mm_model_block_1_block_2_1_b->ne[0];
        case PROJECTOR_TYPE_LDPV2:
            return ctx->model.mm_model_peg_0_b->ne[0];
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_PHI4:
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
        case PROJECTOR_TYPE_DOTS3NOTE_A:
        case PROJECTOR_TYPE_DOTS3NOTE_V:
        case PROJECTOR_TYPE_DOTS_OCR:
        case PROJECTOR_TYPE_COHERE2V:
        case PROJECTOR_TYPE_INKLING2V:
        case PROJECTOR_TYPE_MUSE_GLIMMER:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_MLP_NORM:
            return ctx->model.mm_3_b->ne[0];
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            return ctx->model.mm_ffn_down_w->ne[1];
        case PROJECTOR_TYPE_MINICPMV:
            return ctx->model.mm_model_proj->ne[0];
        case PROJECTOR_TYPE_GLM_EDGE:
            return ctx->model.mm_model_mlp_3_w->ne[1];
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_MIMOVL:
            return ctx->model.mm_1_w->ne[1];
        case PROJECTOR_TYPE_MAGEVL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_LFM3VL:
        case PROJECTOR_TYPE_EXAONE4_5:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_YOUTUVL:
        case PROJECTOR_TYPE_LING3VL:
            return ctx->model.mm_1_b->ne[0];
        case PROJECTOR_TYPE_QWEN3VL:
            // main path + deepstack paths
            return ctx->model.mm_1_b->ne[0] * (1 + ctx->model.n_deepstack_layers);
        case PROJECTOR_TYPE_STEP3VL:
            return ctx->model.mm_model_proj->ne[1];
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA3NV:
            return ctx->model.mm_input_proj_w->ne[0];
        case PROJECTOR_TYPE_GEMMA4UA:
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_GEMMA4V:
            return ctx->model.mm_input_proj_w->ne[1];
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
            return ctx->model.mm_fc_w->ne[1];
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_VOXTRAL_RT:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
        case PROJECTOR_TYPE_HIGGS_AUDIO:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_MERALION:
            return ctx->model.mm_3_w->ne[1]; // out_proj output dim
        case PROJECTOR_TYPE_INTERNVL:
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
        case PROJECTOR_TYPE_NEMOTRON_OMNI:
            return ctx->model.mm_3_w->ne[1];
        case PROJECTOR_TYPE_LLAMA4:
            return ctx->model.mm_model_proj->ne[1];
        case PROJECTOR_TYPE_QWEN2A:
            return ctx->model.mm_fc_w->ne[1];
        case PROJECTOR_TYPE_QWEN3A:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_VIBEVOICE_ASR:
            return ctx->model.mm_1_w->ne[1];
        case PROJECTOR_TYPE_GRANITE_SPEECH:
            return ctx->model.qf_proj_blocks[0].qf_proj_linear_w->ne[1];
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_D1OMNI_V:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_KIMIK31:
        case PROJECTOR_TYPE_YASA2:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_HUNYUANOCR:
        case PROJECTOR_TYPE_HUNYUANVL:
            return ctx->model.mm_model_proj->ne[1];
        case PROJECTOR_TYPE_HY_V4_FLASH:
            return ctx->model.mm_1_w->ne[3];
        case PROJECTOR_TYPE_MINIMAX_M3:
            return ctx->model.mm_merger_fc2_w->ne[1];
        case PROJECTOR_TYPE_COGVLM:
            return ctx->model.mm_4h_to_h_w->ne[1];
        case PROJECTOR_TYPE_GRANITE4_VISION:
            return ctx->model.qf_proj_blocks.size() * ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_DEEPSEEK4V:
        case PROJECTOR_TYPE_DEEPSEEK41V:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_DEEPSEEKOCR:
        case PROJECTOR_TYPE_DEEPSEEKOCR2:
            return ctx->model.mm_fc_w->ne[1];
        case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
            return ctx->model.mm_fc_w->ne[1];
        case PROJECTOR_TYPE_MIMO_AUDIO:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_PARAKEET:
            return ctx->model.mm_1_w->ne[1];
        case PROJECTOR_TYPE_D1OMNI_A:
        case PROJECTOR_TYPE_LFM3A:
            return ctx->model.mm_3_w->ne[1];
        case PROJECTOR_TYPE_LFM3A_GEN:
        case PROJECTOR_TYPE_VOXCPM2_GEN:
            return ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_LFM2A:
            return ctx->model.position_embeddings->ne[0];
        case PROJECTOR_TYPE_POCKETTTS_GEN:
        case PROJECTOR_TYPE_MOSHI:
        case PROJECTOR_TYPE_MOSHI_GEN:
        case PROJECTOR_TYPE_QWEN3TTS_GEN:
        case PROJECTOR_TYPE_FISH_S2_GEN:
        case PROJECTOR_TYPE_DRAMA3_GEN:
        case PROJECTOR_TYPE_ZONOS3_GEN:
        case PROJECTOR_TYPE_GEMMA4A:
            return ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_SENSENOVA_U1:
            return ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_GLM5V:
            return ctx->model.mm_ffn_down_w->ne[1];
        default:
            GGML_ABORT("Unknown projector type");
    }
}

int clip_is_minicpmv(const struct clip_ctx * ctx) {
    // TODO: remove this function
    if (ctx->proj_type() == PROJECTOR_TYPE_MINICPMV) {
        return ctx->model.hparams.minicpmv_version;
    }
    return 0;
}

bool clip_is_glm(const struct clip_ctx * ctx) {
    // TODO: remove this function
    return ctx->proj_type() == PROJECTOR_TYPE_GLM_EDGE;
}

bool clip_is_llava(const struct clip_ctx * ctx) {
    return ctx->model.hparams.has_llava_projector;
}

bool clip_has_vision_encoder(const struct clip_ctx * ctx) {
    return ctx->model.modality == CLIP_MODALITY_VISION;
}

bool clip_has_audio_encoder(const struct clip_ctx * ctx) {
    return ctx->model.modality == CLIP_MODALITY_AUDIO;
}

bool clip_has_whisper_encoder(const struct clip_ctx * ctx) {
    switch (ctx->proj_type()) {
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_HIGGS_AUDIO:
        case PROJECTOR_TYPE_QWEN3A:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_MERALION:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            return true;
        default:
            return false;
    }
}

bool clip_encode_float_image (struct clip_ctx * ctx, int n_threads, float * img, int h, int w, float * vec) {
    clip_image_f32 clip_img;
    clip_img.buf.resize(h * w * 3);
    for (int i = 0; i < h*w*3; i++)
    {
        clip_img.buf[i] = img[i];
    }
    clip_img.nx = w;
    clip_img.ny = h;
    clip_image_encode(ctx, n_threads, &clip_img, vec);
    return true;
}

//
// API used internally with mtmd
//

projector_type clip_get_projector_type(const struct clip_ctx * ctx) {
    return ctx->proj_type();
}

void clip_image_f32_batch_add_mel(struct clip_image_f32_batch * batch, int n_mel, int n_frames, float * mel) {
    clip_image_f32 * audio = new clip_image_f32;
    audio->nx = n_frames;
    audio->ny = n_mel;
    audio->buf.resize(n_frames * n_mel);
    std::memcpy(audio->buf.data(), mel, n_frames * n_mel * sizeof(float));

    batch->entries.push_back(clip_image_f32_ptr(audio));
    batch->is_audio = true;
}

const clip_hparams * clip_get_hparams(const struct clip_ctx * ctx) {
    return &ctx->model.hparams;
}

int32_t clip_get_n_deepstack_layers(const struct clip_ctx * ctx) {
    return ctx->model.n_deepstack_layers;
}

//
// API for debugging
//

void clip_set_debug_output_embeddings(clip_ctx * ctx, bool enable) {
    ctx->debug_output_embeddings = enable;
}
