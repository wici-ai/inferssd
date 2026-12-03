// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml-cpu/ssd/inkling-resident.h"
#include "ggml-impl.h"

#include <array>
#include <utility>

namespace inkling_resident {
struct window;
inline thread_local window * active = nullptr;

struct window {
    struct mapped {
        inkling_resident_layer       layer{};
        ggml_backend_buffer_t        buffer = nullptr;
        std::array<ggml_tensor *, 3> weights{};
    };

    ggml_backend_t             metal = nullptr;
    ggml_backend_sched_t       sched = nullptr;
    ssd_cpu_sink *             sink  = nullptr;
    inkling_release_fn         close = nullptr;
    std::vector<mapped>        layers;
    std::vector<ggml_tensor *> bound;
    // A callback can enter another context on this thread during graph execution.
    window *                   previous  = std::exchange(active, nullptr);
    bool                       submitted = false;

    bool find_metal(ggml_backend_sched_t s) {
        auto * reg = ggml_backend_reg_by_name("MTL");
        if (!reg) {
            return false;
        }
        using supports_fn = bool (*)(ggml_backend_dev_t);
        auto supports = (supports_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_supports_inkling_resident");
        if (!supports) {
            return false;
        }
        for (int i = 0; i < ggml_backend_sched_get_n_backends(s); ++i) {
            auto * b = ggml_backend_sched_get_backend(s, i);
            auto * dev = ggml_backend_get_device(b);
            if (ggml_backend_dev_backend_reg(dev) == reg && supports(dev)) {
                metal = b;
                break;
            }
        }
        return metal != nullptr;
    }

    bool begin(ggml_backend_sched_t s, llama_ssd_executor_group & group) {
        if (group.executors.size() != 1) {
            return false;
        }
        auto & rt = *group.executors.front();
        if (!rt.sink || !rt.cpu_reg) {
            return false;
        }
        // The indexed kernels support a Q8_K input and a Q8_0 intermediate for
        // these expert triples. Validate every physical layer before borrowing.
        const auto & layout = *rt.layout.abi();
        if (layout.latent % 256 || layout.hidden % 32) {
            return false;
        }
        for (int i = 0; i < layout.n_formats; ++i) {
            const auto & f  = layout.formats[i].role;
            const int    up = f[0].type, down = f[2].type;
            if (f[1].type != up || (down != GGML_TYPE_Q2_0 && down != GGML_TYPE_IQ4_NL) ||
                (up != GGML_TYPE_IQ1_S && up != GGML_TYPE_IQ2_XXS && up != GGML_TYPE_IQ2_S && up != GGML_TYPE_IQ3_XXS &&
                 up != GGML_TYPE_IQ3_S && up != GGML_TYPE_IQ2_XS)) {
                return false;
            }
        }
        auto open = (inkling_acquire_fn) ggml_backend_reg_get_proc_address(rt.cpu_reg, "ssd_inkling_resident_acquire");
        close     = (inkling_release_fn) ggml_backend_reg_get_proc_address(rt.cpu_reg, "ssd_inkling_resident_release");
        if (!open || !close) {
            return false;
        }
        using map_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
        auto * reg   = ggml_backend_dev_backend_reg(ggml_backend_get_device(metal));
        auto   map   = (map_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_buffer_from_host_ptr");
        if (!map) {
            return false;
        }
        std::vector<inkling_resident_layer> spans(rt.layout.abi()->n_layers);
        if (!open(rt.sink, spans.data(), spans.size())) {
            return false;
        }
        sink  = rt.sink;
        sched = s;
        auto get =
            (inkling_get_buffer_fn) ggml_backend_reg_get_proc_address(rt.cpu_reg, "ssd_inkling_resident_get_buffer");
        if (!get) {
            finish();
            return false;
        }
        layers.reserve(spans.size());
        bound.reserve(3 * spans.size());
        for (const auto & span : spans) {
            auto * buffer = get(sink, ggml_backend_get_device(metal), span.base, span.bytes, map);
            if (!buffer) {
                finish();
                return false;
            }
            layers.push_back({ span, buffer, {} });
        }
        active = this;
        return true;
    }

    mapped * find(int id) {
        for (auto & l : layers) {
            if (l.layer.id == id) {
                return &l;
            }
        }
        return nullptr;
    }

    static std::string name(int id, int role) {
        return "inkling_resident_role_" + std::to_string(id) + "_" + std::to_string(role);
    }

    bool bind(mapped & m, int role, ggml_tensor * w) {
        if (!w || w->type != m.layer.type[role] || w->ne[0] != m.layer.columns[role] ||
            w->ne[1] != m.layer.rows[role] || w->ne[2] != m.layer.experts || w->nb[2] != m.layer.stride ||
            uint32_t(w->op_params[0]) != m.layer.prefix[role] || uint32_t(w->op_params[1]) != m.layer.step[role]) {
            return false;
        }
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(m.buffer));
        if (ggml_backend_tensor_alloc(m.buffer, w, base + m.layer.role_offset[role]) != GGML_STATUS_SUCCESS) {
            return false;
        }
        bound.push_back(w);
        m.weights[role] = w;
        return true;
    }

    ggml_tensor * weight(ggml_context * ctx, int id, int role) {
        auto * m = find(id);
        GGML_ASSERT(m);
        if (m->weights[role]) {
            return m->weights[role];
        }
        const auto & l  = m->layer;
        auto *       w  = ggml_new_tensor_3d(ctx, ggml_type(l.type[role]), l.columns[role], l.rows[role], l.experts);
        w->nb[2]        = l.stride;
        w->nb[3]        = l.stride * l.experts;
        w->op_params[0] = l.prefix[role];
        w->op_params[1] = l.step[role];
        ggml_set_name(w, name(id, role).c_str());
        GGML_ASSERT(bind(*m, role, w));
        ggml_backend_sched_set_tensor_backend(sched, w, metal);
        return w;
    }

    bool restore(ggml_cgraph * graph) {
        // These graph leaves retain only shape and checked offset parameters between tokens.
        for (auto & m : layers) {
            for (int r = 0; r < 3; ++r) {
                if (!bind(m, r, ggml_graph_get_tensor(graph, name(m.layer.id, r).c_str()))) {
                    unbind();
                    return false;
                }
            }
        }
        return true;
    }

    void unbind() {
        for (auto * w : bound) {
            w->buffer = nullptr;
            w->data   = nullptr;
        }
        bound.clear();
        for (auto & m : layers) {
            m.weights = {};
        }
    }

    void finish() {
        if (submitted) {
            ggml_backend_sched_synchronize(sched);
            submitted = false;
        }
        unbind();
        layers.clear();
        if (sink) {
            close(sink);
            sink = nullptr;
        }
        if (active == this) {
            active = nullptr;
        }
    }

    window()                           = default;
    window(const window &)             = delete;
    window & operator=(const window &) = delete;

    ~window() {
        finish();
        active = previous;
    }
};

inline ggml_tensor * projection(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) {
    auto * p         = ggml_mul_mat_id(ctx, w, x, ids);
    p->op_params[8]  = GGML_METAL_INKLING_RESIDENT_PROJECTION;
    p->op_params[9]  = w->op_params[0];
    p->op_params[10] = w->op_params[1];
    ggml_backend_sched_set_tensor_backend(active->sched, p, active->metal);
    return p;
}
}  // namespace inkling_resident
