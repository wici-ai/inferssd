#include "dense-homes.h"
#include "llama-direct-transfer.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/gpu/shared-memory.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>

namespace {

enum class direct_io_status {
    ok,
    unsupported,
    io_error,
};

bool find_mapped_file_span(
        const std::vector<llama_dense_homes::file> & files,
        const void * host_data,
        size_t nbytes,
        size_t & file_idx_out,
        size_t & file_offs_out) {
    if (!host_data || nbytes == 0) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(host_data);
    for (size_t i = 0; i < files.size(); ++i) {
        const auto & f = files[i];
        if (!f.base || nbytes > f.bytes || f.path.empty()) {
            continue;
        }
        const uintptr_t b = reinterpret_cast<uintptr_t>(f.base);
        if (p >= b && (p - b) <= (f.bytes - nbytes)) {
            file_idx_out  = i;
            file_offs_out = size_t(p - b);
            return true;
        }
    }
    return false;
}

bool check_direct_handles(
        const std::vector<std::unique_ptr<llama_file>> & handles,
        const std::vector<bool> & used,
        size_t & max_alignment) {
    max_alignment = 1;
    bool any = false;
    for (size_t i = 0; i < used.size(); ++i) {
        if (!used[i]) {
            continue;
        }
        if (i >= handles.size() || !handles[i]) {
            return false;
        }
        const size_t align = handles[i]->read_alignment();
        if (!handles[i]->has_direct_io() || !handles[i]->supports_concurrent_read() ||
                align == 0 || (align & (align - 1)) != 0) {
            return false;
        }
        max_alignment = std::max(max_alignment, align);
        any = true;
    }
    return any;
}

direct_io_status read_direct_spans_to_host(
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_host_span> & spans,
        size_t max_alignment,
        const char * tag) {
    try {
        (void) llama_direct_read_to_host(files, spans, max_alignment, tag);
        return direct_io_status::ok;
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: parallel direct read failed: %s\n", tag, e.what());
        return direct_io_status::io_error;
    } catch (...) {
        LLAMA_LOG_WARN("%s: parallel direct read failed\n", tag);
        return direct_io_status::io_error;
    }
}

direct_io_status upload_direct_spans_to_device(
        ggml_backend_dev_t dev,
        ggml_backend_t caller_backend,
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_device_span> & raw_spans,
        size_t max_alignment) {
    if (raw_spans.empty()) {
        return direct_io_status::ok;
    }

    size_t total_bytes = 0;
    for (const auto & s : raw_spans) {
        total_bytes += s.len;
    }
    if (total_bytes == 0) {
        return direct_io_status::ok;
    }

    const size_t chunk_bytes       = std::min<size_t>(LLAMA_DIRECT_UPLOAD_CHUNK_BYTES, total_bytes);
    const size_t slot_usable_bytes = llama_direct_upload_slot_usable_bytes(chunk_bytes, max_alignment);
    const size_t slot_alloc_bytes  = slot_usable_bytes + max_alignment;
    const size_t est_chunks        = (total_bytes + chunk_bytes - 1) / chunk_bytes;
    const size_t want_slots        = std::min<size_t>(
        LLAMA_DIRECT_UPLOAD_SLOTS, std::max<size_t>(2, std::max(est_chunks, raw_spans.size())));

    llama_direct_upload_ring ring;
    if (!ring.init(dev, want_slots, /*min_slots=*/2, slot_alloc_bytes, caller_backend, "llama_dense_homes::hold")) {
        return direct_io_status::unsupported;
    }

    try {
        (void) llama_direct_upload_to_device(
            ring, files, raw_spans, max_alignment, slot_usable_bytes, "llama_dense_homes::hold");
        return direct_io_status::ok;
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("llama_dense_homes::hold: parallel direct upload failed: %s\n", e.what());
        return direct_io_status::io_error;
    } catch (...) {
        LLAMA_LOG_WARN("llama_dense_homes::hold: parallel direct upload failed\n");
        return direct_io_status::io_error;
    }
}

} // namespace

bool llama_ssd_device_streams(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    const auto dev_type = ggml_backend_dev_type(dev);
    if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    const auto registry = ggml_backend_dev_backend_reg(dev);
    const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_provider_v1"));
    const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_provider_v1"));
    const auto * provider = get_dev ? get_dev(dev) : (get ? get() : nullptr);
    return provider && provider->version == 2 && provider->size == sizeof(*provider) && provider->transport;
}

llama_dense_homes::~llama_dense_homes() {
    for (auto & l : layers) {
        if (l.copy || l.pinned) {
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
        }
        if (l.copy) {
            ggml_backend_buffer_free(l.copy);
        }
        if (l.pinned) {
            ggml_backend_buffer_free(l.pinned);
        }
    }
}

void llama_dense_homes::add(int il, ggml_backend_dev_t layer_dev, ggml_tensor * t) {
    if (il < 0 || !layer_dev || !t || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
        throw std::invalid_argument("a layer's matrix to home is not in host memory");
    }
    if (dev && dev != layer_dev) {
        throw std::invalid_argument("the layers' matrices are homed for one GPU");
    }
    dev = layer_dev;
    if (layers.size() <= size_t(il)) {
        layers.resize(size_t(il) + 1);
    }
    layer & l = layers[size_t(il)];
    l.il = il;
    l.matrices.push_back({t, t->buffer, t->data});
    l.host_bytes += ggml_nbytes(t);
}

void llama_dense_homes::add_file(
        std::string path,
        const void * base,
        size_t bytes,
        const llama_file * mapped_file) {
    std::unique_ptr<llama_file> direct;
    if (!path.empty()) {
        try {
            auto f = std::make_unique<llama_file>(path.c_str(), "rb", /*use_direct_io=*/true);
            const size_t align = f->read_alignment();
            const bool align_ok = align >= 1 && (align & (align - 1)) == 0;
            const bool id_ok = !mapped_file || f->same_file(*mapped_file);
            if (f->has_direct_io() && f->supports_concurrent_read() && align_ok && id_ok) {
                direct = std::move(f);
            } else if (!id_ok) {
                LLAMA_LOG_WARN("%s: direct I/O handle for '%s' does not match mapped file identity; using mapping fallback\n",
                    __func__, path.c_str());
            }
        } catch (...) {
            direct.reset();
        }
    }
    files_.push_back({ std::move(path), base, bytes });
    direct_files_.push_back(std::move(direct));
}

void llama_dense_homes::note_unhomed_stream_matrix(const ggml_tensor * matrix) {
    if (!matrix) {
        return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    unhomed_stream_largest_ = std::max(unhomed_stream_largest_, ggml_nbytes(matrix));
    unhomed_stream_largest_f16_ = std::max(unhomed_stream_largest_f16_, size_t(ggml_nelements(matrix)) * 2);
}

size_t llama_dense_homes::unhomed_stream_largest() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return unhomed_stream_largest_;
}

size_t llama_dense_homes::unhomed_stream_largest_f16() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return unhomed_stream_largest_f16_;
}

void llama_dense_homes::finish() {
    // the layers in bit-reversed index order: every prefix of it spreads over the model
    std::vector<size_t> present;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!layers[i].matrices.empty()) {
            present.push_back(i);
        }
    }
    unsigned bits = 0;
    while ((size_t(1) << bits) < present.size()) {
        ++bits;
    }
    const auto reversed = [bits](size_t v) {
        size_t r = 0;
        for (unsigned b = 0; b < bits; ++b) {
            r = (r << 1) | ((v >> b) & 1);
        }
        return r;
    };
    std::vector<size_t> rank(present.size());
    for (size_t i = 0; i < present.size(); ++i) {
        rank[i] = i;
    }
    std::stable_sort(rank.begin(), rank.end(), [&](size_t a, size_t b) { return reversed(a) < reversed(b); });
    order.clear();
    for (size_t r : rank) {
        order.push_back(present[r]);
    }
}

bool llama_dense_homes::empty() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return layers.empty();
}

ggml_backend_dev_t llama_dense_homes::device() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return dev;
}

size_t llama_dense_homes::largest() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, ggml_nbytes(m.tensor));
        }
    }
    return bytes;
}

size_t llama_dense_homes::largest_f16() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, size_t(ggml_nelements(m.tensor)) * 2);
        }
    }
    return bytes;
}

size_t llama_dense_homes::held_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (size_t i = 0; i < n_held; ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::held_unified_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!dev || !ssd::gpu::shares_host_memory(dev)) {
        return 0;
    }
    size_t bytes = 0;
    for (size_t i = 0; i < n_held; ++i) {
        const layer & l = layers[order[i]];
        bytes += l.copy_bytes ? l.copy_bytes : l.host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::streamed_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (size_t i = n_held; i < order.size(); ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::pinned_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        bytes += l.pinned_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::pin_bytes_locked(const layer & l) const {
    if (!dev || ssd::gpu::shares_host_memory(dev)) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    if (!buft) {
        return 0;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        bytes += GGML_PAD(ggml_nbytes(m.tensor), align);
    }
    return bytes;
}

size_t llama_dense_homes::next_to_pin_index_locked() const {
    if (!dev || ssd::gpu::shares_host_memory(dev)) {
        return SIZE_MAX;
    }
    for (size_t i = order.size(); i > n_held; --i) {
        const size_t idx = order[i - 1];
        if (!layers[idx].pinned) {
            return idx;
        }
    }
    return SIZE_MAX;
}

size_t llama_dense_homes::next_pin_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const size_t idx = next_to_pin_index_locked();
    return idx != SIZE_MAX ? pin_bytes_locked(layers[idx]) : 0;
}

bool llama_dense_homes::pin_next() {
    size_t idx = SIZE_MAX;
    size_t bytes = 0;
    ggml_backend_buffer_type_t buft = nullptr;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        idx = next_to_pin_index_locked();
        if (idx == SIZE_MAX || !dev) {
            return false;
        }
        buft = ggml_backend_dev_host_buffer_type(dev);
        bytes = pin_bytes_locked(layers[idx]);
    }
    if (!bytes || !buft) {
        return false;
    }
    ggml_backend_buffer_t pinned = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (!pinned) {
        return false;
    }
    if (ggml_backend_buffer_get_type(pinned) != buft) {
        // Reject silent fallback to pageable CPU memory (e.g. ROCm/CUDA host allocator hitting
        // TTM or pinned-memory limits) so layers stay on Direct I/O instead of duplicating in RAM.
        ggml_backend_buffer_free(pinned);
        return false;
    }
    ggml_backend_buffer_set_usage(pinned, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(pinned));
    const size_t pinned_sz = ggml_backend_buffer_get_size(pinned);
    layer & l = layers[idx];

    std::vector<size_t> offsets(l.matrices.size(), 0);
    std::vector<llama_direct_host_span> file_spans;
    std::vector<size_t> mem_indices;
    std::vector<bool> used_files(files_.size(), false);
    size_t offset = 0;
    for (size_t mi = 0; mi < l.matrices.size(); ++mi) {
        auto & m = l.matrices[mi];
        const size_t nbytes = ggml_nbytes(m.tensor);
        offsets[mi] = offset;
        size_t f_idx = 0;
        size_t f_offs = 0;
        if (!files_.empty() && find_mapped_file_span(files_, m.host_data, nbytes, f_idx, f_offs)) {
            file_spans.push_back({ f_idx, f_offs, base + offset, nbytes });
            used_files[f_idx] = true;
        } else {
            mem_indices.push_back(mi);
        }
        offset += GGML_PAD(nbytes, align);
    }

    bool file_loaded_direct = false;
    if (!file_spans.empty()) {
        size_t max_align = 1;
        if (check_direct_handles(direct_files_, used_files, max_align)) {
            const direct_io_status st = read_direct_spans_to_host(
                direct_files_, file_spans, max_align, "llama_dense_homes::pin_next");
            if (st == direct_io_status::io_error) {
                ggml_backend_buffer_free(pinned);
                return false;
            }
            file_loaded_direct = (st == direct_io_status::ok);
        }
    }

    for (size_t mi = 0; mi < l.matrices.size(); ++mi) {
        auto & m = l.matrices[mi];
        const bool need_memcpy = !file_loaded_direct ||
            std::find(mem_indices.begin(), mem_indices.end(), mi) != mem_indices.end();
        if (need_memcpy) {
            std::memcpy(base + offsets[mi], m.tensor->data, ggml_nbytes(m.tensor));
        }
        m.tensor->buffer = pinned;
        m.tensor->data = base + offsets[mi];
        if (drop_pages) {
            drop_pages(m.host_data, ggml_nbytes(m.tensor));
        }
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        l.pinned = pinned;
        l.pinned_bytes = pinned_sz;
    }
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

size_t llama_dense_homes::unpin(size_t bytes) {
    size_t freed = 0;
    std::vector<ggml_backend_buffer_t> to_free;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (size_t i = n_held; i < order.size() && freed < bytes; ++i) {
            layer & l = layers[order[i]];
            if (!l.pinned) {
                continue;
            }
            freed += l.pinned_bytes;
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
            to_free.push_back(l.pinned);
            l.pinned = nullptr;
            l.pinned_bytes = 0;
        }
    }
    for (ggml_backend_buffer_t b : to_free) {
        ggml_backend_buffer_free(b);
    }
    if (freed > 0) {
        generation_.fetch_add(1, std::memory_order_release);
    }
    return freed;
}

size_t llama_dense_homes::next_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return n_held < order.size() ? device_bytes_locked(layers[order[n_held]]) : 0;
}

size_t llama_dense_homes::device_bytes_locked(const layer & l) const {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, m.tensor), align);
    }
    return bytes;
}

size_t llama_dense_homes::plan_hold(size_t budget) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!dev) {
        return 0;
    }
    size_t planned = 0;
    for (size_t i = n_held; i < order.size(); ++i) {
        const size_t bytes = device_bytes_locked(layers[order[i]]);
        if (bytes > budget - planned) {
            break;
        }
        planned += bytes;
    }
    return planned;
}

size_t llama_dense_homes::hold(size_t budget, ggml_backend_t caller_backend) {
    ggml_backend_dev_t target_dev = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    size_t start_pos = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!dev || n_held >= order.size()) {
            return 0;
        }
        target_dev = dev;
        buft = ggml_backend_dev_buffer_type(dev);
        start_pos = n_held;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);

    struct saved_binding {
        ggml_backend_buffer_t buffer = nullptr;
        void * data = nullptr;
    };
    struct planned_layer {
        size_t idx = 0;
        size_t bytes = 0;
        ggml_backend_buffer_t copy = nullptr;
        size_t copy_sz = 0;
        bool had_pinned = false;
        std::vector<saved_binding> saved;
    };

    // Phase 1: pre-allocate device buffers for as many consecutive layers in `order` as fit
    // in `budget` (and succeed allocation + init_tensor), so all file reads can be sorted
    // sequentially by file offset rather than seeking in bit-reversed layer order.
    std::vector<planned_layer> planned;
    size_t held = 0;
    for (size_t pos = start_pos; pos < order.size(); ++pos) {
        size_t idx = SIZE_MAX;
        size_t bytes = 0;
        bool had_pinned = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            idx = order[pos];
            bytes = device_bytes_locked(layers[idx]);
            if (bytes > budget - held) {
                break;
            }
            had_pinned = layers[idx].pinned != nullptr;
        }
        layer & l = layers[idx];
        ggml_backend_buffer_t copy = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (!copy) {
            break;
        }
        // a weights buffer: placing a quantized matrix zeroes its pad, as the model's own buffers do
        ggml_backend_buffer_set_usage(copy, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(copy));
        const size_t copy_sz = ggml_backend_buffer_get_size(copy);

        planned_layer pl;
        pl.idx = idx;
        pl.bytes = bytes;
        pl.copy = copy;
        pl.copy_sz = copy_sz;
        pl.had_pinned = had_pinned;
        pl.saved.reserve(l.matrices.size());

        size_t offset = 0;
        bool placed = true;
        for (auto & m : l.matrices) {
            ggml_tensor * t = m.tensor;
            pl.saved.push_back({ t->buffer, t->data });
            t->buffer = copy;
            t->data = base + offset;
            if (ggml_backend_buffer_init_tensor(copy, t) != GGML_STATUS_SUCCESS) {
                placed = false;
                break;
            }
            offset += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
        if (!placed) {
            for (size_t mi = 0; mi < pl.saved.size(); ++mi) {
                l.matrices[mi].tensor->buffer = pl.saved[mi].buffer;
                l.matrices[mi].tensor->data   = pl.saved[mi].data;
            }
            ggml_backend_buffer_free(copy);
            break;
        }
        planned.push_back(std::move(pl));
        held += bytes;
    }

    if (planned.empty()) {
        return 0;
    }

    auto rollback_all = [&]() -> size_t {
        for (auto & pl : planned) {
            layer & l = layers[pl.idx];
            for (size_t mi = 0; mi < pl.saved.size(); ++mi) {
                l.matrices[mi].tensor->buffer = pl.saved[mi].buffer;
                l.matrices[mi].tensor->data   = pl.saved[mi].data;
            }
            ggml_backend_buffer_free(pl.copy);
            pl.copy = nullptr;
        }
        return 0;
    };

    // Phase 2: classify matrices into already-pinned host copies, direct-I/O file spans, and
    // ordinary host-memory fallbacks.
    struct copy_item {
        ggml_tensor * tensor = nullptr;
        const void *  from   = nullptr;
        size_t        nbytes = 0;
    };

    const bool host_accessible_dev =
        !ggml_backend_buffer_is_host(planned[0].copy) &&
        ggml_backend_buffer_is_host_accessible(planned[0].copy);

    std::vector<copy_item>                pinned_items;
    std::vector<copy_item>                mem_items;
    std::vector<copy_item>                file_fallback_items;
    std::vector<llama_direct_device_span> file_dev_spans;
    std::vector<llama_direct_host_span>   file_host_spans;
    std::vector<bool>                     used_files(files_.size(), false);
    bool all_host_accessible_ptrs = host_accessible_dev;

    for (const auto & pl : planned) {
        layer & l = layers[pl.idx];
        for (size_t mi = 0; mi < l.matrices.size(); ++mi) {
            auto & m = l.matrices[mi];
            ggml_tensor * t = m.tensor;
            const size_t nbytes = ggml_nbytes(t);
            const void * from = pl.saved[mi].data;
            if (pl.had_pinned) {
                // Already hot in pinned host RAM: copy across PCIe without re-reading disk.
                pinned_items.push_back({ t, from, nbytes });
                continue;
            }
            size_t f_idx = 0;
            size_t f_offs = 0;
            if (!files_.empty() && find_mapped_file_span(files_, m.host_data, nbytes, f_idx, f_offs)) {
                used_files[f_idx] = true;
                file_dev_spans.push_back({ f_idx, f_offs, t, 0, nbytes });
                if (all_host_accessible_ptrs && t->view_src == nullptr && t->data != nullptr) {
                    file_host_spans.push_back({ f_idx, f_offs, t->data, nbytes });
                } else {
                    all_host_accessible_ptrs = false;
                }
                file_fallback_items.push_back({ t, from, nbytes });
            } else {
                mem_items.push_back({ t, from, nbytes });
            }
        }
    }

    // Phase 3: transfer file-backed matrices via parallel Direct I/O (zero-copy/direct-to-host
    // on host-accessible UMA buffers, or multi-slot pinned async H2D on discrete GPUs), falling
    // back to synchronous ggml_backend_tensor_set when Direct I/O or async upload is unavailable.
    if (!file_dev_spans.empty()) {
        size_t max_align = 1;
        direct_io_status st = direct_io_status::unsupported;
        if (check_direct_handles(direct_files_, used_files, max_align)) {
            if (all_host_accessible_ptrs && !file_host_spans.empty()) {
                st = read_direct_spans_to_host(
                    direct_files_, file_host_spans, max_align, "llama_dense_homes::hold");
            } else {
                st = upload_direct_spans_to_device(
                    target_dev, caller_backend, direct_files_, file_dev_spans, max_align);
            }
        }
        if (st == direct_io_status::io_error) {
            return rollback_all();
        }
        if (st == direct_io_status::unsupported) {
            for (const auto & item : file_fallback_items) {
                ggml_backend_tensor_set(item.tensor, item.from, 0, item.nbytes);
            }
        }
    }

    // Transfer matrices that were already pinned in host memory (pipelined async H2D when the
    // caller supplies an idle matching backend with async + event support; synchronized before
    // freeing old_pinned below).
    if (!pinned_items.empty()) {
        bool async_pinned_done = false;
        if (caller_backend && ggml_backend_get_device(caller_backend) == target_dev) {
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(target_dev, &props);
            if (props.caps.async && props.caps.events) {
                ggml_backend_event_t ev = ggml_backend_event_new(target_dev);
                if (ev) {
                    for (const auto & item : pinned_items) {
                        ggml_backend_tensor_set_async(caller_backend, item.tensor, item.from, 0, item.nbytes);
                    }
                    ggml_backend_event_record(ev, caller_backend);
                    ggml_backend_event_synchronize(ev);
                    ggml_backend_event_free(ev);
                    async_pinned_done = true;
                }
            }
        }
        if (!async_pinned_done) {
            for (const auto & item : pinned_items) {
                ggml_backend_tensor_set(item.tensor, item.from, 0, item.nbytes);
            }
        }
    }

    for (const auto & item : mem_items) {
        ggml_backend_tensor_set(item.tensor, item.from, 0, item.nbytes);
    }

    // Phase 4: commit all held layers, then release superseded pinned buffers and mapped pages.
    std::vector<ggml_backend_buffer_t> old_pinned_bufs;
    old_pinned_bufs.reserve(planned.size());
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (const auto & pl : planned) {
            layer & l = layers[pl.idx];
            if (l.pinned) {
                old_pinned_bufs.push_back(l.pinned);
                l.pinned = nullptr;
                l.pinned_bytes = 0;
            }
            l.copy = pl.copy;
            l.copy_bytes = pl.copy_sz;
            ++n_held;
        }
    }
    for (ggml_backend_buffer_t b : old_pinned_bufs) {
        ggml_backend_buffer_free(b);
    }
    if (drop_pages) {
        for (const auto & pl : planned) {
            const layer & l = layers[pl.idx];
            for (const auto & m : l.matrices) {
                drop_pages(m.host_data, ggml_nbytes(m.tensor));
            }
        }
    }
    generation_.fetch_add(1, std::memory_order_release);
    return held;
}

size_t llama_dense_homes::give_back(size_t bytes, bool unified_only) {
    size_t given = 0;
    std::vector<ggml_backend_buffer_t> to_free;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (unified_only && (!dev || !ssd::gpu::shares_host_memory(dev))) {
            return 0;
        }
        while (n_held > 0 && given < bytes) {
            layer & l = layers[order[n_held - 1]];
            given += l.copy_bytes;
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
            to_free.push_back(l.copy);
            l.copy = nullptr;
            l.copy_bytes = 0;
            --n_held;
        }
    }
    for (ggml_backend_buffer_t b : to_free) {
        ggml_backend_buffer_free(b);
    }
    if (given > 0) {
        generation_.fetch_add(1, std::memory_order_release);
    }
    return given;
}

uint64_t llama_dense_homes::attach_consumer(consumer_callbacks cb) {
    uint64_t id = 0;
    uint64_t initial_unified = 0;
    std::function<void(uint64_t)> initial_publish_cb;
    std::lock_guard<std::mutex> pub_lock(publish_mutex_);
    {
        std::lock_guard<std::mutex> lock(coord_mutex_);
        id = next_consumer_id_++;
        const bool can_pub = cb.can_publish;
        consumers_.push_back({ id, can_pub, false, 0, std::move(cb) });
        if (publisher_id_ == 0 && can_pub) {
            publisher_id_ = id;
            auto & entry = consumers_.back();
            if (entry.cb.on_publish_change) {
                ++entry.inflight_cbs;
                initial_publish_cb = entry.cb.on_publish_change;
                initial_unified = uint64_t(held_unified_bytes());
            }
        }
    }
    if (initial_publish_cb) {
        try {
            initial_publish_cb(initial_unified);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == id && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == id && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return id;
}

size_t llama_dense_homes::detach_consumer(uint64_t id) {
    auto find_entry = [this](uint64_t target) -> consumer_entry * {
        for (auto & e : consumers_) {
            if (e.id == target) {
                return &e;
            }
        }
        return nullptr;
    };

    auto erase_self_locked = [this, id]() -> size_t {
        consumers_.erase(
            std::remove_if(consumers_.begin(), consumers_.end(),
                [id](const consumer_entry & c) { return c.id == id; }),
            consumers_.end());
        return consumers_.size();
    };

    // Acquire exclusive mutation rights only when this consumer is the publisher or appears to be
    // the last live consumer; RAII guarantees mutating_ is ALWAYS cleared on every exit path (F13).
    struct scoped_detach_mutating {
        llama_dense_homes * self = nullptr;
        void engage(llama_dense_homes * s) noexcept { self = s; }
        ~scoped_detach_mutating() {
            if (self) {
                std::lock_guard<std::mutex> lock(self->coord_mutex_);
                self->mutating_ = false;
                self->mutating_thread_ = {};
                self->coord_cv_.notify_all();
            }
        }
    } mut_guard;

    bool was_publisher = false;
    uint64_t promoted_id = 0;
    uint64_t promoted_unified = 0;
    std::function<void(uint64_t)> promote_cb;
    bool need_free_all = false;
    bool need_free_unified = false;
    std::vector<std::pair<uint64_t, std::function<void()>>> peer_cbs;

    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        consumer_entry * self = find_entry(id);
        if (!self) {
            return consumers_.size();
        }
        // Mark detaching first so no new callbacks can target `id`, then drain any callbacks
        // already in flight before returning to the consumer's destructor.
        self->detaching = true;
        coord_cv_.wait(lock, [&]() {
            consumer_entry * cur = find_entry(id);
            return !cur || cur->inflight_cbs == 0;
        });

        was_publisher = (publisher_id_ == id);
        size_t other_live = 0;
        for (const auto & e : consumers_) {
            if (e.id != id && !e.detaching) {
                ++other_live;
            }
        }

        if (!was_publisher && other_live > 0) {
            const size_t remaining = erase_self_locked();
            coord_cv_.notify_all();
            return remaining;
        }

        // Either `id` is the publisher (handoff or last publisher free) or `id` appears to be the
        // last live consumer. Serialize with all mutations and active readers via mutating_ so:
        //  - publisher handoff cannot race with a promoted peer's hold()/notify_publisher() (F9)
        //  - freeing unified/all copies keeps `id` as publisher until the actual free finishes (F9)
        //  - concurrent attach while waiting never leaks mutating_ (F13 via mut_guard).
        coord_cv_.wait(lock, [this]() { return !mutating_ && active_uses_ == 0; });
        mutating_ = true;
        mutating_thread_ = std::this_thread::get_id();
        mut_guard.engage(this);

        // Re-check publisher role and surviving peers after waiting.
        was_publisher = (publisher_id_ == id);
        other_live = 0;
        consumer_entry * next_pub = nullptr;
        for (auto & e : consumers_) {
            if (e.id != id && !e.detaching) {
                ++other_live;
                if (!next_pub && e.can_publish) {
                    next_pub = &e;
                }
            }
        }

        if (was_publisher && next_pub != nullptr) {
            // Hand off publication under mutating_ + publish_mutex_ before `id` clears its debit.
            publisher_id_ = next_pub->id;
            promoted_id = next_pub->id;
            promoted_unified = uint64_t(held_unified_bytes());
            if (next_pub->cb.on_publish_change) {
                ++next_pub->inflight_cbs;
                promote_cb = next_pub->cb.on_publish_change;
            }
        } else if (other_live == 0 || was_publisher) {
            need_free_all = (other_live == 0);
            need_free_unified = (!need_free_all && was_publisher);
            for (auto & e : consumers_) {
                if (e.id != id && !e.detaching && e.cb.before_mutate) {
                    ++e.inflight_cbs;
                    peer_cbs.emplace_back(e.id, e.cb.before_mutate);
                }
            }
        } else {
            // Another consumer attached while we waited and we were not publisher: erase cleanly;
            // mut_guard clears mutating_ and notifies waiters on scope exit.
            const size_t remaining = erase_self_locked();
            coord_cv_.notify_all();
            return remaining;
        }
    }

    if (promote_cb) {
        std::lock_guard<std::mutex> pub_lock(publish_mutex_);
        try {
            promote_cb(promoted_unified);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            if (auto * e = find_entry(promoted_id); e && e->inflight_cbs > 0) {
                --e->inflight_cbs;
            }
            (void) erase_self_locked();
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        if (auto * e = find_entry(promoted_id); e && e->inflight_cbs > 0) {
            --e->inflight_cbs;
        }
        const size_t remaining = erase_self_locked();
        coord_cv_.notify_all();
        return remaining;
    }

    if (need_free_all || need_free_unified) {
        for (auto & [pid, cb] : peer_cbs) {
            try {
                cb();
            } catch (...) {
            }
            std::lock_guard<std::mutex> lock(coord_mutex_);
            if (auto * e = find_entry(pid); e && e->inflight_cbs > 0) {
                --e->inflight_cbs;
            }
            coord_cv_.notify_all();
        }
        if (need_free_all) {
            (void) unpin(SIZE_MAX);
            (void) give_back(SIZE_MAX);
        } else if (need_free_unified) {
            (void) give_back(SIZE_MAX, /*unified_only=*/true);
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        if (publisher_id_ == id) {
            publisher_id_ = 0;
            // If another host-backed consumer attached while we were freeing under mutating_,
            // promote it to publisher now (held_unified_bytes is 0 until mutating_ clears).
            for (auto & e : consumers_) {
                if (e.id != id && !e.detaching && e.can_publish) {
                    publisher_id_ = e.id;
                    break;
                }
            }
        }
        const size_t remaining = erase_self_locked();
        coord_cv_.notify_all();
        return remaining;
    }

    std::lock_guard<std::mutex> lock(coord_mutex_);
    if (publisher_id_ == id) {
        publisher_id_ = 0;
    }
    const size_t remaining = erase_self_locked();
    coord_cv_.notify_all();
    return remaining;
}

size_t llama_dense_homes::consumer_count() const {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    size_t live = 0;
    for (const auto & e : consumers_) {
        if (!e.detaching) {
            ++live;
        }
    }
    return live;
}

bool llama_dense_homes::is_publisher(uint64_t id) const {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    return id != 0 && publisher_id_ == id;
}

bool llama_dense_homes::notify_publisher() {
    uint64_t pub_id = 0;
    uint64_t unified_bytes = 0;
    std::function<void(uint64_t)> cb;
    bool has_publisher = false;
    std::lock_guard<std::mutex> pub_lock(publish_mutex_);
    {
        std::lock_guard<std::mutex> lock(coord_mutex_);
        consumer_entry * target = nullptr;
        for (auto & e : consumers_) {
            if (e.id == publisher_id_ && !e.detaching) {
                target = &e;
                break;
            }
        }
        // If the current publisher already entered detach_consumer() while a peer holds mutating_
        // (or no publisher is set yet), immediately hand off publication to a live host-backed
        // consumer so callers never commit a tracked host ticket without an active publisher (F9).
        if (!target) {
            for (auto & e : consumers_) {
                if (!e.detaching && e.can_publish) {
                    publisher_id_ = e.id;
                    target = &e;
                    break;
                }
            }
        }
        if (target) {
            has_publisher = true;
            pub_id = target->id;
            unified_bytes = uint64_t(held_unified_bytes());
            if (target->cb.on_publish_change) {
                ++target->inflight_cbs;
                cb = target->cb.on_publish_change;
            }
        }
    }
    if (cb) {
        try {
            cb(unified_bytes);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == pub_id && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == pub_id && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return has_publisher;
}

void llama_dense_homes::begin_mutate(uint64_t caller_id) {
    const bool acquired = try_begin_mutate(caller_id);
    GGML_ASSERT(acquired);
}

bool llama_dense_homes::try_begin_mutate(uint64_t caller_id) {
    const auto self_tid = std::this_thread::get_id();
    std::vector<std::pair<uint64_t, std::function<void()>>> peer_cbs;
    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        const auto rit = reader_threads_.find(self_tid);
        const size_t self_uses = rit != reader_threads_.end() ? rit->second : 0;
        if (self_uses == 0) {
            coord_cv_.wait(lock, [this]() { return !mutating_ && active_uses_ == 0; });
        } else {
            // Same-thread read->write upgrade for synchronous reclaim during graph preparation or
            // CPU work allocation. Reject a second concurrent upgrader to prevent AB-BA deadlock.
            if (!upgrading_threads_.empty() && active_uses_ > self_uses) {
                return false;
            }
            upgrading_threads_.insert(self_tid);
            try {
                coord_cv_.wait(lock, [this, self_uses]() {
                    return !mutating_ && active_uses_ == self_uses;
                });
            } catch (...) {
                upgrading_threads_.erase(self_tid);
                coord_cv_.notify_all();
                throw;
            }
            upgrading_threads_.erase(self_tid);
        }
        mutating_ = true;
        mutating_thread_ = self_tid;
        for (auto & e : consumers_) {
            if (e.id != caller_id && !e.detaching && e.cb.before_mutate) {
                ++e.inflight_cbs;
                peer_cbs.emplace_back(e.id, e.cb.before_mutate);
            }
        }
    }
    for (auto & [pid, cb] : peer_cbs) {
        try {
            cb();
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == pid && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            continue;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == pid && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return true;
}

void llama_dense_homes::end_mutate() {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    mutating_ = false;
    mutating_thread_ = {};
    coord_cv_.notify_all();
}

void llama_dense_homes::begin_use() {
    const auto self_tid = std::this_thread::get_id();
    std::unique_lock<std::mutex> lock(coord_mutex_);
    const auto rit = reader_threads_.find(self_tid);
    const size_t self_uses = rit != reader_threads_.end() ? rit->second : 0;
    coord_cv_.wait(lock, [this, self_tid, self_uses]() {
        return (!mutating_ || mutating_thread_ == self_tid) &&
               (upgrading_threads_.empty() || self_uses > 0);
    });
    ++reader_threads_[self_tid];
    ++active_uses_;
}

void llama_dense_homes::end_use() {
    const auto self_tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(coord_mutex_);
    auto rit = reader_threads_.find(self_tid);
    if (rit != reader_threads_.end()) {
        if (--rit->second == 0) {
            reader_threads_.erase(rit);
        }
    }
    if (active_uses_ > 0) {
        --active_uses_;
    }
    coord_cv_.notify_all();
}
