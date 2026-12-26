#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_file;

// Whether a GPU's backend streams the weights a context keeps in host memory to it (the SSD provider's transport):
// a discrete or unified/integrated GPU of such a backend can run every layer while its memory holds only some of them.
LLAMA_API bool llama_ssd_device_streams(ggml_backend_dev_t dev);

// The layers' matrices of a model whose SSD context homes them (llama_model_params::ssd_homes). Each lives in host
// memory, where the model loaded it (the mapped GGUF); a GPU holds a copy of as many layers as its memory allows, and
// the context streams the others to it for each graph (ggml_backend_sched_ssd_hooks), from a copy in the GPU's pinned
// host memory where the host's budget has room for one (a pinned copy crosses the bus at its full rate, a mapped or
// plain one at about 60% of it). Every token uses every layer, so the layers come before the expert caches; the KV cache
// of the context comes before both as it grows.
//
// The layers held are spread over the model: any count of them is a prefix of one order, the layer indices in
// bit-reversed order, so that a streamed layer sits between held ones and its copy overlaps their work. A held layer's
// matrices point at its device copy; given back, at their host memory again: a context's graphs split before either
// read weights that moved.
class llama_dense_homes {
public:
    llama_dense_homes() = default;
    ~llama_dense_homes();
    llama_dense_homes(const llama_dense_homes &) = delete;
    llama_dense_homes & operator=(const llama_dense_homes &) = delete;

    // a matrix of layer il in host memory, whose layer runs on dev
    void add(int il, ggml_backend_dev_t dev, ggml_tensor * matrix);
    // records a host-resident 1D/2D MUL_MAT weight outside homed_matrices (e.g. partial offload)
    // that the scheduler can still stream to the GPU even when all homed layers are resident
    void note_unhomed_stream_matrix(const ggml_tensor * matrix);
    size_t unhomed_stream_largest() const;
    size_t unhomed_stream_largest_f16() const;
    // a model file and where the model maps it: a streamed layer without a pinned copy is read from it, around the
    // page cache
    struct file {
        std::string path;
        const void * base;
        size_t bytes;
    };
    // Registers a mapped model file span and retains an identity-verified direct I/O handle
    // (matching `mapped_file` when provided) so later hold()/pin_next() reads stay bound to the
    // original mapped file even if `path` is atomically replaced on disk.
    void add_file(std::string path, const void * base, size_t bytes, const llama_file * mapped_file = nullptr);
    const std::vector<file> & files() const { return files_; }
    // drops the file pages behind host bytes of the model's mapping (nothing for other memory): a layer's mapped pages
    // go once a device or pinned copy holds its matrices, read from the file again if it streams from them later
    void set_drop_pages(std::function<void(const void *, size_t)> drop) { drop_pages = std::move(drop); }
    // the order the layers are held in, once every matrix is added
    void finish();

    bool empty() const;
    ggml_backend_dev_t device() const;
    // monotonic counter bumped whenever held or pinned tensor bindings change
    uint64_t generation() const noexcept { return generation_.load(std::memory_order_acquire); }
    // the bytes of the largest matrix, and of a copy of it at 16 bits
    size_t largest() const;
    size_t largest_f16() const;
    // the bytes the device holds and those it streams
    size_t held_bytes() const;
    // held device bytes residing on a unified-memory GPU sharing host DRAM
    size_t held_unified_bytes() const;
    size_t streamed_bytes() const;
    // the device bytes the next layer to hold takes, 0 when the device holds every layer
    size_t next_bytes() const;
    // the host bytes of the streamed layers' pinned copies, and those the next copy takes (0: every streamed layer has
    // one, or the GPU has no pinned host memory / shares host memory)
    size_t pinned_bytes() const;
    size_t next_pin_bytes() const;

    // returns how many device bytes hold(budget) would allocate without mutating state
    size_t plan_hold(size_t budget) const;
    // holds the next layers in order while their copies fit in `budget` bytes of the device's memory: the bytes held
    // anew; a layer held gives up its pinned copy. The work queued on the device must not read the matrices meanwhile.
    // When `upload_backend` is non-null and matches the target device, async pinned uploads reuse it (and synchronize
    // before returning) instead of initializing a temporary backend.
    size_t hold(size_t budget, ggml_backend_t upload_backend = nullptr);
    // a pinned copy of the next streamed layer without one, the last in order first (the last to be held again): false
    // when there is none or it cannot be had
    bool pin_next();
    // releases pinned host copies of streamed layers, closest to `n_held` first (reverse of pin_next), until at least
    // `bytes` of pinned host memory are freed, restoring tensors to their original host buffers. Any queued work or
    // stream plan referencing the pinned copies must be drained before calling.
    size_t unpin(size_t bytes);
    // gives back held layers, the last held first, until `bytes` of device memory are free again: the bytes given
    // back. When `unified_only` is true, only evicts if `dev` shares host memory. The work queued on the device must
    // be complete.
    size_t give_back(size_t bytes, bool unified_only = false);

    // Multi-context consumer coordination: multiple llama_context instances may share one model's
    // llama_dense_homes. Readers hold scoped_use across graph preparation/submission/compute;
    // writers hold scoped_mutate across peer invalidation, buffer mutations, and serialized
    // unified-memory publication; detach_consumer drains outstanding callbacks before destroying
    // targets, hands off unified-memory publication under mutation exclusion only to host-backed
    // publishers, and releases unified/model buffers while the last publisher's host ledger still
    // accounts for them.
    struct consumer_callbacks {
        std::function<void()> before_mutate;
        std::function<void(uint64_t unified_bytes)> on_publish_change;
        bool can_publish = false;
    };
    class scoped_use {
    public:
        scoped_use() = default;
        explicit scoped_use(llama_dense_homes * h) { acquire(h); }
        ~scoped_use() { reset(); }
        scoped_use(const scoped_use &) = delete;
        scoped_use & operator=(const scoped_use &) = delete;
        scoped_use(scoped_use && other) noexcept : homes_(other.homes_) { other.homes_ = nullptr; }
        scoped_use & operator=(scoped_use && other) noexcept {
            if (this != &other) {
                reset();
                homes_ = other.homes_;
                other.homes_ = nullptr;
            }
            return *this;
        }
        void acquire(llama_dense_homes * h) {
            if (homes_ == h) { return; }
            reset();
            if (h) {
                h->begin_use();
                homes_ = h;
            }
        }
        void reset() noexcept {
            if (homes_) {
                homes_->end_use();
                homes_ = nullptr;
            }
        }
        explicit operator bool() const noexcept { return homes_ != nullptr; }
    private:
        llama_dense_homes * homes_ = nullptr;
    };
    class scoped_mutate {
    public:
        scoped_mutate() = default;
        scoped_mutate(llama_dense_homes * h, uint64_t caller_id) { acquire(h, caller_id); }
        ~scoped_mutate() { reset(); }
        scoped_mutate(const scoped_mutate &) = delete;
        scoped_mutate & operator=(const scoped_mutate &) = delete;
        void acquire(llama_dense_homes * h, uint64_t caller_id) {
            if (homes_) { return; }
            if (h) {
                h->begin_mutate(caller_id);
                homes_ = h;
            }
        }
        bool try_acquire(llama_dense_homes * h, uint64_t caller_id) {
            if (homes_) { return true; }
            if (!h) { return false; }
            if (h->try_begin_mutate(caller_id)) {
                homes_ = h;
                return true;
            }
            return false;
        }
        void reset() noexcept {
            if (homes_) {
                homes_->end_mutate();
                homes_ = nullptr;
            }
        }
        explicit operator bool() const noexcept { return homes_ != nullptr; }
    private:
        llama_dense_homes * homes_ = nullptr;
    };
    uint64_t attach_consumer(consumer_callbacks cb);
    // Drains in-flight callbacks targeting `id`, hands off publisher ownership under mutation
    // exclusion to another host-backed consumer if one exists (or frees unified/all held copies
    // while `id` still accounts for them when `id` is the last publisher/consumer), and returns
    // the number of remaining live consumers.
    size_t detach_consumer(uint64_t id);
    size_t consumer_count() const;
    bool is_publisher(uint64_t id) const;
    // Publishes the current held_unified_bytes() snapshot to the active live publisher, handing
    // off from a detaching publisher to a live host-backed peer if needed. Returns true iff a
    // live host-backed publisher handled publication.
    bool notify_publisher();
    void begin_use();
    void end_use();
    void begin_mutate(uint64_t caller_id);
    // Acquires exclusive mutation rights; supports safe same-thread upgrade when the caller holds
    // scoped_use (e.g., synchronous reclaim during graph reservation/CPU work allocation), returning
    // false instead of deadlocking if another active reader is already upgrading.
    bool try_begin_mutate(uint64_t caller_id);
    void end_mutate();

private:
    struct matrix {
        ggml_tensor * tensor;
        ggml_backend_buffer_t host_buffer;
        void * host_data;
    };
    struct layer {
        int il = -1;
        std::vector<matrix> matrices;
        size_t host_bytes = 0;
        ggml_backend_buffer_t copy = nullptr;   // the device copy while held
        size_t copy_bytes = 0;
        ggml_backend_buffer_t pinned = nullptr; // the pinned host copy it streams from
        size_t pinned_bytes = 0;
    };
    // Strict leaf lock guarding `layers`, `order`, `n_held`, and `dev` for data-race-free
    // snapshots from any thread (never held across buffer alloc/free or callbacks).
    mutable std::mutex state_mutex_;
    ggml_backend_dev_t dev = nullptr;
    std::vector<layer> layers;     // by layer index
    std::vector<size_t> order;     // indices into layers, the order they are held in
    size_t n_held = 0;             // a prefix of order
    size_t unhomed_stream_largest_ = 0;
    size_t unhomed_stream_largest_f16_ = 0;
    std::atomic<uint64_t> generation_{ 0 };
    std::function<void(const void *, size_t)> drop_pages;
    std::vector<file> files_;
    std::vector<std::unique_ptr<llama_file>> direct_files_;

    struct consumer_entry {
        uint64_t id = 0;
        bool can_publish = false;
        bool detaching = false;
        size_t inflight_cbs = 0;
        consumer_callbacks cb;
    };
    // Strict lock order: mutating_ -> publish_mutex_ -> coord_mutex_ -> consumer publish lock -> state_mutex_.
    mutable std::mutex publish_mutex_;
    mutable std::mutex coord_mutex_;
    std::condition_variable coord_cv_;
    size_t active_uses_ = 0;
    std::unordered_map<std::thread::id, size_t> reader_threads_;
    std::unordered_set<std::thread::id> upgrading_threads_;
    bool mutating_ = false;
    std::thread::id mutating_thread_{};
    uint64_t next_consumer_id_ = 1;
    uint64_t publisher_id_ = 0;
    std::vector<consumer_entry> consumers_;

    size_t device_bytes_locked(const layer & l) const;
    size_t pin_bytes_locked(const layer & l) const;
    size_t next_to_pin_index_locked() const;
};
