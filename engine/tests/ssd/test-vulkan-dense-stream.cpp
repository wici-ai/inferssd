// Streamed dense weights through the context's real SSD owner, the native Vulkan GPU transport
// (discrete timeline-semaphore async DMA or UMA host-direct ring writes + Direct I/O drive
// streaming) and the scheduler:
//  1. Host-resident matrices (Vulkan_Host pinned on discrete GPUs, plain CPU on UMA iGPUs):
//     bit-exact vs device-resident reference at 1 and 64 tokens with ahead-of-use pipelining.
//  2. Mixed plain CPU + pinned matrices (when pinned host buffers exist), plan changes, short
//     reuse (A, B, A), and wraparound reuse (including >8 MiB matrices): bit-exact vs reference.
//  3. Direct I/O mapped/backed file (32-byte aligned offsets): bit-exact vs device-resident
//     reference, and hard graph failure once the file is truncated.
//  4. Constrained host-budget staging admission: non-reclaiming admission rejects oversized
//     staging cleanly (reclaim_calls == 0) and succeeds bit-for-bit once within budget.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ssd/options.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/platform/file.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

constexpr int64_t K = 512;   // columns: 16 Q8_0 blocks of 34 bytes, 544 bytes a row
constexpr int64_t M = 256;   // rows
constexpr int n_host = 6;    // w0..w5 in host memory, w5 through a reshape; the ring holds four of them

struct copy_delta {
    uint64_t tensors, bytes, ahead;
};

copy_delta copies_since(ggml_backend_sched_t sched, const ggml_backend_sched_ssd_copy_stats & a) {
    ggml_backend_sched_ssd_copy_stats b = {};
    ggml_backend_sched_ssd_copy_stats_get(sched, &b);
    return { b.dense_tensors - a.dense_tensors, b.dense_bytes - a.dense_bytes, b.dense_readahead - a.dense_readahead };
}

#if defined(__linux__)
struct temp_file {
    std::string path;
    int fd = -1;
    temp_file() {
        const char * tmp = std::getenv("TMPDIR");
        std::string pattern = std::string(tmp && *tmp ? tmp : "/tmp") + "/inferssd-vk-dense-stream-XXXXXX";
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        fd = mkstemp(buf.data());
        require(fd >= 0, "mkstemp failed");
        path = buf.data();
    }
    ~temp_file() {
        if (fd >= 0) {
            close(fd);
        }
        unlink(path.c_str());
    }
    void write(const void * data, size_t bytes, uint64_t offset) const {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        for (size_t done = 0; done < bytes;) {
            const ssize_t n = pwrite(fd, p + done, bytes - done, off_t(offset + done));
            require(n > 0 || errno == EINTR, "pwrite failed");
            done += n > 0 ? size_t(n) : 0;
        }
    }
    void sync() const {
        require(fsync(fd) == 0, "fsync failed");
    }
    void truncate_to(uint64_t new_size) const {
        require(ftruncate(fd, off_t(new_size)) == 0, "truncate failed");
    }
};
#elif defined(_WIN32)
struct temp_file {
    std::wstring wpath;
    std::string path;
    HANDLE handle = INVALID_HANDLE_VALUE;
    temp_file() {
        wchar_t dir[MAX_PATH] = {};
        const DWORD dir_len = GetTempPathW(MAX_PATH, dir);
        require(dir_len > 0 && dir_len < MAX_PATH, "GetTempPathW failed");
        wchar_t file[MAX_PATH] = {};
        require(GetTempFileNameW(dir, L"ivk", 0, file) != 0, "GetTempFileNameW failed");
        wpath = file;
        const int utf8_len = WideCharToMultiByte(
            CP_UTF8, 0, wpath.c_str(), -1, nullptr, 0, nullptr, nullptr);
        require(utf8_len > 1, "WideCharToMultiByte length failed");
        path.resize(static_cast<size_t>(utf8_len - 1));
        require(WideCharToMultiByte(
            CP_UTF8, 0, wpath.c_str(), -1, &path[0], utf8_len, nullptr, nullptr) > 0,
            "WideCharToMultiByte conversion failed");
        handle = CreateFileW(
            wpath.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        require(handle != INVALID_HANDLE_VALUE, "CreateFileW failed");
    }
    ~temp_file() {
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
        DeleteFileW(wpath.c_str());
    }
    void write(const void * data, size_t bytes, uint64_t offset) const {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(offset);
        require(SetFilePointerEx(handle, li, nullptr, FILE_BEGIN) != 0, "SetFilePointerEx failed");
        const uint8_t * p = static_cast<const uint8_t *>(data);
        size_t done = 0;
        while (done < bytes) {
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - done, 1u << 24));
            DWORD written = 0;
            require(WriteFile(handle, p + done, chunk, &written, nullptr) != 0 && written > 0, "WriteFile failed");
            done += written;
        }
    }
    void close_writer() {
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
    }
    void sync() {
        require(FlushFileBuffers(handle) != 0, "FlushFileBuffers failed");
        // open_direct() on Windows opens with FILE_SHARE_READ | FILE_SHARE_DELETE (no write share),
        // so release the writer handle before Direct I/O opens the file.
        close_writer();
    }
};
#endif

std::vector<float> run_graph_dims(ggml_backend_sched_t sched, const std::vector<ggml_tensor *> & w, ggml_tensor * r,
                                  int64_t k_dim, int64_t m_dim, int n_tokens, const std::vector<float> & x_data,
                                  ggml_status * status = nullptr, bool reuse_first_late = false) {
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_tokens);
    ggml_set_input(x);
    ggml_tensor * out = ggml_mul_mat(ctx, r, x);
    for (size_t i = 0; i + 1 < w.size(); ++i) {
        out = ggml_add(ctx, out, ggml_mul_mat(ctx, w[i], x));
    }
    if (reuse_first_late && w.size() > 1) {
        // Reuse w[0] after w[1..n-2] (spanning past the 4-slot ring) and before the reshaped w.back().
        out = ggml_add(ctx, out, ggml_mul_mat(ctx, w[0], x));
    }
    ggml_tensor * x3 = ggml_cont(ctx, ggml_repeat(ctx, ggml_reshape_3d(ctx, x, k_dim, n_tokens, 1),
                                                  ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_dim, n_tokens, 2)));
    ggml_tensor * y3 = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, w.back(), k_dim, m_dim / 2, 2), x3);
    out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y3, 0, 2, 1, 3)), m_dim, n_tokens));
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(sched);
    require(ggml_backend_sched_alloc_graph(sched, gf), "graph allocation failed");
    ggml_backend_tensor_set(x, x_data.data(), 0, sizeof(float) * size_t(k_dim) * n_tokens);
    const ggml_status computed = ggml_backend_sched_graph_compute(sched, gf);
    if (status) {
        *status = computed;
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
        return {};
    }
    require(computed == GGML_STATUS_SUCCESS, "graph compute failed");
    std::vector<float> result(size_t(m_dim) * n_tokens);
    ggml_backend_tensor_get(out, result.data(), 0, sizeof(float) * result.size());
    ggml_free(ctx);
    return result;
}

std::vector<float> run_graph(ggml_backend_sched_t sched, const std::vector<ggml_tensor *> & w, ggml_tensor * r,
                             int n_tokens, const std::vector<float> & x_data, ggml_status * status = nullptr,
                             bool reuse_first_late = false) {
    return run_graph_dims(sched, w, r, K, M, n_tokens, x_data, status, reuse_first_late);
}

// Short reuse without wraparound: out = r*x + w0*x + w1*x + w0*x (A, B, A).
// Fits inside the 4-weight ring without wrapping, so both w0 and w1 must stay streamed.
std::vector<float> run_short_reuse(ggml_backend_sched_t sched, ggml_tensor * w0, ggml_tensor * w1,
                                   ggml_tensor * r, int n_tokens, const std::vector<float> & x_data) {
    ggml_init_params params = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tokens);
    ggml_set_input(x);
    ggml_tensor * out = ggml_mul_mat(ctx, r, x);
    out = ggml_add(ctx, out, ggml_mul_mat(ctx, w0, x));
    out = ggml_add(ctx, out, ggml_mul_mat(ctx, w1, x));
    out = ggml_add(ctx, out, ggml_mul_mat(ctx, w0, x));
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(sched);
    require(ggml_backend_sched_alloc_graph(sched, gf), "short-reuse graph allocation failed");
    ggml_backend_tensor_set(x, x_data.data(), 0, sizeof(float) * K * n_tokens);
    require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "short-reuse graph compute failed");
    std::vector<float> result(size_t(M) * n_tokens);
    ggml_backend_tensor_get(out, result.data(), 0, sizeof(float) * result.size());
    ggml_free(ctx);
    return result;
}

std::vector<ggml_backend_dev_t> find_streamable_vk_devices() {
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> out;
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    if (!reg) {
        return out;
    }
    const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
    const size_t count = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        const auto dtype = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (dev && (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            const auto * provider = get_dev ? get_dev(dev) : nullptr;
            if (provider && provider->transport) {
                out.push_back(dev);
            }
        }
    }
    return out;
}

void run_for_device(ggml_backend_dev_t vk_dev) {
    const bool is_uma = ggml_backend_dev_type(vk_dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    std::printf("=== Vulkan dense stream test on %s (uma=%d) ===\n",
                ggml_backend_dev_description(vk_dev), is_uma ? 1 : 0);

    const size_t nbytes = ggml_row_size(GGML_TYPE_Q8_0, K) * M;
    std::mt19937 rng(20261120);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::vector<uint8_t>> q(n_host + 1, std::vector<uint8_t>(nbytes));
    for (auto & m : q) {
        std::vector<float> f(size_t(K) * M);
        for (float & v : f) {
            v = normal(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), m.data(), 0, M, K, nullptr);
    }

    const auto settings = ssd::settings::parse("", "", {});
    require(bool(settings), settings.error);
    const llama_ssd_options options{settings.value, {}, {}};
    auto runtime = std::make_unique<llama_ssd_context>(options);
    using backend_owner = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    backend_owner gpu_owned(ggml_backend_dev_init(vk_dev, nullptr), ggml_backend_free);
    backend_owner cpu_owned(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_t gpu = gpu_owned.get(), cpu = cpu_owned.get();
    require(gpu && cpu, "backend init failed");
    runtime->attach_backend(gpu, LLAMA_SPLIT_MODE_NONE);
    require(runtime->services.gpu && runtime->services.gpu_transport, "Vulkan context has no GPU transport");
    require(runtime->services.gpu->device_is_unified(runtime->services.gpu_device) == is_uma,
            "Vulkan device_is_unified disagrees with device type");
    ssd::host::client_config budget;
    budget.unified = runtime->services.gpu->device_is_unified(runtime->services.gpu_device);
    require(bool(runtime->host->configure(budget)), "host budget configuration failed");

    ggml_init_params wparams = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * all_pinned_ctx = ggml_init(wparams);
    ggml_context * plain_ctx = ggml_init(wparams);
    ggml_context * pinned_ctx = ggml_init(wparams);
    ggml_context * dev_ctx = ggml_init(wparams);
    ggml_backend_buffer_type_t pinned_type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
    if (!is_uma) {
        require(pinned_type != nullptr, "discrete Vulkan GPU has no pinned host buffer type");
    }
    ggml_backend_buffer_type_t primary_host_type = pinned_type ? pinned_type : ggml_backend_cpu_buffer_type();
    std::vector<ggml_tensor *> all_pinned(n_host), mixed(n_host), dev(n_host + 1);
    for (int i = 0; i < n_host; ++i) {
        all_pinned[i] = ggml_new_tensor_2d(all_pinned_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(all_pinned[i], "blk.%d.attn_v.weight", i);
        mixed[i] = ggml_new_tensor_2d((pinned_type && (i % 2)) ? pinned_ctx : plain_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(mixed[i], "blk.%d.attn_q.weight", i);
    }
    for (int i = 0; i <= n_host; ++i) {
        dev[i] = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(dev[i], "dev.%d.weight", i);
    }
    ggml_backend_buffer_t all_pinned_buf = ggml_backend_alloc_ctx_tensors_from_buft(all_pinned_ctx, primary_host_type);
    ggml_backend_buffer_t plain_buf = ggml_backend_alloc_ctx_tensors(plain_ctx, cpu);
    ggml_backend_buffer_t pinned_buf = pinned_type
        ? ggml_backend_alloc_ctx_tensors_from_buft(pinned_ctx, pinned_type)
        : nullptr;
    ggml_backend_buffer_t dev_buf = ggml_backend_alloc_ctx_tensors(dev_ctx, gpu);
    require(all_pinned_buf && plain_buf && (!pinned_type || pinned_buf) && dev_buf, "weight buffers");
    for (ggml_backend_buffer_t b : { all_pinned_buf, plain_buf, pinned_buf, dev_buf }) {
        if (b) {
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
    }
    for (int i = 0; i < n_host; ++i) {
        ggml_backend_tensor_set(all_pinned[i], q[i].data(), 0, nbytes);
        ggml_backend_tensor_set(mixed[i], q[i].data(), 0, nbytes);
        ggml_backend_tensor_set(dev[i], q[i].data(), 0, nbytes);
    }
    ggml_backend_tensor_set(dev[n_host], q[n_host].data(), 0, nbytes);
    ggml_tensor * r = dev[n_host];

    ggml_backend_t backends[2] = { gpu, cpu };
    using sched_owner = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
    sched_owner scheduler(ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
    ggml_backend_sched_t sched = scheduler.get();
    require(sched, "scheduler creation failed");
    runtime->stream.attach(sched);

    const std::vector<ggml_tensor *> ref_w(dev.begin(), dev.begin() + n_host);

    // 1. All-pinned Vulkan_Host matrices: deterministic zero-copy readahead across graphs.
    bool first = true;
    for (int n_tokens : { 1, 64 }) {
        std::vector<float> x(size_t(K) * n_tokens);
        for (float & v : x) {
            v = normal(rng);
        }
        const std::vector<float> ref = run_graph(sched, ref_w, r, n_tokens, x);
        for (int pass = 0; pass < 3; ++pass) {
            ggml_backend_sched_ssd_copy_stats before = {};
            ggml_backend_sched_ssd_copy_stats_get(sched, &before);
            const std::vector<float> got = run_graph(sched, all_pinned, r, n_tokens, x);
            const copy_delta d = copies_since(sched, before);
            require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                    "pinned Vulkan streamed product differs at " + std::to_string(n_tokens) +
                    " tokens, graph " + std::to_string(pass));
            require(d.tensors == n_host && d.bytes == n_host * nbytes,
                    "pinned copies " + std::to_string(d.tensors) + " of " + std::to_string(d.bytes));
            require(d.ahead == (first ? n_host - 1 : n_host), "pinned ahead " + std::to_string(d.ahead));
            std::printf("pinned tokens=%d graph=%d copies=%llu ahead=%llu splits=%d\n", n_tokens, pass,
                        (unsigned long long) d.tensors, (unsigned long long) d.ahead,
                        ggml_backend_sched_get_n_splits(sched));
            first = false;
        }
    }

    // 2. Mixed plain CPU + Vulkan_Host pinned matrices and plan changes.
    for (int n_tokens : { 1, 64 }) {
        std::vector<float> x(size_t(K) * n_tokens);
        for (float & v : x) {
            v = normal(rng);
        }
        const std::vector<float> ref = run_graph(sched, ref_w, r, n_tokens, x);
        for (int pass = 0; pass < 2; ++pass) {
            ggml_backend_sched_ssd_copy_stats before = {};
            ggml_backend_sched_ssd_copy_stats_get(sched, &before);
            const std::vector<float> got = run_graph(sched, mixed, r, n_tokens, x);
            const copy_delta d = copies_since(sched, before);
            require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                    "mixed Vulkan streamed product differs at " + std::to_string(n_tokens) +
                    " tokens, graph " + std::to_string(pass));
            require(d.tensors == n_host && d.bytes == n_host * nbytes,
                    "mixed copies " + std::to_string(d.tensors));
            std::printf("mixed tokens=%d graph=%d copies=%llu ahead=%llu\n", n_tokens, pass,
                        (unsigned long long) d.tensors, (unsigned long long) d.ahead);
        }
    }
    {
        std::vector<float> x(size_t(K) * 64);
        for (float & v : x) {
            v = normal(rng);
        }
        const std::vector<ggml_tensor *> few_host(mixed.begin() + 2, mixed.end());
        const std::vector<ggml_tensor *> few_dev(dev.begin() + 2, dev.begin() + n_host);
        const std::vector<float> ref = run_graph(sched, few_dev, r, 64, x);
        const std::vector<float> got = run_graph(sched, few_host, r, 64, x);
        require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                "Vulkan streamed product differs after plan change");
        const std::vector<float> all_ref = run_graph(sched, ref_w, r, 64, x);
        const std::vector<float> all_got = run_graph(sched, mixed, r, 64, x);
        require(std::memcmp(all_got.data(), all_ref.data(), sizeof(float) * all_got.size()) == 0,
                "Vulkan streamed product differs after plan changed back");

        // Short reuse without wraparound (A, B, A): fits inside the 4-weight ring without wrapping,
        // so the stream runtime must keep BOTH weights streamed rather than excluding A.
        for (int n_tokens : { 1, 64 }) {
            std::vector<float> xs(size_t(K) * n_tokens);
            for (float & v : xs) {
                v = normal(rng);
            }
            const std::vector<float> ref_short = run_short_reuse(sched, dev[0], dev[1], r, n_tokens, xs);
            for (int pass = 0; pass < 2; ++pass) {
                ggml_backend_sched_ssd_copy_stats before = {};
                ggml_backend_sched_ssd_copy_stats_get(sched, &before);
                const std::vector<float> got_short = run_short_reuse(sched, mixed[0], mixed[1], r, n_tokens, xs);
                const copy_delta d = copies_since(sched, before);
                require(std::memcmp(got_short.data(), ref_short.data(), sizeof(float) * got_short.size()) == 0,
                        "short-reuse Vulkan streamed product differs at " + std::to_string(n_tokens) +
                        " tokens, graph " + std::to_string(pass));
                require(d.tensors == 2 && d.bytes == 2 * nbytes,
                        "short-reuse dropped a weight: copies=" + std::to_string(d.tensors));
                std::printf("short_reuse tokens=%d graph=%d copies=%llu ahead=%llu\n", n_tokens, pass,
                            (unsigned long long) d.tensors, (unsigned long long) d.ahead);
            }
        }

        // Reused-weight wraparound lifetime test: w[0] is read at split 0 and again after w[4] before reshaped w[5].
        // Authoritative ring placement in runtime.cpp must exclude w[0] from the ring while w[1..5] still stream,
        // for both mixed CPU+pinned weights and all-pinned Vulkan_Host weights.
        for (bool use_all_pinned : { false, true }) {
            const auto & src_w = use_all_pinned ? all_pinned : mixed;
            const char * label = use_all_pinned ? "reuse_pinned" : "reuse_mixed";
            for (int n_tokens : { 1, 64 }) {
                std::vector<float> xr(size_t(K) * n_tokens);
                for (float & v : xr) {
                    v = normal(rng);
                }
                const std::vector<float> ref_reuse = run_graph(sched, ref_w, r, n_tokens, xr, nullptr, /*reuse_first_late=*/true);
                for (int pass = 0; pass < 2; ++pass) {
                    ggml_backend_sched_ssd_copy_stats before = {};
                    ggml_backend_sched_ssd_copy_stats_get(sched, &before);
                    const std::vector<float> got_reuse = run_graph(sched, src_w, r, n_tokens, xr, nullptr, /*reuse_first_late=*/true);
                    const copy_delta d = copies_since(sched, before);
                    require(std::memcmp(got_reuse.data(), ref_reuse.data(), sizeof(float) * got_reuse.size()) == 0,
                            std::string(label) + " Vulkan streamed product differs at " + std::to_string(n_tokens) +
                            " tokens, graph " + std::to_string(pass));
                    require(d.tensors == n_host - 1 && d.bytes == (n_host - 1) * nbytes,
                            std::string(label) + " copies " + std::to_string(d.tensors));
                    std::printf("%s tokens=%d graph=%d copies=%llu ahead=%llu\n", label, n_tokens, pass,
                                (unsigned long long) d.tensors, (unsigned long long) d.ahead);
                }
            }
        }

        // Large (>8 MiB) all-pinned wraparound reuse at 1 token: excluded weight w[0] (4096x4096 Q8_0 = 17 MiB)
        // bypasses the <=8 MiB patch path and reaches ggml_backend_vk_cpy_tensor_async() into an exclusive normal
        // graph buffer; when compute and transfer queue families differ, the copy must stay on the compute family.
        {
            constexpr int64_t K_big = 4096;
            constexpr int64_t M_big = 4096;
            const size_t big_nbytes = ggml_row_size(GGML_TYPE_Q8_0, K_big) * M_big;
            ggml_context * big_pin_ctx = ggml_init(wparams);
            ggml_context * big_dev_ctx = ggml_init(wparams);
            std::vector<ggml_tensor *> big_pin(n_host), big_dev(n_host + 1);
            for (int i = 0; i < n_host; ++i) {
                big_pin[i] = ggml_new_tensor_2d(big_pin_ctx, GGML_TYPE_Q8_0, K_big, M_big);
                ggml_format_name(big_pin[i], "blk.%d.ffn_gate.weight", i);
            }
            for (int i = 0; i <= n_host; ++i) {
                big_dev[i] = ggml_new_tensor_2d(big_dev_ctx, GGML_TYPE_Q8_0, K_big, M_big);
                ggml_format_name(big_dev[i], "big_dev.%d.weight", i);
            }
            ggml_backend_buffer_t big_pin_buf = ggml_backend_alloc_ctx_tensors_from_buft(big_pin_ctx, primary_host_type);
            ggml_backend_buffer_t big_dev_buf = ggml_backend_alloc_ctx_tensors(big_dev_ctx, gpu);
            require(big_pin_buf && big_dev_buf, "large pinned reuse weight buffers");
            ggml_backend_buffer_set_usage(big_pin_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_set_usage(big_dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            // Deterministic non-trivial Q8_0 blocks (2-byte fp16 scale + 32 int8 quants = 34 bytes/block).
            std::vector<uint8_t> big_q(big_nbytes);
            const size_t n_blocks = big_nbytes / 34;
            for (int i = 0; i <= n_host; ++i) {
                for (size_t b = 0; b < n_blocks; ++b) {
                    uint8_t * blk = big_q.data() + b * 34;
                    // fp16 0x2400 = 2^-7 = 0.0078125 (small enough to avoid overflow across 4096 columns)
                    blk[0] = 0x00;
                    blk[1] = 0x24;
                    const int8_t base_q = int8_t(((b * 7 + size_t(i) * 13) % 15) - 7);
                    for (int j = 0; j < 32; ++j) {
                        blk[2 + j] = uint8_t(int8_t(base_q + ((j & 3) - 1)));
                    }
                }
                ggml_backend_tensor_set(big_dev[i], big_q.data(), 0, big_nbytes);
                if (i < n_host) {
                    ggml_backend_tensor_set(big_pin[i], big_q.data(), 0, big_nbytes);
                }
            }

            std::vector<float> xb(static_cast<size_t>(K_big));
            for (size_t i = 0; i < xb.size(); ++i) {
                xb[i] = float(int(i % 11) - 5) * 0.125f;
            }
            const std::vector<ggml_tensor *> big_ref_w(big_dev.begin(), big_dev.begin() + n_host);
            const std::vector<float> ref_big = run_graph_dims(
                sched, big_ref_w, big_dev[n_host], K_big, M_big, 1, xb, nullptr, /*reuse_first_late=*/true);
            for (int pass = 0; pass < 2; ++pass) {
                ggml_backend_sched_ssd_copy_stats before = {};
                ggml_backend_sched_ssd_copy_stats_get(sched, &before);
                const std::vector<float> got_big = run_graph_dims(
                    sched, big_pin, big_dev[n_host], K_big, M_big, 1, xb, nullptr, /*reuse_first_late=*/true);
                const copy_delta d = copies_since(sched, before);
                require(std::memcmp(got_big.data(), ref_big.data(), sizeof(float) * got_big.size()) == 0,
                        "large pinned reuse Vulkan product differs at graph " + std::to_string(pass));
                require(d.tensors == n_host - 1 && d.bytes == (n_host - 1) * big_nbytes,
                        "large pinned reuse copies " + std::to_string(d.tensors));
                std::printf("reuse_pinned_17m tokens=1 graph=%d copies=%llu ahead=%llu\n", pass,
                            (unsigned long long) d.tensors, (unsigned long long) d.ahead);
            }
            // Drop ring/plan before freeing large buffers so no async copy still references big_pin_buf.
            ggml_backend_sched_reset(sched);
            runtime->stream.release_ring();
            ggml_backend_buffer_free(big_pin_buf);
            ggml_backend_buffer_free(big_dev_buf);
            ggml_free(big_pin_ctx);
            ggml_free(big_dev_ctx);
        }
    }

    // 3. Direct I/O file (32-byte aligned non-page-boundary offsets) and truncated failure.
#if defined(__linux__) || defined(_WIN32)
    temp_file data;
    std::vector<uint64_t> offset(n_host);
    uint64_t cursor = 4096 + 96;
    for (int i = 0; i < n_host; ++i) {
        offset[i] = cursor;
        data.write(q[i].data(), nbytes, cursor);
        cursor += (nbytes + 32 + 31) / 32 * 32;
    }
    data.sync();
    const size_t map_bytes = size_t(cursor);
#if defined(__linux__)
    void * map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, data.fd, 0);
    require(map != MAP_FAILED, "mmap failed");
#else
    // On Windows, keep a distinct poisoned host backing buffer (0xCC) instead of a file mapping so:
    //  (a) bit-exact output proves weights were read via Direct I/O rather than the host pointer, and
    //  (b) SetEndOfFile() can truncate the underlying file without ERROR_USER_MAPPED_FILE.
    std::vector<uint8_t> win_backing(map_bytes, 0xCC);
    void * map = win_backing.data();
#endif
    ggml_backend_buffer_t mapped = ggml_backend_cpu_buffer_from_ptr(map, map_bytes);
    ggml_backend_buffer_set_usage(mapped, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_context * file_ctx = ggml_init(wparams);
    std::vector<ggml_tensor *> filed(n_host);
    for (int i = 0; i < n_host; ++i) {
        filed[i] = ggml_new_tensor_2d(file_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(filed[i], "blk.%d.attn_k.weight", i);
        require(ggml_backend_tensor_alloc(mapped, filed[i], (char *) map + offset[i]) == GGML_STATUS_SUCCESS, "alloc");
    }
    std::string error;
    const int direct = ssd::platform::open_direct(data.path.c_str(), &error);
    if (direct >= 0) {
        const ssd::gpu::stream_file file = { map, map_bytes, direct };
        require(runtime->stream.stream_files(&file, 1), "Vulkan transport refused the file");
        for (int n_tokens : { 1, 64 }) {
            std::vector<float> x(size_t(K) * n_tokens);
            for (float & v : x) {
                v = normal(rng);
            }
            const std::vector<float> ref = run_graph(sched, ref_w, r, n_tokens, x);
            for (int pass = 0; pass < 2; ++pass) {
                ggml_backend_sched_ssd_copy_stats before = {};
                ggml_backend_sched_ssd_copy_stats_get(sched, &before);
                const std::vector<float> got = run_graph(sched, filed, r, n_tokens, x);
                const copy_delta d = copies_since(sched, before);
                require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                        "Vulkan drive streamed product differs at " + std::to_string(n_tokens) +
                        " tokens, graph " + std::to_string(pass));
                require(d.tensors == n_host && d.bytes == n_host * nbytes, "drive copies " + std::to_string(d.tensors));
                std::printf("drive tokens=%d graph=%d copies=%llu ahead=%llu\n", n_tokens, pass,
                            (unsigned long long) d.tensors, (unsigned long long) d.ahead);
            }
        }
        // Short reuse (A, B, A) on a Direct I/O mapped file must stay streamed through the direct reader.
        {
            std::vector<float> xd(size_t(K) * 16);
            for (float & v : xd) {
                v = normal(rng);
            }
            const std::vector<float> ref_dshort = run_short_reuse(sched, dev[0], dev[1], r, 16, xd);
            ggml_backend_sched_ssd_copy_stats before = {};
            ggml_backend_sched_ssd_copy_stats_get(sched, &before);
            const std::vector<float> got_dshort = run_short_reuse(sched, filed[0], filed[1], r, 16, xd);
            const copy_delta d = copies_since(sched, before);
            require(std::memcmp(got_dshort.data(), ref_dshort.data(), sizeof(float) * got_dshort.size()) == 0,
                    "drive short-reuse product differs");
            require(d.tensors == 2 && d.bytes == 2 * nbytes,
                    "drive short-reuse dropped a mapped weight: copies=" + std::to_string(d.tensors));
            std::printf("drive_short_reuse tokens=16 copies=%llu ahead=%llu\n",
                        (unsigned long long) d.tensors, (unsigned long long) d.ahead);
        }
#if defined(__linux__)
        data.truncate_to(offset[n_host - 1] + nbytes / 2);
        {
            std::vector<float> x(size_t(K) * 1, 1.0f);
            ggml_status status = GGML_STATUS_SUCCESS;
            (void) run_graph(sched, filed, r, 1, x, &status);
            require(status != GGML_STATUS_SUCCESS, "a short drive read was accepted or read from the mapping");
        }
#endif
    } else {
        std::printf("drive phase skipped (open_direct unavailable on tmpdir: %s)\n", error.c_str());
    }
#endif

    std::vector<float> x_bounce(size_t(K) * 16);
    for (float & v : x_bounce) {
        v = normal(rng);
    }
    const std::vector<float> ref_bounce = run_graph(sched, ref_w, r, 16, x_bounce);
    // Use q[n_host] (the resident matrix r) as the host-backing fallback weights so sum_i(w_i @ x)
    // is mathematically distinct from sum_i(q[i] @ x) regardless of FP summation order.
    std::vector<ggml_tensor *> ref_alt_w(n_host, dev[n_host]);
    const std::vector<float> ref_bounce_alt = run_graph(sched, ref_alt_w, r, 16, x_bounce);
    require(std::memcmp(ref_bounce.data(), ref_bounce_alt.data(), sizeof(float) * ref_bounce.size()) != 0,
            "distinct fallback reference must differ from primary reference");

    scheduler.reset();
#if defined(__linux__) || defined(_WIN32)
    ggml_backend_buffer_free(mapped);
    ggml_free(file_ctx);
#if defined(__linux__)
    munmap(map, map_bytes);
#endif
#endif
    cpu_owned.reset();
    gpu_owned.reset(); // backend quiesces the transport before Vulkan queues/semaphores tear down
    runtime.reset();

    // 4. Constrained-budget staging admission:
    //    - Discrete Vulkan (host import disabled): bounce staging needs 2x 128 MiB host blocks
    //      (raw + coherent Vulkan bounce buffer); 180 MiB refuses cleanly, 384 MiB succeeds.
    //    - UMA Vulkan iGPU: Direct I/O staging needs 1x 128 MiB aligned host block (no Vulkan bounce
    //      buffer); 64 MiB refuses Direct I/O staging cleanly (reclaim_calls == 0), 256 MiB admits
    //      Direct I/O staging bit-for-bit and hard-fails on a truncated file.
    if (!is_uma) {
        using set_allow_import_fn = void (*)(bool);
        ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
        const auto set_allow_import = vk_reg
            ? reinterpret_cast<set_allow_import_fn>(
                ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_vk_ssd_dense_set_allow_host_import"))
            : nullptr;
        require(set_allow_import != nullptr, "Vulkan dense host-import test hook missing");
        struct import_guard {
            set_allow_import_fn fn;
            ~import_guard() { if (fn) { fn(true); } }
        } restore_import{ set_allow_import };
        set_allow_import(false);

        auto run_with_budget = [&](uint64_t room_bytes, bool expect_stream) {
            auto rt = std::make_unique<llama_ssd_context>(options);
            ssd::host::client_config cfg;
            const uint64_t envelope_bytes = cfg.reserve_bytes + room_bytes;
#if defined(__linux__)
            auto test_owner = std::make_shared<ssd::host::process_arbiter>(
                [envelope_bytes](const std::string & path, std::string & out) -> bool {
                    if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(envelope_bytes) + "\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.current") { out = "0\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
                    if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
                    if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
                    if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
                    if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
                    return false;
                });
#else
            auto test_owner = std::make_shared<ssd::host::process_arbiter>();
#endif
            rt->host.reset();
            rt->host_owner = std::move(test_owner);
            auto made_host = rt->host_owner->make_client();
            require(bool(made_host), "bounce budget make_client failed");
            rt->host = std::move(made_host.value);
            rt->services.host = rt->host.get();

            backend_owner g_own(ggml_backend_dev_init(vk_dev, nullptr), ggml_backend_free);
            backend_owner c_own(ggml_backend_cpu_init(), ggml_backend_free);
            require(g_own && c_own, "bounce budget backend init failed");
            rt->attach_backend(g_own.get(), LLAMA_SPLIT_MODE_NONE);
#if !defined(__linux__)
            {
                auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
                auto probe_client = probe_owner->make_client();
                require(bool(probe_client), "bounce budget probe make_client failed");
                if (ggml_backend_dev_type(vk_dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(vk_dev, &props);
                    require(bool(probe_client.value->use_gpu(props.device_id)), "bounce budget probe use_gpu failed");
                }
                ssd::host::client_config pcfg;
                pcfg.unified = rt->services.gpu->device_is_unified(rt->services.gpu_device);
                pcfg.budget_bytes = 64ull << 30;
                require(bool(probe_client.value->configure(pcfg)), "bounce budget probe configure failed");
                auto m = probe_client.value->measure(0);
                require(bool(m) && m.value.cgroup != ssd::host::room_unreadable, "bounce budget probe measure failed");
                const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
                const uint64_t measured_used = pcfg.budget_bytes > avail_plus_res ? pcfg.budget_bytes - avail_plus_res : 0;
                cfg.budget_bytes = measured_used + envelope_bytes;
            }
#endif
            cfg.unified = rt->services.gpu->device_is_unified(rt->services.gpu_device);
            require(bool(rt->host->configure(cfg)), "bounce budget host configure failed");

            // Register a pinned-dense-cache reclaimer that calls release_ring() (mirroring llama_context's
            // unpin_dense_layers -> release_ring -> stream_plan path) to verify non-reclaiming staging admission
            // never deadlocks or invalidates the plan under construction.
            int reclaim_calls = 0;
            ssd::host::actions reclaimer{};
            reclaimer.reclaim_cache = [&](uint64_t, uint64_t) -> bool {
                ++reclaim_calls;
                rt->stream.release_ring();
                return true;
            };
            require(bool(rt->host->set_reclaimer(reclaimer)), "bounce budget set_reclaimer failed");

            ggml_backend_t bs[2] = { g_own.get(), c_own.get() };
            sched_owner sc(ggml_backend_sched_new(bs, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
            require(sc != nullptr, "bounce budget scheduler creation failed");
            rt->stream.attach(sc.get());

            ggml_backend_sched_ssd_copy_stats before = {};
            ggml_backend_sched_ssd_copy_stats_get(sc.get(), &before);
            const std::vector<float> got = run_graph(sc.get(), mixed, r, 16, x_bounce);
            const copy_delta d = copies_since(sc.get(), before);
            require(reclaim_calls == 0,
                    "staging admission invoked cache reclaimer synchronously under transport lock");
            require(std::memcmp(got.data(), ref_bounce.data(), sizeof(float) * got.size()) == 0,
                    "bounce-staged Vulkan product differs from resident reference");
            if (expect_stream) {
                require(d.tensors == n_host && d.bytes == n_host * nbytes,
                        "expected bounce-staged streaming copies, got " + std::to_string(d.tensors));
            } else {
                require(d.tensors == 0,
                        "2-block bounce staging was not refused under 1-block host budget (copies=" +
                        std::to_string(d.tensors) + ")");
            }
            rt->host->clear_reclaimer();
            sc.reset();
            c_own.reset();
            g_own.reset();
            rt.reset();
        };

        // 180 MiB fits one 128 MiB block, not two (~256 MiB): bounce staging must be refused.
        run_with_budget(180ULL << 20, /*expect_stream=*/false);
        // 384 MiB fits both 128 MiB blocks: bounce staging must succeed bit-for-bit.
        run_with_budget(384ULL << 20, /*expect_stream=*/true);
        std::printf("bounce_admission_budget_ok\n");
    } else {
#if defined(__linux__) || defined(_WIN32)
        // UMA ring host-arbiter admission (independent of Direct I/O staging):
        // 6 x 17 MiB (4096x4096 Q8_0) host weights need a 4-weight (~68 MiB) mapped UMA ring,
        // while 2 weights need a 2-weight (~34 MiB) ring. Verify hard-limit refusal (< 68 MiB),
        // admission under a sufficient limit, and ring growth (34 MiB -> 68 MiB) without double
        // charging (limit 92 MiB < 34 + 68 MiB).
        {
            constexpr int64_t K_big = 4096;
            constexpr int64_t M_big = 4096;
            const size_t big_nbytes = ggml_row_size(GGML_TYPE_Q8_0, K_big) * M_big;
            ggml_context * big_host_ctx = ggml_init(wparams);
            ggml_context * big_dev_ctx = ggml_init(wparams);
            std::vector<ggml_tensor *> big_host(n_host), big_dev(n_host + 1);
            for (int i = 0; i < n_host; ++i) {
                big_host[i] = ggml_new_tensor_2d(big_host_ctx, GGML_TYPE_Q8_0, K_big, M_big);
                ggml_format_name(big_host[i], "blk.%d.ffn_up.weight", i);
            }
            for (int i = 0; i <= n_host; ++i) {
                big_dev[i] = ggml_new_tensor_2d(big_dev_ctx, GGML_TYPE_Q8_0, K_big, M_big);
                ggml_format_name(big_dev[i], "big_ring_dev.%d.weight", i);
            }
            backend_owner ref_gpu_own(ggml_backend_dev_init(vk_dev, nullptr), ggml_backend_free);
            backend_owner ref_cpu_own(ggml_backend_cpu_init(), ggml_backend_free);
            require(ref_gpu_own && ref_cpu_own, "uma ring budget reference backend init failed");
            ggml_backend_buffer_t big_host_buf = ggml_backend_alloc_ctx_tensors(big_host_ctx, ref_cpu_own.get());
            ggml_backend_buffer_t big_dev_buf = ggml_backend_alloc_ctx_tensors(big_dev_ctx, ref_gpu_own.get());
            require(big_host_buf && big_dev_buf, "uma ring budget weight buffers");
            ggml_backend_buffer_set_usage(big_host_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_set_usage(big_dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<uint8_t> big_q(big_nbytes);
            const size_t n_blocks = big_nbytes / 34;
            for (int i = 0; i <= n_host; ++i) {
                for (size_t b = 0; b < n_blocks; ++b) {
                    uint8_t * blk = big_q.data() + b * 34;
                    blk[0] = 0x00;
                    blk[1] = 0x24;
                    const int8_t base_q = int8_t(((b * 7 + size_t(i) * 13) % 15) - 7);
                    for (int j = 0; j < 32; ++j) {
                        blk[2 + j] = uint8_t(int8_t(base_q + ((j & 3) - 1)));
                    }
                }
                ggml_backend_tensor_set(big_dev[i], big_q.data(), 0, big_nbytes);
                if (i < n_host) {
                    ggml_backend_tensor_set(big_host[i], big_q.data(), 0, big_nbytes);
                }
            }
            std::vector<float> xb(static_cast<size_t>(K_big));
            for (size_t i = 0; i < xb.size(); ++i) {
                xb[i] = float(int(i % 11) - 5) * 0.125f;
            }
            ggml_backend_t ref_bs[2] = { ref_gpu_own.get(), ref_cpu_own.get() };
            sched_owner ref_sc(ggml_backend_sched_new(ref_bs, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
            require(ref_sc != nullptr, "uma ring budget reference scheduler");
            const std::vector<ggml_tensor *> big_ref_2(big_dev.begin(), big_dev.begin() + 2);
            const std::vector<ggml_tensor *> big_ref_all(big_dev.begin(), big_dev.begin() + n_host);
            const std::vector<float> ref_big_2 = run_graph_dims(ref_sc.get(), big_ref_2, big_dev[n_host], K_big, M_big, 1, xb);
            const std::vector<float> ref_big_all = run_graph_dims(ref_sc.get(), big_ref_all, big_dev[n_host], K_big, M_big, 1, xb);
            ref_sc.reset();
            ref_cpu_own.reset();
            ref_gpu_own.reset();

            auto run_uma_ring_budget = [&](uint64_t hard_limit_bytes, bool expect_ring, bool test_growth) {
                auto rt = std::make_unique<llama_ssd_context>(options);
                ssd::host::client_config cfg;
#if defined(__linux__)
                auto test_owner = std::make_shared<ssd::host::process_arbiter>(
                    [hard_limit_bytes](const std::string & path, std::string & out) -> bool {
                        if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
                        if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(hard_limit_bytes) + "\n"; return true; }
                        if (path == "/sys/fs/cgroup/test/memory.current") { out = "0\n"; return true; }
                        if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
                        if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
                        if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
                        if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
                        if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
                        return false;
                    });
#else
                auto test_owner = std::make_shared<ssd::host::process_arbiter>();
#endif
                rt->host.reset();
                rt->host_owner = std::move(test_owner);
                auto made_host = rt->host_owner->make_client();
                require(bool(made_host), "uma ring budget make_client failed");
                rt->host = std::move(made_host.value);
                rt->services.host = rt->host.get();

                backend_owner g_own(ggml_backend_dev_init(vk_dev, nullptr), ggml_backend_free);
                backend_owner c_own(ggml_backend_cpu_init(), ggml_backend_free);
                require(g_own && c_own, "uma ring budget backend init failed");
                rt->attach_backend(g_own.get(), LLAMA_SPLIT_MODE_NONE);

                // Allocate r_big on g_own before measuring baseline process memory so hard_limit_bytes
                // measures strictly the headroom available for the UMA ring.
                ggml_context * r_ctx = ggml_init(wparams);
                ggml_tensor * r_big = ggml_new_tensor_2d(r_ctx, GGML_TYPE_Q8_0, K_big, M_big);
                ggml_format_name(r_big, "r_big.weight");
                ggml_backend_buffer_t r_buf = ggml_backend_alloc_ctx_tensors(r_ctx, g_own.get());
                require(r_buf != nullptr, "uma ring budget r_big alloc failed");
                ggml_backend_buffer_set_usage(r_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_set(r_big, big_q.data(), 0, big_nbytes);
#if !defined(__linux__)
                {
                    auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
                    auto probe_client = probe_owner->make_client();
                    require(bool(probe_client), "uma ring budget probe make_client failed");
                    ssd::host::client_config pcfg;
                    pcfg.unified = true;
                    pcfg.budget_bytes = 64ull << 30;
                    require(bool(probe_client.value->configure(pcfg)), "uma ring budget probe configure failed");
                    auto m = probe_client.value->measure(0);
                    require(bool(m) && m.value.cgroup != ssd::host::room_unreadable, "uma ring budget probe measure failed");
                    const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
                    const uint64_t measured_used = pcfg.budget_bytes > avail_plus_res ? pcfg.budget_bytes - avail_plus_res : 0;
                    cfg.budget_bytes = measured_used + hard_limit_bytes;
                }
#endif
                cfg.unified = true;
                require(bool(rt->host->configure(cfg)), "uma ring budget host configure failed");

                ggml_backend_t bs[2] = { g_own.get(), c_own.get() };
                sched_owner sc(ggml_backend_sched_new(bs, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
                require(sc != nullptr, "uma ring budget scheduler creation failed");
                rt->stream.attach(sc.get());

                if (test_growth) {
                    const std::vector<ggml_tensor *> big_host_2(big_host.begin(), big_host.begin() + 2);
                    ggml_backend_sched_ssd_copy_stats b0 = {};
                    ggml_backend_sched_ssd_copy_stats_get(sc.get(), &b0);
                    const std::vector<float> got2 = run_graph_dims(sc.get(), big_host_2, r_big, K_big, M_big, 1, xb);
                    const copy_delta d2 = copies_since(sc.get(), b0);
                    require(std::memcmp(got2.data(), ref_big_2.data(), sizeof(float) * got2.size()) == 0,
                            "UMA ring growth step 1 product differs from resident reference");
                    require(d2.tensors == 2 && d2.bytes == 2 * big_nbytes,
                            "UMA ring growth step 1 did not stream 2 weights");
                    const uint64_t ring1 = rt->stream.ring_bytes();
                    require(ring1 >= 2 * big_nbytes && ring1 < 4 * big_nbytes,
                            "unexpected initial 2-weight UMA ring size");
                    const auto st1 = rt->host->state();
                    require(bool(st1) && st1.value.pending_bytes == 0 && st1.value.granted >= ring1,
                            "UMA ring step 1 host accounting mismatch");

                    ggml_backend_sched_ssd_copy_stats b1 = {};
                    ggml_backend_sched_ssd_copy_stats_get(sc.get(), &b1);
                    const std::vector<float> got_all = run_graph_dims(sc.get(), big_host, r_big, K_big, M_big, 1, xb);
                    const copy_delta d_all = copies_since(sc.get(), b1);
                    require(std::memcmp(got_all.data(), ref_big_all.data(), sizeof(float) * got_all.size()) == 0,
                            "UMA ring growth step 2 product differs from resident reference");
                    require(d_all.tensors == n_host && d_all.bytes == n_host * big_nbytes,
                            "UMA ring growth step 2 did not stream all weights under tight limit");
                    const uint64_t ring2 = rt->stream.ring_bytes();
                    require(ring2 >= 4 * big_nbytes && ring2 > ring1,
                            "UMA ring did not grow to 4-weight size");
                    const auto st2 = rt->host->state();
                    require(bool(st2) && st2.value.pending_bytes == 0 && st2.value.granted >= st1.value.granted + ring2,
                            "UMA ring growth host accounting mismatch");

                    // Steady-state reuse of the grown ring must not re-admit or reallocate.
                    const uint64_t granted_before_reuse = st2.value.granted;
                    const std::vector<float> got_again = run_graph_dims(sc.get(), big_host, r_big, K_big, M_big, 1, xb);
                    require(std::memcmp(got_again.data(), ref_big_all.data(), sizeof(float) * got_again.size()) == 0,
                            "UMA ring steady-state product differs");
                    const auto st3 = rt->host->state();
                    require(bool(st3) && st3.value.pending_bytes == 0 && st3.value.granted == granted_before_reuse,
                            "UMA ring steady-state reuse unexpectedly charged host arbiter");
                } else {
                    ggml_backend_sched_ssd_copy_stats b0 = {};
                    ggml_backend_sched_ssd_copy_stats_get(sc.get(), &b0);
                    const std::vector<float> got = run_graph_dims(sc.get(), big_host, r_big, K_big, M_big, 1, xb);
                    const copy_delta d = copies_since(sc.get(), b0);
                    require(std::memcmp(got.data(), ref_big_all.data(), sizeof(float) * got.size()) == 0,
                            "UMA ring budget product differs from resident reference");
                    const auto st = rt->host->state();
                    require(bool(st) && st.value.pending_bytes == 0,
                            "UMA ring budget left pending host ticket open");
                    if (expect_ring) {
                        require(d.tensors == n_host && d.bytes == n_host * big_nbytes,
                                "UMA ring was not admitted under sufficient hard limit");
                        require(rt->stream.ring_bytes() >= 4 * big_nbytes &&
                                st.value.granted >= rt->stream.ring_bytes(),
                                "UMA ring host admission grant not recorded");
                    } else {
                        require(d.tensors == 0 && rt->stream.ring_bytes() == 0,
                                "UMA ring was not refused under hard limit below ring size");
                        require(st.value.granted < big_nbytes,
                                "refused UMA ring unexpectedly committed a ring-sized host grant");
                    }
                }

                sc.reset();
                rt->stream.release_ring();
                ggml_backend_buffer_free(r_buf);
                ggml_free(r_ctx);
                c_own.reset();
                g_own.reset();
                rt.reset();
            };

            // 48 MiB hard limit is below the ~68 MiB 4-weight UMA ring -> must be refused cleanly.
            run_uma_ring_budget(48ULL << 20, /*expect_ring=*/false, /*test_growth=*/false);
            // 92 MiB fits the ~34 MiB ring and after replacement fits the ~68 MiB ring (92 < 34 + 68).
            run_uma_ring_budget(92ULL << 20, /*expect_ring=*/true, /*test_growth=*/true);
            std::printf("uma_ring_admission_budget_ok\n");

            ggml_backend_buffer_free(big_host_buf);
            ggml_backend_buffer_free(big_dev_buf);
            ggml_free(big_host_ctx);
            ggml_free(big_dev_ctx);
        }

        auto run_uma_drive_budget = [&](uint64_t room_bytes, bool expect_direct_stage) -> bool {
            temp_file uma_file;
            std::vector<uint64_t> uoff(n_host);
            uint64_t ucur = 4096 + 96;
            for (int i = 0; i < n_host; ++i) {
                uoff[i] = ucur;
                uma_file.write(q[i].data(), nbytes, ucur);
                ucur += (nbytes + 32 + 31) / 32 * 32;
            }
            uma_file.sync();
            const size_t umap_bytes = size_t(ucur);
            std::string uerr;
            const int udirect = ssd::platform::open_direct(uma_file.path.c_str(), &uerr);
            if (udirect < 0) {
                std::printf("uma_stage_admission_skipped (open_direct unavailable: %s)\n", uerr.c_str());
                return false;
            }
            // Put primary weights q[i] on disk and q[n_host] in the host backing buffer so output
            // unambiguously distinguishes admitted Direct I/O (matches ref_bounce) from refused
            // staging reading through the host backing (matches ref_bounce_alt).
            std::vector<uint8_t> ubacking(umap_bytes, 0);
            for (int i = 0; i < n_host; ++i) {
                std::memcpy(ubacking.data() + uoff[i], q[n_host].data(), nbytes);
            }
            ggml_backend_buffer_t umap_buf = ggml_backend_cpu_buffer_from_ptr(ubacking.data(), umap_bytes);
            ggml_backend_buffer_set_usage(umap_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_context * ufile_ctx = ggml_init(wparams);
            std::vector<ggml_tensor *> ufiled(n_host);
            for (int i = 0; i < n_host; ++i) {
                ufiled[i] = ggml_new_tensor_2d(ufile_ctx, GGML_TYPE_Q8_0, K, M);
                ggml_format_name(ufiled[i], "blk.%d.attn_k.weight", i);
                require(ggml_backend_tensor_alloc(umap_buf, ufiled[i], ubacking.data() + uoff[i]) == GGML_STATUS_SUCCESS,
                        "uma budget file tensor alloc");
            }

            auto rt = std::make_unique<llama_ssd_context>(options);
            ssd::host::client_config cfg;
            const uint64_t envelope_bytes = cfg.reserve_bytes + room_bytes;
#if defined(__linux__)
            auto test_owner = std::make_shared<ssd::host::process_arbiter>(
                [envelope_bytes](const std::string & path, std::string & out) -> bool {
                    if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(envelope_bytes) + "\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.current") { out = "0\n"; return true; }
                    if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
                    if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
                    if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
                    if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
                    if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
                    return false;
                });
#else
            auto test_owner = std::make_shared<ssd::host::process_arbiter>();
#endif
            rt->host.reset();
            rt->host_owner = std::move(test_owner);
            auto made_host = rt->host_owner->make_client();
            require(bool(made_host), "uma budget make_client failed");
            rt->host = std::move(made_host.value);
            rt->services.host = rt->host.get();

            backend_owner g_own(ggml_backend_dev_init(vk_dev, nullptr), ggml_backend_free);
            backend_owner c_own(ggml_backend_cpu_init(), ggml_backend_free);
            require(g_own && c_own, "uma budget backend init failed");
            rt->attach_backend(g_own.get(), LLAMA_SPLIT_MODE_NONE);
#if !defined(__linux__)
            {
                auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
                auto probe_client = probe_owner->make_client();
                require(bool(probe_client), "uma budget probe make_client failed");
                ssd::host::client_config pcfg;
                pcfg.unified = true;
                pcfg.budget_bytes = 64ull << 30;
                require(bool(probe_client.value->configure(pcfg)), "uma budget probe configure failed");
                auto m = probe_client.value->measure(0);
                require(bool(m) && m.value.cgroup != ssd::host::room_unreadable, "uma budget probe measure failed");
                const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
                const uint64_t measured_used = pcfg.budget_bytes > avail_plus_res ? pcfg.budget_bytes - avail_plus_res : 0;
                cfg.budget_bytes = measured_used + envelope_bytes;
            }
#endif
            cfg.unified = true;
            require(bool(rt->host->configure(cfg)), "uma budget host configure failed");

            int reclaim_calls = 0;
            ssd::host::actions reclaimer{};
            reclaimer.reclaim_cache = [&](uint64_t, uint64_t) -> bool {
                ++reclaim_calls;
                rt->stream.release_ring();
                return true;
            };
            require(bool(rt->host->set_reclaimer(reclaimer)), "uma budget set_reclaimer failed");

            const ssd::gpu::stream_file sf = { ubacking.data(), umap_bytes, udirect };
            require(rt->stream.stream_files(&sf, 1), "uma budget stream_files failed");

            ggml_backend_t bs[2] = { g_own.get(), c_own.get() };
            sched_owner sc(ggml_backend_sched_new(bs, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
            require(sc != nullptr, "uma budget scheduler creation failed");
            rt->stream.attach(sc.get());

            const std::vector<float> got = run_graph(sc.get(), ufiled, r, 16, x_bounce);
            require(reclaim_calls == 0,
                    "UMA staging admission invoked cache reclaimer synchronously under transport lock");
            if (expect_direct_stage) {
                require(std::memcmp(got.data(), ref_bounce.data(), sizeof(float) * got.size()) == 0,
                        "UMA 256 MiB budget did not admit 1x Direct I/O staging (output did not match disk weights)");
#if defined(__linux__)
                uma_file.truncate_to(uoff[n_host - 1] + nbytes / 2);
                ggml_status trunc_status = GGML_STATUS_SUCCESS;
                (void) run_graph(sc.get(), ufiled, r, 16, x_bounce, &trunc_status);
                require(trunc_status != GGML_STATUS_SUCCESS,
                        "UMA 256 MiB Direct I/O staging did not fail on truncated file");
#endif
            } else {
                require(std::memcmp(got.data(), ref_bounce_alt.data(), sizeof(float) * got.size()) == 0,
                        "UMA 64 MiB budget unexpectedly admitted 128 MiB Direct I/O staging");
            }

            rt->host->clear_reclaimer();
            sc.reset();
            c_own.reset();
            g_own.reset();
            rt.reset();
            ggml_backend_buffer_free(umap_buf);
            ggml_free(ufile_ctx);
            return true;
        };

        // 64 MiB cannot admit the 128 MiB Direct I/O staging ring; 256 MiB admits 1x staging cleanly.
        const bool ran_small = run_uma_drive_budget(64ULL << 20, /*expect_direct_stage=*/false);
        const bool ran_large = run_uma_drive_budget(256ULL << 20, /*expect_direct_stage=*/true);
        if (ran_small && ran_large) {
            std::printf("uma_stage_admission_budget_ok\n");
        }
#endif
    }

    ggml_backend_buffer_free(all_pinned_buf);
    ggml_backend_buffer_free(plain_buf);
    if (pinned_buf) {
        ggml_backend_buffer_free(pinned_buf);
    }
    ggml_backend_buffer_free(dev_buf);
    ggml_free(all_pinned_ctx);
    ggml_free(plain_ctx);
    ggml_free(pinned_ctx);
    ggml_free(dev_ctx);
}

int run() {
    const auto vk_devs = find_streamable_vk_devices();
    if (vk_devs.empty()) {
        std::printf("SSD_VULKAN_DENSE_STREAM_SKIPPED (no streamable Vulkan GPU or UMA IGPU)\n");
        return 77;
    }
    for (ggml_backend_dev_t vk_dev : vk_devs) {
        run_for_device(vk_dev);
    }
    std::printf("SSD_VULKAN_DENSE_STREAM_OK\n");
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "SSD_VULKAN_DENSE_STREAM_FAILED: %s\n", e.what());
        return 1;
    }
}
