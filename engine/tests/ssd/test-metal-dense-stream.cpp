// Streamed dense weights through the context's real SSD owner, the native Metal UMA GPU transport
// (MTLSharedEvent release sync + F_NOCACHE Direct I/O drive streaming) and the scheduler:
//  1. Host CPU matrices (including reshaped 3D view) and plan changes: bit-exact vs Metal-resident
//     reference at 1 and 64 tokens across repeated graphs.
//  2. Mapped file read around the page cache (F_NOCACHE Direct I/O, 32-byte aligned offsets):
//     bit-exact vs Metal-resident reference, and hard graph failure once the file is truncated.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ssd/options.h"
#include "ggml-ssd/gpu/provider.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include "ggml-ssd/platform/file.h"

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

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

struct temp_file {
    std::string path;
    int fd = -1;
    temp_file() {
        const char * tmp = std::getenv("TMPDIR");
        std::string pattern = std::string(tmp && *tmp ? tmp : "/tmp") + "/inferssd-metal-dense-stream-XXXXXX";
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
};

std::vector<float> run_graph(ggml_backend_sched_t sched, const std::vector<ggml_tensor *> & w, ggml_tensor * r,
                             int n_tokens, const std::vector<float> & x_data, ggml_status * status = nullptr) {
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tokens);
    ggml_set_input(x);
    ggml_tensor * out = ggml_mul_mat(ctx, r, x);
    for (size_t i = 0; i + 1 < w.size(); ++i) {
        out = ggml_add(ctx, out, ggml_mul_mat(ctx, w[i], x));
    }
    ggml_tensor * x3 = ggml_cont(ctx, ggml_repeat(ctx, ggml_reshape_3d(ctx, x, K, n_tokens, 1),
                                                  ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_tokens, 2)));
    ggml_tensor * y3 = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, w.back(), K, M / 2, 2), x3);
    out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y3, 0, 2, 1, 3)), M, n_tokens));
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(sched);
    require(ggml_backend_sched_alloc_graph(sched, gf), "graph allocation failed");
    ggml_backend_tensor_set(x, x_data.data(), 0, sizeof(float) * K * n_tokens);
    const ggml_status computed = ggml_backend_sched_graph_compute(sched, gf);
    if (status) {
        *status = computed;
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
        return {};
    }
    require(computed == GGML_STATUS_SUCCESS, "graph compute failed");
    std::vector<float> result(size_t(M) * n_tokens);
    ggml_backend_tensor_get(out, result.data(), 0, sizeof(float) * result.size());
    ggml_free(ctx);
    return result;
}

ggml_backend_dev_t find_streaming_metal_device() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("MTL");
    if (!reg) {
        return nullptr;
    }
    const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
    const size_t count = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        if (dev && get_dev) {
            const auto * provider = get_dev(dev);
            if (provider && provider->transport) {
                return dev;
            }
        }
    }
    return nullptr;
}

int run() {
    ggml_backend_dev_t mtl_dev = find_streaming_metal_device();
    if (!mtl_dev) {
        std::printf("SSD_METAL_DENSE_STREAM_SKIPPED (no unified Metal GPU)\n");
        return 77;
    }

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
    const llama_ssd_options options{ settings.value, {}, {} };
    auto runtime = std::make_unique<llama_ssd_context>(options);
    using backend_owner = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    backend_owner gpu_owned(ggml_backend_dev_init(mtl_dev, nullptr), ggml_backend_free);
    backend_owner cpu_owned(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_t gpu = gpu_owned.get(), cpu = cpu_owned.get();
    require(gpu && cpu, "backend init failed");
    runtime->attach_backend(gpu, LLAMA_SPLIT_MODE_NONE);
    require(runtime->services.gpu && runtime->services.gpu_transport, "Metal context has no GPU transport");
    ssd::host::client_config budget;
    budget.unified = runtime->services.gpu->device_is_unified(runtime->services.gpu_device);
    require(bool(runtime->host->configure(budget)), "host budget configuration failed");

    ggml_init_params wparams = { ggml_tensor_overhead() * 16, nullptr, true };
    using ctx_owner = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using buf_owner = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    ctx_owner plain_ctx_owned(ggml_init(wparams), ggml_free);
    ctx_owner dev_ctx_owned(ggml_init(wparams), ggml_free);
    ggml_context * plain_ctx = plain_ctx_owned.get();
    ggml_context * dev_ctx = dev_ctx_owned.get();
    std::vector<ggml_tensor *> plain(n_host), dev(n_host + 1);
    for (int i = 0; i < n_host; ++i) {
        plain[i] = ggml_new_tensor_2d(plain_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(plain[i], "blk.%d.attn_q.weight", i);
    }
    for (int i = 0; i <= n_host; ++i) {
        dev[i] = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_Q8_0, K, M);
        ggml_format_name(dev[i], "dev.%d.weight", i);
    }
    buf_owner plain_buf_owned(ggml_backend_alloc_ctx_tensors(plain_ctx, cpu), ggml_backend_buffer_free);
    buf_owner dev_buf_owned(ggml_backend_alloc_ctx_tensors(dev_ctx, gpu), ggml_backend_buffer_free);
    ggml_backend_buffer_t plain_buf = plain_buf_owned.get();
    ggml_backend_buffer_t dev_buf = dev_buf_owned.get();
    require(plain_buf && dev_buf, "weight buffers");
    for (ggml_backend_buffer_t b : { plain_buf, dev_buf }) {
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    for (int i = 0; i < n_host; ++i) {
        ggml_backend_tensor_set(plain[i], q[i].data(), 0, nbytes);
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

    // 1. Plain CPU host matrices and plan changes.
    for (int n_tokens : { 1, 64 }) {
        std::vector<float> x(size_t(K) * n_tokens);
        for (float & v : x) {
            v = normal(rng);
        }
        const std::vector<float> ref = run_graph(sched, ref_w, r, n_tokens, x);
        for (int pass = 0; pass < 3; ++pass) {
            ggml_backend_sched_ssd_copy_stats before = {};
            ggml_backend_sched_ssd_copy_stats_get(sched, &before);
            const std::vector<float> got = run_graph(sched, plain, r, n_tokens, x);
            const copy_delta d = copies_since(sched, before);
            require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                    "Metal host streamed product differs at " + std::to_string(n_tokens) +
                    " tokens, graph " + std::to_string(pass));
            require(d.tensors == n_host && d.bytes == n_host * nbytes,
                    "host copies " + std::to_string(d.tensors));
            std::printf("host tokens=%d graph=%d copies=%llu ahead=%llu splits=%d\n", n_tokens, pass,
                        (unsigned long long) d.tensors, (unsigned long long) d.ahead,
                        ggml_backend_sched_get_n_splits(sched));
        }
    }
    {
        std::vector<float> x(size_t(K) * 64);
        for (float & v : x) {
            v = normal(rng);
        }
        const std::vector<ggml_tensor *> few_host(plain.begin() + 2, plain.end());
        const std::vector<ggml_tensor *> few_dev(dev.begin() + 2, dev.begin() + n_host);
        const std::vector<float> ref = run_graph(sched, few_dev, r, 64, x);
        const std::vector<float> got = run_graph(sched, few_host, r, 64, x);
        require(std::memcmp(got.data(), ref.data(), sizeof(float) * got.size()) == 0,
                "Metal streamed product differs after plan change");
        const std::vector<float> all_ref = run_graph(sched, ref_w, r, 64, x);
        const std::vector<float> all_got = run_graph(sched, plain, r, 64, x);
        require(std::memcmp(all_got.data(), all_ref.data(), sizeof(float) * all_got.size()) == 0,
                "Metal streamed product differs after plan changed back");
    }

    // 2. Direct I/O mapped file (F_NOCACHE, 32-byte aligned non-page-boundary offsets) and truncated failure.
    temp_file data;
    std::vector<uint64_t> offset(n_host);
    uint64_t cursor = 4096 + 96;
    for (int i = 0; i < n_host; ++i) {
        offset[i] = cursor;
        data.write(q[i].data(), nbytes, cursor);
        cursor += (nbytes + 32 + 31) / 32 * 32;
    }
    require(fsync(data.fd) == 0, "fsync failed");
    const size_t map_bytes = size_t(cursor);
    void * map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, data.fd, 0);
    require(map != MAP_FAILED, "mmap failed");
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
        require(runtime->stream.stream_files(&file, 1), "Metal transport refused the file");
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
                        "Metal drive streamed product differs at " + std::to_string(n_tokens) +
                        " tokens, graph " + std::to_string(pass));
                require(d.tensors == n_host && d.bytes == n_host * nbytes, "drive copies " + std::to_string(d.tensors));
                std::printf("drive tokens=%d graph=%d copies=%llu ahead=%llu\n", n_tokens, pass,
                            (unsigned long long) d.tensors, (unsigned long long) d.ahead);
            }
        }
        require(ftruncate(data.fd, off_t(offset[n_host - 1] + nbytes / 2)) == 0, "truncate failed");
        {
            std::vector<float> x(size_t(K) * 1, 1.0f);
            ggml_status status = GGML_STATUS_SUCCESS;
            (void) run_graph(sched, filed, r, 1, x, &status);
            require(status != GGML_STATUS_SUCCESS, "a short drive read was accepted or read from the mapping");
        }
    } else {
        std::printf("drive phase skipped (open_direct unavailable on tmpdir: %s)\n", error.c_str());
    }

    std::vector<float> x_budget(size_t(K) * 16);
    for (float & v : x_budget) {
        v = normal(rng);
    }
    const std::vector<float> ref_budget = run_graph(sched, ref_w, r, 16, x_budget);

    scheduler.reset();
    ggml_backend_buffer_free(mapped);
    ggml_free(file_ctx);
    munmap(map, map_bytes);
    cpu_owned.reset();
    gpu_owned.reset(); // backend quiesces the transport before Metal queue/events tear down
    runtime.reset();

    // 3. Constrained-budget drive staging admission:
    //    Drive staging allocates 8 x 16 MiB (~128 MiB) via stream_transport_admit_stage()
    //    (non-reclaiming try_take_free) before touching pages. With only ~64 MiB host room,
    //    drive staging must be refused cleanly without invoking reclaimers; with ~256 MiB
    //    it succeeds bit-for-bit.
    {
        temp_file budget_data;
        std::vector<uint64_t> boff(n_host);
        uint64_t bcur = 4096 + 96;
        for (int i = 0; i < n_host; ++i) {
            boff[i] = bcur;
            budget_data.write(q[i].data(), nbytes, bcur);
            bcur += (nbytes + 32 + 31) / 32 * 32;
        }
        require(fsync(budget_data.fd) == 0, "budget fsync failed");
        const size_t bmap_bytes = size_t(bcur);
        void * bmap = mmap(nullptr, bmap_bytes, PROT_READ, MAP_SHARED, budget_data.fd, 0);
        require(bmap != MAP_FAILED, "budget mmap failed");
        ggml_backend_buffer_t bmapped = ggml_backend_cpu_buffer_from_ptr(bmap, bmap_bytes);
        ggml_backend_buffer_set_usage(bmapped, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_context * bctx = ggml_init(wparams);
        std::vector<ggml_tensor *> bfiled(n_host);
        for (int i = 0; i < n_host; ++i) {
            bfiled[i] = ggml_new_tensor_2d(bctx, GGML_TYPE_Q8_0, K, M);
            ggml_format_name(bfiled[i], "blk.%d.attn_v.weight", i);
            require(ggml_backend_tensor_alloc(bmapped, bfiled[i], (char *) bmap + boff[i]) == GGML_STATUS_SUCCESS,
                    "budget alloc");
        }

        std::string berr;
        const int probe_fd = ssd::platform::open_direct(budget_data.path.c_str(), &berr);
        if (probe_fd >= 0) {
            close(probe_fd);
            auto measure_process_used = [&](bool unified) -> uint64_t {
                auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
                auto probe_client = probe_owner->make_client();
                require(bool(probe_client), "metal budget probe make_client failed");
                ssd::host::client_config pcfg;
                pcfg.unified = unified;
                pcfg.budget_bytes = 64ull << 30;
                require(bool(probe_client.value->configure(pcfg)), "metal budget probe configure failed");
                auto m = probe_client.value->measure(0);
                require(bool(m) && m.value.cgroup != ssd::host::room_unreadable,
                        "metal budget probe measure failed");
                const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
                return pcfg.budget_bytes > avail_plus_res ? pcfg.budget_bytes - avail_plus_res : 0;
            };

            auto run_with_budget = [&](uint64_t room_bytes, bool expect_drive_stage) {
                auto rt = std::make_unique<llama_ssd_context>(options);
                auto test_owner = std::make_shared<ssd::host::process_arbiter>();
                rt->host.reset();
                rt->host_owner = std::move(test_owner);
                auto made_host = rt->host_owner->make_client();
                require(bool(made_host), "metal budget make_client failed");
                rt->host = std::move(made_host.value);
                rt->services.host = rt->host.get();

                backend_owner g_own(ggml_backend_dev_init(mtl_dev, nullptr), ggml_backend_free);
                backend_owner c_own(ggml_backend_cpu_init(), ggml_backend_free);
                require(g_own && c_own, "metal budget backend init failed");
                rt->attach_backend(g_own.get(), LLAMA_SPLIT_MODE_NONE);

                ssd::host::client_config cfg;
                cfg.unified = rt->services.gpu->device_is_unified(rt->services.gpu_device);
                const uint64_t used_before = measure_process_used(cfg.unified);
                cfg.budget_bytes = used_before + cfg.reserve_bytes + room_bytes;
                require(bool(rt->host->configure(cfg)), "metal budget host configure failed");

                // Register reclaimers mirroring llama_context (whose reclaim_cache calls
                // unpin_dense_layers -> release_ring -> stream_plan and would deadlock on
                // transport_owner::mutex if invoked synchronously). Returning false lets a
                // regression fail immediately on reclaim_calls == 0 instead of hanging.
                int reclaim_calls = 0;
                ssd::host::actions reclaimer{};
                reclaimer.reclaim_tier = [&](uint64_t, uint64_t) -> bool {
                    ++reclaim_calls;
                    return false;
                };
                reclaimer.reclaim_cache = [&](uint64_t, uint64_t) -> bool {
                    ++reclaim_calls;
                    return false;
                };
                require(bool(rt->host->set_reclaimer(reclaimer)), "metal budget set_reclaimer failed");
                require(bool(rt->host->set_homes_reclaimer([&](uint64_t) -> bool {
                    ++reclaim_calls;
                    return false;
                })), "metal budget set_homes_reclaimer failed");

                ggml_backend_t bs[2] = { g_own.get(), c_own.get() };
                sched_owner sc(ggml_backend_sched_new(bs, nullptr, 2, 2048, false, true), ggml_backend_sched_free);
                require(sc != nullptr, "metal budget scheduler creation failed");
                rt->stream.attach(sc.get());

                std::string derr;
                const int dfd = ssd::platform::open_direct(budget_data.path.c_str(), &derr);
                require(dfd >= 0, "metal budget open_direct failed: " + derr);
                const ssd::gpu::stream_file bfile = { bmap, bmap_bytes, dfd };
                require(rt->stream.stream_files(&bfile, 1), "metal budget stream_files failed");

                ggml_backend_sched_ssd_copy_stats before = {};
                ggml_backend_sched_ssd_copy_stats_get(sc.get(), &before);
                const std::vector<float> got = run_graph(sc.get(), bfiled, r, 16, x_budget);
                const copy_delta d = copies_since(sc.get(), before);
                require(reclaim_calls == 0,
                        "Metal drive staging invoked cache reclaimer synchronously under transport lock");
                require(std::memcmp(got.data(), ref_budget.data(), sizeof(float) * got.size()) == 0,
                        "metal budget product differs from resident reference");
                require(d.tensors == n_host && d.bytes == n_host * nbytes,
                        "expected streamed metal copies, got " + std::to_string(d.tensors));

                // Check exact arbiter grants committed by host->try_take_free() during drive staging.
                const auto snap = rt->host->state();
                require(bool(snap), "metal budget host state failed");
                if (expect_drive_stage) {
                    require(snap.value.granted >= (128ULL << 20),
                            "expected >=128 MiB Metal drive staging grant, observed=" +
                            std::to_string(snap.value.granted >> 20) + " MiB");
                    // Prove Direct I/O drive streaming actually ran: truncating the file must fail the graph.
                    require(ftruncate(budget_data.fd, off_t(boff[n_host - 1] + nbytes / 2)) == 0,
                            "metal budget truncate failed");
                    std::vector<float> x1(size_t(K), 1.0f);
                    ggml_status status = GGML_STATUS_SUCCESS;
                    (void) run_graph(sc.get(), bfiled, r, 1, x1, &status);
                    require(status != GGML_STATUS_SUCCESS,
                            "short drive read was not caught under admitted Metal drive staging");
                } else {
                    require(snap.value.granted == 0,
                            "Metal drive staging admitted under tight 64 MiB host budget (granted=" +
                            std::to_string(snap.value.granted >> 20) + " MiB)");
                }
                rt->host->clear_homes_reclaimer();
                rt->host->clear_reclaimer();
                sc.reset();
                c_own.reset();
                g_own.reset();
                rt.reset();
            };

            run_with_budget(64ULL << 20, /*expect_drive_stage=*/false);
            run_with_budget(256ULL << 20, /*expect_drive_stage=*/true);
            std::printf("metal_stage_admission_budget_ok\n");
        } else {
            std::printf("metal budget phase skipped (open_direct unavailable: %s)\n", berr.c_str());
        }
        ggml_backend_buffer_free(bmapped);
        ggml_free(bctx);
        munmap(bmap, bmap_bytes);
    }

    plain_buf_owned.reset();
    dev_buf_owned.reset();
    plain_ctx_owned.reset();
    dev_ctx_owned.reset();
    std::printf("SSD_METAL_DENSE_STREAM_OK\n");
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "SSD_METAL_DENSE_STREAM_FAILED: %s\n", e.what());
        return 1;
    }
}

#else
int main() {
    return 77;
}
#endif
