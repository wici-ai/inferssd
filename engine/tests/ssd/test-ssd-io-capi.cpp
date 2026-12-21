// Contract tests for the libinferssd_io C ABI: direct/buffered opens, file identity,
// positional reads, and pipelined OS read-ring batch execution.
#include "inferssd_io.h"
#include "platform/memory.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "test-ssd-io-capi:%d: assertion failed: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct aligned_buf {
    void * ptr = nullptr;
    size_t len = 0;

    aligned_buf(size_t align, size_t nbytes) : len(nbytes) {
        ptr = ssd::platform::aligned_alloc_bytes(align, nbytes);
        CHECK(ptr != nullptr);
        std::memset(ptr, 0, nbytes);
    }
    ~aligned_buf() {
        if (ptr) {
            ssd::platform::aligned_free(ptr);
        }
    }
    aligned_buf(const aligned_buf &) = delete;
    aligned_buf & operator=(const aligned_buf &) = delete;
    uint8_t * bytes() const { return static_cast<uint8_t *>(ptr); }
};

std::filesystem::path make_temp_dir() {
#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const auto base = std::filesystem::current_path() / ("inferssd-io-capi-test-" + std::to_string(pid));
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base);
    return base;
}

std::vector<uint8_t> make_pattern(size_t nbytes, uint8_t seed) {
    std::vector<uint8_t> data(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        data[i] = static_cast<uint8_t>((i * 31u + seed + (i >> 8)) & 0xffu);
    }
    return data;
}

void write_file(const std::filesystem::path & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    CHECK(out.good());
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    out.flush();
    CHECK(out.good());
}

} // namespace

int main() {
    // 1. ABI version and default backend name.
    CHECK(inferssd_io_abi_version() == INFERSSD_IO_ABI_VERSION);
    const char * default_backend = inferssd_io_backend_name(nullptr);
    CHECK(default_backend != nullptr && std::strlen(default_backend) > 0);
#if defined(__linux__)
    CHECK(std::strcmp(default_backend, "io_uring") == 0);
#endif

    // 2. Invalid arguments and error boundaries.
    int32_t err = 0;
    CHECK(inferssd_io_open_direct(nullptr, &err) == -1 && err == EINVAL);
    CHECK(inferssd_io_open_buffered("", &err) == -1 && err == EINVAL);
    CHECK(inferssd_io_is_direct(-1) == 0);
    CHECK(inferssd_io_direct_alignment(-1) == 4096u);
    inferssd_io_file_identity bad_id{};
    CHECK(inferssd_io_file_identity_get(-1, &bad_id) == -EBADF);
    CHECK(inferssd_io_file_identity_get(0, nullptr) == -EINVAL);
    CHECK(inferssd_io_pread_some(-1, &bad_id, 16, 0) == -EBADF);
    CHECK(inferssd_io_ring_create(0, &err) == nullptr && err == EINVAL);
    inferssd_io_ring_destroy(nullptr);

    const auto tmp_dir = make_temp_dir();
    const auto aligned_path = tmp_dir / "aligned.bin";
    const auto tail_path = tmp_dir / "unaligned_tail.bin";
    const auto replace_path = tmp_dir / "replaceable.bin";
    const auto replacement_tmp = tmp_dir / "replacement.tmp";

    // 64 KiB aligned file (16 pages) and 10000-byte unaligned-EOF file.
    const auto aligned_data = make_pattern(64u * 1024u, 7u);
    const auto tail_data = make_pattern(10000u, 23u);
    const auto repl_a = make_pattern(8192u, 41u);
    const auto repl_b = make_pattern(12288u, 99u);
    write_file(aligned_path, aligned_data);
    write_file(tail_path, tail_data);
    write_file(replace_path, repl_a);

    // 3. Direct vs buffered open, is_direct, direct_alignment.
    int32_t fd_buf = inferssd_io_open_buffered(aligned_path.string().c_str(), &err);
    CHECK(fd_buf >= 0 && err == 0);
    CHECK(inferssd_io_is_direct(fd_buf) == 0);

    int32_t fd_direct = inferssd_io_open_direct(aligned_path.string().c_str(), &err);
    bool have_direct = (fd_direct >= 0);
    if (have_direct) {
        CHECK(err == 0);
        CHECK(inferssd_io_is_direct(fd_direct) == 1);
        const uint64_t align = inferssd_io_direct_alignment(fd_direct);
        CHECK(align >= 1u && (align & (align - 1u)) == 0u && align <= 65536u);
#if defined(__APPLE__)
        CHECK(align == 1u);
#elif defined(__linux__)
        CHECK(align == 4096u);
#endif
    } else {
        // Only acceptable if the underlying filesystem explicitly refuses O_DIRECT.
        CHECK(err == EINVAL || err == EOPNOTSUPP);
        fd_direct = inferssd_io_open_buffered(aligned_path.string().c_str(), &err);
        CHECK(fd_direct >= 0);
    }

    // 4. File identity and replaced-file inode/identity change detection.
    int32_t fd_repl_a = inferssd_io_open_buffered(replace_path.string().c_str(), &err);
    CHECK(fd_repl_a >= 0);
    inferssd_io_file_identity id_a1{}, id_a2{};
    CHECK(inferssd_io_file_identity_get(fd_repl_a, &id_a1) == 0);
    CHECK(inferssd_io_file_identity_get(fd_repl_a, &id_a2) == 0);
    CHECK(id_a1.device == id_a2.device && id_a1.id_lo == id_a2.id_lo &&
          id_a1.id_hi == id_a2.id_hi && id_a1.size == repl_a.size());

    write_file(replacement_tmp, repl_b);
    // Close before rename for Windows NTFS safety; replacement_tmp already holds a distinct inode/id.
    inferssd_io_close(fd_repl_a);
    std::filesystem::rename(replacement_tmp, replace_path);
    int32_t fd_repl_b = inferssd_io_open_buffered(replace_path.string().c_str(), &err);
    CHECK(fd_repl_b >= 0);
    inferssd_io_file_identity id_b{};
    CHECK(inferssd_io_file_identity_get(fd_repl_b, &id_b) == 0);
    CHECK(id_b.size == repl_b.size());
    CHECK(id_a1.id_lo != id_b.id_lo || id_a1.id_hi != id_b.id_hi || id_a1.size != id_b.size);
    inferssd_io_close(fd_repl_b);

    // 5. pread_some (buffered, direct aligned, and direct unaligned-EOF).
    {
        uint8_t buf[31]{};
        CHECK(inferssd_io_pread_some(fd_buf, buf, sizeof(buf), 17u) == 31);
        CHECK(std::memcmp(buf, aligned_data.data() + 17u, sizeof(buf)) == 0);
        CHECK(inferssd_io_pread_some(fd_buf, buf, sizeof(buf), UINT64_MAX) == -EINVAL);
    }
    {
        aligned_buf buf(4096u, 16384u);
        const int64_t n = inferssd_io_pread_some(fd_direct, buf.ptr, 16384u, 8192u);
        CHECK(n == 16384);
        CHECK(std::memcmp(buf.bytes(), aligned_data.data() + 8192u, 16384u) == 0);
    }
    int32_t fd_tail = have_direct
        ? inferssd_io_open_direct(tail_path.string().c_str(), &err)
        : inferssd_io_open_buffered(tail_path.string().c_str(), &err);
    CHECK(fd_tail >= 0);
    {
        aligned_buf buf(4096u, 12288u);
        const int64_t n = inferssd_io_pread_some(fd_tail, buf.ptr, 12288u, 0u);
        CHECK(n == static_cast<int64_t>(tail_data.size()));
        CHECK(std::memcmp(buf.bytes(), tail_data.data(), tail_data.size()) == 0);
    }

    // 6. Read ring creation, backend name, empty batch, and pipelined batch > depth.
    inferssd_io_ring * ring = inferssd_io_ring_create(4u, &err);
    CHECK(ring != nullptr && err == 0);
    const char * ring_backend = inferssd_io_backend_name(ring);
    CHECK(ring_backend != nullptr && std::strlen(ring_backend) > 0);
#if defined(__linux__)
    CHECK(std::strcmp(ring_backend, "io_uring") == 0);
#endif

    // Empty batch is a no-op.
    CHECK(inferssd_io_ring_read_batch(ring, nullptr, 0u, nullptr) == 0);
    CHECK(inferssd_io_ring_read_batch(nullptr, nullptr, 0u, nullptr) == -EINVAL);

    // 12 aligned 4 KiB reads across ring of depth 4 (count > depth), out-of-order offsets.
    {
        constexpr uint32_t k_count = 12u;
        aligned_buf slab(4096u, k_count * 4096u);
        std::vector<inferssd_io_read_req> reqs(k_count);
        std::vector<inferssd_io_completion> comps(k_count);
        for (uint32_t i = 0; i < k_count; ++i) {
            const uint32_t page = (i * 5u + 3u) % 16u;
            reqs[i].fd        = fd_direct;
            reqs[i]._pad      = 0u;
            reqs[i].offset    = static_cast<uint64_t>(page) * 4096u;
            reqs[i].nbytes    = 4096u;
            reqs[i].dst       = slab.bytes() + static_cast<size_t>(i) * 4096u;
            reqs[i].user_data = 0x1000u + static_cast<uint64_t>(i) * 17u;
        }
        CHECK(inferssd_io_ring_read_batch(ring, reqs.data(), k_count, comps.data()) == 0);
        for (uint32_t i = 0; i < k_count; ++i) {
            CHECK(comps[i].user_data == reqs[i].user_data);
            CHECK(comps[i].res == 4096);
            CHECK(std::memcmp(reqs[i].dst, aligned_data.data() + reqs[i].offset, 4096u) == 0);
        }
    }

    // 7. Unaligned-EOF direct read, invalid fd (-1 and closed fd), unaligned dst, zero-len read in one batch.
    int32_t fd_closed = inferssd_io_open_buffered(aligned_path.string().c_str(), &err);
    CHECK(fd_closed >= 0);
    inferssd_io_close(fd_closed);
    {
        aligned_buf tail_buf(4096u, 12288u);
        aligned_buf ok_buf(4096u, 4096u);
        aligned_buf dummy_buf(4096u, 4096u);

        inferssd_io_read_req reqs[6]{};
        // [0] unaligned-EOF direct read (request 12288, file is 10000 bytes)
        reqs[0] = { fd_tail, 0u, 0u, 12288u, tail_buf.ptr, 101u };
        // [1] negative fd -> -EBADF
        reqs[1] = { -1, 0u, 0u, 4096u, dummy_buf.ptr, 102u };
        // [2] closed fd -> kernel returns -EBADF without breaking ring
        reqs[2] = { fd_closed, 0u, 0u, 4096u, dummy_buf.ptr, 103u };
        // [3] unaligned dst -> -EINVAL
        reqs[3] = { fd_direct, 0u, 0u, 4096u, dummy_buf.bytes() + 1u, 104u };
        // [4] zero-byte read -> 0
        reqs[4] = { fd_direct, 0u, 0u, 0u, ok_buf.ptr, 105u };
        // [5] valid aligned read after errors -> 4096
        reqs[5] = { fd_direct, 0u, 4096u, 4096u, ok_buf.ptr, 106u };

        inferssd_io_completion comps[6]{};
        CHECK(inferssd_io_ring_read_batch(ring, reqs, 6u, comps) == 0);

        CHECK(comps[0].user_data == 101u && comps[0].res == static_cast<int64_t>(tail_data.size()));
        CHECK(std::memcmp(tail_buf.bytes(), tail_data.data(), tail_data.size()) == 0);
        CHECK(comps[1].user_data == 102u && comps[1].res == -EBADF);
        CHECK(comps[2].user_data == 103u && comps[2].res < 0);
        CHECK(comps[3].user_data == 104u && comps[3].res == -EINVAL);
        CHECK(comps[4].user_data == 105u && comps[4].res == 0);
        CHECK(comps[5].user_data == 106u && comps[5].res == 4096);
        CHECK(std::memcmp(ok_buf.bytes(), aligned_data.data() + 4096u, 4096u) == 0);
    }

    // Invalid ranges fail individually, including between two valid reads.
    {
        aligned_buf slab(4096u, 5u * 4096u);
        std::vector<inferssd_io_read_req> reqs = {
            { fd_direct, 0u, 0u, 4096u, slab.ptr, 201u },
            { fd_direct, 0u, UINT64_MAX, 4096u, slab.bytes() + 4096u, 202u },
#if defined(_WIN32)
            { fd_direct, 0u, 512u, 4096u, slab.bytes() + 8192u, 203u },
            { fd_direct, 0u, 0u, 512u, slab.bytes() + 12288u, 204u },
#endif
            { fd_direct, 0u, 4096u, 4096u, slab.bytes() + 16384u, 205u },
        };
        std::vector<inferssd_io_completion> comps(reqs.size());
        CHECK(inferssd_io_ring_read_batch(ring, reqs.data(), uint32_t(reqs.size()), comps.data()) == 0);
        for (size_t i = 0; i < reqs.size(); ++i) {
            CHECK(comps[i].user_data == reqs[i].user_data);
            if (i == 0 || i == reqs.size() - 1) {
                CHECK(comps[i].res == 4096);
                CHECK(std::memcmp(reqs[i].dst, aligned_data.data() + reqs[i].offset, 4096u) == 0);
            } else {
                CHECK(comps[i].res == -EINVAL);
            }
        }
    }

    // 8. Ring remains healthy for a follow-up batch after error completions.
    {
        aligned_buf ok_buf(4096u, 4096u);
        inferssd_io_read_req req{ fd_direct, 0u, 12288u, 4096u, ok_buf.ptr, 777u };
        inferssd_io_completion comp{};
        CHECK(inferssd_io_ring_read_batch(ring, &req, 1u, &comp) == 0);
        CHECK(comp.user_data == 777u && comp.res == 4096);
        CHECK(std::memcmp(ok_buf.bytes(), aligned_data.data() + 12288u, 4096u) == 0);
    }

    inferssd_io_ring_destroy(ring);
    inferssd_io_close(fd_tail);
    inferssd_io_close(fd_direct);
    inferssd_io_close(fd_buf);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("test-ssd-io-capi passed (direct=%d, backend=%s)\n", have_direct ? 1 : 0, default_backend);
    return 0;
}
