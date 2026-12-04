#include "llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static std::vector<char> page_residency(const void * base, size_t bytes, size_t page) {
    std::vector<char> pages((bytes + page - 1) / page);
    require(mincore(reinterpret_cast<caddr_t>(const_cast<void *>(base)), bytes, pages.data()) == 0, "mincore failed");
    return pages;
}

struct temporary_file {
    char path[64] = "/tmp/llama-mmap-dontneed-XXXXXX";
    int fd = -1;

    temporary_file() {
        fd = mkstemp(path);
        require(fd >= 0, "mkstemp failed");
    }

    ~temporary_file() {
        if (fd >= 0) {
            close(fd);
        }
        unlink(path);
    }
};

int main() {
    try {
        const long page_size_long = sysconf(_SC_PAGESIZE);
        require(page_size_long > 0, "sysconf(_SC_PAGESIZE) failed");
        const size_t page = size_t(page_size_long);
        std::vector<uint8_t> expected(5 * page);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = uint8_t(i % 251);
        }
        temporary_file fixture;
        require(write(fixture.fd, expected.data(), expected.size()) == ssize_t(expected.size()), "fixture write failed");
        require(fsync(fixture.fd) == 0, "fixture fsync failed");
        llama_file file(fixture.path, "rb");
        llama_mmap mapping(&file, 0, false);
        const auto * base = static_cast<const uint8_t *>(mapping.addr());
        require(std::memcmp(base, expected.data(), expected.size()) == 0, "initial mapped data differs");
        {
            const auto before = page_residency(base, expected.size(), page);
            for (size_t i = 0; i < 5; ++i) {
                require((before[i] & MINCORE_INCORE) != 0, "expected touched fixture page to be resident");
            }
        }

        size_t advised = 0;
        require(mapping.dontneed_fragment(page + 17, 4 * page - 19, &advised), "dontneed_fragment failed");
        require(advised == page, "advice included a partial boundary page");
        require(mapping.addr() == base, "advice changed the mapping address");
        {
            const auto after = page_residency(base, expected.size(), page);
            require((after[0] & MINCORE_INCORE) != 0, "prefix page 0 evicted");
            require((after[1] & MINCORE_INCORE) != 0, "boundary page 1 evicted");
            require((after[2] & MINCORE_INCORE) == 0, "advised whole page 2 remained resident in UBC");
            require((after[3] & MINCORE_INCORE) != 0, "boundary page 3 evicted");
            require((after[4] & MINCORE_INCORE) != 0, "suffix page 4 evicted");
        }
        require(std::memcmp(base, expected.data(), expected.size()) == 0, "advice changed mapped data or boundary pages");
        advised = 1;
        require(mapping.dontneed_fragment(17, page - 19, &advised), "empty whole-page range failed");
        require(advised == 0, "partial-page range reported advice");

        // Darwin msync must reject an unmapped range with ENOMEM.
        mapping.unmap_fragment(2 * page, 3 * page);
        errno = 0;
        require(!mapping.dontneed_fragment(2 * page, 3 * page), "unmapped advice falsely reported success");
        require(errno == ENOMEM, "unmapped advice did not report ENOMEM");
        require(std::memcmp(base, expected.data(), 2 * page) == 0, "prefix mapping changed");
        require(std::memcmp(base + 3 * page, expected.data() + 3 * page, 2 * page) == 0, "suffix mapping changed");

        // Verify llama_file direct I/O (F_NOCACHE) reads unaligned spans accurately without populating UBC.
        {
            temporary_file direct_fixture;
            require(fcntl(direct_fixture.fd, F_NOCACHE, 1) == 0, "F_NOCACHE on fixture write failed");
            std::vector<uint8_t> direct_expected(8 * page);
            for (size_t i = 0; i < direct_expected.size(); ++i) {
                direct_expected[i] = uint8_t((i * 7 + 13) % 251);
            }
            require(write(direct_fixture.fd, direct_expected.data(), direct_expected.size()) == ssize_t(direct_expected.size()),
                    "direct fixture write failed");
            require(fsync(direct_fixture.fd) == 0, "direct fixture fsync failed");

            llama_file direct_file(direct_fixture.path, "rb", true);
            require(direct_file.has_direct_io(), "llama_file direct I/O not active on Darwin");
            require(direct_file.read_alignment() == 1, "F_NOCACHE should not require alignment bounce buffers");
            require(direct_file.supports_concurrent_read(), "F_NOCACHE direct_file should support concurrent pread");
            const size_t offset = 17;
            const size_t span = 7 * page - 19;
            std::vector<uint8_t> got(span);
            direct_file.seek(offset, SEEK_SET);
            direct_file.read_raw(got.data(), span);
            require(std::memcmp(got.data(), direct_expected.data() + offset, span) == 0, "direct read bytes differ");

            llama_file probe_file(direct_fixture.path, "rb", false);
            llama_mmap probe_map(&probe_file, 0, false);
            const auto after_direct = page_residency(probe_map.addr(), direct_expected.size(), page);
            for (size_t i = 0; i < 8; ++i) {
                require((after_direct[i] & MINCORE_INCORE) == 0, "direct I/O read populated UBC page");
            }
        }

        // Verify concurrent llama_file::read_raw_at() across 4 threads on unaligned/large spans
        // produces byte-exact results without populating UBC.
        {
            temporary_file mt_fixture;
            require(fcntl(mt_fixture.fd, F_NOCACHE, 1) == 0, "F_NOCACHE on MT fixture write failed");
            const size_t n_pages = 256; // 4 MiB on 16 KiB Apple Silicon pages
            std::vector<uint8_t> mt_expected(n_pages * page);
            for (size_t i = 0; i < mt_expected.size(); ++i) {
                mt_expected[i] = uint8_t((i * 131 + (i >> 8) * 17 + 29) & 0xFF);
            }
            require(write(mt_fixture.fd, mt_expected.data(), mt_expected.size()) == ssize_t(mt_expected.size()),
                    "MT fixture write failed");
            require(fsync(mt_fixture.fd) == 0, "MT fixture fsync failed");

            llama_file mt_file(mt_fixture.path, "rb", true);
            require(mt_file.has_direct_io(), "MT direct I/O not active on Darwin");
            require(mt_file.read_alignment() == 1, "MT F_NOCACHE should have alignment 1");
            require(mt_file.supports_concurrent_read(), "MT F_NOCACHE should support concurrent reads");

            struct span_t {
                size_t offs;
                size_t len;
            };
            std::vector<span_t> spans;
            // Partition the entire file into intentionally unaligned spans (varying from tiny to multi-page),
            // plus a zero-length span to test boundary handling.
            spans.push_back({ 0, 0 });
            size_t cursor = 0;
            size_t step_idx = 0;
            while (cursor < mt_expected.size()) {
                const size_t raw_len = ((step_idx % 5) + 1) * page + (step_idx * 137 + 19) % (page - 1);
                const size_t len = std::min(raw_len, mt_expected.size() - cursor);
                spans.push_back({ cursor, len });
                cursor += len;
                ++step_idx;
            }
            require(spans.size() >= 16, "expected at least 16 spans for concurrent read test");

            std::vector<uint8_t> mt_got(mt_expected.size(), 0xA5);
            std::atomic<size_t> next_span{0};
            std::mutex err_mutex;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            for (size_t t = 0; t < 4; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        const size_t idx = next_span.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= spans.size()) {
                            break;
                        }
                        try {
                            mt_file.read_raw_at(mt_got.data() + spans[idx].offs, spans[idx].offs, spans[idx].len);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(err_mutex);
                            if (!first_err) {
                                first_err = std::current_exception();
                            }
                            break;
                        }
                    }
                });
            }
            for (auto & t : workers) {
                t.join();
            }
            if (first_err) {
                std::rethrow_exception(first_err);
            }
            require(std::memcmp(mt_got.data(), mt_expected.data(), mt_expected.size()) == 0,
                    "concurrent read_raw_at bytes differ");

            // Out-of-bounds read_raw_at must throw cleanly.
            bool oob_threw = false;
            try {
                uint8_t byte = 0;
                mt_file.read_raw_at(&byte, mt_expected.size(), 1);
            } catch (const std::runtime_error &) {
                oob_threw = true;
            }
            require(oob_threw, "out-of-bounds read_raw_at did not throw");

            llama_file mt_probe(mt_fixture.path, "rb", false);
            llama_mmap mt_map(&mt_probe, 0, false);
            const auto after_mt = page_residency(mt_map.addr(), mt_expected.size(), page);
            for (size_t i = 0; i < n_pages; ++i) {
                require((after_mt[i] & MINCORE_INCORE) == 0, "concurrent direct I/O read populated UBC page");
            }
        }
        std::puts("PASS mmap dontneed: UBC eviction, boundary pages, unmapped errors and Darwin concurrent direct I/O");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-llama-mmap-dontneed: %s\n", error.what());
        return 1;
    }
    return 0;
}
