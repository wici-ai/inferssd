#include "llama-mmap.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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
        std::puts("PASS mmap dontneed: UBC eviction, boundary pages, unmapped errors and Darwin direct I/O");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-llama-mmap-dontneed: %s\n", error.what());
        return 1;
    }
    return 0;
}
