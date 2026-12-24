#undef NDEBUG
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/stream/transport-core.h"
#include <cassert>
#include <cstdlib>
#include <new>

static thread_local bool fail_next_allocation = false;
void * operator new(std::size_t size) {
    if (fail_next_allocation) {
        fail_next_allocation = false;
        throw std::bad_alloc();
    }
    if (void * ptr = std::malloc(size ? size : 1)) { return ptr; }
    throw std::bad_alloc();
}
void operator delete(void * ptr) noexcept { std::free(ptr); }
void operator delete(void * ptr, std::size_t) noexcept { std::free(ptr); }

static void test_transport_owner_allocation_failure() {
    ssd::runtime_services services{};
    ssd::gpu::stream_transport_ops ops{};
    int destroyed = 0;
    ops.destroy_backend = [](void * ctx) noexcept { ++*static_cast<int *>(ctx); };
    // The caller has handed over its backend even if the owner cannot be allocated.
    fail_next_allocation = true;
    void * handle = ssd::gpu::stream_transport_create(&services, &ops, &destroyed, nullptr, 0);
    assert(!handle && !fail_next_allocation && destroyed == 1);
}

int main() {
    test_transport_owner_allocation_failure();
    ssd::platform::file_identity file;
    file.device = 7; file.id_lo = 11; file.id_hi = 29; file.size = 4096;
    file.mtime_ns = 13000000017; file.ctime_ns = -1000000000 + 23; // before the epoch: -1 s + 23 ns
    const auto source = ssd_vram_source_identity(file, 32, 64);
    assert(source.device == 7 && source.inode == 11 && source.inode_hi == 29 && source.size == 4096 &&
           source.offset == 32 && source.bytes == 64);
    // Seconds and nanoseconds as POSIX stat splits them.
    assert(source.mtime_s == 13 && source.mtime_ns == 17 && source.ctime_s == -1 && source.ctime_ns == 23);
    file.ctime_ns = -1; // 1 ns before the epoch
    const auto early = ssd_vram_source_identity(file, 32, 64);
    assert(early.ctime_s == -1 && early.ctime_ns == 999999999);
}
