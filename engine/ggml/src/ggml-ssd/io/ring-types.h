#pragma once
#include <cstddef>
#include <cstdint>

namespace ssd { namespace io {
// The experts a CPU sink keeps in flight on its read ring, three role reads each.
constexpr int expert_ring_depth = 8;
// The request and completion shapes every read ring shares, whatever the OS.
// fd_direct comes from platform::open_direct.
// skip: the bytes a direct read takes before the ones wanted, which are to start at the target's start. A ring whose own
// threads read (pool_ring) moves them there, side by side, and says so (shifted); after any other ring's read they are
// the caller's to move.
struct read_range { int fd_direct; uint64_t offset; size_t nbytes; size_t skip = 0; };
// res is the byte count read, or a negative errno code.
struct completion { uint64_t user_data; int32_t res; uint32_t flags; bool shifted = false; };
// A target registered for fixed reads; its index in the registered vector is
// the tag a fixed read passes.
struct buffer_span { void * base; size_t len; };
}} // namespace ssd::io
