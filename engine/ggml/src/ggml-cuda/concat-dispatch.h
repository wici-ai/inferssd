#pragma once

#include "ggml.h"

#include <climits>
#include <cstddef>
#include <cstdint>

#define CUDA_CONCAT_BLOCK_SIZE         256
#define CUDA_CONCAT_TILED_ROWS         64
#define CUDA_CONCAT_TILED_THREADS      256
#define CUDA_CONCAT_TILED_MAX_SRC1_NE0 32
#define CUDA_CONCAT_TILED_MAX_DST_NE0  64

// fastdiv(n, magic) computes __umulhi(n, m) + n in uint32_t, which can overflow 32 bits for n > INT32_MAX.
static inline bool ggml_cuda_concat_flat_can_use_fastdiv(
        int64_t total, int64_t ne0, int64_t ne1, int64_t ne2) {
    return total > 0 && total <= INT32_MAX &&
           ne0 > 0 && ne0 <= INT32_MAX &&
           ne1 > 0 && ne1 <= INT32_MAX &&
           ne2 > 0 && ne2 <= INT32_MAX;
}

// Eligibility for concat_dim0_f32_src1_trans_tiled:
// - narrow destination width (<= 64, i.e. <= 2 warps) so 64-row tiling avoids serializing wide src0
//   prefixes and stays bounded to <= 4096 elements per tile (provably free of loop-increment overflow)
// - enough 64-row tiled blocks across planes to saturate the device's SMs (>= nsm)
static inline bool ggml_cuda_concat_tiled_eligible(
        int32_t dim, enum ggml_type type,
        int64_t ne00, int64_t ne10, int64_t dst_ne0, int64_t dst_ne1, int64_t dst_ne2, int64_t dst_ne3,
        size_t nb00, size_t nb10, size_t nb11, size_t dst_nb0,
        int nsm) {
    if (dim != 0 || type != GGML_TYPE_F32) {
        return false;
    }
    if (nb00 != sizeof(float) || dst_nb0 != sizeof(float) ||
        nb11 != sizeof(float) || nb10 <= sizeof(float)) {
        return false;
    }
    if (ne00 <= 0 || ne10 <= 0 || ne10 > CUDA_CONCAT_TILED_MAX_SRC1_NE0 ||
        dst_ne0 <= 0 || dst_ne0 > CUDA_CONCAT_TILED_MAX_DST_NE0 ||
        dst_ne1 <= 0 || dst_ne1 > INT32_MAX ||
        dst_ne2 <= 0 || dst_ne2 > INT32_MAX ||
        dst_ne3 <= 0 || dst_ne2 * dst_ne3 > 65535) {
        return false;
    }
    // Guarantee unsigned loop induction k += CUDA_CONCAT_TILED_THREADS cannot wrap past UINT32_MAX.
    const uint64_t max_tile_elems = (uint64_t) CUDA_CONCAT_TILED_ROWS * (uint64_t) dst_ne0;
    if (max_tile_elems > (uint64_t) UINT32_MAX - CUDA_CONCAT_TILED_THREADS) {
        return false;
    }
    const int64_t n_row_tiles = (dst_ne1 + CUDA_CONCAT_TILED_ROWS - 1) / CUDA_CONCAT_TILED_ROWS;
    const int64_t n_planes    = dst_ne2 * dst_ne3;
    return nsm > 0 && n_row_tiles * n_planes >= (int64_t) nsm;
}
