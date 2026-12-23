#include "concat-dispatch.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

static void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

int main() {
    // The 32-bit sum hi + n can overflow above INT32_MAX.
    require(ggml_cuda_concat_flat_can_use_fastdiv(INT32_MAX, 1, INT32_MAX, 1),
            "total == INT32_MAX should allow fastdiv");
    require(!ggml_cuda_concat_flat_can_use_fastdiv((int64_t) INT32_MAX + 1, 4, 32768, 16384),
            "total == INT32_MAX + 1 must use 64-bit div");
    // At index 2684354560 in the last plane, fastdiv by 5 would return 0 instead of 536870912.
    const int64_t total = (int64_t) 5 * 32768 * 16385;
    require(!ggml_cuda_concat_flat_can_use_fastdiv(total, 5, 32768, 16385),
            "(3+2)x32768x16385 must use 64-bit div");
    require(!ggml_cuda_concat_flat_can_use_fastdiv(0, 5, 1, 1),
            "zero total rejected");

    // Tiled dispatch width and SM-saturation boundaries on an 82-SM GPU.
    const size_t f32 = sizeof(float);
    require(ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 32, 32, 64, 8192, 1, 1, f32, 8192*f32, f32, f32, 82),
            "64 columns should be eligible");
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 33, 32, 65, 8192, 1, 1, f32, 8192*f32, f32, f32, 82),
            "65 columns must fall back");
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 31, 33, 64, 8192, 1, 1, f32, 8192*f32, f32, f32, 82),
            "33 transposed columns must fall back");
    // Narrow high-row shapes saturate 82 SMs -> eligible
    require(ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 16, 19, 8192, 1, 1, f32, 8192*f32, f32, f32, 82),
            "(3+16)x8192 on 82 SMs should be eligible");
    require(ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 32, 35, 8192, 1, 1, f32, 8192*f32, f32, f32, 82),
            "(3+32)x8192 on 82 SMs should be eligible");
    require(ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 32, 35, 5248, 1, 1, f32, 5248*f32, f32, f32, 82),
            "(3+32)x5248 (82 tiles) on 82 SMs should be eligible");
    require(ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 1, 4, 128, 64, 1, f32, 128*f32, f32, f32, 82),
            "(3+1)x128x64 (128 tiles) on 82 SMs should be eligible");
    // Low row count under-fills 82 SMs -> rejected
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 32, 35, 1024, 1, 1, f32, 1024*f32, f32, f32, 82),
            "(3+32)x1024 (16 tiles < 82 SMs) must fall back");
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 3, 32, 35, 5184, 1, 1, f32, 5184*f32, f32, f32, 82),
            "(3+32)x5184 (81 tiles < 82 SMs) must fall back");
    // Wide src0 prefix -> rejected
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 128, 16, 144, 2048, 1, 1, f32, 2048*f32, f32, f32, 82),
            "(128+16)x2048 must fall back");
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 1024, 16, 1040, 1024, 1, 1, f32, 1024*f32, f32, f32, 82),
            "(1024+16)x1024 must fall back");
    // A signed 32-bit loop counter would overflow on the final tile increment.
    require(!ggml_cuda_concat_tiled_eligible(0, GGML_TYPE_F32, 33554429, 2, 33554431, 64, 1, 1, f32, 64*f32, f32, f32, 1),
            "(33554429+2)x64 must be rejected");

    std::printf("test-cuda-concat-dispatch: OK\n");
    return 0;
}
