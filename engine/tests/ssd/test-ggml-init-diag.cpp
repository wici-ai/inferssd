// Regression test: ggml_init logs allocation size and OS error before aborting
// when mem_buffer allocation fails.

#include "ggml.h"

#include <cerrno>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

std::jmp_buf g_abort_jmp;
volatile int g_aborted = 0;
std::string g_logs;
std::string g_abort_msg;

void capture_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (text) {
        g_logs += text;
    }
}

void capture_abort(const char * message) {
    g_aborted = 1;
    if (message) {
        g_abort_msg = message;
    }
    std::longjmp(g_abort_jmp, 1);
}

void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\nlogs:\n%s\nabort:\n%s\n",
            what, g_logs.c_str(), g_abort_msg.c_str());
        std::exit(1);
    }
}

} // namespace

int main() {
    ggml_log_set(capture_log, nullptr);
    ggml_set_abort_callback(capture_abort);

    // Aligned huge size guaranteed to fail allocation immediately without touching RAM.
    const size_t huge_bytes = (SIZE_MAX / 4) & ~(size_t(64) - 1);
    struct ggml_init_params params = {
        /*.mem_size   =*/ huge_bytes,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    if (setjmp(g_abort_jmp) == 0) {
        (void) ggml_init(params);
    }

    require(g_aborted == 1, "expected ggml_init to abort on unallocatable mem_buffer");
    require(g_abort_msg.find("ctx->mem_buffer != NULL") != std::string::npos,
        "expected GGML_ASSERT(ctx->mem_buffer != NULL)");

    const std::string expected_prefix =
        "ggml_init: mem_buffer alloc failed (" + std::to_string(huge_bytes) + " B, no_alloc=1, errno=";
    require(g_logs.find(expected_prefix) != std::string::npos,
        "expected ggml_init allocation diagnostic with bytes, no_alloc, and errno");
#if defined(_WIN32)
    require(g_logs.find("ggml_init: win32_err=") != std::string::npos,
        "expected Win32 error and memory status diagnostic");
#endif

    std::printf("ggml_init_diag: PASS\n");
    return 0;
}
