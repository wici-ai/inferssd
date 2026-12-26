// Regression test: ggml_init synchronously includes allocation size and OS error
// details in its ggml_abort message when ctx or mem_buffer allocation fails,
// even when the ggml log callback defers output and mutates errno.

#include "ggml.h"

#include <cerrno>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__) && defined(__GLIBC__)
extern "C" void * __libc_malloc(size_t size);
static volatile int g_fail_next_malloc = 0;
static volatile size_t g_failed_size = 0;

extern "C" void * malloc(size_t size) {
    if (g_fail_next_malloc) {
        g_fail_next_malloc = 0;
        g_failed_size = size;
        errno = ENOMEM;
        return nullptr;
    }
    return __libc_malloc(size);
}
#endif

namespace {

std::jmp_buf g_abort_jmp;
volatile int g_aborted = 0;
bool g_logged = false;
char g_abort_msg[2048];

// Simulate an asynchronous/deferred logger that drops pending lines on abort
// and mutates errno before ggml_init reaches its fatal report.
void deferred_log_clobber_errno(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) text;
    (void) user_data;
    g_logged = true;
    errno = EINVAL;
}

void capture_abort(const char * message) {
    g_aborted = 1;
    if (message) {
        std::snprintf(g_abort_msg, sizeof(g_abort_msg), "%s", message);
    } else {
        g_abort_msg[0] = '\0';
    }
    std::longjmp(g_abort_jmp, 1);
}

void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\nabort:\n%s\n", what, g_abort_msg);
        std::exit(1);
    }
}

void test_mem_buffer_alloc_failure() {
    g_aborted = 0;
    g_abort_msg[0] = '\0';
    errno = 0;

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

    const std::string abort_str(g_abort_msg);
    require(g_aborted == 1, "expected ggml_init to abort on unallocatable mem_buffer");
    require(!g_logged, "mem_buffer failure reached a potentially allocating logger before abort");
    require(abort_str.find("GGML_ASSERT(ctx->mem_buffer != NULL) failed") != std::string::npos,
        "expected preserved GGML_ASSERT(ctx->mem_buffer != NULL) failed text");

    const std::string expected_diag =
        "ggml_init mem_buffer alloc failed (" + std::to_string(huge_bytes) +
        " B, no_alloc=1, errno=" + std::to_string(ENOMEM);
#if defined(_WIN32)
    const std::string prefix = expected_diag + ", win32_err=";
    const auto pos = abort_str.find(prefix);
    require(pos != std::string::npos, "expected bytes, no_alloc, ENOMEM and Win32 error");
    const char * value = abort_str.c_str() + pos + prefix.size();
    const size_t digits = std::strspn(value, "0123456789");
    require(digits > 0 && (value[digits] == ',' || value[digits] == ')'),
        "expected a numeric Win32 error code");
#else
    require(abort_str.find(expected_diag + ")") != std::string::npos,
        "expected synchronous fatal abort message with bytes, no_alloc, and preserved ENOMEM");
#endif
}

#if defined(__linux__) && defined(__GLIBC__)
void test_context_struct_alloc_failure() {
    g_aborted = 0;
    g_abort_msg[0] = '\0';
    errno = 0;

    struct ggml_init_params params = {
        /*.mem_size   =*/ 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    if (setjmp(g_abort_jmp) == 0) {
        g_fail_next_malloc = 1;
        (void) ggml_init(params);
    }
    g_fail_next_malloc = 0;

    const std::string abort_str(g_abort_msg);
    require(g_aborted == 1, "expected ggml_init to abort on ggml_context malloc failure");
    require(!g_logged, "context failure reached a potentially allocating logger before abort");
    require(abort_str.find("GGML_ASSERT(ctx != NULL) failed") != std::string::npos,
        "expected GGML_ASSERT(ctx != NULL) failed text");
    const std::string expected_diag =
        "ggml_init ggml_context alloc failed (" + std::to_string(g_failed_size) +
        " B, no_alloc=1, errno=" + std::to_string(ENOMEM) + ")";
    require(abort_str.find(expected_diag) != std::string::npos,
        "expected bytes, no_alloc=1 and ENOMEM in ggml_context fatal abort message");
}
#endif

} // namespace

int main() {
    // Prime ggml_init once so one-time initialization runs before any failure injection.
    {
        struct ggml_init_params warmup = { 4096, nullptr, true };
        struct ggml_context * ctx = ggml_init(warmup);
        ggml_free(ctx);
    }

    ggml_log_set(deferred_log_clobber_errno, nullptr);
    ggml_set_abort_callback(capture_abort);

    test_mem_buffer_alloc_failure();
#if defined(__linux__) && defined(__GLIBC__)
    test_context_struct_alloc_failure();
#endif

    std::printf("ggml_init_diag: PASS\n");
    return 0;
}
