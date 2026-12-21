# C-ABI shared library exposing InferSSD's per-OS direct file opens and read ring
# (io_uring on Linux, IoRing/overlapped on Windows, reader pool on macOS).
add_library(inferssd-io SHARED inferssd_io.cpp inferssd_io.h)
set_target_properties(inferssd-io PROPERTIES
    OUTPUT_NAME "inferssd_io"
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(inferssd-io PRIVATE cxx_std_17)
target_compile_definitions(inferssd-io PRIVATE INFERSSD_IO_BUILD)
target_include_directories(inferssd-io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
if (MSVC)
    target_compile_options(inferssd-io PRIVATE /W4)
else()
    target_compile_options(inferssd-io PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
endif()

if (TARGET ggml-ssd-linux-ring)
    target_link_libraries(inferssd-io PRIVATE ggml-ssd-linux-ring)
elseif (TARGET ggml-ssd-win-ring)
    target_link_libraries(inferssd-io PRIVATE ggml-ssd-win-ring shell32)
else()
    target_link_libraries(inferssd-io PRIVATE ggml-ssd-pool-ring)
endif()
target_link_libraries(inferssd-io PRIVATE ggml-ssd-platform)

# The static ring and platform objects were compiled with their own visibility.
if (APPLE)
    target_link_options(inferssd-io PRIVATE "-Wl,-exported_symbol,_inferssd_io_*")
elseif (UNIX)
    target_link_options(inferssd-io PRIVATE "-Wl,--exclude-libs,ALL")
endif()

install(TARGETS inferssd-io LIBRARY RUNTIME ARCHIVE)
