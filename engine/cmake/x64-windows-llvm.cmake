# Only declare target system identity when cross-compiling. Setting CMAKE_SYSTEM_NAME in a
# toolchain file forces CMAKE_CROSSCOMPILING=TRUE even on native Windows x64, which sets
# GGML_NATIVE_DEFAULT=OFF and disables ggml's portable x86 SIMD defaults (INS_ENB=OFF)
# whenever GGML_NATIVE=OFF.
if (NOT (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows" AND
         CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"))
    set( CMAKE_SYSTEM_NAME Windows )
    set( CMAKE_SYSTEM_PROCESSOR x86_64 )
endif()

set( CMAKE_C_COMPILER    clang )
set( CMAKE_CXX_COMPILER  clang++ )

# The clang driver links with -l and -L. Keep that per language: CUDA's platform module
# brings MSVC's link flags for every language.
foreach(lang C CXX)
    set( CMAKE_${lang}_LINK_LIBRARY_FLAG "-l" )
    set( CMAKE_${lang}_LIBRARY_PATH_FLAG "-L" )
endforeach()
