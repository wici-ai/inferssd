# mtmd

find_package(Threads REQUIRED)

add_library(mtmd
            mtmd.cpp
            mtmd-audio.cpp
            mtmd-llama-weights.cpp
            voxcpm2-residual.cpp
            voxcpm2.cpp
            mtmd-audio-file.h
            tiny-voca.cpp
            soprano.cpp
            soprano.h
            chatterbox.cpp
            chatterbox.h
            kokoro.cpp
            lfm3a.cpp
            moshi.cpp
            yue2.cpp yue2.h
            music-vae.cpp
            music3.cpp
            pockettts.cpp
            qwen3tts.cpp
            qwen3tts.h
            qwen3tts-graph.h
            qwen3tts-speaker.h
            zonos3.cpp
            zonos3.h
            qwen3tts-reference.h
            pockettts.h
            pockettts-graph.h
            mtmd-image.cpp
            mtmd.h
            mtmd-helper.cpp
            mtmd-helper.h
            clip.cpp
            clip.h
            clip-impl.h
            clip-model.h
            clip-graph.h
            models/models.h
            models/chatterbox-gen.cpp
            models/chatterbox-spkenc.cpp
            models/chatterbox.h
            models/cogvlm.cpp
            models/parakeet.cpp
            models/nemotron-transcribe.cpp
            models/conformer.cpp
            models/dots3note.cpp
            models/dotsocr.cpp
            models/exaone4_5.cpp
            models/inkling2v.cpp
            models/lfm3vl.cpp
            models/lfm3a.cpp
            models/lfm3a-gen.cpp
            models/magevl.cpp
            models/mimovl.cpp
            models/mimo-audio.cpp
            models/minimax-m3.cpp
            models/gemma4a.cpp
            models/gemma4ua.cpp
            models/gemma4uv.cpp
            models/gemma4v.cpp
            models/glm4v.cpp
            models/sensenova-u1.cpp
            models/granite4-vision.cpp
    models/granite-speech.cpp
    models/vibevoice-asr.cpp
            models/hunyuanocr.cpp
            models/internvl.cpp
            models/kimivl.cpp
            models/kimik25.cpp
            models/nemotron-v2-vl.cpp
            models/llama4.cpp
            models/llava.cpp
            models/minicpmv.cpp
            models/paddleocr.cpp
            models/pixtral.cpp
            models/qwen2vl.cpp
            models/qwen3vl.cpp
            models/qwen3a.cpp
            models/step3vl.cpp
            models/muse-glimmer.cpp
            models/muse-spark-audio.cpp
            models/siglip.cpp
            models/whisper-enc.cpp
            models/voxtral-rt.cpp
            models/deepseekocr.cpp
            models/deepseek4v.cpp
            models/deepseekocr2.cpp
            models/mobilenetv5.cpp
            models/youtuvl.cpp
            models/yasa2.cpp
            models/tiny-voca.cpp
            models/kokoro.cpp
            models/moshi.cpp
            models/mtmd-audio-causal-graph.cpp
            models/voxcpm2.cpp
            models/pockettts.cpp
            models/pockettts-codec.cpp
            models/zonos3-codec.cpp
            models/zonos3-speaker.cpp
            models/qwen3tts.cpp
            models/qwen3tts-speaker.cpp
            models/qwen3tts-reference.cpp
            )

set_target_properties(mtmd PROPERTIES
    VERSION ${LLAMA_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_link_libraries     (mtmd PUBLIC ggml llama)
target_link_libraries     (mtmd PRIVATE ggml-ssd-stream Threads::Threads)
target_include_directories(mtmd PUBLIC  .)
target_include_directories(mtmd PRIVATE ../..)
target_include_directories(mtmd PRIVATE ../../vendor)
target_compile_features   (mtmd PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties     (mtmd PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(mtmd PRIVATE MTMD_BUILD)
    target_compile_definitions(mtmd PUBLIC  LLAMA_SHARED)
endif()

set(MTMD_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd-helper.h
    )

set_target_properties(mtmd
    PROPERTIES
    PUBLIC_HEADER "${MTMD_PUBLIC_HEADERS}")

set_target_properties(mtmd
    PROPERTIES
    PRIVATE_HEADER debug/mtmd-debug.h)

install(TARGETS mtmd LIBRARY PUBLIC_HEADER)

if (NOT MSVC)
    # for stb_image.h and miniaudio.h
    target_compile_options(mtmd PRIVATE -Wno-cast-qual)
endif()

if (ANDROID)
    # miniaudio.h defines ma_android_sdk_version() without a prior prototype
    target_compile_options(mtmd PRIVATE -Wno-missing-prototypes)
endif()

if (TARGET BUILD_INFO)
    add_dependencies(mtmd        BUILD_INFO)
    add_dependencies(mtmd-helper BUILD_INFO)
endif()

# if mtmd is linked against llama-common, we throw an error
if (TARGET mtmd)
    get_target_property(libs mtmd LINK_LIBRARIES)
    if (libs AND "llama-common" IN_LIST libs)
        message(FATAL_ERROR "mtmd is designed to be a public library.\n"
                            "It must not link against llama-common")
    endif()
endif()

add_executable(llama-llava-cli    deprecation-warning.cpp)
add_executable(llama-gemma3-cli   deprecation-warning.cpp)
add_executable(llama-minicpmv-cli deprecation-warning.cpp)
add_executable(llama-qwen2vl-cli  deprecation-warning.cpp)

set(TARGET llama-mtmd-cli)
add_executable         (${TARGET} mtmd-cli.cpp)
set_target_properties  (${TARGET} PROPERTIES OUTPUT_NAME llama-mtmd-cli)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries  (${TARGET} PRIVATE llama-common mtmd Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# mtmd-debug tool
add_executable(llama-mtmd-debug debug/mtmd-debug.cpp)
set_target_properties(llama-mtmd-debug PROPERTIES OUTPUT_NAME llama-mtmd-debug)
target_link_libraries(llama-mtmd-debug PRIVATE llama-common mtmd Threads::Threads)
target_compile_features(llama-mtmd-debug PRIVATE cxx_std_17)
