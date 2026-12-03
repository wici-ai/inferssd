// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "mtmd.h"

#include <filesystem>
#include <random>
#include <string>

int main() {
    ggml_backend_load_all();
    ggml_backend_device device{};
    // Exercise discrete-device placement with a real buffer allocator on CPU-only CI.
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    device.iface.get_buffer_type = [](ggml_backend_dev_t) {
        return ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    };

    const auto path = std::filesystem::temp_directory_path() /
            ("inferssd-generator-fit-" + std::to_string(std::random_device{}()) + ".gguf");
    ggml_context_ptr tensors(ggml_init({65536, nullptr, false}));
    gguf_context_ptr header(gguf_init_empty());
    const auto add = [&](const char * name, int64_t width) {
        auto * tensor = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, width);
        ggml_set_name(tensor, name);
        gguf_add_tensor(header.get(), tensor);
    };
    add("a.gen.block.weight", 256);
    add("a.spk.proj.weight", 128);
    add("voice.default", 64);
    add("v.unused.weight", 512);
    const auto write = [&](const char * generator, const char * encoder) {
        gguf_set_val_str(header.get(), "clip.gen.audio.projector_type", generator);
        gguf_set_val_str(header.get(), "clip.audio.projector_type", encoder);
        GGML_ASSERT(gguf_write_to_file(header.get(), path.string().c_str(), false));
    };
    const auto check = [&](bool speaker, size_t room, size_t total, size_t resident) {
        mtmd_projector_placement result{};
        GGML_ASSERT(mtmd_projector_fit(path.string().c_str(), &device, room, true, speaker, &result));
        GGML_ASSERT(result.tensor_bytes == total);
        GGML_ASSERT(result.resident_bytes == resident);
        GGML_ASSERT(result.allocation_bytes >= resident && result.allocation_bytes <= room);
    };
    write("pockettts_gen", "pockettts_spkenc");
    check(false, 8192, 1792, 1792);
    check(false, 256, 1792, 256);
    check(false, 0, 1792, 0);
    write("pockettts_gen", "");
    check(true, 8192, 1280, 1280);
    write("fish_s2_gen", "fish_s2_enc");
    check(false, 8192, 1280, 1280);
    check(true, 8192, 1792, 1792);
    std::filesystem::remove(path);
}
