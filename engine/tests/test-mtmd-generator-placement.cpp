// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../tools/mtmd/mtmd-ssd-fit.h"

#include <filesystem>
#include <random>
#include <string>

int main() {
    ggml_backend_load_all();
    ggml_backend_device device{};
    // Exercise discrete-device placement with a real buffer allocator on CPU-only CI.
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    device.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props *) {};
    device.iface.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = size_t(2) << 30; };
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
        GGML_ASSERT(result.companion_bytes == 0);
    };
    write("pockettts_gen", "pockettts_spkenc");
    check(false, 8192, 1792, 1792);
    check(false, 256, 1792, 256);
    check(false, 0, 1792, 0);
    const auto check_pockettts_fit = [&](bool use_gpu, int32_t layers, uint64_t room, uint64_t host, bool stream) {
        common_params params;
        params.mmproj.path = path.string();
        params.mmproj_use_gpu = use_gpu;
        params.n_gpu_layers = layers;
        params.ssd_weight_auto_host_bytes = 8192;
        mtmd_configure_ssd_projector_fit(params, mtmd_ssd_projector_mode::pockettts);
        const auto result = params.ssd_projector_fit({{&device, room}});
        GGML_ASSERT(result && result->host_bytes == host && result->requires_streaming == stream);
        GGML_ASSERT(result->companion_bytes == 0 && result->device_commit_bytes == 0);
    };
    check_pockettts_fit(true, 1, 8192, 0, false);
    check_pockettts_fit(true, 1, 256, 1536, true);
    check_pockettts_fit(true, 0, 8192, 1792, false);
    check_pockettts_fit(false, 1, 8192, 1792, false);

    ggml_backend_device meta{};
    meta.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_META; };
    common_params meta_params;
    meta_params.mmproj.path = path.string();
    meta_params.devices = {&device, nullptr};
    meta_params.ssd_weight_auto_host_bytes = 8192;
    mtmd_configure_ssd_projector_fit(meta_params, mtmd_ssd_projector_mode::pockettts);
    const auto meta_fit = meta_params.ssd_projector_fit({{&meta, 8192}});
    GGML_ASSERT(meta_fit && meta_fit->host_bytes == 1792 && meta_fit->requires_streaming);

    write("pockettts_gen", "");
    check(true, 8192, 1280, 1280);
    write("fish_s2_gen", "fish_s2_enc");
    check(false, 8192, 1280, 1280);
    check(true, 8192, 1792, 1792);

    const auto check_companion = [&](size_t selected, size_t companion) {
        mtmd_projector_placement result{};
        GGML_ASSERT(mtmd_projector_fit(path.string().c_str(), nullptr, 0, true, false, &result));
        GGML_ASSERT(result.tensor_bytes == selected && result.companion_bytes == companion);
        GGML_ASSERT(result.resident_bytes == 0 && result.allocation_bytes == 0);
    };
    add("a.gen.prosody.blk.0.attn_k.weight", 16);
    add("a.gen.prosody.unused.weight", 32);
    write("tiny_voca", "");
    check_companion(1280, 64);

    add("a.gen.res.output_norm.weight", 32);
    write("voxcpm2_gen", "");
    check_companion(1472, 128);
    std::filesystem::remove(path);
}
