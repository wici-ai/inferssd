// SPDX-License-Identifier: Apache-2.0
#include "options.h"
#include "../common.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-gguf-shards.h"
#include "llama-ssd.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <stdexcept>

std::string common_ssd_option_name(const char * key) {
    std::string option = std::string("--ssd-") + key;
    std::replace(option.begin(), option.end(), '.', '-');
    std::replace(option.begin(), option.end(), '_', '-');
    return option;
}

void common_ssd_enable_auto_host_limit(common_params & params) {
    uint64_t available;
    if (params.use_mlock || params.ssd_weight_budget || params.ssd_weight_auto_host_bytes || !llama_ssd_host_room(available)) {
        return;
    }
    params.ssd_weight_auto_host_bytes = available;
    params.ssd_enabled = true;
    if (!params.ssd_options) {
        common_ssd_prepare(params);
    }
}

void common_ssd_prepare(common_params & params) {
    char error[1024] = {};
    if (!llama_ssd_check_environment(error, sizeof(error))) { throw std::invalid_argument(error); }
    if (!params.ssd_enabled) { return; }
    std::vector<llama_ssd_override> overrides;
    bool ordinary_experts = false;
    for (const auto & entry : params.ssd_overrides) {
        if (entry.first == common_ssd_no_experts_option) {
            ordinary_experts = true;
            continue;
        }
        overrides.push_back({entry.first.c_str(), entry.second.c_str()});
    }
    auto options = std::shared_ptr<llama_ssd_options>(llama_ssd_options_create(params.ssd_settings_file.c_str(),
        overrides.data(), overrides.size(), params.ssd_telemetry_file.c_str(), error, sizeof(error)), llama_ssd_options_free);
    if (!options) { throw std::invalid_argument(error); }
    // The CLI alias applies after the file and canonical overrides have resolved the source.
    if (ordinary_experts && !llama_ssd_options_make_empty_expert_source_explicit(*options, common_ssd_no_experts_option)) {
        throw std::invalid_argument("--no-ssd-experts conflicts with a nonempty expert.source");
    }
    llama_ssd_options_set_layer_events(options.get(), params.ssd_layer_events);
    params.ssd_options = std::move(options);
}

void common_ssd_print_schema() {
    const auto size = llama_ssd_schema_json(nullptr, 0);
    if (!size) { throw std::runtime_error("cannot serialize SSD settings schema"); }
    std::vector<char> output(size);
    if (llama_ssd_schema_json(output.data(), output.size()) != size) {
        throw std::runtime_error("SSD settings schema changed while serializing");
    }
    std::puts(output.data());
}

bool common_ssd_print_projector_bytes(const char * path) {
    try {
        return std::printf("%" PRIu64 "\n", llama_gguf_weight_bytes(path)) > 0 && std::fflush(stdout) == 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return false;
    }
}

bool common_ssd_print_model_facts(const std::string & path, const std::vector<std::string> & shards, bool mtp,
        const std::string & projector) {
    // the files the model loads from, as common_init_from_params takes them
    common_params_model model;
    model.path   = path;
    model.shards = shards;
    const std::vector<std::string> paths = model.get_paths();
    std::vector<const char *> c_paths;
    for (const auto & item : paths) { c_paths.push_back(item.c_str()); }
    std::string facts;
    char error[1024];
    const auto append = [](const char * text, size_t size, void * user) { static_cast<std::string *>(user)->append(text, size); };
    if (!llama_ssd_model_facts(c_paths.data(), c_paths.size(), mtp, append, &facts, error, sizeof error)) {
        std::fprintf(stderr, "error: %s\n", error);
        return false;
    }
    if (!projector.empty()) {
        try {
            const auto sidecar = llama_gguf_weight_facts(projector);
            auto model = nlohmann::ordered_json::parse(facts);
            model["projector"] = {{"files", sidecar.files}, {"tensor_bytes", sidecar.tensor_bytes}};
            facts = model.dump();
        } catch (const std::exception & error) {
            std::fprintf(stderr, "error: %s\n", error.what());
            return false;
        }
    }
    std::fwrite(facts.data(), 1, facts.size(), stdout);
    std::fputc('\n', stdout);
    return std::fflush(stdout) == 0;
}
