#include "arg.h"
#include "common.h"
#include "download.h"
#include "llama-ssd.h"
#include "../src/llama-ext.h"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static std::vector<char *> list_str_to_char(std::vector<std::string> & argv) {
    std::vector<char *> res;
    for (auto & arg : argv) {
        res.push_back(const_cast<char *>(arg.data()));
    }
    return res;
}

// --shard/--ple (upstream llama.cpp 9581154a): every value is kept, in order, across the alias, repeated options,
// comma separated and quoted values and LLAMA_ARG_SHARD; the model loads from the model path, then each shard once.
static void test_ple_args() {
    std::vector<std::string> argv;
#ifndef _WIN32
    const char * previous = getenv("LLAMA_ARG_SHARD");
    const bool had_previous = previous != nullptr;
    const std::string saved_shards = previous ? previous : "";
    unsetenv("LLAMA_ARG_SHARD");
#endif
    printf("test-arg-parser: test extra GGUF shards\n\n");
    common_params shard_params;
    argv = {"binary_name", "-m", "model.gguf", "--shard", "first.gguf,\"table,quant.gguf\"",
            "--ple", "third.gguf", "--shard", "first.gguf", "--ple", "model.gguf"};
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), shard_params, LLAMA_EXAMPLE_COMMON));
    const std::vector<std::string> expected_shards = {"first.gguf", "table,quant.gguf", "third.gguf", "first.gguf", "model.gguf"};
    assert(shard_params.model.shards == expected_shards);
    const std::vector<std::string> expected_paths = {"model.gguf", "first.gguf", "table,quant.gguf", "third.gguf"};
    assert(shard_params.model.get_paths() == expected_paths);

    common_params no_shards;
    argv = {"binary_name", "-m", "model.gguf"};
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), no_shards, LLAMA_EXAMPLE_COMMON));
    assert(no_shards.model.get_paths() == std::vector<std::string>{"model.gguf"});

#ifndef _WIN32
    printf("test-arg-parser: test extra GGUF shards from the environment and the command line\n\n");
    setenv("LLAMA_ARG_SHARD", "env.gguf,\"env,quant.gguf\"", true);
    common_params env_shards;
    argv = {"binary_name", "-m", "model.gguf", "--ple", "cli.gguf"};
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), env_shards, LLAMA_EXAMPLE_COMMON));
    const std::vector<std::string> expected_env_shards = {"env.gguf", "env,quant.gguf", "cli.gguf"};
    assert(env_shards.model.shards == expected_env_shards);
    unsetenv("LLAMA_ARG_SHARD");
    if (had_previous) {
        setenv("LLAMA_ARG_SHARD", saved_shards.c_str(), true);
    }
#endif
}

static void test_ssd_weight_fit_args() {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
    printf("test-arg-parser: test native SSD weight fitting and MTP shard arguments\n\n");
    common_params auto_weights;
    std::vector<std::string> argv = {
        "binary_name", "-m", "model.gguf", "--fit", "on", "--ssd-weight-auto-host-bytes", "4294967296",
        "--ple", "other-shard.gguf", "--spec-type", "draft-mtp", "--spec-draft-model", "mtp-head.gguf",
        "--ssd-expert-fit-defaults", R"({"batch":512,"ubatch":128})", "--ssd-place-costs", "cpu_fixed_us=204",
    };
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), auto_weights, LLAMA_EXAMPLE_SERVER));
    assert(auto_weights.fit_params && auto_weights.ssd_enabled);
    assert(auto_weights.ssd_weight_auto_host_bytes == 4294967296ULL);
    assert(!auto_weights.ssd_weight_budget);
    assert(auto_weights.ssd_expert_batch_default == 512 && auto_weights.ssd_expert_ubatch_default == 128);
    const decltype(auto_weights.ssd_overrides) expected_overrides = {{"place.costs", "cpu_fixed_us=204"}};
    assert(auto_weights.ssd_overrides == expected_overrides);
    assert(!auto_weights.main_gpu_explicit);
    assert(common_model_params_to_llama(auto_weights).split_mode == LLAMA_SPLIT_MODE_LAYER);
    const std::vector<std::string> paths = {"model.gguf", "other-shard.gguf", "mtp-head.gguf"};
    assert(auto_weights.model.get_paths() == paths);

    common_params invalid_defaults;
    argv = {"binary_name", "-m", "model.gguf", "--ssd-expert-fit-defaults", R"({"place.costs":"cpu_fixed_us=204"})"};
    assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), invalid_defaults, LLAMA_EXAMPLE_SERVER));

    common_params explicit_weights;
    argv = {"binary_name", "-m", "model.gguf", "--ssd-weight-budget-mib", "64", "--split-mode", "none", "-mg", "0"};
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), explicit_weights, LLAMA_EXAMPLE_SERVER));
    assert(explicit_weights.ssd_enabled && explicit_weights.ssd_weight_budget == (64ULL << 20));
    assert(!explicit_weights.ssd_weight_auto_host_bytes);
    assert(explicit_weights.main_gpu_explicit);
    assert(common_model_params_to_llama(explicit_weights).split_mode == LLAMA_SPLIT_MODE_NONE);
#endif
}

static void test_ssd_expert_source_args() {
    printf("test-arg-parser: resolve the SSD expert loader before fitting\n\n");
    const llama_ssd_override cli_alias[] = {{"--no-ssd-experts", ""}};
    char error[1024] = {};
    assert(!llama_ssd_options_create(nullptr, cli_alias, 1, nullptr, error, sizeof(error)));
    assert(std::string(error).find("unknown key") != std::string::npos);

    auto parse = [](common_params & params, std::vector<std::string> args) {
        args.insert(args.begin(), {"binary_name", "-m", "model.gguf"});
        return common_params_parse(args.size(), list_str_to_char(args).data(), params, LLAMA_EXAMPLE_SERVER);
    };
    auto ordinary = [&](std::vector<std::string> args, uint64_t budget = 0) {
        common_params params;
        assert(parse(params, args));
        assert(params.ssd_enabled && params.ssd_options && !llama_ssd_options_can_infer_experts(params.ssd_options.get()));
        assert(!llama_ssd_options_has_experts(params.ssd_options.get()));
        const auto model = common_model_params_to_llama(params);
        assert(model.ssd_weights_dense_only && !model.check_tensor_split && !model.defer_experts);
        assert(model.ssd_weight_budget == budget);
    };
    const std::string sources = R"(["experts.gguf"])";
    ordinary({"--no-ssd-experts", "--ssd-weight-budget-mib", "64"}, 64ULL << 20);
    ordinary({"--ssd-weight-budget-mib", "64", "--no-ssd-experts"}, 64ULL << 20);
    ordinary({"--ssd-expert-source", "[ ]", "--defer-experts"});
    ordinary({"--defer-experts", "--no-ssd-experts"});

    common_params rejected;
    assert(!parse(rejected, {"--no-ssd-experts", "--ssd-expert-source", sources}));
    assert(!parse(rejected, {"--ssd-expert-source", sources, "--no-ssd-experts"}));

    common_params defaults;
    assert(parse(defaults, {"--ssd-weight-budget-mib", "64", "--defer-experts"}));
    assert(llama_ssd_options_can_infer_experts(defaults.ssd_options.get()));
    const auto default_model = common_model_params_to_llama(defaults);
    assert(!default_model.ssd_weights_dense_only && default_model.defer_experts);
    assert(default_model.ssd_weight_budget == (64ULL << 20));

    common_params grouped;
    assert(parse(grouped, {"--ssd-expert-source", sources, "--defer-experts"}));
    assert(llama_ssd_options_has_experts(grouped.ssd_options.get()));
    assert(!llama_ssd_options_can_infer_experts(grouped.ssd_options.get()));
    const auto grouped_model = common_model_params_to_llama(grouped);
    assert(grouped_model.check_tensor_split && grouped_model.defer_experts);

    const auto settings = std::filesystem::temp_directory_path() /
        ("inferssd-arg-parser-" + std::to_string(std::random_device{}()) + ".ssd");
    auto write_settings = [&](const std::string & source) {
        std::ofstream out(settings);
        out << "inferssd-settings 1\nexpert.source = " << source << '\n';
        out.close();
        assert(out);
    };
    write_settings(sources);
    assert(!parse(rejected, {"--no-ssd-experts", "--ssd-settings", settings.string()}));
    assert(!parse(rejected, {"--ssd-settings", settings.string(), "--no-ssd-experts"}));
    ordinary({"--no-ssd-experts", "--ssd-settings", settings.string(), "--ssd-expert-source", "[]"});
    ordinary({"--ssd-settings", settings.string(), "--ssd-expert-source", "[]", "--no-ssd-experts"});
    write_settings("[]");
    ordinary({"--ssd-settings", settings.string(), "--defer-experts"});
    ordinary({"--ssd-settings", settings.string(), "--no-ssd-experts"});
    assert(std::filesystem::remove(settings));
}

int main(int argc, char ** args) {
    test_ple_args();
    test_ssd_weight_fit_args();
    test_ssd_expert_source_args();
    if (argc == 2 && std::string(args[1]) == "--ple-only") {
        return 0;
    }
    common_params params;

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    // negated arg
    argv = {"binary_name", "--no-mmap"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));


    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    common_params suffix_params;
    assert(suffix_params.sampling.reasoning_budget_suffix.empty());
    argv = {"binary_name", "--reasoning-budget-suffix", "<|open|>response<|sep|>"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), suffix_params, LLAMA_EXAMPLE_SERVER));
    assert(suffix_params.sampling.reasoning_budget_suffix == "<|open|>response<|sep|>");

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_MMAP", "0", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.use_mmap == false);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}
