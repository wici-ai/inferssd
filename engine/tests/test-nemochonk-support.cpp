#include "chat.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

bool test_nemochonk_pixtral_vision();
bool test_mtmd_image_token_limits();

static bool test_tekken_num3() {
    auto run_case = [](const char * pre, const char * text, const std::vector<std::string> & expected_pieces) -> bool {
        gguf_context * meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "qwen2");
        gguf_set_val_str(meta, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(meta, "tokenizer.ggml.pre", pre);
        const char * tokens[] = {
            "1", "2", "3", "4", "5", "6", "7",
            "12", "23", "45", "56",
            "123", "234", "456", "567", "1234",
            "a", "b", "c", "ab", "abc", "abc1",
            "<|endoftext|>",
        };
        const char * merges[] = {
            "1 2", "12 3", "123 4",
            "2 3", "23 4",
            "4 5", "45 6",
            "5 6", "56 7",
            "a b", "ab c", "abc 1",
        };
        gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tokens, sizeof(tokens) / sizeof(tokens[0]));
        gguf_set_arr_str(meta, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));
        gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 22);
        gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 22);

        llama_model_params params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        llama_model * model = llama_model_init_from_user(meta, nullptr, nullptr, params);
        bool ok = false;
        if (model) {
            const llama_vocab * vocab = llama_model_get_vocab(model);
            llama_token ids[16];
            int n = llama_tokenize(vocab, text, int(std::char_traits<char>::length(text)), ids, 16, false, false);
            if (n == int(expected_pieces.size())) {
                ok = true;
                for (int i = 0; i < n; ++i) {
                    if (expected_pieces[size_t(i)] != tokens[ids[i]]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                std::fprintf(stderr, "tekken-num3 mismatch for pre=%s text=%s got %d tokens\n", pre, text, n);
            }
            llama_model_free(model);
        }
        gguf_free(meta);
        return ok;
    };

    return run_case("tekken-num3", "1234567", { "1", "234", "567" }) &&
           run_case("tekken-num3", "123456",  { "123", "456" }) &&
           run_case("tekken-num3", "abc1234", { "abc", "1", "234" }) &&
           run_case("tekken",      "1234567", { "1", "2", "3", "4", "5", "6", "7" });
}

static bool test_chat_template_model_settings() {
    const std::string base_tmpl =
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'system' -%}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]{%- endif -%}"
        "{%- if message['role'] == 'user' -%}[INST]{{ message['content'] }}[/INST]{%- endif -%}"
        "{%- if message['role'] == 'assistant' -%}"
        "{%- if message['tool_calls'] is defined -%}[TOOL_CALLS]fn[ARGS]{}{%- endif -%}"
        "{{ message['content'] }}</s>{%- endif -%}"
        "{%- endfor -%}";
    const std::string nemochonk_tmpl = "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]" + base_tmpl;

    auto apply = [](const std::string & src) {
        auto tmpls = common_chat_templates_init(nullptr, src);
        common_chat_templates_inputs inputs;
        common_chat_msg msg;
        msg.role = "user";
        msg.content = "hi";
        inputs.messages.push_back(msg);
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        return common_chat_templates_apply(tmpls.get(), inputs);
    };

    const auto has_tok = [](const std::vector<std::string> & toks, const std::string & needle) {
        return std::find(toks.begin(), toks.end(), needle) != toks.end();
    };

    const common_chat_params with_settings = apply(nemochonk_tmpl);
    if (with_settings.format != COMMON_CHAT_FORMAT_PEG_NATIVE ||
        !has_tok(with_settings.preserved_tokens, "[MODEL_SETTINGS]") ||
        !has_tok(with_settings.preserved_tokens, "[/MODEL_SETTINGS]")) {
        std::fprintf(stderr, "expected [MODEL_SETTINGS] preserved in NemoChonk template\n");
        return false;
    }

    const common_chat_params without_settings = apply(base_tmpl);
    if (without_settings.format != COMMON_CHAT_FORMAT_PEG_NATIVE ||
        has_tok(without_settings.preserved_tokens, "[MODEL_SETTINGS]") ||
        has_tok(without_settings.preserved_tokens, "[/MODEL_SETTINGS]")) {
        std::fprintf(stderr, "unexpected [MODEL_SETTINGS] preserved in plain Ministral-3 template\n");
        return false;
    }

    // Response-format JSON schema combined with tools (e.g. Codex CLI --output-schema):
    // grammar must stay eager (not lazy with empty root) and accept both raw and fenced JSON.
    {
        auto tmpls = common_chat_templates_init(nullptr, nemochonk_tmpl);
        common_chat_templates_inputs inputs;
        common_chat_msg msg;
        msg.role = "user";
        msg.content = "return component";
        inputs.messages.push_back(msg);
        common_chat_tool tool;
        tool.name = "lookup";
        tool.description = "lookup a component";
        tool.parameters = R"({"type":"object","properties":{"q":{"type":"string"}},"required":["q"]})";
        inputs.tools.push_back(tool);
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.json_schema = R"({"type":"object","properties":{"component":{"type":"string"}},"required":["component"]})";
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

        const common_chat_params schema_params = common_chat_templates_apply(tmpls.get(), inputs);
        if (schema_params.grammar_lazy || schema_params.grammar.empty() ||
            schema_params.grammar.find("root ::= \n") != std::string::npos ||
            !schema_params.grammar_triggers.empty()) {
            std::fprintf(stderr, "invalid response-format grammar with tools (lazy=%d, len=%zu)\n",
                int(schema_params.grammar_lazy), schema_params.grammar.size());
            return false;
        }
        common_chat_parser_params syntax(schema_params);
        syntax.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        syntax.parse_tool_calls = true;
        syntax.parser.load(schema_params.parser);

        const auto parsed_raw = common_chat_parse("[THINK]plan[/THINK]{\"component\":\"engine\"}", false, syntax);
        if (parsed_raw.reasoning_content != "plan" || parsed_raw.content != "{\"component\":\"engine\"}") {
            std::fprintf(stderr, "raw JSON parse mismatch: reasoning='%s' content='%s'\n",
                parsed_raw.reasoning_content.c_str(), parsed_raw.content.c_str());
            return false;
        }
        const auto parsed_fenced = common_chat_parse(
            "[THINK]plan[/THINK]\n```json\n{\"component\":\"engine\"}\n```", false, syntax);
        if (parsed_fenced.reasoning_content != "plan" ||
            (parsed_fenced.content != "{\"component\":\"engine\"}" &&
             parsed_fenced.content != "{\"component\":\"engine\"}\n")) {
            std::fprintf(stderr, "fenced JSON parse mismatch: reasoning='%s' content='%s'\n",
                parsed_fenced.reasoning_content.c_str(), parsed_fenced.content.c_str());
            return false;
        }
        // Verify the generated GBNF grammar itself compiles cleanly in llama's grammar parser.
        gguf_context * gmeta = gguf_init_empty();
        gguf_set_val_str(gmeta, "general.architecture", "qwen2");
        gguf_set_val_str(gmeta, "tokenizer.ggml.model", "gpt2");
        const char * gtoks[] = { "{", "}", "\"", ":", ",", "a", " ", "\n", "`", "[", "]", "<|endoftext|>" };
        const char * gmerges[] = { "{ }" };
        gguf_set_arr_str(gmeta, "tokenizer.ggml.tokens", gtoks, sizeof(gtoks) / sizeof(gtoks[0]));
        gguf_set_arr_str(gmeta, "tokenizer.ggml.merges", gmerges, sizeof(gmerges) / sizeof(gmerges[0]));
        gguf_set_val_u32(gmeta, "tokenizer.ggml.bos_token_id", 11);
        gguf_set_val_u32(gmeta, "tokenizer.ggml.eos_token_id", 11);
        llama_model_params gparams = llama_model_default_params();
        gparams.vocab_only = true;
        gparams.n_gpu_layers = 0;
        llama_model * gmodel = llama_model_init_from_user(gmeta, nullptr, nullptr, gparams);
        bool grammar_ok = false;
        if (gmodel) {
            llama_sampler * gsampler = llama_sampler_init_grammar(
                llama_model_get_vocab(gmodel), schema_params.grammar.c_str(), "root");
            grammar_ok = gsampler != nullptr;
            if (gsampler) {
                llama_sampler_free(gsampler);
            }
            llama_model_free(gmodel);
        }
        gguf_free(gmeta);
        if (!grammar_ok) {
            std::fprintf(stderr, "response-format grammar failed to parse:\n%s\n", schema_params.grammar.c_str());
            return false;
        }
    }

    return true;
}

int main() {
    llama_backend_init();
    const bool ok = test_tekken_num3() &&
                    test_nemochonk_pixtral_vision() &&
                    test_mtmd_image_token_limits() &&
                    test_chat_template_model_settings();
    llama_backend_free();
    if (ok) {
        std::printf("NEMOCHONK_SUPPORT_PASS\n");
    }
    return ok ? 0 : 1;
}
